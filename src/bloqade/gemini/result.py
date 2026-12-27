from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Self, Generic, TypeVar
from dataclasses import field, replace, dataclass
from collections.abc import Callable, Sequence

import numpy as np
from bloqade.core.device import Result

if TYPE_CHECKING:
    from bloqade.lanes.analysis.atom.analysis import PostProcessing

RetType = TypeVar("RetType")


@dataclass(kw_only=True)
class GeminiResult(Result, ABC, Generic[RetType]):
    """Result view over stored Gemini shots.

    Merge-oriented methods assume each selected task ID has the same subtask
    structure. Post-processing is applied to each selected subtask's flat shot
    array.

    Raw SLM result properties reconstruct their measurement mapping by compiling
    the stored kernel with the locally installed Bloqade Lanes compiler
    and Gemini physical architecture. The reconstructed mapping is valid only
    when those match the compiler and architecture used for remote execution.

    Attributes:
        storage (StorageBackend): Storage backend that holds shots and task
            metadata.
        shot_filter (ShotFilter): Filter used when reading shots and deriving
            subtask scope. Defaults to the DETECTED frame type.
    """

    _compiled: (
        tuple[dict[int, str], dict[int, tuple[Callable, PostProcessing]]] | None
    ) = field(default=None, init=False, repr=False, compare=False)

    @staticmethod
    @abstractmethod
    def _program_postprocessing(kernel_json: str) -> tuple[Callable, PostProcessing]:
        """Decode one stored program and build its frame mapper and return functions."""

    @staticmethod
    def _sorted_bits(mapper, shots):
        return mapper(shots, invert=False)

    def _program_contents_by_index(self, task_ids: tuple[str, ...]) -> dict[int, str]:
        """Return one kernel payload per selected program index.

        Program indices are local to a task. Multiple selected task IDs may
        reuse an index only when the serialized kernel contents are identical.
        """
        programs_by_index: dict[int, tuple[str, str]] = {}
        for program in self.storage.get_programs(task_ids=task_ids):
            idx = program["program_index"]
            task_id = program["task_id"]
            content = program["content"]
            previous = programs_by_index.get(idx)
            if previous is not None and previous[1] != content:
                raise ValueError(
                    "Selected task IDs contain different kernels for "
                    f"program_index={idx}: {previous[0]!r} and {task_id!r}. "
                    "Narrow the result view to compatible task IDs."
                )
            programs_by_index[idx] = (task_id, content)

        return {idx: content for idx, (_, content) in programs_by_index.items()}

    def _slm_postprocessing_functions(self, task_ids: tuple[str, ...]) -> dict[
        int,
        tuple[Callable[..., list[list[bool]]], PostProcessing[RetType]],
    ]:
        """Decode stored programs and build SLM-frame postprocessors.

        Recheck the selected programs on each read. Appending a task may
        introduce a different kernel at an existing program index. Reuse
        compiled mappings only while the serialized programs are unchanged.
        Callers select their SLM bit convention through the mapper's
        ``invert`` keyword argument.
        """
        contents = self._program_contents_by_index(task_ids)
        if self._compiled is None or self._compiled[0] != contents:
            functions = {
                idx: self._program_postprocessing(content)
                for idx, content in contents.items()
            }
            self._compiled = contents, functions
        return self._compiled[1]

    def postprocessing_functions(
        self,
    ) -> dict[int, tuple[Callable[..., list[list[bool]]], PostProcessing[RetType]]]:
        """Return the SLM-frame mapper and post-processor for each program.

        This was the compact-shot entry point, for stores whose bitstrings
        were already in physical measurement order. Nothing produces that
        format any more, so it is now an alias for
        ``_slm_postprocessing_functions`` and returns a
        ``(slm_to_raw, post_processing)`` pair per program index rather than
        a bare callable.
        """
        task_ids = tuple(sorted({row["task_id"] for row in self.full_subtasks()}))
        return self._slm_postprocessing_functions(task_ids)

    def _frame_data(self, frame_type: str):
        """Use the same task IDs for the frame and its postprocessors."""
        rows = self.full_subtasks()
        task_ids = tuple(sorted({row["task_id"] for row in rows}))
        functions = self._slm_postprocessing_functions(task_ids)
        frame = replace(
            self,
            shot_filter=replace(
                self.shot_filter, task_ids=task_ids, frame_type=frame_type
            ),
        )
        programs = {row["subtask_index"]: row["program_index"] for row in rows}
        for idx, shots in zip(sorted(programs), frame.shot_results(), strict=True):
            mapper, post = functions[programs[idx]]
            if frame_type == "SORTED":
                yield self._sorted_bits(mapper, shots), post
            else:
                yield mapper(shots, invert=True), post

    @property
    def measurements(self) -> Sequence[Sequence[Sequence[bool]]]:
        """
        Returns a nested list of "[subtask[shot_per_subtask[measurement_val]]]",
        where `list[i]` represents the results for subtask `i`, `list[i][j]` represents the results for subtask `i` and shot `j`, and `list[i][j][k]` represents the specific measurement value for subtask `i` and shot `j`.

        True indicates a projective measurement of the |1> state or atom loss; False indicates a projective measurement of the |0> state.
        > To be specific, True means that the atom was not detected, meaning that it could be lost or in an excited state. False means the atom was detected, so it was in the ground state.
        """
        return [bits for bits, _ in self._frame_data("DETECTED")]

    @property
    def return_values(self) -> Sequence[Sequence[RetType]]:
        """Return canonical logical values reconstructed from raw SLM shots.

        Results are grouped as ``subtask -> shot -> kernel return value``.
        Raw shots remain available through ``shot_results``.
        """
        return [
            list(post.emit_return(bits)) for bits, post in self._frame_data("DETECTED")
        ]

    @property
    def detectors(self) -> Sequence[Sequence[Sequence[bool]]]:
        """
        Returns a nested list of "[subtask[shot_per_subtask[detector_val]]]",
        where `list[i]` represents the results for subtask `i`, `list[i][j]` represents the results for subtask `i` and shot `j`, and `list[i][j][k]` represents the specific detector value for subtask `i` and shot `j`.
        """
        return [
            list(post.emit_detectors(bits))
            for bits, post in self._frame_data("DETECTED")
        ]

    @property
    def observables(self) -> Sequence[Sequence[Sequence[bool]]]:
        """
        Returns a nested list of "[subtask[shot_per_subtask[observable_val]]]",
        where `list[i]` represents the results for subtask `i`, `list[i][j]` represents the results for subtask `i` and shot `j`, and `list[i][j][k]` represents the specific observable value for subtask `i` and shot `j`.
        """
        return [
            list(post.emit_observables(bits))
            for bits, post in self._frame_data("DETECTED")
        ]

    @property
    def filling_at_start(self) -> Sequence[Sequence[Sequence[bool]]]:
        """
        Returns a nested list of "[subtask[shot_per_subtask[filling_val]]]",
        where `list[i]` represents the results for subtask `i`, `list[i][j]` represents the results for subtask `i` and shot `j`, and `list[i][j][k]` represents the specific filling value for subtask `i` and shot `j`.

        True indicates that the atom was present in the sorted frame; False indicates that the atom was not present in the sorted frame.
        """
        return [bits for bits, _ in self._frame_data("SORTED")]

    def postselect_on_fully_filled(self) -> Self:
        """Return a result view containing only fully filled shots.

        The predicate reads the ``SORTED`` SLM frame and projects it through
        the stored kernel's SLM-to-raw mapping. A shot is kept only when every
        mapped physical-measurement bit is true. The returned result preserves
        this result's output frame selection, which is normally ``DETECTED``.
        """
        program_index_by_subtask = {
            (subtask["task_id"], subtask["subtask_index"]): subtask["program_index"]
            for subtask in self.full_subtasks()
        }
        task_ids = tuple(sorted({task_id for task_id, _ in program_index_by_subtask}))
        slm_postprocessing_functions = self._slm_postprocessing_functions(task_ids)

        def is_fully_filled(shot) -> bool:
            program_index = program_index_by_subtask[(shot.task_id, shot.subtask_index)]
            slm_to_raw = slm_postprocessing_functions[program_index][0]
            raw_shot = self._sorted_bits(
                slm_to_raw, np.asarray([shot.bitstring], dtype=bool)
            )
            return bool(np.all(raw_shot))

        return self.where_shots(
            is_fully_filled,
            predicate_filter=replace(
                self.shot_filter, task_ids=task_ids, frame_type="SORTED"
            ),
        )
