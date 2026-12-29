"""Flagged logical S from Dasu and Criger, arXiv:2603.24573, Sec. 4, Fig. 14."""

from typing import Literal

from bloqade.types import Register, MeasurementResult
from kirin.dialects import ilist

from bloqade.gemini import physical
from bloqade.gemini.steane_defaults import set_detector

from .steane import Steane7


@physical.kernel(verify=False)
def _extract_z(data: Register, anc: Register):
    """Extract the three Z syndromes into a verified encoded |+> target.

    Prepare |0> with Goto's eight-CX encoder and verify its logical Z
    (Sci. Rep. 6, 19578). The last atom retains the verification result.
    Transversal H gives |+>, so the transversal CX reveals only the syndrome.
    """
    physical.broadcast.h([anc[0], anc[5], anc[6]])
    physical.broadcast.cx([anc[0], anc[5], anc[6]], [anc[1], anc[4], anc[3]])
    physical.broadcast.cx([anc[6], anc[5], anc[0]], [anc[4], anc[2], anc[3]])
    physical.broadcast.cx([anc[5], anc[3]], [anc[1], anc[2]])
    for i in (1, 3, 4):
        physical.cx(anc[i], anc[7])
    physical.broadcast.h(anc[:7])
    physical.broadcast.cx(data, anc[:7])


@physical.kernel(verify=False)
def _prepare_cat(cat: Register):
    """Verify a three-atom cat with an endpoint parity on its fourth atom."""
    physical.h(cat[0])
    physical.cx(cat[0], cat[1])
    physical.cx(cat[1], cat[2])
    physical.cx(cat[2], cat[3])
    physical.cx(cat[0], cat[3])


@physical.kernel(verify=False)
def _s_without_ancillas(data: Register):
    """Apply S to the logical Z parity on data atoms 0, 1 and 5."""
    physical.cx(data[5], data[1])
    physical.cx(data[1], data[0])
    physical.s(data[0])
    physical.cx(data[1], data[0])
    physical.cx(data[5], data[1])


class FlaggedSteane7(Steane7):
    """Steane7 with a nontransversal flag-protected S on one block.

    Set `use_ancillas=False` to keep the nontransversal S but omit its
    flags, syndrome extraction and gate detectors. The three data checks
    remain. Only the default circuit has the fault protection described below.

    The circuit in Fig. 14 of https://arxiv.org/abs/2603.24573 measures
    how S conjugates logical X using two verified cats. Two verified Steane
    ancillas extract Z syndromes around the phase rotation. Each call uses
    26 fresh atoms. The first 16 hold the two syndrome blocks and their
    verification bits, the next eight hold the two cats and their checks,
    and the last two compare data bits before and after the gadget.

    Each cat has random individual X outcomes and even total parity in
    the ideal circuit. Terminal readout gives three Steane checks per block,
    fourteen detectors per S, and the raw logical Z observable. Accept the
    zero detector record for postselection. For Z and Y readout,
    test_flagged_steane.py constructs an offline lookup from each single-fault
    detector record to the required correction of the logical measurement.

    The distance-three gate starts at an encoded input, after the ordinary
    Steane7 encoder. It includes single-atom Pauli faults, arbitrary two-atom
    Paulis at native entangling gates, ancilla preparation and readout flips.
    The closing measurement supplies Steane checks in the readout basis.
    """

    def __init__(self, *, use_ancillas: bool = True):
        if not use_ancillas:
            self.s = _s_without_ancillas

    @physical.kernel(verify=False)
    def s(data: Register) -> Register:
        anc = physical.qalloc(26)
        az = anc[24:26]
        a = anc[16:20]
        b = anc[20:24]
        # The paper's q0,q1,q2 and q1,q4,q6 are our 0,1,5 and 1,2,6.
        x_support = [data[1], data[2], data[6]]
        physical.broadcast.cx(data[:2], az)
        _prepare_cat(a)
        _prepare_cat(b)
        physical.broadcast.cx(a[:3], x_support)
        physical.broadcast.cx(b[:3], x_support)

        _extract_z(data, anc[:8])
        _s_without_ancillas(data)
        _extract_z(data, anc[8:16])

        # Close each controlled-X check with S X S† = Y = i X Z.
        # The controlled i on the last spoke is an S on its cat control.
        for cat in (b, a):
            physical.broadcast.cz(cat[:3], x_support)
            physical.s(cat[2])
            physical.broadcast.cx(cat[:3], x_support)
            physical.broadcast.h(cat[:3])
        physical.broadcast.cx(data[:2], az)
        return anc

    @physical.kernel(verify=False)
    def s_detectors(anc: ilist.IList[MeasurementResult, Literal[26]]):
        """Check the two verified syndrome blocks, two cats and two outer flags."""

        def syndrome(block):
            return set_detector(block[:7]) + [physical.set_detector([block[7]], [])]

        def cat(bits):
            return [
                physical.set_detector(bits[:3], []),
                physical.set_detector([bits[3]], []),
            ]

        return (
            syndrome(anc[:8])
            + syndrome(anc[8:16])
            + cat(anc[16:20])
            + cat(anc[20:24])
            + [
                physical.set_detector([anc[24]], []),
                physical.set_detector([anc[25]], []),
            ]
        )
