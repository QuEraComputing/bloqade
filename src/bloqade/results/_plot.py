"""Probability charts for Analysis. Matplotlib is an optional dependency."""

from __future__ import annotations

from math import ceil, fsum
from heapq import nsmallest
from typing import TYPE_CHECKING
from numbers import Integral
from textwrap import wrap
from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_NAVY = "#1A2340"
_SLATE = "#323844"
_GRID = "#E6E8EB"
_COLORS = ("#8A40F7", "#FF5900")


@dataclass(frozen=True)
class Distribution:
    """Keep shot data sparse and state data numeric until outcomes are selected."""

    probabilities: Mapping[str, float] | NDArray[np.float64]
    basis: str
    source: str

    def candidates(self, limit: int | None) -> set[str]:
        p = self.probabilities
        if isinstance(p, np.ndarray):
            if limit is None or limit >= len(p):
                indices = np.flatnonzero(p)
            else:
                cutoff = np.partition(p, -limit)[-limit]
                indices = np.flatnonzero(p > cutoff)
                if cutoff > 0:
                    # Resolve ties in displayed bitstring order, including uniform states.
                    tied = np.flatnonzero(p == cutoff)[: limit - len(indices)]
                    indices = np.concatenate((indices, tied))
            return {f"{i:0{len(self.basis)}b}" for i in indices}
        if limit is None or limit >= len(p):
            return set(p)
        return set(nsmallest(limit, p, key=lambda key: (-p[key], key)))

    def weight(self, key: str) -> float:
        p = self.probabilities
        if isinstance(p, np.ndarray):
            return float(p[int(key, 2)])
        return p.get(key, 0.0)

    def remainder(self, kept: set[str]) -> float:
        """Sum the tail directly to preserve small masses lost in 1 - sum(kept)."""
        p = self.probabilities
        if isinstance(p, np.ndarray):
            mask = np.ones(len(p), dtype=bool)
            mask[[int(key, 2) for key in kept]] = False
            return float(np.sum(p, where=mask))
        return fsum(value for key, value in p.items() if key not in kept)


def _bars(
    series: list[Distribution], number_to_keep: int | None, sort: str
) -> tuple[list[str], list[list[float]]]:
    """Select one shared set of outcomes and conserve mass in each series."""
    if number_to_keep is not None:
        if (
            isinstance(number_to_keep, bool)
            or not isinstance(number_to_keep, Integral)
            or number_to_keep < 1
        ):
            raise ValueError("number_to_keep must be a positive integer or None.")
        number_to_keep = int(number_to_keep)
    if sort not in ("outcome", "probability"):
        raise ValueError("sort must be 'outcome' or 'probability'.")

    # A top outcome by maximum probability must be a top outcome in at least
    # one series. Read its *actual* weight in both series, even below the cutoff.
    candidates = series[0].candidates(number_to_keep)
    if len(series) == 2:
        candidates.update(series[1].candidates(number_to_keep))

    def rank(key: str) -> tuple[float, str]:
        return -max(s.weight(key) for s in series), key

    if number_to_keep is not None and len(candidates) > number_to_keep:
        candidates = set(nsmallest(number_to_keep, candidates, key=rank))
    labels = sorted(candidates, key=rank if sort == "probability" else None)
    values = [[s.weight(key) for key in labels] for s in series]
    if number_to_keep is not None and len(labels) == number_to_keep:
        kept = set(labels)
        tails = [s.remainder(kept) for s in series]
        if any(tails):
            labels.append("Other")
            for row, tail in zip(values, tails):
                row.append(tail)
    return labels, values


def _percent(p: float) -> str:
    if p == 0:
        return ""
    if p < 0.001:
        return "<0.1%"
    if 0.999 < p < 1:
        return ">99.9%"
    return f"{p * 100:.1f}".removesuffix(".0") + "%"


def _draw_bars(
    ax: Axes,
    series: list[Distribution],
    labels: list[str],
    values: list[list[float]],
    available: float,
    body: str,
    bar_labels: bool,
) -> None:
    """Draw each series in a fixed position within every outcome group."""
    n = len(labels)
    group_width = min(0.76, len(series) * 84 / available)
    bar_width = group_width / len(series)
    handles = []
    for i, (row, data) in enumerate(zip(values, series)):
        offset = (i - (len(series) - 1) / 2) * bar_width
        source = data.source
        if len(series) == 2 and series[0].source == series[1].source:
            source = f"{'AB'[i]} · {source}"
        bars = ax.bar(
            [j + offset for j in range(n)],
            row,
            width=0.91 * bar_width,
            color=_COLORS[i],
            linewidth=0,
            edgecolor="white",
            label=source,
        )
        handles.append(bars)
        if labels[-1] == "Other":
            bars.patches[-1].set_hatch("///")
        if bar_labels and available * bar_width >= 30:
            ax.bar_label(
                bars,
                labels=[_percent(p) for p in row],
                padding=5,
                fontsize=9,
                color=_NAVY,
                fontfamily=body,
            )
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.015),
        borderaxespad=0,
        borderpad=0,
        ncols=len(series),
        frameon=False,
        handlelength=1.2,
        handletextpad=0.6,
        labelcolor=_SLATE,
        prop={"family": body, "size": 10},
    )


def plot_distribution(
    series: list[Distribution],
    *,
    number_to_keep: int | None,
    sort: str,
    bar_labels: bool,
    title: str | None,
    ax: Axes | None,
) -> Axes:
    labels, values = _bars(series, number_to_keep, sort)
    try:
        from matplotlib import font_manager
        from matplotlib.ticker import MaxNLocator
        from matplotlib.layout_engine import ConstrainedLayoutEngine
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise ImportError("Install 'bloqade[atom-vis]' to plot distributions.") from exc

    basis = series[0].basis
    n = len(labels)
    if ax is None:
        import matplotlib.pyplot as plt

        width = min(16, max(6.6, 1.2 + n * (0.76 if len(series) == 1 else 1.36)))
        height = 4.6 + max(0, len(basis) - 8) / 12
        _, ax = plt.subplots(
            figsize=(width, height),
            facecolor="white",
            layout=ConstrainedLayoutEngine(w_pad=0.18, h_pad=0.18),
        )
        if title is None:
            title = "Outcome probabilities"

    fonts = font_manager.get_font_names()
    body = "DM Sans" if "DM Sans" in fonts else "DejaVu Sans"
    # Some versions of Matplotlib see only the thin face of variable fonts.
    heading = next(
        (
            face.name
            for face in font_manager.fontManager.ttflist
            if face.name == "Outfit" and face.weight in (400, 500, "normal", "medium")
        ),
        body,
    )
    mono = next(
        (font for font in ("SF Mono", "Menlo", "Consolas") if font in fonts),
        "DejaVu Sans Mono",
    )
    ax.set_facecolor("white")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(False, which="both")
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.tick_params(
        axis="both", which="both", length=0, pad=8, labelsize=10, colors=_SLATE
    )
    if title:
        ax.set_title(
            title,
            loc="left",
            y=1,
            pad=29,
            color=_NAVY,
            fontsize=16,
            fontfamily=heading,
            fontweight="normal",
        )

    # Work in points so layout choices are independent of the export DPI.
    available = max(0.01, ax.get_window_extent().width * 72 / ax.figure.dpi / n)
    _draw_bars(ax, series, labels, values, available, body, bar_labels)

    ax.set_xlim(-0.5, n - 0.5)
    peak = max(map(max, values))
    top = peak * 1.17
    ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 4, 5, 10]).tick_values(0, peak)
    ax.set_yticks([t for t in ticks if t <= min(1, top)])
    ax.yaxis.set_major_formatter(lambda x, _: f"{100 * x:g}%")
    ax.set_ylim(0, top)
    rotation = 90 if 6 * max(map(len, labels)) + 8 > available else 0
    step = ceil(13 / available)
    indices = list(range(0, n, step))
    if labels[-1] == "Other" and indices[-1] != n - 1:
        indices[-1] = n - 1
    ax.set_xticks(
        indices, [labels[i] for i in indices], fontfamily=mono, rotation=rotation
    )
    if len(basis) > 4 and len(set(basis)) == 1:
        basis = basis[0]
    xlabel = f"Outcome ({basis} basis)"
    if len(basis) > 24:
        xlabel = "Outcome in measurement basis\n" + "\n".join(wrap(basis, 32))
    ax.set_xlabel(
        xlabel,
        labelpad=7,
        color=_NAVY,
        fontfamily=body,
        fontsize=11,
    )
    ax.set_ylabel("Probability", labelpad=10, color=_NAVY, fontfamily=body, fontsize=11)
    for tick in ax.get_yticklabels():
        tick.set_fontfamily(body)
    return ax
