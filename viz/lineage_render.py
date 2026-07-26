"""Color agents by novel mutation lineage ID."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

WILD_COLOR = np.array([0.75, 0.75, 0.78, 0.55])

LINEAGE_PALETTE = np.array(
    [
        [0.90, 0.10, 0.15, 0.95],
        [0.10, 0.55, 0.95, 0.95],
        [0.15, 0.75, 0.25, 0.95],
        [0.95, 0.55, 0.10, 0.95],
        [0.65, 0.20, 0.75, 0.95],
        [0.10, 0.85, 0.85, 0.95],
        [0.95, 0.85, 0.10, 0.95],
        [0.55, 0.25, 0.15, 0.95],
    ]
)


def lineage_facecolors(lineage_id: np.ndarray) -> np.ndarray:
    colors = np.tile(WILD_COLOR, (lineage_id.size, 1))
    active = lineage_id > 0
    if not active.any():
        return colors
    palette_idx = (lineage_id[active] - 1) % len(LINEAGE_PALETTE)
    colors[active] = LINEAGE_PALETTE[palette_idx]
    return colors


def scatter_by_lineage(
    ax: Axes,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    lineage_id: np.ndarray,
    *,
    size: float = 12.0,
    alpha: float = 0.9,
) -> plt.PathCollection:
    return ax.scatter(
        pos_x,
        pos_y,
        c=lineage_facecolors(lineage_id),
        s=size,
        alpha=alpha,
        edgecolors="white",
        linewidths=0.15,
        zorder=2,
    )


def add_lineage_legend(ax: Axes, lineage_id: np.ndarray, max_entries: int = 6) -> None:
    unique = np.unique(lineage_id[lineage_id > 0])
    if unique.size == 0:
        ax.text(
            0.02, 0.98, "No novel lineages yet",
            transform=ax.transAxes, va="top", fontsize=8, color="0.3",
        )
        return
    show = unique[:max_entries]
    handles = [
        plt.Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor=LINEAGE_PALETTE[(int(lid) - 1) % len(LINEAGE_PALETTE)],
            markersize=8,
            label=f"Lineage {int(lid)}",
        )
        for lid in show
    ]
    if unique.size > max_entries:
        handles.append(
            plt.Line2D([0], [0], color="none", label=f"+{unique.size - max_entries} more")
        )
    handles.insert(
        0,
        plt.Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=WILD_COLOR[:3], markersize=8, label="Wild-type",
        ),
    )
    ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.85)
