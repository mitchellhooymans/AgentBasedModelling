"""Species coloring for spatial plots and video."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from scipy.cluster.vq import kmeans2


SPECIES_COLORS = np.array(
    [
        [0.121, 0.466, 0.705, 1.0],
        [1.000, 0.498, 0.054, 1.0],
        [0.172, 0.627, 0.172, 1.0],
        [0.839, 0.152, 0.156, 1.0],
        [0.580, 0.404, 0.741, 1.0],
        [0.549, 0.337, 0.294, 1.0],
        [0.890, 0.467, 0.761, 1.0],
        [0.498, 0.498, 0.498, 1.0],
    ]
)


def infer_species_labels(
    trait_coop: np.ndarray,
    trait_temp_opt: np.ndarray | None = None,
    *,
    n_species: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Post-hoc species assignment when species_id not stored in artifact."""
    if trait_temp_opt is None:
        features = trait_coop.reshape(-1, 1)
    else:
        features = np.column_stack((trait_coop, trait_temp_opt))
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
    k = min(n_species, features.shape[0])
    if k <= 1:
        return np.zeros(features.shape[0], dtype=np.int64)
    _, labels = kmeans2(features, k, minit="++", seed=seed)
    return labels.astype(np.int64)


def resolve_species_ids(
    data: dict[str, np.ndarray],
    *,
    n_species: int = 4,
) -> np.ndarray:
    if "species_id" in data:
        ids = data["species_id"].astype(np.int64)
        ids[ids < 0] = 0
        return ids
    temp = data.get("trait_temp_opt")
    return infer_species_labels(data["trait_coop"], temp, n_species=n_species)


def species_facecolors(species_id: np.ndarray) -> np.ndarray:
    palette = SPECIES_COLORS
    return palette[species_id % len(palette)]


def scatter_by_species(
    ax: Axes,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    species_id: np.ndarray,
    *,
    size: float = 12.0,
    alpha: float = 0.9,
    edgecolors: str = "white",
    linewidths: float = 0.2,
) -> plt.PathCollection:
    colors = species_facecolors(species_id)
    return ax.scatter(
        pos_x,
        pos_y,
        c=colors,
        s=size,
        alpha=alpha,
        edgecolors=edgecolors,
        linewidths=linewidths,
        zorder=2,
    )


def add_species_legend(ax: Axes, species_id: np.ndarray) -> None:
    unique = np.unique(species_id)
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=SPECIES_COLORS[s % len(SPECIES_COLORS)],
            markersize=8,
            label=f"Species {int(s)}",
        )
        for s in unique
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.85)
