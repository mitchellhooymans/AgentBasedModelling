"""Cultural transmission mechanisms (Stage 3: horizontal dual inheritance)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from core.geometry import domain_boxsize_for
from core.state import SimulationState
from mechanisms.base import BaseMechanism


@dataclass(frozen=True)
class _LiveSpatialIndex:
    live_idx: np.ndarray
    n_live: int
    tree: cKDTree
    neighbor_lists: list[list[int]]


def _build_live_spatial_index(
    state: SimulationState,
    interaction_radius: float,
) -> _LiveSpatialIndex | None:
    live_idx = np.flatnonzero(state.is_alive)
    n_live = live_idx.size
    if n_live == 0:
        return None

    coords = np.column_stack((state.pos_x[live_idx], state.pos_y[live_idx]))
    tree = cKDTree(coords, boxsize=domain_boxsize_for(state))
    neighbor_lists = tree.query_ball_tree(tree, r=interaction_radius)
    return _LiveSpatialIndex(live_idx, n_live, tree, neighbor_lists)


def _local_culture_means(
    culture: np.ndarray,
    coop: np.ndarray,
    neighbor_lists: list[list[int]],
    n_live: int,
) -> np.ndarray:
    local_means = culture.copy()
    for i, neighbors in enumerate(neighbor_lists):
        if neighbors:
            neighbor_arr = np.asarray(neighbors, dtype=np.int64)
            mean_culture = culture[neighbor_arr].mean()
            if mean_culture < 1e-8:
                mean_culture = coop[neighbor_arr].mean()
            local_means[i] = mean_culture
    return local_means


def _prestige_culture_targets(
    culture: np.ndarray,
    coop: np.ndarray,
    energy: np.ndarray,
    neighbor_lists: list[list[int]],
    n_live: int,
) -> np.ndarray:
    targets = culture.copy()
    for i, neighbors in enumerate(neighbor_lists):
        if len(neighbors) <= 1:
            continue
        neighbor_arr = np.asarray(neighbors, dtype=np.int64)
        others = neighbor_arr[neighbor_arr != i]
        if others.size == 0:
            continue
        best_idx = others[np.argmax(energy[others])]
        demo = culture[best_idx]
        if demo < 1e-8:
            demo = coop[best_idx]
        targets[i] = demo
    return targets


class ConformistTransmission(BaseMechanism):
    """Agents move trait_culture toward the local neighborhood mean (conformist bias)."""

    def __init__(self, interaction_radius: float, learning_rate: float = 0.2) -> None:
        self.interaction_radius = interaction_radius
        self.learning_rate = learning_rate

    def apply(self, state: SimulationState) -> None:
        spatial = _build_live_spatial_index(state, self.interaction_radius)
        if spatial is None:
            return

        culture = state.trait_culture[spatial.live_idx]
        coop = state.trait_coop[spatial.live_idx]
        local_means = _local_culture_means(
            culture, coop, spatial.neighbor_lists, spatial.n_live
        )
        updated = culture + self.learning_rate * (local_means - culture)
        np.clip(updated, 0.0, 1.0, out=updated)
        state.trait_culture[spatial.live_idx] = updated


class PrestigeTransmission(BaseMechanism):
    """Agents copy trait_culture from the highest-energy neighbor (prestige bias)."""

    def __init__(self, interaction_radius: float, learning_rate: float = 0.2) -> None:
        self.interaction_radius = interaction_radius
        self.learning_rate = learning_rate

    def apply(self, state: SimulationState) -> None:
        spatial = _build_live_spatial_index(state, self.interaction_radius)
        if spatial is None:
            return

        culture = state.trait_culture[spatial.live_idx]
        coop = state.trait_coop[spatial.live_idx]
        energy = state.energy[spatial.live_idx]
        targets = _prestige_culture_targets(
            culture, coop, energy, spatial.neighbor_lists, spatial.n_live
        )

        updated = culture + self.learning_rate * (targets - culture)
        np.clip(updated, 0.0, 1.0, out=updated)
        state.trait_culture[spatial.live_idx] = updated
