"""Spatial social interaction mechanisms (Stage 2: public goods game)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from core.geometry import domain_boxsize_for
from core.state import ENERGY_BASELINE, SimulationState
from mechanisms.base import BaseMechanism


class SpatialPublicGoodsGame(BaseMechanism):
    """Local PGG on a spatial graph built via cKDTree ball queries each generation."""

    def __init__(
        self,
        interaction_radius: float,
        cost_multiplier: float,
        benefit_multiplier: float,
    ) -> None:
        if benefit_multiplier <= cost_multiplier:
            raise ValueError(
                "benefit_multiplier B must exceed cost_multiplier C (B > C)."
            )
        self.interaction_radius = interaction_radius
        self.cost_multiplier = cost_multiplier
        self.benefit_multiplier = benefit_multiplier

    def apply(self, state: SimulationState) -> None:
        live_idx = np.flatnonzero(state.is_alive)
        n_live = live_idx.size
        if n_live == 0:
            return

        state.energy[live_idx] = ENERGY_BASELINE

        coords = np.column_stack((state.pos_x[live_idx], state.pos_y[live_idx]))
        tree = cKDTree(coords, boxsize=domain_boxsize_for(state))
        neighbor_lists = tree.query_ball_tree(tree, r=self.interaction_radius)

        coop = state.trait_coop[live_idx]
        energy_delta = -coop * self.cost_multiplier

        pools = coop * self.benefit_multiplier
        benefit = np.zeros(n_live, dtype=np.float64)
        for i, neighbors in enumerate(neighbor_lists):
            n_neighbors = len(neighbors)
            if n_neighbors > 0:
                benefit[neighbors] += pools[i] / n_neighbors

        state.energy[live_idx] += energy_delta + benefit
