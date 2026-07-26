"""Demographic mechanisms (Wright–Fisher and energy-weighted reproduction)."""

from __future__ import annotations

import numpy as np

from core.state import (
    COOP_INIT_MEAN,
    COOP_INIT_SPREAD,
    DOMAIN_MAX,
    DOMAIN_MIN,
    ENERGY_BASELINE,
    TRAIT_INIT_SPREAD,
    TRAIT_NEUTRAL_MEAN,
    SimulationState,
)
from core.geometry import wrap_state_positions
from mechanisms.base import BaseMechanism


def _thermal_fitness(state: SimulationState, indices: np.ndarray, sigma: float) -> np.ndarray:
    delta = state.trait_temp_opt[indices] - state.local_temperature[indices]
    return np.exp(-0.5 * (delta / sigma) ** 2)


def _sample_demic_parents(
    state: SimulationState,
    live_idx: np.ndarray,
    *,
    demic_radius: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    lo = state.domain_min
    span = state.domain_max - lo
    cell_size = max(demic_radius, span / 50.0)
    n_cells = max(1, int(np.ceil(span / cell_size)))

    if weights is None:
        weights = np.ones(live_idx.size, dtype=np.float64)
    else:
        weights = np.maximum(weights, 0.0)

    cell_buckets: dict[tuple[int, int], list[int]] = {}
    for local_i, agent_i in enumerate(live_idx):
        cx = int((state.pos_x[agent_i] - lo) / cell_size) % n_cells
        cy = int((state.pos_y[agent_i] - lo) / cell_size) % n_cells
        cell_buckets.setdefault((cx, cy), []).append(local_i)

    focal_local = state.rng.integers(0, live_idx.size, size=state.N)
    parent_indices = np.empty(state.N, dtype=np.int64)

    for i, f_local in enumerate(focal_local):
        agent_i = live_idx[f_local]
        cx = int((state.pos_x[agent_i] - lo) / cell_size) % n_cells
        cy = int((state.pos_y[agent_i] - lo) / cell_size) % n_cells
        candidates: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                candidates.extend(cell_buckets.get(((cx + dx) % n_cells, (cy + dy) % n_cells), []))
        if not candidates:
            candidates = [f_local]
        cand_weights = weights[np.asarray(candidates, dtype=np.int64)]
        total = cand_weights.sum()
        if total <= 0.0:
            pick_local = int(state.rng.choice(candidates))
        else:
            pick_local = int(state.rng.choice(candidates, p=cand_weights / total))
        parent_indices[i] = live_idx[pick_local]
    return parent_indices


class WrightFisherReproduction(BaseMechanism):
    """Sample offspring from survivors; refill arrays to fixed N."""

    def apply(self, state: SimulationState) -> None:
        survivor_indices = np.flatnonzero(state.is_alive)
        n_survivors = survivor_indices.size

        if n_survivors == 0:
            self._reinitialize_population(state)
            return

        parent_pool = state.rng.integers(0, n_survivors, size=state.N)
        parent_indices = survivor_indices[parent_pool]

        state.trait_temp_opt[:] = state.trait_temp_opt[parent_indices]
        state.trait_coop[:] = state.trait_coop[parent_indices]
        state.trait_culture[:] = state.trait_culture[parent_indices]
        state.species_id[:] = state.species_id[parent_indices]
        state.novel_lineage_id[:] = state.novel_lineage_id[parent_indices]
        state.pos_x[:] = state.pos_x[parent_indices]
        state.pos_y[:] = state.pos_y[parent_indices]
        state.is_alive[:] = True

    @staticmethod
    def _reinitialize_population(state: SimulationState) -> None:
        state.trait_temp_opt[:] = state.rng.normal(
            TRAIT_NEUTRAL_MEAN, TRAIT_INIT_SPREAD, size=state.N
        )
        state.trait_coop[:] = np.clip(
            state.rng.normal(COOP_INIT_MEAN, COOP_INIT_SPREAD, size=state.N),
            0.0,
            1.0,
        )
        state.trait_culture[:] = state.rng.uniform(0.0, 1.0, size=state.N)
        state.novel_lineage_id[:] = 0
        state.pos_x[:] = state.rng.uniform(DOMAIN_MIN, DOMAIN_MAX, size=state.N)
        state.pos_y[:] = state.rng.uniform(DOMAIN_MIN, DOMAIN_MAX, size=state.N)
        state.energy[:] = ENERGY_BASELINE
        state.is_alive[:] = True


class DemicThermalReproduction(BaseMechanism):
    """Wright–Fisher reproduction localized within demic neighborhoods."""

    def __init__(self, demic_radius: float = 8.0, selection_sigma: float = 3.0) -> None:
        self.demic_radius = demic_radius
        self.selection_sigma = selection_sigma

    def apply(self, state: SimulationState) -> None:
        live_idx = np.flatnonzero(state.is_alive)
        if live_idx.size == 0:
            WrightFisherReproduction._reinitialize_population(state)
            return

        fitness = _thermal_fitness(state, live_idx, self.selection_sigma)
        parent_indices = _sample_demic_parents(
            state,
            live_idx,
            demic_radius=self.demic_radius,
            weights=fitness,
        )

        state.trait_temp_opt[:] = state.trait_temp_opt[parent_indices]
        state.trait_coop[:] = state.trait_coop[parent_indices]
        state.trait_culture[:] = state.trait_culture[parent_indices]
        state.species_id[:] = state.species_id[parent_indices]
        state.novel_lineage_id[:] = state.novel_lineage_id[parent_indices]
        state.pos_x[:] = state.pos_x[parent_indices]
        state.pos_y[:] = state.pos_y[parent_indices]
        state.is_alive[:] = True


class EnergyWeightedReproduction(BaseMechanism):
    """Sample parents proportional to post-game energy; viscous spatial inheritance."""

    def __init__(self, dispersal_sigma: float = 0.5) -> None:
        self.dispersal_sigma = dispersal_sigma

    def apply(self, state: SimulationState) -> None:
        live_idx = np.flatnonzero(state.is_alive)
        n_live = live_idx.size

        if n_live == 0:
            WrightFisherReproduction._reinitialize_population(state)
            return

        energies = np.maximum(state.energy[live_idx], 0.0)
        energy_sum = energies.sum()
        if energy_sum == 0.0:
            probabilities = np.full(n_live, 1.0 / n_live)
        else:
            probabilities = energies / energy_sum

        parent_pool = state.rng.choice(n_live, size=state.N, replace=True, p=probabilities)
        parent_indices = live_idx[parent_pool]

        state.trait_temp_opt[:] = state.trait_temp_opt[parent_indices]
        state.trait_coop[:] = state.trait_coop[parent_indices]
        state.trait_culture[:] = state.trait_culture[parent_indices]
        state.species_id[:] = state.species_id[parent_indices]
        state.novel_lineage_id[:] = state.novel_lineage_id[parent_indices]

        state.pos_x[:] = state.pos_x[parent_indices] + state.rng.normal(
            0.0, self.dispersal_sigma, size=state.N
        )
        state.pos_y[:] = state.pos_y[parent_indices] + state.rng.normal(
            0.0, self.dispersal_sigma, size=state.N
        )
        wrap_state_positions(state)

        state.energy[:] = ENERGY_BASELINE
        state.is_alive[:] = True


class DualInheritanceReproduction(BaseMechanism):
    """Energy-weighted reproduction with separate genetic and cultural channels."""

    def __init__(
        self,
        dispersal_sigma: float = 0.5,
        *,
        inherit_culture_vertically: bool = False,
        assortative_mating: bool = False,
        demic_radius: float | None = None,
    ) -> None:
        self.dispersal_sigma = dispersal_sigma
        self.inherit_culture_vertically = inherit_culture_vertically
        self.assortative_mating = assortative_mating
        self.demic_radius = demic_radius

    def apply(self, state: SimulationState) -> None:
        live_idx = np.flatnonzero(state.is_alive)
        n_live = live_idx.size

        if n_live == 0:
            WrightFisherReproduction._reinitialize_population(state)
            return

        parent_indices = _sample_parent_indices(
            state,
            live_idx,
            assortative=self.assortative_mating,
            demic_radius=self.demic_radius,
        )

        state.trait_temp_opt[:] = state.trait_temp_opt[parent_indices]
        state.trait_coop[:] = state.trait_coop[parent_indices]
        state.species_id[:] = state.species_id[parent_indices]
        state.novel_lineage_id[:] = state.novel_lineage_id[parent_indices]

        if self.inherit_culture_vertically:
            state.trait_culture[:] = state.trait_culture[parent_indices]
        else:
            state.trait_culture[:] = 0.0

        state.pos_x[:] = state.pos_x[parent_indices] + state.rng.normal(
            0.0, self.dispersal_sigma, size=state.N
        )
        state.pos_y[:] = state.pos_y[parent_indices] + state.rng.normal(
            0.0, self.dispersal_sigma, size=state.N
        )
        wrap_state_positions(state)

        state.energy[:] = ENERGY_BASELINE
        state.is_alive[:] = True


def _sample_parent_indices(
    state: SimulationState,
    live_idx: np.ndarray,
    *,
    assortative: bool,
    demic_radius: float | None = None,
) -> np.ndarray:
    if demic_radius is not None and demic_radius > 0.0 and not assortative:
        energies = np.maximum(state.energy[live_idx], 0.0)
        return _sample_demic_parents(
            state, live_idx, demic_radius=demic_radius, weights=energies,
        )

    energies = np.maximum(state.energy[live_idx], 0.0)
    n_live = live_idx.size

    if not assortative:
        energy_sum = energies.sum()
        probabilities = (
            np.full(n_live, 1.0 / n_live)
            if energy_sum == 0.0
            else energies / energy_sum
        )
        parent_pool = state.rng.choice(n_live, size=state.N, replace=True, p=probabilities)
        return live_idx[parent_pool]

    species_ids = state.species_id[live_idx]
    unique_species = np.unique(species_ids)
    spec_totals = np.array(
        [energies[species_ids == sp].sum() for sp in unique_species],
        dtype=np.float64,
    )
    total = spec_totals.sum()
    spec_prob = (
        np.full(unique_species.size, 1.0 / unique_species.size)
        if total == 0.0
        else spec_totals / total
    )

    chosen_species_idx = state.rng.choice(
        unique_species.size, size=state.N, replace=True, p=spec_prob
    )
    parent_indices = np.empty(state.N, dtype=np.int64)
    for i, sp_idx in enumerate(chosen_species_idx):
        species = unique_species[sp_idx]
        pool_mask = species_ids == species
        pool = live_idx[pool_mask]
        pool_energy = np.maximum(state.energy[pool], 0.0)
        pool_sum = pool_energy.sum()
        if pool_sum == 0.0:
            parent_indices[i] = state.rng.choice(pool)
        else:
            parent_indices[i] = state.rng.choice(pool, p=pool_energy / pool_sum)
    return parent_indices
