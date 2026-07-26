"""Environmental fields and selection (Stage 1+: multi-preset landscapes)."""

from __future__ import annotations

import numpy as np

from core.environment_fields import (
    DEFAULT_ATOL_PEAK_BOOST,
    DEFAULT_ATOL_SIGMA,
    DEFAULT_N_ATOLLS,
    DEFAULT_WATER_TEMP,
    island_temperature,
    normalize_preset,
    sample_atoll_centers,
    scalar_field,
)
from core.state import SimulationState
from core.terrain import TerrainParams, generate_continent, sample_temperature
from mechanisms.base import BaseMechanism


class ThermalLandscape(BaseMechanism):
    """Legacy alias: linear gradient T(x, y) = x."""

    def apply(self, state: SimulationState) -> None:
        state.local_temperature[:] = state.pos_x


class CompositeLandscape(BaseMechanism):
    """Environmental field on state.local_temperature."""

    def __init__(
        self,
        preset: str = "linear_x",
        *,
        n_atolls: int = DEFAULT_N_ATOLLS,
        atol_sigma: float = DEFAULT_ATOL_SIGMA,
        water_temp: float = DEFAULT_WATER_TEMP,
        atol_peak_boost: float = DEFAULT_ATOL_PEAK_BOOST,
        terrain_n_rivers: int = 5,
        river_temp: float = 18.0,
        shore_temp: float = 40.0,
        peak_temp: float = 82.0,
    ) -> None:
        self.preset = normalize_preset(preset)
        self.n_atolls = n_atolls
        self.atol_sigma = atol_sigma
        self.water_temp = water_temp
        self.atol_peak_boost = atol_peak_boost
        self.terrain_params = TerrainParams(
            n_rivers=terrain_n_rivers,
            water_temp=water_temp,
            river_temp=river_temp,
            shore_temp=shore_temp,
            peak_temp=peak_temp,
        )

    def apply(self, state: SimulationState) -> None:
        if self.preset == "continent":
            self._ensure_continent(state)
            terrain = self._terrain_from_state(state)
            state.local_temperature[:] = sample_temperature(
                terrain,
                state.pos_x,
                state.pos_y,
                domain_min=state.domain_min,
                domain_max=state.domain_max,
            )
            return

        if self.preset == "islands":
            self._ensure_atolls(state)
            state.local_temperature[:] = island_temperature(
                state.pos_x,
                state.pos_y,
                state.atol_centers_x,
                state.atol_centers_y,
                domain_min=state.domain_min,
                domain_max=state.domain_max,
                water_temp=self.water_temp,
                atol_peak_boost=self.atol_peak_boost,
                atol_sigma=self.atol_sigma,
            )
            return

        state.local_temperature[:] = scalar_field(
            state.pos_x, state.pos_y, self.preset,
            domain_min=state.domain_min, domain_max=state.domain_max,
        )

    def _ensure_atolls(self, state: SimulationState) -> None:
        if state.atol_centers_x is not None:
            return
        cx, cy = sample_atoll_centers(
            state.rng,
            self.n_atolls,
            domain_min=state.domain_min,
            domain_max=state.domain_max,
        )
        state.atol_centers_x = cx
        state.atol_centers_y = cy

    def _ensure_continent(self, state: SimulationState) -> None:
        if state.terrain_temperature is not None:
            return
        terrain = generate_continent(
            state.rng,
            domain_min=state.domain_min,
            domain_max=state.domain_max,
            params=self.terrain_params,
        )
        state.terrain_axis = terrain.axis
        state.terrain_elevation = terrain.elevation
        state.terrain_temperature = terrain.temperature
        state.terrain_is_river = terrain.is_river
        state.terrain_is_peak = terrain.is_peak
        state.terrain_is_ocean = terrain.is_ocean

    @staticmethod
    def _terrain_from_state(state: SimulationState):
        from core.terrain import ContinentTerrain

        return ContinentTerrain(
            axis=state.terrain_axis,
            elevation=state.terrain_elevation,
            temperature=state.terrain_temperature,
            is_ocean=state.terrain_is_ocean,
            is_river=state.terrain_is_river,
            is_peak=state.terrain_is_peak,
            is_land=~state.terrain_is_ocean,
        )


class ThermalSelection(BaseMechanism):
    """Viability: agents with trait_temp_opt matching local T survive better."""

    def __init__(self, sigma_sel: float = 5.0) -> None:
        self.sigma_sel = sigma_sel

    def apply(self, state: SimulationState) -> None:
        delta = state.trait_temp_opt - state.local_temperature
        fitness = np.exp(-0.5 * (delta / self.sigma_sel) ** 2)
        survival_draw = state.rng.random(size=state.N)
        state.is_alive &= survival_draw <= fitness


class ThermalPlasticity(BaseMechanism):
    """Nudge traits toward local temperature (developmental / acclimation)."""

    def __init__(self, rate: float = 0.12) -> None:
        self.rate = rate

    def apply(self, state: SimulationState) -> None:
        live = state.is_alive
        if not live.any():
            return
        delta = state.local_temperature - state.trait_temp_opt
        state.trait_temp_opt[live] += self.rate * delta[live]
