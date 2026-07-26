"""Spatial dispersal mechanisms (Stage 1)."""

from __future__ import annotations

import numpy as np

from core.geometry import wrap_state_positions
from core.state import SimulationState
from core.terrain import sample_field
from mechanisms.base import BaseMechanism


class RandomWalkMigration(BaseMechanism):
    """Gaussian random walk on pos_x, pos_y with toroidal (wrap-around) boundaries."""

    def __init__(self, sigma_mig: float = 1.0) -> None:
        self.sigma_mig = sigma_mig

    def apply(self, state: SimulationState) -> None:
        live = state.is_alive
        if not live.any():
            return

        dx = state.rng.normal(0.0, self.sigma_mig, size=state.N)
        dy = state.rng.normal(0.0, self.sigma_mig, size=state.N)

        state.pos_x[live] += dx[live]
        state.pos_y[live] += dy[live]

        wrap_state_positions(state)


class HabitatAffinityMigration(BaseMechanism):
    """Random walk plus weak drift toward temperatures matching each agent's trait."""

    def __init__(
        self,
        sigma_mig: float = 1.0,
        affinity: float = 0.35,
        grad_step: float = 0.75,
    ) -> None:
        self.sigma_mig = sigma_mig
        self.affinity = affinity
        self.grad_step = grad_step

    def apply(self, state: SimulationState) -> None:
        live = state.is_alive
        if not live.any():
            return

        dx = state.rng.normal(0.0, self.sigma_mig, size=state.N)
        dy = state.rng.normal(0.0, self.sigma_mig, size=state.N)
        prev_x = state.pos_x.copy()
        prev_y = state.pos_y.copy()

        if (
            self.affinity > 0.0
            and state.terrain_temperature is not None
            and state.terrain_axis is not None
        ):
            eps = self.grad_step
            x = state.pos_x
            y = state.pos_y
            axis = state.terrain_axis
            field = state.terrain_temperature
            t0 = sample_field(
                field, axis, x, y,
                domain_min=state.domain_min, domain_max=state.domain_max,
            )
            tx_p = sample_field(
                field, axis, x + eps, y,
                domain_min=state.domain_min, domain_max=state.domain_max,
            )
            tx_m = sample_field(
                field, axis, x - eps, y,
                domain_min=state.domain_min, domain_max=state.domain_max,
            )
            ty_p = sample_field(
                field, axis, x, y + eps,
                domain_min=state.domain_min, domain_max=state.domain_max,
            )
            ty_m = sample_field(
                field, axis, x, y - eps,
                domain_min=state.domain_min, domain_max=state.domain_max,
            )
            grad_x = (tx_p - tx_m) / (2.0 * eps)
            grad_y = (ty_p - ty_m) / (2.0 * eps)
            mismatch = state.trait_temp_opt - t0
            dx += self.affinity * mismatch * grad_x
            dy += self.affinity * mismatch * grad_y

        state.pos_x[live] += dx[live]
        state.pos_y[live] += dy[live]

        if state.terrain_is_ocean is not None and state.terrain_axis is not None:
            ocean = sample_field(
                state.terrain_is_ocean.astype(np.float64),
                state.terrain_axis,
                state.pos_x,
                state.pos_y,
                domain_min=state.domain_min,
                domain_max=state.domain_max,
            ) > 0.5
            revert = live & ocean
            state.pos_x[revert] = prev_x[revert]
            state.pos_y[revert] = prev_y[revert]

        wrap_state_positions(state)
