"""Neutral mutation mechanisms with per-trait toggles."""

from __future__ import annotations

import numpy as np

from core.state import SimulationState
from mechanisms.base import BaseMechanism


class NeutralContinuousMutation(BaseMechanism):
    """Add i.i.d. Gaussian noise to selected traits (neutral, no fitness bias)."""

    def __init__(
        self,
        sigma: float = 0.05,
        coop_sigma: float = 0.02,
        *,
        mutate_culture: bool = True,
        mutate_temp: bool = True,
        mutate_coop_gene: bool = True,
    ) -> None:
        self.sigma = sigma
        self.coop_sigma = coop_sigma
        self.mutate_culture = mutate_culture
        self.mutate_temp = mutate_temp
        self.mutate_coop_gene = mutate_coop_gene

    def apply(self, state: SimulationState) -> None:
        if self.mutate_temp and self.sigma > 0:
            state.trait_temp_opt += state.rng.normal(0.0, self.sigma, size=state.N)
        if self.mutate_coop_gene and self.coop_sigma > 0:
            state.trait_coop += state.rng.normal(0.0, self.coop_sigma, size=state.N)
            np.clip(state.trait_coop, 0.0, 1.0, out=state.trait_coop)
        if self.mutate_culture and self.coop_sigma > 0:
            state.trait_culture += state.rng.normal(0.0, self.coop_sigma, size=state.N)
            np.clip(state.trait_culture, 0.0, 1.0, out=state.trait_culture)
