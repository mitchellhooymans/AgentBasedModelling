"""Novel mutation lineages: rare de novo events with trackable spread."""

from __future__ import annotations

import numpy as np

from core.state import SimulationState
from mechanisms.base import BaseMechanism


class NovelLineageMutation(BaseMechanism):
    """Introduce rare de novo lineages on wild-type agents (novel_lineage_id == 0).

    Each new event assigns a unique positive lineage ID. Offspring inherit the ID
    at reproduction; use engine logs and ``viz/plot_novel_spread.py`` to track spread.
    """

    def __init__(self, rate: float = 0.001) -> None:
        if rate < 0:
            raise ValueError("novel mutation rate must be non-negative")
        self.rate = rate

    def apply(self, state: SimulationState) -> None:
        if self.rate == 0:
            return

        wild = state.novel_lineage_id == 0
        if not wild.any():
            return

        hits = wild & (state.rng.random(state.N) < self.rate)
        n_hits = int(hits.sum())
        if n_hits == 0:
            return

        new_ids = state.allocate_lineage_ids(n_hits)
        state.novel_lineage_id[hits] = new_ids
