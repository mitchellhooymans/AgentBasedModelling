"""Pure SoA data container for vectorized simulation state."""

from __future__ import annotations

import numpy as np

DOMAIN_MIN = 0.0
DOMAIN_MAX = 100.0
TRAIT_NEUTRAL_MEAN = 50.0
TRAIT_INIT_SPREAD = 5.0
COOP_INIT_MEAN = 0.1
COOP_INIT_SPREAD = 0.05
ENERGY_BASELINE = 10.0


class SimulationState:
    """Contiguous NumPy arrays holding population state (no dynamics here)."""

    def __init__(
        self,
        N: int,
        seed: int | None = None,
        *,
        domain_size: float = DOMAIN_MAX,
    ) -> None:
        self.N: int = N
        self.timestep: int = 0
        self.rng = np.random.default_rng(seed)

        self.domain_min: float = DOMAIN_MIN
        self.domain_max: float = float(domain_size)

        self.pos_x: np.ndarray = self.rng.uniform(
            self.domain_min, self.domain_max, size=N
        ).astype(np.float64)
        self.pos_y: np.ndarray = self.rng.uniform(
            self.domain_min, self.domain_max, size=N
        ).astype(np.float64)

        self.trait_temp_opt: np.ndarray = self.rng.normal(
            TRAIT_NEUTRAL_MEAN, TRAIT_INIT_SPREAD, size=N
        ).astype(np.float64)

        self.trait_coop: np.ndarray = np.clip(
            self.rng.normal(COOP_INIT_MEAN, COOP_INIT_SPREAD, size=N),
            0.0,
            1.0,
        ).astype(np.float64)

        self.trait_culture: np.ndarray = self.rng.uniform(0.0, 1.0, size=N).astype(
            np.float64
        )

        self.energy: np.ndarray = np.full(N, ENERGY_BASELINE, dtype=np.float64)

        self.is_alive: np.ndarray = np.ones(N, dtype=bool)

        self.species_id: np.ndarray = np.zeros(N, dtype=np.int64)

        # 0 = wild-type; >0 = unique de novo mutation lineage (vertically inherited)
        self.novel_lineage_id: np.ndarray = np.zeros(N, dtype=np.int64)
        self._next_lineage_id: int = 1

        self.local_temperature: np.ndarray = np.empty(N, dtype=np.float64)
        self.environment_preset: str = "linear_x"

        self.atol_centers_x: np.ndarray | None = None
        self.atol_centers_y: np.ndarray | None = None

        self.terrain_axis: np.ndarray | None = None
        self.terrain_elevation: np.ndarray | None = None
        self.terrain_temperature: np.ndarray | None = None
        self.terrain_is_river: np.ndarray | None = None
        self.terrain_is_peak: np.ndarray | None = None
        self.terrain_is_ocean: np.ndarray | None = None

    @property
    def n_alive(self) -> int:
        return int(self.is_alive.sum())

    @property
    def z_mean(self) -> float:
        return self.trait_mean

    @property
    def z_var(self) -> float:
        return self.trait_var

    @property
    def trait_mean(self) -> float:
        live = self.is_alive
        if not live.any():
            return float("nan")
        return float(self.trait_temp_opt[live].mean())

    @property
    def trait_var(self) -> float:
        live = self.is_alive
        if live.sum() < 2:
            return float("nan")
        return float(self.trait_temp_opt[live].var())

    @property
    def coop_mean(self) -> float:
        live = self.is_alive
        if not live.any():
            return float("nan")
        return float(self.trait_coop[live].mean())

    @property
    def culture_mean(self) -> float:
        live = self.is_alive
        if not live.any():
            return float("nan")
        return float(self.trait_culture[live].mean())

    @property
    def n_species(self) -> int:
        live = self.is_alive
        if not live.any():
            return 0
        ids = self.species_id[live]
        return int(np.unique(ids).size)

    def allocate_lineage_ids(self, count: int) -> np.ndarray:
        """Return ``count`` fresh unique lineage IDs."""
        start = self._next_lineage_id
        self._next_lineage_id += count
        return np.arange(start, start + count, dtype=np.int64)

    @property
    def novel_carrier_fraction(self) -> float:
        live = self.is_alive
        if not live.any():
            return float("nan")
        return float((self.novel_lineage_id[live] > 0).mean())

    @property
    def n_novel_lineages(self) -> int:
        live = self.is_alive
        if not live.any():
            return 0
        ids = self.novel_lineage_id[live]
        active = ids[ids > 0]
        return int(np.unique(active).size) if active.size else 0

    @property
    def dominant_lineage_fraction(self) -> float:
        """Share of population carrying the most common novel lineage."""
        live = self.is_alive
        if not live.any():
            return float("nan")
        ids = self.novel_lineage_id[live]
        novel = ids[ids > 0]
        if novel.size == 0:
            return 0.0
        _, counts = np.unique(novel, return_counts=True)
        return float(counts.max() / live.sum())
