"""Simulation engine: mechanism pipeline + time integration + logging."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.state import SimulationState
from mechanisms.base import BaseMechanism


class SimulationEngine:
    """Orchestrates mechanism application and records census time series."""

    def __init__(self, state: SimulationState) -> None:
        self.state = state
        self._mechanisms: list[BaseMechanism] = []
        self._history: dict[str, np.ndarray] | None = None
        self._trajectory: dict[str, np.ndarray] | None = None

    def register_mechanism(self, mechanism: BaseMechanism) -> None:
        self._mechanisms.append(mechanism)

    def run(
        self,
        timesteps: int,
        *,
        record_frames: bool = False,
        frame_stride: int = 1,
    ) -> None:
        if timesteps < 0:
            raise ValueError("timesteps must be non-negative")
        if frame_stride < 1:
            raise ValueError("frame_stride must be >= 1")

        n_records = timesteps + 1
        t = np.arange(n_records, dtype=np.float64)
        n_alive = np.empty(n_records, dtype=np.int64)
        z_mean = np.empty(n_records, dtype=np.float64)
        z_var = np.empty(n_records, dtype=np.float64)
        coop_mean = np.empty(n_records, dtype=np.float64)
        culture_mean = np.empty(n_records, dtype=np.float64)
        n_species = np.empty(n_records, dtype=np.int64)
        novel_fraction = np.empty(n_records, dtype=np.float64)
        n_novel_lineages = np.empty(n_records, dtype=np.int64)
        dominant_lineage_fraction = np.empty(n_records, dtype=np.float64)

        trajectory: dict[str, np.ndarray] | None = None
        frame_slot = 0
        if record_frames:
            n_frames = (n_records - 1) // frame_stride + 1
            n_agents = self.state.N
            trajectory = {
                "frame_t": np.empty(n_frames, dtype=np.float64),
                "pos_x_history": np.empty((n_frames, n_agents), dtype=np.float64),
                "pos_y_history": np.empty((n_frames, n_agents), dtype=np.float64),
                "trait_temp_opt_history": np.empty((n_frames, n_agents), dtype=np.float64),
                "trait_coop_history": np.empty((n_frames, n_agents), dtype=np.float64),
                "trait_culture_history": np.empty((n_frames, n_agents), dtype=np.float64),
                "species_id_history": np.empty((n_frames, n_agents), dtype=np.int64),
                "novel_lineage_history": np.empty((n_frames, n_agents), dtype=np.int64),
            }

        self._record_snapshot(
            0, n_alive, z_mean, z_var, coop_mean, culture_mean,
            n_species, novel_fraction, n_novel_lineages, dominant_lineage_fraction,
        )
        if record_frames:
            self._record_frame(trajectory, frame_slot, 0)
            frame_slot += 1

        for step in range(1, timesteps + 1):
            for mechanism in self._mechanisms:
                mechanism.apply(self.state)
            self.state.timestep = step
            self._record_snapshot(
                step, n_alive, z_mean, z_var, coop_mean, culture_mean,
                n_species, novel_fraction, n_novel_lineages, dominant_lineage_fraction,
            )
            if record_frames and step % frame_stride == 0:
                self._record_frame(trajectory, frame_slot, step)
                frame_slot += 1

        if record_frames and trajectory["frame_t"][frame_slot - 1] != timesteps:
            if frame_slot < n_frames:
                self._record_frame(trajectory, frame_slot, timesteps)
            else:
                self._record_frame(trajectory, n_frames - 1, timesteps)

        self._history = {
            "t": t,
            "n_alive": n_alive,
            "z_mean": z_mean,
            "z_var": z_var,
            "coop_mean": coop_mean,
            "culture_mean": culture_mean,
            "n_species": n_species,
            "novel_fraction": novel_fraction,
            "n_novel_lineages": n_novel_lineages,
            "dominant_lineage_fraction": dominant_lineage_fraction,
        }
        self._trajectory = trajectory

    def save_results(
        self,
        path: str | Path,
        *,
        include_spatial: bool = False,
        include_trajectory: bool = True,
    ) -> None:
        if self._history is None:
            raise RuntimeError("No results to save; call run() first.")

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload = dict(self._history)
        if include_trajectory and self._trajectory is not None:
            payload.update(self._trajectory)
        if include_spatial:
            payload.update(
                {
                    "pos_x": self.state.pos_x.copy(),
                    "pos_y": self.state.pos_y.copy(),
                    "trait_temp_opt": self.state.trait_temp_opt.copy(),
                    "trait_coop": self.state.trait_coop.copy(),
                    "trait_culture": self.state.trait_culture.copy(),
                    "species_id": self.state.species_id.copy(),
                    "novel_lineage_id": self.state.novel_lineage_id.copy(),
                    "environment_preset": np.array(self.state.environment_preset),
                }
            )
            if self.state.atol_centers_x is not None:
                payload["atol_centers_x"] = self.state.atol_centers_x.copy()
                payload["atol_centers_y"] = self.state.atol_centers_y.copy()
            if self.state.terrain_temperature is not None:
                payload["terrain_axis"] = self.state.terrain_axis.copy()
                payload["terrain_elevation"] = self.state.terrain_elevation.copy()
                payload["terrain_temperature"] = self.state.terrain_temperature.copy()
                payload["terrain_is_river"] = self.state.terrain_is_river.copy()
                payload["terrain_is_peak"] = self.state.terrain_is_peak.copy()
                payload["terrain_is_ocean"] = self.state.terrain_is_ocean.copy()

        np.savez(output_path, **payload)

    def _record_snapshot(
        self,
        index: int,
        n_alive: np.ndarray,
        z_mean: np.ndarray,
        z_var: np.ndarray,
        coop_mean: np.ndarray,
        culture_mean: np.ndarray,
        n_species: np.ndarray,
        novel_fraction: np.ndarray,
        n_novel_lineages: np.ndarray,
        dominant_lineage_fraction: np.ndarray,
    ) -> None:
        n_alive[index] = self.state.n_alive
        z_mean[index] = self.state.z_mean
        z_var[index] = self.state.z_var
        coop_mean[index] = self.state.coop_mean
        culture_mean[index] = self.state.culture_mean
        n_species[index] = self.state.n_species
        novel_fraction[index] = self.state.novel_carrier_fraction
        n_novel_lineages[index] = self.state.n_novel_lineages
        dominant_lineage_fraction[index] = self.state.dominant_lineage_fraction

    def _record_frame(
        self,
        trajectory: dict[str, np.ndarray],
        index: int,
        timestep: int,
    ) -> None:
        trajectory["frame_t"][index] = timestep
        trajectory["pos_x_history"][index] = self.state.pos_x
        trajectory["pos_y_history"][index] = self.state.pos_y
        trajectory["trait_temp_opt_history"][index] = self.state.trait_temp_opt
        trajectory["trait_coop_history"][index] = self.state.trait_coop
        trajectory["trait_culture_history"][index] = self.state.trait_culture
        trajectory["species_id_history"][index] = self.state.species_id
        trajectory["novel_lineage_history"][index] = self.state.novel_lineage_id
