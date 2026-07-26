"""Experiment configuration: all tunable simulation parameters."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    """Single source of truth for a simulation run.

    Size-like parameters and their typical interpretation:

    - ``population_size`` (N): census size; genetic drift strength ~ 1/N.
    - ``domain_size``: torus side length; agent density ~ N / domain_size².
    - ``interaction_radius``: social/cultural neighborhood; larger = more mixing.
    - ``migration_sigma`` / ``dispersal_sigma``: spatial step per gen; smaller = kin clustering.
    - ``timesteps``: number of generations simulated.
    - ``n_species``: founding genetic clusters (vertical inheritance thereafter).
    - ``trait_mut_sigma`` / ``coop_mut_sigma``: neutral mutation noise per trait.
    - ``selection_sigma``: thermal selection width (Stage 1); smaller = stronger selection.
    - ``pgg_benefit`` / ``pgg_cost``: public-goods game payoff (require B > C).
    """

    # --- Core ---
    stage: int = 3
    population_size: int = 1000
    domain_size: float = 100.0
    timesteps: int = 1000
    seed: int = 42

    # --- Output ---
    output_dir: str = "outputs"
    output_name: str = "experiment"
    record_frames: bool = True
    frame_stride: int = 2

    # --- Environment (Stage 1+) ---
    environment_preset: str = "mosaic"
    enable_thermal_selection: bool = False
    n_atolls: int = 18
    atol_sigma: float = 9.0
    water_temp: float = 15.0
    atol_peak_boost: float = 70.0
    river_temp: float = 18.0
    shore_temp: float = 40.0
    peak_temp: float = 82.0
    terrain_n_rivers: int = 5
    habitat_affinity: float = 0.35
    niche_init: bool = True
    demic_radius: float = 8.0
    thermal_plasticity: float = 0.15

    # --- Mutation (neutral Gaussian noise) ---
    trait_mut_sigma: float = 0.05
    coop_mut_sigma: float = 0.02
    mutate_trait_temp: bool = True
    mutate_coop: bool = True
    mutate_culture: bool = False

    # --- Spatial ---
    migration_sigma: float = 1.0
    dispersal_sigma: float = 0.5
    interaction_radius: float = 10.0

    # --- Selection (Stage 1) ---
    selection_sigma: float = 5.0

    # --- Public goods (Stage 2+) ---
    pgg_cost: float = 1.0
    pgg_benefit: float = 3.0

    # --- Speciation ---
    n_species: int = 5
    assortative_mating: bool = True

    # --- Culture (Stage 3): prestige | conformist | none ---
    culture_mode: str = "prestige"
    culture_learning_rate: float = 0.5

    # --- Novel mutation lineages (trackable de novo events) ---
    enable_novel_lineage: bool = True
    novel_mut_rate: float = 0.002

    def validate(self) -> None:
        if self.stage not in (0, 1, 2, 3):
            raise ValueError(f"stage must be 0–3, got {self.stage}")
        if self.environment_preset in ("islands", "continent") and self.stage == 0:
            raise ValueError("islands/continent preset requires stage >= 1 (spatial domain)")
        if self.stage == 1:
            pass  # thermal selection always on in stage 1 pipeline
        elif self.environment_preset in ("islands", "continent"):
            self.enable_thermal_selection = True
        if self.population_size < 1:
            raise ValueError("population_size must be >= 1")
        if self.domain_size <= 0:
            raise ValueError("domain_size must be > 0")
        if self.pgg_benefit <= self.pgg_cost:
            raise ValueError("pgg_benefit must exceed pgg_cost")
        if self.culture_mode not in ("prestige", "conformist", "none"):
            raise ValueError("culture_mode must be prestige, conformist, or none")
        if self.interaction_radius <= 0:
            raise ValueError("interaction_radius must be > 0")

    def output_path(self, root: Path | None = None) -> Path:
        base = root or Path(".")
        tag = f"stage{self.stage}_N{self.population_size}_R{self.interaction_radius:g}_seed{self.seed}"
        name = self.output_name if self.output_name != "experiment" else tag
        return base / self.output_dir / f"{name}.npz"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> ExperimentConfig:
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = cls.from_dict(data)
        cfg.validate()
        return cfg


def preset_library() -> dict[str, ExperimentConfig]:
    """Named presets for quick exploration."""
    return {
        "stage0_default": ExperimentConfig(
            stage=0,
            timesteps=500,
            output_name="stage0_history",
            record_frames=False,
            mutate_trait_temp=True,
            mutate_coop=False,
            mutate_culture=False,
        ),
        "stage1_default": ExperimentConfig(
            stage=1,
            environment_preset="sinusoidal",
            timesteps=500,
            output_name="stage1_history",
            mutate_trait_temp=True,
            mutate_coop=False,
            mutate_culture=False,
        ),
        "stage2_default": ExperimentConfig(
            stage=2,
            environment_preset="dual_ridge",
            output_name="stage2_history",
            mutate_trait_temp=False,
            mutate_coop=True,
            mutate_culture=False,
        ),
        "stage3_default": ExperimentConfig(
            stage=3,
            environment_preset="mosaic",
            output_name="stage3_history",
            mutate_trait_temp=True,
            mutate_coop=True,
            mutate_culture=False,
        ),
        # --- Size explorations ---
        "small_population": ExperimentConfig(
            stage=3,
            population_size=200,
            n_species=3,
            output_name="small_pop_N200",
        ),
        "large_population": ExperimentConfig(
            stage=3,
            population_size=5000,
            n_species=8,
            frame_stride=5,
            output_name="large_pop_N5000",
        ),
        "small_world": ExperimentConfig(
            stage=3,
            domain_size=50.0,
            population_size=800,
            interaction_radius=5.0,
            dispersal_sigma=0.25,
            output_name="small_world_tight",
        ),
        "large_world": ExperimentConfig(
            stage=3,
            domain_size=200.0,
            population_size=1500,
            interaction_radius=20.0,
            dispersal_sigma=1.5,
            migration_sigma=2.0,
            output_name="large_world_diffuse",
        ),
        "high_drift": ExperimentConfig(
            stage=0,
            population_size=100,
            trait_mut_sigma=0.12,
            coop_mut_sigma=0.05,
            timesteps=800,
            output_name="high_drift",
        ),
        "low_drift": ExperimentConfig(
            stage=0,
            population_size=5000,
            trait_mut_sigma=0.01,
            coop_mut_sigma=0.005,
            timesteps=800,
            record_frames=False,
            output_name="low_drift",
        ),
        "strong_selection": ExperimentConfig(
            stage=1,
            selection_sigma=2.0,
            migration_sigma=0.5,
            output_name="strong_selection",
        ),
        "weak_cooperation": ExperimentConfig(
            stage=2,
            pgg_benefit=1.5,
            pgg_cost=1.0,
            coop_mut_sigma=0.01,
            output_name="weak_cooperation",
        ),
        "strong_cooperation": ExperimentConfig(
            stage=2,
            pgg_benefit=5.0,
            pgg_cost=1.0,
            interaction_radius=15.0,
            output_name="strong_cooperation",
        ),
        "cultural_conformists": ExperimentConfig(
            stage=3,
            culture_mode="conformist",
            culture_learning_rate=0.35,
            output_name="culture_conformist",
        ),
        "novel_mutation_high": ExperimentConfig(
            stage=3,
            novel_mut_rate=0.01,
            output_name="novel_mutation_high",
        ),
        "island_atolls": ExperimentConfig(
            stage=1,
            environment_preset="continent",
            timesteps=1000,
            migration_sigma=0.35,
            selection_sigma=3.0,
            trait_mut_sigma=0.04,
            habitat_affinity=0.9,
            demic_radius=9.0,
            thermal_plasticity=0.18,
            terrain_n_rivers=6,
            output_name="island_atolls",
        ),
        "island_society": ExperimentConfig(
            stage=3,
            environment_preset="continent",
            enable_thermal_selection=True,
            migration_sigma=0.35,
            dispersal_sigma=0.25,
            selection_sigma=3.0,
            trait_mut_sigma=0.04,
            habitat_affinity=0.9,
            demic_radius=9.0,
            thermal_plasticity=0.18,
            terrain_n_rivers=6,
            timesteps=1000,
            n_species=5,
            assortative_mating=False,
            output_name="island_society",
        ),
        "continent_ecology": ExperimentConfig(
            stage=1,
            environment_preset="continent",
            timesteps=1200,
            migration_sigma=0.65,
            selection_sigma=2.8,
            trait_mut_sigma=0.09,
            habitat_affinity=0.45,
            terrain_n_rivers=7,
            output_name="continent_ecology",
        ),
    }


def load_preset(name: str) -> ExperimentConfig:
    presets = preset_library()
    if name not in presets:
        raise KeyError(f"Unknown preset '{name}'. Available: {sorted(presets)}")
    cfg = presets[name]
    cfg.validate()
    return cfg
