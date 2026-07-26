"""Build simulation pipeline from ExperimentConfig."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config.experiment_config import ExperimentConfig
from core.engine import SimulationEngine
from core.state import SimulationState
from core.terrain import generate_continent, niche_land_coordinates
from mechanisms.base import BaseMechanism
from mechanisms.culture import ConformistTransmission, PrestigeTransmission
from mechanisms.demography import (
    DemicThermalReproduction,
    DualInheritanceReproduction,
    EnergyWeightedReproduction,
    WrightFisherReproduction,
)
from mechanisms.environment import CompositeLandscape, ThermalPlasticity, ThermalSelection
from mechanisms.migration import HabitatAffinityMigration, RandomWalkMigration
from mechanisms.mutation import NeutralContinuousMutation
from mechanisms.novel_lineage import NovelLineageMutation
from mechanisms.social import SpatialPublicGoodsGame
from mechanisms.speciation import initialize_species_clusters


def build_simulation(config: ExperimentConfig) -> tuple[SimulationState, SimulationEngine]:
    config.validate()

    state = SimulationState(
        N=config.population_size,
        seed=config.seed,
        domain_size=config.domain_size,
    )
    state.environment_preset = config.environment_preset

    if config.environment_preset == "continent":
        _initialize_continent_population(state, config)

    if config.stage >= 1 and config.n_species > 0:
        initialize_species_clusters(state, config.n_species, seed=config.seed)

    engine = SimulationEngine(state)

    if config.stage == 0:
        engine.register_mechanism(WrightFisherReproduction())
        engine.register_mechanism(_mutation(config))
        _register_novel_lineage(engine, config)
        return state, engine

    if config.stage == 1:
        engine.register_mechanism(_migration(config))
        engine.register_mechanism(_landscape(config))
        _register_thermal_ecology(engine, config)
        engine.register_mechanism(_reproduction(config))
        engine.register_mechanism(_mutation(config))
        _register_novel_lineage(engine, config)
        return state, engine

    if config.stage == 2:
        if _uses_thermal_ecology(config):
            engine.register_mechanism(_migration(config))
            engine.register_mechanism(_landscape(config))
            _register_thermal_ecology(engine, config)
        engine.register_mechanism(
            SpatialPublicGoodsGame(
                interaction_radius=config.interaction_radius,
                cost_multiplier=config.pgg_cost,
                benefit_multiplier=config.pgg_benefit,
            )
        )
        engine.register_mechanism(
            EnergyWeightedReproduction(dispersal_sigma=config.dispersal_sigma)
        )
        engine.register_mechanism(_mutation(config))
        _register_novel_lineage(engine, config)
        return state, engine

    # Stage 3
    engine.register_mechanism(
        DualInheritanceReproduction(
            dispersal_sigma=config.dispersal_sigma,
            inherit_culture_vertically=False,
            assortative_mating=config.assortative_mating,
            demic_radius=config.demic_radius if config.environment_preset == "continent" else None,
        )
    )
    engine.register_mechanism(_mutation(config))
    _register_novel_lineage(engine, config)
    if _uses_thermal_ecology(config):
        engine.register_mechanism(_migration(config))
        engine.register_mechanism(_landscape(config))
        _register_thermal_ecology(engine, config)
    engine.register_mechanism(
        SpatialPublicGoodsGame(
            interaction_radius=config.interaction_radius,
            cost_multiplier=config.pgg_cost,
            benefit_multiplier=config.pgg_benefit,
        )
    )
    if config.culture_mode == "prestige":
        engine.register_mechanism(
            PrestigeTransmission(
                interaction_radius=config.interaction_radius,
                learning_rate=config.culture_learning_rate,
            )
        )
    elif config.culture_mode == "conformist":
        engine.register_mechanism(
            ConformistTransmission(
                interaction_radius=config.interaction_radius,
                learning_rate=config.culture_learning_rate,
            )
        )

    return state, engine


def _uses_thermal_ecology(config: ExperimentConfig) -> bool:
    return (
        config.environment_preset in ("islands", "continent")
        or config.enable_thermal_selection
    )


def _migration(config: ExperimentConfig) -> BaseMechanism:
    if config.environment_preset == "continent" and config.habitat_affinity > 0.0:
        return HabitatAffinityMigration(
            sigma_mig=config.migration_sigma,
            affinity=config.habitat_affinity,
        )
    return RandomWalkMigration(sigma_mig=config.migration_sigma)


def _initialize_continent_population(
    state: SimulationState,
    config: ExperimentConfig,
) -> None:
    from core.terrain import TerrainParams

    terrain = generate_continent(
        state.rng,
        domain_min=state.domain_min,
        domain_max=state.domain_max,
        params=TerrainParams(
            n_rivers=config.terrain_n_rivers,
            water_temp=config.water_temp,
            river_temp=config.river_temp,
            shore_temp=config.shore_temp,
            peak_temp=config.peak_temp,
        ),
    )
    state.terrain_axis = terrain.axis
    state.terrain_elevation = terrain.elevation
    state.terrain_temperature = terrain.temperature
    state.terrain_is_river = terrain.is_river
    state.terrain_is_peak = terrain.is_peak
    state.terrain_is_ocean = terrain.is_ocean

    if config.niche_init:
        px, py, traits = niche_land_coordinates(
            terrain,
            state.rng,
            state.N,
            domain_min=state.domain_min,
            domain_max=state.domain_max,
        )
        state.pos_x[:] = px
        state.pos_y[:] = py
        state.trait_temp_opt[:] = traits


def _register_thermal_ecology(engine: SimulationEngine, config: ExperimentConfig) -> None:
    if config.environment_preset == "continent" and config.thermal_plasticity > 0.0:
        engine.register_mechanism(ThermalPlasticity(rate=config.thermal_plasticity))
    engine.register_mechanism(ThermalSelection(sigma_sel=config.selection_sigma))


def _reproduction(config: ExperimentConfig) -> BaseMechanism:
    if config.environment_preset == "continent":
        return DemicThermalReproduction(
            demic_radius=config.demic_radius,
            selection_sigma=config.selection_sigma,
        )
    return WrightFisherReproduction()


def _landscape(config: ExperimentConfig) -> CompositeLandscape:
    return CompositeLandscape(
        preset=config.environment_preset,
        n_atolls=config.n_atolls,
        atol_sigma=config.atol_sigma,
        water_temp=config.water_temp,
        atol_peak_boost=config.atol_peak_boost,
        terrain_n_rivers=config.terrain_n_rivers,
        river_temp=config.river_temp,
        shore_temp=config.shore_temp,
        peak_temp=config.peak_temp,
    )


def _mutation(config: ExperimentConfig) -> NeutralContinuousMutation:
    return NeutralContinuousMutation(
        sigma=config.trait_mut_sigma if config.mutate_trait_temp else 0.0,
        coop_sigma=config.coop_mut_sigma if config.mutate_coop else 0.0,
        mutate_culture=config.mutate_culture,
        mutate_temp=config.mutate_trait_temp,
        mutate_coop_gene=config.mutate_coop,
    )


def _register_novel_lineage(engine: SimulationEngine, config: ExperimentConfig) -> None:
    if config.enable_novel_lineage:
        engine.register_mechanism(NovelLineageMutation(rate=config.novel_mut_rate))


def run_experiment(
    config: ExperimentConfig,
    *,
    project_root: Path | None = None,
) -> Path:
    state, engine = build_simulation(config)

    engine.run(
        config.timesteps,
        record_frames=config.record_frames,
        frame_stride=config.frame_stride,
    )

    root = project_root or Path(__file__).resolve().parent.parent.parent
    output_path = config.output_path(root)
    engine.save_results(output_path, include_spatial=config.stage >= 1)

    meta = config.to_dict()
    meta["n_species_final"] = state.n_species
    _append_config_metadata(output_path, meta)

    return output_path


def _append_config_metadata(path: Path, meta: dict) -> None:
    data = dict(np.load(path, allow_pickle=False))
    data["experiment_config_json"] = np.array(json.dumps(meta))
    np.savez(path, **data)
