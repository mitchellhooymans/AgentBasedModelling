# EvoDyna Experiment Parameters

All runs can be configured via `ExperimentConfig` (`src/config/experiment_config.py`) or the CLI:

```bash
cd src
python run_experiment.py --list-presets
python run_experiment.py --preset stage3_default
python run_experiment.py --preset stage3_default -N 2000 -R 15 --domain-size 150
python run_experiment.py --config ../experiments/presets/small_population.json
```

Parameter sweeps:

```bash
python experiments/sweep.py --preset stage3_default --param population_size --values 200,500,1000,2000
python experiments/sweep.py --preset stage2_default --param interaction_radius --values 5,10,20,30
```

---

## Size & scale parameters

| Parameter | Code field | Typical meaning |
|-----------|------------|-----------------|
| **Population size** | `population_size` (N) | Census size; **genetic drift** ~ 1/N; larger N = stabler traits |
| **Domain size** | `domain_size` | Torus side length; **density** ~ N / domain²; larger world = sparser agents |
| **Interaction radius** | `interaction_radius` (R) | Social/cultural neighborhood; larger R = more mixing, less local structure |
| **Timesteps** | `timesteps` | Generations run; longer = more time for clines/cooperation/speciation |
| **Species count** | `n_species` | Founding genetic clusters (inherited vertically after init) |

## Dispersal & migration

| Parameter | Code field | Typical meaning |
|-----------|------------|-----------------|
| **Migration sigma** | `migration_sigma` | Random-walk step (Stage 1); higher = faster spatial mixing |
| **Dispersal sigma** | `dispersal_sigma` | Offspring jitter from parent; lower = **viscous** populations, kin clusters |

## Mutation (neutral)

| Parameter | Code field | Applies to |
|-----------|------------|------------|
| **Trait mut sigma** | `trait_mut_sigma` | `trait_temp_opt` (thermal optimum) |
| **Coop mut sigma** | `coop_mut_sigma` | `trait_coop` (genetic cooperation) |
| **Mutate culture** | `mutate_culture` | `trait_culture` (usually False in Stage 3) |

## Selection & games

| Parameter | Code field | Stage |
|-----------|------------|-------|
| **Selection sigma** | `selection_sigma` | Thermal fitness width (1); smaller = stronger selection |
| **PGG cost / benefit** | `pgg_cost`, `pgg_benefit` | Public goods (2+); need B > C |

## Culture (Stage 3)

| Parameter | Code field | Options |
|-----------|------------|---------|
| **Culture mode** | `culture_mode` | `prestige`, `conformist`, `none` |
| **Learning rate** | `culture_learning_rate` | Adoption speed toward demonstrators / local mean |

## Named presets

| Preset | Intent |
|--------|--------|
| `stage0_default` … `stage3_default` | Baseline per stage |
| `small_population` / `large_population` | Explore N = 200 vs 5000 |
| `small_world` / `large_world` | Tight vs diffuse space (domain + R + dispersal) |
| `high_drift` / `low_drift` | Small N + high mutation vs large N + low mutation |
| `strong_selection` | Narrow thermal fitness (Stage 1) |
| `weak_cooperation` / `strong_cooperation` | PGG payoff regimes |
| `cultural_conformists` | Conformist vs prestige culture |

Each `.npz` output embeds `experiment_config_json` for reproducibility.
