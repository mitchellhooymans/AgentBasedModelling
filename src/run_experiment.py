"""Unified CLI for configurable EvoDyna experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config.experiment_config import ExperimentConfig, load_preset, preset_library
from config.pipeline import run_experiment


def _apply_overrides(cfg: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    d = cfg.to_dict()
    overrides = {
        "stage": args.stage,
        "population_size": args.population_size,
        "domain_size": args.domain_size,
        "timesteps": args.timesteps,
        "seed": args.seed,
        "environment_preset": args.environment_preset,
        "trait_mut_sigma": args.trait_mut_sigma,
        "coop_mut_sigma": args.coop_mut_sigma,
        "migration_sigma": args.migration_sigma,
        "dispersal_sigma": args.dispersal_sigma,
        "interaction_radius": args.interaction_radius,
        "selection_sigma": args.selection_sigma,
        "pgg_cost": args.pgg_cost,
        "pgg_benefit": args.pgg_benefit,
        "n_species": args.n_species,
        "culture_learning_rate": args.culture_learning_rate,
        "culture_mode": args.culture_mode,
        "novel_mut_rate": args.novel_mut_rate,
        "output_name": args.output_name,
        "frame_stride": args.frame_stride,
    }
    for key, val in overrides.items():
        if val is not None:
            d[key] = val
    if args.no_frames:
        d["record_frames"] = False
    if args.no_novel_lineage:
        d["enable_novel_lineage"] = False
    cfg = ExperimentConfig.from_dict(d)
    cfg.validate()
    return cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run an EvoDyna experiment with tunable size and trait parameters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--preset", type=str, default=None, help="Named preset from config library")
    p.add_argument("--config", type=Path, default=None, help="Load JSON config file")
    p.add_argument("--list-presets", action="store_true", help="Print available presets and exit")

    p.add_argument("--stage", type=int, default=None, choices=(0, 1, 2, 3))
    p.add_argument("-N", "--population-size", type=int, default=None, dest="population_size")
    p.add_argument("--domain-size", type=float, default=None, help="Torus side length")
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)

    p.add_argument("--environment-preset", type=str, default=None)
    p.add_argument("--trait-mut-sigma", type=float, default=None)
    p.add_argument("--coop-mut-sigma", type=float, default=None)
    p.add_argument("--migration-sigma", type=float, default=None)
    p.add_argument("--dispersal-sigma", type=float, default=None)
    p.add_argument("-R", "--interaction-radius", type=float, default=None)
    p.add_argument("--selection-sigma", type=float, default=None)
    p.add_argument("--pgg-cost", type=float, default=None)
    p.add_argument("--pgg-benefit", type=float, default=None)
    p.add_argument("--n-species", type=int, default=None)
    p.add_argument("--culture-mode", choices=("prestige", "conformist", "none"), default=None)
    p.add_argument("--culture-learning-rate", type=float, default=None)
    p.add_argument("--novel-mut-rate", type=float, default=None, help="De novo lineage rate per wild-type agent")
    p.add_argument("--no-novel-lineage", action="store_true")
    p.add_argument("--output-name", type=str, default=None)
    p.add_argument("--frame-stride", type=int, default=None)
    p.add_argument("--no-frames", action="store_true")
    p.add_argument(
        "--save-config",
        type=Path,
        default=None,
        help="Write resolved config JSON alongside the run",
    )
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_presets:
        print("Available presets:\n")
        for name, cfg in sorted(preset_library().items()):
            print(f"  {name:24s}  stage={cfg.stage}  N={cfg.population_size}  R={cfg.interaction_radius}")
        return

    if args.config is not None:
        cfg = ExperimentConfig.load_json(args.config)
    elif args.preset is not None:
        cfg = load_preset(args.preset)
    else:
        cfg = ExperimentConfig()

    cfg = _apply_overrides(cfg, args)
    root = Path(__file__).resolve().parent.parent
    out = run_experiment(cfg, project_root=root)

    if args.save_config:
        cfg.save_json(args.save_config)

    print(f"Saved experiment to {out}")
    print(f"  stage={cfg.stage}  N={cfg.population_size}  domain={cfg.domain_size}  R={cfg.interaction_radius}")
    print(f"  trait_mut={cfg.trait_mut_sigma}  coop_mut={cfg.coop_mut_sigma}")
    if cfg.stage >= 1:
        print(
            f"  viz: python viz/plot_stage{cfg.stage}.py --input {out} "
            f"--env {cfg.environment_preset}"
        )


if __name__ == "__main__":
    main()
