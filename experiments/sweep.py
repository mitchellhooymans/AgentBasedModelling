#!/usr/bin/env python3
"""Sweep a single parameter over multiple simulation runs."""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config.experiment_config import ExperimentConfig, load_preset
from config.pipeline import run_experiment

SWEEPABLE = {
    "population_size",
    "domain_size",
    "timesteps",
    "trait_mut_sigma",
    "coop_mut_sigma",
    "novel_mut_rate",
    "interaction_radius",
    "migration_sigma",
    "dispersal_sigma",
    "selection_sigma",
    "pgg_cost",
    "pgg_benefit",
    "n_species",
    "culture_learning_rate",
    "seed",
}


def parse_values(raw: str) -> list:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    out = []
    for p in parts:
        if "." in p or "e" in p.lower():
            out.append(float(p))
        else:
            out.append(int(p))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Parameter sweep for EvoDyna experiments.")
    parser.add_argument("--preset", type=str, default="stage3_default")
    parser.add_argument("--param", type=str, required=True, help=f"One of: {sorted(SWEEPABLE)}")
    parser.add_argument("--values", type=str, required=True, help="Comma-separated values, e.g. 200,500,1000")
    parser.add_argument("--output-prefix", type=str, default="sweep")
    args = parser.parse_args()

    if args.param not in SWEEPABLE:
        raise SystemExit(f"Cannot sweep '{args.param}'. Choose from: {sorted(SWEEPABLE)}")

    values = parse_values(args.values)
    print(f"Sweeping {args.param} over {values} (preset={args.preset})")

    for i, val in enumerate(values):
        cfg = deepcopy(load_preset(args.preset))
        setattr(cfg, args.param, val)
        cfg.output_name = f"{args.output_prefix}_{args.param}_{val}"
        cfg.seed = cfg.seed + i
        cfg.validate()
        out = run_experiment(cfg, project_root=ROOT)
        print(f"  [{i+1}/{len(values)}] {args.param}={val} -> {out}")


if __name__ == "__main__":
    main()
