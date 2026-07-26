"""Stage 3 entry point — delegates to configurable experiment runner."""

from __future__ import annotations

from config.experiment_config import load_preset
from config.pipeline import run_experiment
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = run_experiment(load_preset("stage3_default"), project_root=root)
    print(f"Saved Stage 3 history to {out}")


if __name__ == "__main__":
    main()
