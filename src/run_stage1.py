"""Stage 1 entry point — delegates to configurable experiment runner."""

from __future__ import annotations

from pathlib import Path

from config.experiment_config import load_preset
from config.pipeline import run_experiment


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = run_experiment(load_preset("stage1_default"), project_root=root)
    print(f"Saved Stage 1 history to {out}")


if __name__ == "__main__":
    main()
