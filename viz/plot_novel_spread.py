"""Visualize spread of novel mutation lineages."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_render import read_preset_from_artifact, draw_environment_background
from lineage_render import add_lineage_legend, scatter_by_lineage


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot novel mutation lineage spread.")
    parser.add_argument("--input", type=Path, default=Path("outputs/stage3_history.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/novel_spread.png"))
    parser.add_argument("--env", type=str, default=None)
    args = parser.parse_args()

    raw = np.load(args.input)
    data = {k: raw[k] for k in raw.files}

    if "novel_lineage_id" not in data:
        raise KeyError(
            f"{args.input} has no novel_lineage_id. Re-run with enable_novel_lineage=True."
        )

    preset = args.env or read_preset_from_artifact(data, "mosaic")
    t = data["t"]
    novel_frac = data.get("novel_fraction")
    n_lineages = data.get("n_novel_lineages")
    dom_frac = data.get("dominant_lineage_fraction")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax_ts = axes[0]
    if novel_frac is not None:
        ax_ts.plot(t, novel_frac, color="crimson", linewidth=2, label="Novel carrier fraction")
    if dom_frac is not None:
        ax_ts.plot(
            t, dom_frac, color="darkorange", linewidth=1.5, linestyle="--",
            label="Dominant lineage share",
        )
    if n_lineages is not None:
        ax2 = ax_ts.twinx()
        ax2.plot(t, n_lineages, color="0.45", linewidth=1.2, label="Active lineages")
        ax2.set_ylabel("Active lineages", color="0.45")
    ax_ts.set_xlabel("Generation")
    ax_ts.set_ylabel("Population fraction")
    ax_ts.set_title("Novel mutation spread over time")
    ax_ts.set_ylim(0, 1)
    ax_ts.grid(True, alpha=0.3)
    ax_ts.legend(loc="upper left", fontsize=8)

    ax_map = axes[1]
    ax_map.set_facecolor("#1a1a2e")
    draw_environment_background(ax_map, preset, alpha=0.45)
    scatter_by_lineage(
        ax_map, data["pos_x"], data["pos_y"], data["novel_lineage_id"]
    )
    ax_map.set_xlim(0, 100)
    ax_map.set_ylim(0, 100)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("Position x")
    ax_map.set_ylabel("Position y")
    ax_map.set_title("Lineage map at $t = T_{end}$")
    add_lineage_legend(ax_map, data["novel_lineage_id"])

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Saved novel spread figure to {args.output}")

    final_carriers = int((data["novel_lineage_id"] > 0).sum())
    print(f"Final novel carriers: {final_carriers} / {data['novel_lineage_id'].size}")
    active = np.unique(data["novel_lineage_id"][data["novel_lineage_id"] > 0])
    print(f"Active lineages at end: {active.tolist()}")


if __name__ == "__main__":
    main()
