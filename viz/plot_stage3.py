"""Stage 3 visualization: gene-culture coevolution, culture, and speciation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_render import read_preset_from_artifact
from spatial_plot import plot_spatial_panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Stage 3 EvoDyna outputs.")
    parser.add_argument("--input", type=Path, default=Path("outputs/stage3_history.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/stage3_figures.png"))
    parser.add_argument("--env", type=str, default=None)
    args = parser.parse_args()

    raw = np.load(args.input)
    data = {k: raw[k] for k in raw.files}
    preset = args.env or read_preset_from_artifact(data, "mosaic")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].plot(data["t"], data["coop_mean"], color="tab:blue", linewidth=2, label="Genetic")
    axes[0].plot(
        data["t"], data["culture_mean"], color="tab:orange", linewidth=2, label="Cultural"
    )
    if "n_species" in data:
        ax2 = axes[0].twinx()
        ax2.plot(data["t"], data["n_species"], "--", color="tab:pink", linewidth=1.5, label="n_species")
        ax2.set_ylabel("n_species", color="tab:pink")
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Population mean")
    axes[0].set_title("Gene–culture coevolution")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    plot_spatial_panel(
        axes[1],
        data["pos_x"],
        data["pos_y"],
        data,
        color_by="trait",
        trait_values=data["trait_culture"],
        trait_label="trait_culture",
        trait_cmap="plasma",
        trait_vmin=0,
        trait_vmax=1,
        env_preset=preset,
        title="Cultural clustering",
    )
    plot_spatial_panel(
        axes[2],
        data["pos_x"],
        data["pos_y"],
        data,
        color_by="species",
        env_preset=preset,
        title="Genetic speciation",
    )

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Saved Stage 3 figures to {args.output}")


if __name__ == "__main__":
    main()
