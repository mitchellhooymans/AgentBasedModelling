"""Stage 1 visualization with environmental backdrop and optional speciation panel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binned_statistic

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_render import (
    island_temperature,
    read_preset_from_artifact,
    scalar_field,
    terrain_from_artifact,
)
from spatial_plot import plot_spatial_panel


def _sample_mask(
    mask_grid: np.ndarray,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    axis: np.ndarray,
) -> np.ndarray:
    from scipy.ndimage import map_coordinates

    span = 100.0
    n = len(axis) - 1
    col = np.clip((pos_x - 0.0) / span * n, 0.0, n)
    row = np.clip((pos_y - 0.0) / span * n, 0.0, n)
    coords = np.vstack((row, col))
    sampled = map_coordinates(mask_grid.astype(np.float64), coords, order=0, mode="nearest")
    return sampled > 0.5


def plot_cline_validation(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    trait_temp_opt: np.ndarray,
    preset: str,
    ax: plt.Axes,
    *,
    atol_centers_x: np.ndarray | None = None,
    atol_centers_y: np.ndarray | None = None,
    terrain_data: dict[str, np.ndarray | None] | None = None,
    n_bins: int = 20,
) -> None:
    if preset == "continent":
        if not terrain_data or terrain_data.get("terrain_temperature") is None:
            ax.text(0.5, 0.5, "Terrain grids missing", ha="center", transform=ax.transAxes)
            return
        local_t = scalar_field(
            pos_x,
            pos_y,
            "continent",
            terrain_temperature=terrain_data["terrain_temperature"],
            terrain_axis=terrain_data["terrain_axis"],
        )
        axis = terrain_data["terrain_axis"]
        ocean = _sample_mask(terrain_data["terrain_is_ocean"], pos_x, pos_y, axis)
        river = _sample_mask(terrain_data["terrain_is_river"], pos_x, pos_y, axis) & ~ocean
        peak = _sample_mask(terrain_data["terrain_is_peak"], pos_x, pos_y, axis) & ~ocean
        interior = ~ocean & ~river & ~peak
        groups = (
            ("Ocean", ocean, "steelblue"),
            ("Rivers (cold)", river, "deepskyblue"),
            ("Peaks (hot)", peak, "orangered"),
            ("Interior land", interior, "forestgreen"),
        )
        for label, idx, color in groups:
            if not np.any(idx):
                continue
            ax.scatter(
                local_t[idx], trait_temp_opt[idx],
                s=6, alpha=0.45, c=color, label=label,
            )
        lo, hi = float(local_t.min()), float(local_t.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="Perfect match")
        ax.set_xlabel("Local temperature")
        ax.set_ylabel("trait_temp_opt")
        ax.set_title("Thermal adaptation by habitat")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(True, alpha=0.3)
        return

    if preset == "islands":
        if atol_centers_x is None:
            ax.text(0.5, 0.5, "Atol centers missing", ha="center", transform=ax.transAxes)
            return
        local_t = island_temperature(pos_x, pos_y, atol_centers_x, atol_centers_y)
        on_atol = local_t > 40.0
        ax.scatter(
            local_t[~on_atol], trait_temp_opt[~on_atol],
            s=6, alpha=0.4, c="steelblue", label="Ocean (cold)",
        )
        ax.scatter(
            local_t[on_atol], trait_temp_opt[on_atol],
            s=6, alpha=0.5, c="orangered", label="Atolls (hot)",
        )
        ax.plot([15, 85], [15, 85], "k--", linewidth=1, label="Perfect match")
        ax.set_xlabel("Local temperature")
        ax.set_ylabel("trait_temp_opt")
        ax.set_title("Thermal adaptation (island archipelago)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        return

    env_x = np.linspace(0, 100, n_bins)
    env_y = np.full_like(env_x, 50.0)
    env_curve = scalar_field(env_x, env_y, preset)

    bin_centers = np.linspace(0, 100, n_bins)
    bin_means, _, _ = binned_statistic(
        pos_x, trait_temp_opt, statistic="mean", bins=bin_centers
    )
    valid = ~np.isnan(bin_means)
    x_valid = bin_centers[:-1][valid]

    ax.plot(
        env_x, env_curve, "k--", linewidth=2, label=f"Environment ({preset})"
    )
    ax.plot(
        x_valid,
        bin_means[valid],
        "o-",
        color="tab:cyan",
        linewidth=2,
        markersize=5,
        label="Mean trait_temp_opt",
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Position x")
    ax.set_ylabel("Temperature / trait")
    ax.set_title("Cline validation")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Stage 1 EvoDyna outputs.")
    parser.add_argument("--input", type=Path, default=Path("outputs/stage1_history.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/stage1_figures.png"))
    parser.add_argument("--env", type=str, default=None, help="Environment preset override")
    parser.add_argument(
        "--color-by", choices=("trait", "species"), default="trait"
    )
    args = parser.parse_args()

    raw = np.load(args.input)
    data = {k: raw[k] for k in raw.files}
    preset = args.env or read_preset_from_artifact(data, "linear_x")
    terrain_data = terrain_from_artifact(data)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    plot_spatial_panel(
        axes[0],
        data["pos_x"],
        data["pos_y"],
        data,
        color_by=args.color_by,
        trait_values=data["trait_temp_opt"],
        trait_label="trait_temp_opt",
        trait_cmap="coolwarm",
        trait_vmin=0,
        trait_vmax=100,
        env_preset=preset,
        title="Thermal trait on environment",
    )
    plot_cline_validation(
        data["pos_x"],
        data["pos_y"],
        data["trait_temp_opt"],
        preset,
        axes[1],
        atol_centers_x=data.get("atol_centers_x"),
        atol_centers_y=data.get("atol_centers_y"),
        terrain_data=terrain_data,
    )
    plot_spatial_panel(
        axes[2],
        data["pos_x"],
        data["pos_y"],
        data,
        color_by="species",
        env_preset=preset,
        title="Speciation map",
    )

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Saved Stage 1 figures to {args.output}")


if __name__ == "__main__":
    main()
