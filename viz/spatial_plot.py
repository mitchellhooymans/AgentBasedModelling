"""Shared spatial plotting helpers for EvoDyna viz."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from env_render import draw_environment_background, read_preset_from_artifact, terrain_from_artifact
from speciation_render import add_species_legend, resolve_species_ids, scatter_by_species

DOMAIN_MIN = 0.0
DOMAIN_MAX = 100.0


def plot_spatial_panel(
    ax: Axes,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    data: dict[str, np.ndarray],
    *,
    color_by: str = "trait",
    trait_values: np.ndarray | None = None,
    trait_label: str = "trait",
    trait_cmap: str = "viridis",
    trait_vmin: float | None = None,
    trait_vmax: float | None = None,
    env_preset: str | None = None,
    title: str = "Spatial map",
    show_env_colorbar: bool = False,
) -> None:
    preset = env_preset or read_preset_from_artifact(data)
    atol_x = data.get("atol_centers_x")
    atol_y = data.get("atol_centers_y")
    terrain = terrain_from_artifact(data)
    env_sm = draw_environment_background(
        ax,
        preset,
        atol_centers_x=atol_x,
        atol_centers_y=atol_y,
        terrain_axis=terrain.get("terrain_axis"),
        terrain_elevation=terrain.get("terrain_elevation"),
        terrain_temperature=terrain.get("terrain_temperature"),
        terrain_is_river=terrain.get("terrain_is_river"),
        terrain_is_peak=terrain.get("terrain_is_peak"),
        terrain_is_ocean=terrain.get("terrain_is_ocean"),
        alpha=0.5,
    )

    if color_by == "species":
        species_id = resolve_species_ids(data)
        scatter_by_species(ax, pos_x, pos_y, species_id)
        add_species_legend(ax, species_id)
        ax.set_title(f"{title} — colored by species")
    else:
        if trait_values is None:
            raise ValueError("trait_values required when color_by='trait'")
        vmin = trait_vmin if trait_vmin is not None else float(np.nanmin(trait_values))
        vmax = trait_vmax if trait_vmax is not None else float(np.nanmax(trait_values))
        scatter = ax.scatter(
            pos_x,
            pos_y,
            c=trait_values,
            cmap=trait_cmap,
            s=10,
            alpha=0.85,
            vmin=vmin,
            vmax=vmax,
            edgecolors="white",
            linewidths=0.15,
            zorder=2,
        )
        plt.colorbar(scatter, ax=ax, label=trait_label, fraction=0.046)

    ax.set_xlim(DOMAIN_MIN, DOMAIN_MAX)
    ax.set_ylim(DOMAIN_MIN, DOMAIN_MAX)
    ax.set_xlabel("Position x")
    ax.set_ylabel("Position y")
    ax.set_aspect("equal")
    if color_by != "species":
        ax.set_title(title)

    if show_env_colorbar:
        cbar = plt.colorbar(env_sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(f"Environment ({preset})")

    ax.set_facecolor("#1a1a2e")
