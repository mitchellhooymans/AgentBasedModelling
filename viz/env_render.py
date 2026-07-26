"""Environmental background rendering (mirrors src/core/environment_fields.py)."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib import colormaps

DOMAIN_MIN = 0.0
DOMAIN_MAX = 100.0

PRESET_CMAPS = {
    "linear_x": "coolwarm",
    "radial": "inferno",
    "sinusoidal": "terrain",
    "mosaic": "Spectral_r",
    "dual_ridge": "YlOrRd",
    "uniform": "bone",
    "islands": "terrain",
    "continent": "terrain",
}

DEFAULT_WATER_TEMP = 15.0
DEFAULT_ATOL_PEAK_BOOST = 70.0
DEFAULT_ATOL_SIGMA = 9.0


def toroidal_delta(a: np.ndarray, b: np.ndarray, span: float) -> np.ndarray:
    d = np.abs(a - b)
    return np.minimum(d, span - d)


def island_temperature(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    atol_centers_x: np.ndarray,
    atol_centers_y: np.ndarray,
    *,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
    water_temp: float = DEFAULT_WATER_TEMP,
    atol_peak_boost: float = DEFAULT_ATOL_PEAK_BOOST,
    atol_sigma: float = DEFAULT_ATOL_SIGMA,
) -> np.ndarray:
    span = domain_max - domain_min
    px = pos_x.reshape(-1, 1)
    py = pos_y.reshape(-1, 1)
    cx = atol_centers_x.reshape(1, -1)
    cy = atol_centers_y.reshape(1, -1)
    dx = toroidal_delta(px, cx, span)
    dy = toroidal_delta(py, cy, span)
    r2 = dx * dx + dy * dy
    bumps = atol_peak_boost * np.exp(-0.5 * r2 / (atol_sigma**2))
    out = water_temp + bumps.max(axis=1)
    return out.reshape(pos_x.shape).astype(np.float64)


def continent_rgb(
    elevation: np.ndarray,
    is_ocean: np.ndarray,
    is_river: np.ndarray,
    is_peak: np.ndarray,
) -> np.ndarray:
    """Land–ocean–river RGB base layer for continent preset."""
    elev_land = elevation.copy()
    elev_land[is_ocean] = np.nan
    lo = float(np.nanmin(elev_land))
    hi = float(np.nanmax(elev_land))
    norm = (elevation - lo) / (hi - lo + 1e-9)

    rgb = np.zeros((*elevation.shape, 3), dtype=np.float64)
    rgb[..., 0] = 0.12 + 0.45 * norm
    rgb[..., 1] = 0.28 + 0.35 * (1.0 - norm)
    rgb[..., 2] = 0.10 + 0.12 * norm

    rgb[is_ocean] = (0.04, 0.08, 0.28)
    rgb[is_river] = (0.15, 0.50, 0.88)
    rgb[is_peak] = (0.55, 0.28, 0.18)
    return np.clip(rgb, 0.0, 1.0)


def scalar_field(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    preset: str = "linear_x",
    *,
    atol_centers_x: np.ndarray | None = None,
    atol_centers_y: np.ndarray | None = None,
    terrain_temperature: np.ndarray | None = None,
    terrain_axis: np.ndarray | None = None,
) -> np.ndarray:
    x, y = pos_x, pos_y
    if preset == "continent":
        if terrain_temperature is None or terrain_axis is None:
            raise ValueError("continent preset needs terrain grids in artifact")
        from scipy.ndimage import map_coordinates

        span = DOMAIN_MAX - DOMAIN_MIN
        n = len(terrain_axis) - 1
        col = np.clip((x - DOMAIN_MIN) / span * n, 0.0, n)
        row = np.clip((y - DOMAIN_MIN) / span * n, 0.0, n)
        coords = np.vstack((row.ravel(), col.ravel()))
        sampled = map_coordinates(terrain_temperature, coords, order=1, mode="nearest")
        return sampled.reshape(x.shape).astype(np.float64)
    if preset == "islands":
        if atol_centers_x is None or atol_centers_y is None:
            raise ValueError("islands preset needs atol_centers in artifact")
        return island_temperature(x, y, atol_centers_x, atol_centers_y)
    if preset == "linear_x":
        return x.copy()
    if preset == "radial":
        return np.hypot(x - 50.0, y - 50.0)
    if preset == "sinusoidal":
        return 50.0 + 40.0 * np.sin(x / 12.0) * np.cos(y / 12.0)
    if preset == "mosaic":
        return 50.0 + 45.0 * np.sin(x / 10.0) * np.sin(y / 10.0)
    if preset == "dual_ridge":
        return np.maximum(x, y)
    return np.full_like(x, 50.0, dtype=np.float64)


def field_grid(
    preset: str,
    *,
    atol_centers_x: np.ndarray | None = None,
    atol_centers_y: np.ndarray | None = None,
    terrain_temperature: np.ndarray | None = None,
    terrain_axis: np.ndarray | None = None,
    resolution: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if preset == "continent" and terrain_temperature is not None and terrain_axis is not None:
        axis = terrain_axis
        grid_x, grid_y = np.meshgrid(axis, axis)
        return grid_x, grid_y, terrain_temperature.copy()

    axis = np.linspace(DOMAIN_MIN, DOMAIN_MAX, resolution)
    grid_x, grid_y = np.meshgrid(axis, axis)
    grid_z = scalar_field(
        grid_x, grid_y, preset,
        atol_centers_x=atol_centers_x, atol_centers_y=atol_centers_y,
        terrain_temperature=terrain_temperature, terrain_axis=terrain_axis,
    )
    return grid_x, grid_y, grid_z


def read_preset_from_artifact(data: dict[str, np.ndarray], default: str = "mosaic") -> str:
    if "environment_preset" not in data:
        return default
    raw = data["environment_preset"]
    if isinstance(raw, np.ndarray):
        return str(raw.item()) if raw.ndim == 0 else str(raw[0])
    return str(raw)


def terrain_from_artifact(data: dict) -> dict[str, np.ndarray | None]:
    keys = (
        "terrain_axis",
        "terrain_elevation",
        "terrain_temperature",
        "terrain_is_river",
        "terrain_is_peak",
        "terrain_is_ocean",
    )
    return {k: data.get(k) for k in keys}


def draw_environment_background(
    ax: Axes,
    preset: str = "mosaic",
    *,
    atol_centers_x: np.ndarray | None = None,
    atol_centers_y: np.ndarray | None = None,
    terrain_temperature: np.ndarray | None = None,
    terrain_elevation: np.ndarray | None = None,
    terrain_is_river: np.ndarray | None = None,
    terrain_is_peak: np.ndarray | None = None,
    terrain_is_ocean: np.ndarray | None = None,
    terrain_axis: np.ndarray | None = None,
    resolution: int = 200,
    alpha: float = 0.55,
) -> plt.cm.ScalarMappable:
    if (
        preset == "continent"
        and terrain_elevation is not None
        and terrain_is_ocean is not None
        and terrain_is_river is not None
        and terrain_is_peak is not None
        and terrain_axis is not None
    ):
        rgb = continent_rgb(
            terrain_elevation, terrain_is_ocean, terrain_is_river, terrain_is_peak,
        )
        ax.imshow(
            rgb,
            origin="lower",
            extent=(DOMAIN_MIN, DOMAIN_MAX, DOMAIN_MIN, DOMAIN_MAX),
            alpha=1.0,
            aspect="equal",
            zorder=0,
            interpolation="bilinear",
        )
        if terrain_temperature is not None:
            cmap = colormaps["inferno"]
            norm = Normalize(
                vmin=float(terrain_temperature.min()),
                vmax=float(terrain_temperature.max()),
            )
            overlay = cmap(norm(terrain_temperature))
            overlay[..., 3] = 0.22
            ax.imshow(
                overlay,
                origin="lower",
                extent=(DOMAIN_MIN, DOMAIN_MAX, DOMAIN_MIN, DOMAIN_MAX),
                aspect="equal",
                zorder=0,
                interpolation="bilinear",
            )
            return plt.cm.ScalarMappable(norm=norm, cmap=cmap)

    grid_x, grid_y, grid_z = field_grid(
        preset,
        atol_centers_x=atol_centers_x,
        atol_centers_y=atol_centers_y,
        terrain_temperature=terrain_temperature,
        terrain_axis=terrain_axis,
        resolution=resolution,
    )
    cmap_name = PRESET_CMAPS.get(preset, "viridis")
    cmap = colormaps[cmap_name]
    norm = Normalize(vmin=float(grid_z.min()), vmax=float(grid_z.max()))
    ax.imshow(
        grid_z,
        origin="lower",
        extent=(DOMAIN_MIN, DOMAIN_MAX, DOMAIN_MIN, DOMAIN_MAX),
        cmap=cmap,
        norm=norm,
        alpha=alpha,
        aspect="equal",
        zorder=0,
        interpolation="bilinear",
    )
    return plt.cm.ScalarMappable(norm=norm, cmap=cmap)
