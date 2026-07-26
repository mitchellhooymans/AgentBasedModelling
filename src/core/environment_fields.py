"""Vectorized environmental scalar fields (shared by landscape mechanisms)."""

from __future__ import annotations

import numpy as np

from core.state import DOMAIN_MAX, DOMAIN_MIN

PRESET_NAMES = (
    "linear_x",
    "radial",
    "sinusoidal",
    "mosaic",
    "dual_ridge",
    "uniform",
    "islands",
    "continent",
)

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

DEFAULT_N_ATOLLS = 18
DEFAULT_ATOL_SIGMA = 9.0
DEFAULT_WATER_TEMP = 15.0
DEFAULT_ATOL_PEAK_BOOST = 70.0


def normalize_preset(preset: str) -> str:
    if preset not in PRESET_NAMES:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {PRESET_NAMES}.")
    return preset


def toroidal_delta(
    a: np.ndarray,
    b: np.ndarray,
    span: float,
) -> np.ndarray:
    d = np.abs(a - b)
    return np.minimum(d, span - d)


def sample_atoll_centers(
    rng: np.random.Generator,
    n_atolls: int,
    *,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
    margin: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    lo = domain_min + margin
    hi = domain_max - margin
    x = rng.uniform(lo, hi, size=n_atolls)
    y = rng.uniform(lo, hi, size=n_atolls)
    return x.astype(np.float64), y.astype(np.float64)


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
    """Cold ocean baseline with hot Gaussian atolls (toroidal distances)."""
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


def scalar_field(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    preset: str = "linear_x",
    *,
    atol_centers_x: np.ndarray | None = None,
    atol_centers_y: np.ndarray | None = None,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
    water_temp: float = DEFAULT_WATER_TEMP,
    atol_peak_boost: float = DEFAULT_ATOL_PEAK_BOOST,
    atol_sigma: float = DEFAULT_ATOL_SIGMA,
) -> np.ndarray:
    preset = normalize_preset(preset)
    x = pos_x
    y = pos_y

    if preset == "islands":
        if atol_centers_x is None or atol_centers_y is None:
            raise ValueError("islands preset requires atol center coordinates")
        return island_temperature(
            x, y, atol_centers_x, atol_centers_y,
            domain_min=domain_min, domain_max=domain_max,
            water_temp=water_temp, atol_peak_boost=atol_peak_boost,
            atol_sigma=atol_sigma,
        )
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
    preset: str = "linear_x",
    *,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
    resolution: int = 200,
    atol_centers_x: np.ndarray | None = None,
    atol_centers_y: np.ndarray | None = None,
    water_temp: float = DEFAULT_WATER_TEMP,
    atol_peak_boost: float = DEFAULT_ATOL_PEAK_BOOST,
    atol_sigma: float = DEFAULT_ATOL_SIGMA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = np.linspace(domain_min, domain_max, resolution)
    grid_x, grid_y = np.meshgrid(axis, axis)
    grid_z = scalar_field(
        grid_x, grid_y, preset,
        atol_centers_x=atol_centers_x, atol_centers_y=atol_centers_y,
        domain_min=domain_min, domain_max=domain_max,
        water_temp=water_temp, atol_peak_boost=atol_peak_boost,
        atol_sigma=atol_sigma,
    )
    return grid_x, grid_y, grid_z
