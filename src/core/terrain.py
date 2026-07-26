"""Procedural continent: contiguous land, rivers (cold), peaks (hot)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from core.state import DOMAIN_MIN, DOMAIN_MAX


@dataclass(frozen=True)
class TerrainParams:
    resolution: int = 160
    sea_level: float = 0.12
    river_depth: float = 0.18
    n_rivers: int = 5
    water_temp: float = 12.0
    river_temp: float = 18.0
    shore_temp: float = 40.0
    peak_temp: float = 82.0
    peak_elev_quantile: float = 0.82
    river_elev_quantile: float = 0.35


@dataclass
class ContinentTerrain:
    axis: np.ndarray
    elevation: np.ndarray
    temperature: np.ndarray
    is_ocean: np.ndarray
    is_river: np.ndarray
    is_peak: np.ndarray
    is_land: np.ndarray


def _fbm(
    gx: np.ndarray,
    gy: np.ndarray,
    rng: np.random.Generator,
    octaves: int = 5,
) -> np.ndarray:
    out = np.zeros_like(gx)
    amp = 1.0
    freq = 1.0
    for _ in range(octaves):
        phase_x = rng.uniform(0.0, 2.0 * np.pi)
        phase_y = rng.uniform(0.0, 2.0 * np.pi)
        out += amp * np.sin(freq * gx / 14.0 + phase_x) * np.cos(freq * gy / 17.0 + phase_y)
        amp *= 0.52
        freq *= 2.05
    return out


def _carve_river(
    elevation: np.ndarray,
    is_land: np.ndarray,
    rng: np.random.Generator,
    *,
    river_depth: float,
) -> list[tuple[int, int]]:
    h, w = elevation.shape
    land_idx = np.argwhere(is_land)
    if land_idx.size == 0:
        return []

    # Start from elevated interior, flow downhill to ocean.
    weights = elevation[land_idx[:, 0], land_idx[:, 1]]
    weights = np.maximum(weights - elevation[is_land].min(), 0.0) + 1e-6
    weights /= weights.sum()
    pick = rng.choice(land_idx.shape[0], p=weights)
    y, x = int(land_idx[pick, 0]), int(land_idx[pick, 1])

    path: list[tuple[int, int]] = []
    visited = set()
    for _ in range(h + w):
        if (y, x) in visited:
            break
        visited.add((y, x))
        path.append((y, x))
        if not is_land[y, x]:
            break

        best = (y, x)
        best_e = elevation[y, x]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    continue
                e = elevation[ny, nx]
                if e < best_e:
                    best_e = e
                    best = (ny, nx)
        if best == (y, x):
            break
        y, x = best

    radius = 2
    for py, px in path:
        y0, y1 = max(0, py - radius), min(h, py + radius + 1)
        x0, x1 = max(0, px - radius), min(w, px + radius + 1)
        elevation[y0:y1, x0:x1] -= river_depth
    return path


def generate_continent(
    rng: np.random.Generator,
    *,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
    params: TerrainParams | None = None,
) -> ContinentTerrain:
    p = params or TerrainParams()
    axis = np.linspace(domain_min, domain_max, p.resolution)
    gx, gy = np.meshgrid(axis, axis)

    cx = 0.5 * (domain_min + domain_max)
    cy = cx
    span = domain_max - domain_min
    nx = (gx - cx) / (0.42 * span)
    ny = (gy - cy) / (0.38 * span)
    base = 1.0 - nx**2 - ny**2

    noise = _fbm(gx, gy, rng)
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-9)
    elevation = base + 0.38 * (noise - 0.5)
    elevation = gaussian_filter(elevation, sigma=1.2)

    is_land = elevation > p.sea_level
    is_ocean = ~is_land

    for _ in range(p.n_rivers):
        _carve_river(
            elevation, is_land, rng, river_depth=p.river_depth,
        )
        is_land = elevation > p.sea_level
        is_ocean = ~is_land

    land_elev = elevation[is_land]
    if land_elev.size == 0:
        raise RuntimeError("continent generation produced no land")

    river_thr = float(np.quantile(land_elev, p.river_elev_quantile))
    peak_thr = float(np.quantile(land_elev, p.peak_elev_quantile))

    is_river = is_land & (elevation <= river_thr)
    is_peak = is_land & (elevation >= peak_thr)

    elev_land = elevation.copy()
    elev_land[is_ocean] = np.nan
    elev_norm = (elevation - np.nanmin(elev_land)) / (
        np.nanmax(elev_land) - np.nanmin(elev_land) + 1e-9
    )

    temperature = np.full_like(elevation, p.water_temp)
    temperature[is_land] = p.shore_temp + (p.peak_temp - p.shore_temp) * elev_norm[is_land]
    temperature[is_river] = p.river_temp
    temperature[is_peak] = p.peak_temp

    return ContinentTerrain(
        axis=axis.astype(np.float64),
        elevation=elevation.astype(np.float64),
        temperature=temperature.astype(np.float64),
        is_ocean=is_ocean,
        is_river=is_river,
        is_peak=is_peak,
        is_land=is_land,
    )


def sample_field(
    field: np.ndarray,
    axis: np.ndarray,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    *,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
) -> np.ndarray:
    """Bilinear sample ``field`` at agent positions (domain clamped, not toroidal)."""
    span = domain_max - domain_min
    n = len(axis) - 1
    col = (pos_x - domain_min) / span * n
    row = (pos_y - domain_min) / span * n
    col = np.clip(col, 0.0, n)
    row = np.clip(row, 0.0, n)
    coords = np.vstack((row, col))
    sampled = map_coordinates(field, coords, order=1, mode="nearest")
    return sampled.reshape(pos_x.shape).astype(np.float64)


def sample_temperature(
    terrain: ContinentTerrain,
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    *,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
) -> np.ndarray:
    return sample_field(
        terrain.temperature, terrain.axis, pos_x, pos_y,
        domain_min=domain_min, domain_max=domain_max,
    )


def land_coordinates(
    terrain: ContinentTerrain,
    rng: np.random.Generator,
    n: int,
    *,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform random positions on land cells."""
    rows, cols = np.where(terrain.is_land)
    if rows.size == 0:
        raise RuntimeError("no land cells to sample")
    pick = rng.choice(rows.size, size=n, replace=True)
    span = domain_max - domain_min
    res = len(terrain.axis) - 1
    px = domain_min + (cols[pick] / res) * span
    py = domain_min + (rows[pick] / res) * span
    jitter = span / res * 0.35
    px += rng.uniform(-jitter, jitter, size=n)
    py += rng.uniform(-jitter, jitter, size=n)
    px = np.clip(px, domain_min, domain_max)
    py = np.clip(py, domain_min, domain_max)
    return px.astype(np.float64), py.astype(np.float64)


def niche_land_coordinates(
    terrain: ContinentTerrain,
    rng: np.random.Generator,
    n: int,
    *,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place founders in peaks, rivers, shores, and interior; traits match local T."""
    masks = (
        terrain.is_peak,
        terrain.is_river,
        terrain.is_land & ~terrain.is_peak & ~terrain.is_river,
    )
    labels = ("peak", "river", "land")
    quotas = [n // 3, n // 3, n - 2 * (n // 3)]

    px_parts: list[np.ndarray] = []
    py_parts: list[np.ndarray] = []
    trait_parts: list[np.ndarray] = []

    for mask, count in zip(masks, quotas):
        rows, cols = np.where(mask)
        if rows.size == 0:
            rows, cols = np.where(terrain.is_land)
        pick = rng.choice(rows.size, size=count, replace=True)
        span = domain_max - domain_min
        res = len(terrain.axis) - 1
        px = domain_min + (cols[pick] / res) * span
        py = domain_min + (rows[pick] / res) * span
        jitter = span / res * 0.3
        px += rng.uniform(-jitter, jitter, size=count)
        py += rng.uniform(-jitter, jitter, size=count)
        px = np.clip(px, domain_min, domain_max)
        py = np.clip(py, domain_min, domain_max)
        local_t = sample_temperature(terrain, px, py, domain_min=domain_min, domain_max=domain_max)
        traits = local_t + rng.normal(0.0, 2.5, size=count)
        px_parts.append(px)
        py_parts.append(py)
        trait_parts.append(traits)

    return (
        np.concatenate(px_parts),
        np.concatenate(py_parts),
        np.concatenate(trait_parts),
    )
