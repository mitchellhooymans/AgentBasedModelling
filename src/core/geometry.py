"""Toroidal domain geometry helpers."""

from __future__ import annotations

import numpy as np

from core.state import DOMAIN_MAX, DOMAIN_MIN, SimulationState


def domain_span_for(state: SimulationState) -> float:
    return state.domain_max - state.domain_min


def domain_boxsize_for(state: SimulationState) -> np.ndarray:
    span = domain_span_for(state)
    return np.array([span, span], dtype=np.float64)


def domain_span() -> float:
    return DOMAIN_MAX - DOMAIN_MIN


def domain_boxsize() -> np.ndarray:
    span = domain_span()
    return np.array([span, span], dtype=np.float64)


def wrap_coord(
    values: np.ndarray,
    lo: float = DOMAIN_MIN,
    hi: float = DOMAIN_MAX,
) -> np.ndarray:
    span = hi - lo
    return lo + np.mod(values - lo, span)


def wrap_positions(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    *,
    lo: float = DOMAIN_MIN,
    hi: float = DOMAIN_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    return wrap_coord(pos_x, lo, hi), wrap_coord(pos_y, lo, hi)


def wrap_state_positions(state: SimulationState) -> None:
    state.pos_x[:], state.pos_y[:] = wrap_positions(
        state.pos_x,
        state.pos_y,
        lo=state.domain_min,
        hi=state.domain_max,
    )
