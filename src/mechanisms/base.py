"""Abstract base for vectorized simulation mechanisms."""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.state import SimulationState


class BaseMechanism(ABC):
    """One composable step in the simulation pipeline."""

    @abstractmethod
    def apply(self, state: SimulationState) -> None:
        """Mutate ``state`` arrays in place using vectorized operations."""
