"""Speciation: one-time cluster init + vertical inheritance (no per-step relabeling)."""

from __future__ import annotations

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from core.state import SimulationState
from mechanisms.base import BaseMechanism


def _genetic_features(state: SimulationState, indices: np.ndarray) -> np.ndarray:
    features = np.column_stack(
        (
            state.trait_coop[indices],
            state.trait_temp_opt[indices],
        )
    )
    std = features.std(axis=0)
    std[std < 1e-8] = 1.0
    return (features - features.mean(axis=0)) / std


def initialize_species_clusters(
    state: SimulationState,
    n_species: int = 4,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """One-time k-means seeding of species_id before the simulation loop."""
    if n_species < 1:
        raise ValueError("n_species must be >= 1")

    indices = np.arange(state.N, dtype=np.int64)
    features = _genetic_features(state, indices)

    k = min(n_species, state.N)
    rng_seed = seed if seed is not None else int(state.rng.integers(0, 2**31 - 1))
    _, labels = kmeans2(features, k, minit="++", seed=rng_seed)
    state.species_id[:] = labels.astype(np.int64)
    return labels


class GeneticSpeciationTracker(BaseMechanism):
    """Optional species dynamics. Default: initialize once, then inherit only."""

    def __init__(
        self,
        n_species: int = 4,
        *,
        relabel_each_step: bool = False,
        min_cluster_size: int = 5,
    ) -> None:
        if n_species < 1:
            raise ValueError("n_species must be >= 1")
        self.n_species = n_species
        self.relabel_each_step = relabel_each_step
        self.min_cluster_size = min_cluster_size
        self._centroids: np.ndarray | None = None
        self._initialized = False

    def apply(self, state: SimulationState) -> None:
        live_idx = np.flatnonzero(state.is_alive)
        n_live = live_idx.size
        if n_live == 0:
            return

        if not self._initialized:
            features = _genetic_features(state, live_idx)
            if n_live < max(self.n_species, self.min_cluster_size):
                state.species_id[live_idx] = 0
                self._centroids = features.mean(axis=0, keepdims=True)
            else:
                k = min(self.n_species, n_live)
                centroids, labels = kmeans2(
                    features,
                    k,
                    minit="++",
                    seed=int(state.rng.integers(0, 2**31 - 1)),
                )
                self._centroids = centroids
                state.species_id[live_idx] = labels.astype(np.int64)
            state.species_id[~state.is_alive] = -1
            self._initialized = True
            return

        if not self.relabel_each_step:
            return

        features = _genetic_features(state, live_idx)
        labels = self._nearest_centroid_labels(features)
        state.species_id[live_idx] = labels
        self._update_centroids(features, labels)

    def _nearest_centroid_labels(self, features: np.ndarray) -> np.ndarray:
        if self._centroids is None:
            return np.zeros(features.shape[0], dtype=np.int64)
        distances = cdist(features, self._centroids)
        return np.argmin(distances, axis=1).astype(np.int64)

    def _update_centroids(self, features: np.ndarray, labels: np.ndarray) -> None:
        if self._centroids is None:
            return
        alpha = 0.05
        for species in range(self._centroids.shape[0]):
            mask = labels == species
            if mask.any():
                self._centroids[species] = (
                    (1.0 - alpha) * self._centroids[species]
                    + alpha * features[mask].mean(axis=0)
                )
