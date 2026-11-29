"""Reproducible label-free user-selection baselines.

All selectors operate only on receiver coordinates or pre-acquisition scene
features. They never inspect multipath targets, interaction labels, or LoS state.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


SELECTION_STRATEGIES = (
    "clustered",
    "random",
    "spatial_coverage",
    "environmental_coverage",
)


class IndexedSequenceDataset(Dataset):
    """Index-preserving view compatible with the PathFormer sequence loader."""

    def __init__(self, base_dataset, indices):
        self.base_dataset = base_dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        if self.indices.ndim != 1 or len(self.indices) == 0:
            raise ValueError("indices must be a non-empty one-dimensional sequence")
        if self.indices.min() < 0 or self.indices.max() >= len(base_dataset):
            raise IndexError("selected index is outside the candidate dataset")

        self.dataset = base_dataset.dataset
        self.pad_value = base_dataset.pad_value
        self.include_aod = base_dataset.include_aod
        self.sort_by = base_dataset.sort_by
        self.seed = base_dataset.seed
        self.total_length = len(self.indices)
        self.dataset_filtered = defaultdict(
            list,
            {
                key: [values[index] for index in self.indices]
                for key, values in base_dataset.dataset_filtered.items()
            },
        )

    def __len__(self):
        return self.total_length

    def __getitem__(self, index):
        return self.base_dataset[int(self.indices[index])]

    def collate_fn(self, batch):
        return self.base_dataset.collate_fn(batch)


def resolve_budget(candidate_count, budget_fraction=None, budget_count=None):
    """Resolve and validate an integer labeling budget."""
    if budget_count is not None:
        budget = int(budget_count)
    elif budget_fraction is not None:
        if not 0 < budget_fraction <= 1:
            raise ValueError("budget_fraction must lie in (0, 1]")
        budget = max(1, int(round(candidate_count * budget_fraction)))
    else:
        raise ValueError("provide budget_fraction or budget_count")
    if not 1 <= budget <= candidate_count:
        raise ValueError(f"budget must lie in [1, {candidate_count}], got {budget}")
    return budget


def _validate_features(features, name):
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or len(values) == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return values


def _farthest_point_indices(features, budget, seed):
    """Greedy k-center using incremental nearest-center distances."""
    features = _validate_features(features, "coverage features")
    rng = np.random.default_rng(seed)
    first = int(rng.integers(len(features)))
    selected = np.empty(budget, dtype=np.int64)
    selected[0] = first

    min_sq_dist = np.sum((features - features[first]) ** 2, axis=1)
    min_sq_dist[first] = -np.inf
    for step in range(1, budget):
        next_index = int(np.argmax(min_sq_dist))
        selected[step] = next_index
        next_sq_dist = np.sum((features - features[next_index]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, next_sq_dist)
        min_sq_dist[selected[: step + 1]] = -np.inf
    return selected


def standardize_environment_features(features, pca_variance=0.95):
    """Standardize RAG features and optionally retain PCA variance."""
    features = _validate_features(features, "environment features")
    standardized = StandardScaler().fit_transform(features).astype(np.float32)
    metadata = {
        "raw_dimension": int(features.shape[1]),
        "standardized_dimension": int(standardized.shape[1]),
        "pca_variance": None,
    }
    if pca_variance is None or pca_variance >= 1.0:
        return standardized, metadata
    if not 0 < pca_variance < 1:
        raise ValueError("pca_variance must lie in (0, 1], or be None")
    transformed = PCA(n_components=pca_variance, svd_solver="full").fit_transform(standardized)
    metadata["pca_variance"] = float(pca_variance)
    metadata["pca_dimension"] = int(transformed.shape[1])
    return transformed.astype(np.float32), metadata


def select_user_indices(
    strategy,
    receiver_positions,
    budget,
    seed=42,
    environment_features=None,
    pca_variance=0.95,
):
    """Select candidate-local indices using one of four diagnostic baselines."""
    if strategy not in SELECTION_STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {SELECTION_STRATEGIES}")
    positions = _validate_features(receiver_positions, "receiver_positions")
    if not 1 <= budget <= len(positions):
        raise ValueError(f"budget must lie in [1, {len(positions)}]")
    rng = np.random.default_rng(seed)
    metadata = {}

    if strategy == "random":
        selected = rng.choice(len(positions), size=budget, replace=False)
    elif strategy == "clustered":
        anchor = int(rng.integers(len(positions)))
        sq_dist = np.sum((positions - positions[anchor]) ** 2, axis=1)
        selected = np.argsort(sq_dist, kind="stable")[:budget]
        metadata["anchor_index"] = anchor
    elif strategy == "spatial_coverage":
        selected = _farthest_point_indices(positions, budget, seed)
    else:
        if environment_features is None:
            raise ValueError("environment_features are required for environmental_coverage")
        transformed, feature_metadata = standardize_environment_features(
            environment_features,
            pca_variance=pca_variance,
        )
        if len(transformed) != len(positions):
            raise ValueError("environment features and receiver positions have different lengths")
        selected = _farthest_point_indices(transformed, budget, seed)
        metadata.update(feature_metadata)

    return np.asarray(selected, dtype=np.int64), metadata


def build_environment_feature_matrix(
    sequence_dataset,
    scene_bank,
    nearest_k=5,
    corridor_k=5,
    corridor_bins=8,
    radii=(25.0, 50.0, 100.0),
):
    """Build label-free Environmental RAG vectors for a candidate pool."""
    vectors = []
    tx_positions = sequence_dataset.dataset_filtered["tx_pos"]
    rx_positions = sequence_dataset.dataset_filtered["rx_pos"]
    for tx_pos, rx_pos in zip(tx_positions, rx_positions):
        vectors.append(
            scene_bank.build_feature_vector(
                tx_pos=np.asarray(tx_pos, dtype=np.float32),
                rx_pos=np.asarray(rx_pos, dtype=np.float32),
                nearest_k=nearest_k,
                corridor_k=corridor_k,
                radii=radii,
                corridor_bins=corridor_bins,
            )
        )
    return np.stack(vectors).astype(np.float32)


def save_selection_manifest(path, *, scenario, strategy, seed, candidate_count, evaluation_count, selected_indices, metadata=None):
    """Persist candidate-local indices and protocol metadata as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scenario": scenario,
        "strategy": strategy,
        "seed": int(seed),
        "candidate_count": int(candidate_count),
        "evaluation_count": int(evaluation_count),
        "budget_count": int(len(selected_indices)),
        "budget_fraction_of_candidate_pool": float(len(selected_indices) / candidate_count),
        "selected_candidate_indices": [int(index) for index in selected_indices],
        "metadata": metadata or {},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
