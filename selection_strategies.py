"""Reproducible user-selection methods.

The four diagnostic selectors operate only on receiver/transmitter coordinates
or pre-acquisition scene features. Contextual facility location consumes
embeddings prepared separately under the experiment's available-codebook
assumption.
"""

from __future__ import annotations

import heapq
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


SELECTION_STRATEGIES = (
    "clustered",
    "random",
    "spatial_coverage",
    "environmental_coverage",
    "contextual_facility_location",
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
    if pca_variance is None or pca_variance >= 1.0 or len(standardized) <= 1:
        return standardized, metadata
    if not 0 < pca_variance < 1:
        raise ValueError("pca_variance must lie in (0, 1], or be None")
    transformed = PCA(n_components=pca_variance, svd_solver="full").fit_transform(standardized)
    metadata["pca_variance"] = float(pca_variance)
    metadata["pca_dimension"] = int(transformed.shape[1])
    return transformed.astype(np.float32), metadata


def _group_by_transmitter(transmitter_positions, decimals=3):
    """Group candidate indices deterministically by unique rounded tx_pos."""
    tx_pos = _validate_features(transmitter_positions, "transmitter_positions")
    rounded = np.round(tx_pos, decimals=decimals)
    groups = defaultdict(list)
    for idx, row in enumerate(rounded):
        groups[tuple(float(v) for v in row)].append(idx)
    return [
        (tx_key, np.asarray(indices, dtype=np.int64))
        for tx_key, indices in sorted(groups.items(), key=lambda item: item[0])
    ]


def _allocate_group_budgets(group_sizes, total_budget):
    """Allocate integer budgets proportionally via largest-remainder (Hamilton) rounding."""
    sizes = np.asarray(group_sizes, dtype=np.int64)
    total_candidates = int(sizes.sum())
    if not 1 <= total_budget <= total_candidates:
        raise ValueError(f"budget must lie in [1, {total_candidates}], got {total_budget}")

    exact = sizes * (total_budget / total_candidates)
    budgets = np.floor(exact).astype(np.int64)
    # Guarantee at least 1 user per non-empty TX when budget allows
    if total_budget >= len(sizes):
        zero_mask = (budgets == 0) & (sizes > 0)
        budgets[zero_mask] = 1

    # Adjust to match total_budget exactly while respecting [0, sizes]
    diff = total_budget - int(budgets.sum())
    remainders = exact - np.floor(exact)
    if diff > 0:
        order = np.argsort(-remainders, kind="stable")
        for idx in order:
            if diff == 0:
                break
            if budgets[idx] < sizes[idx]:
                budgets[idx] += 1
                diff -= 1
    elif diff < 0:
        order = np.argsort(remainders, kind="stable")
        for idx in order:
            if diff == 0:
                break
            if budgets[idx] > 1:
                budgets[idx] -= 1
                diff += 1
    return budgets.tolist()


def _select_single_pool(
    strategy,
    positions,
    budget,
    seed,
    environment_features=None,
    contextual_features=None,
    pca_variance=0.95,
    facility_neighbors=128,
    facility_query_batch_size=512,
    facility_device=None,
):
    """Run one selector on a single-transmitter candidate pool."""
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
    elif strategy == "environmental_coverage":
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
    elif strategy == "contextual_facility_location":
        if contextual_features is None:
            raise ValueError(
                "contextual_features are required for contextual_facility_location"
            )
        selected, facility_metadata = _sparse_facility_location_indices(
            contextual_features,
            budget,
            n_neighbors=facility_neighbors,
            query_batch_size=facility_query_batch_size,
            device=facility_device,
        )
        metadata.update(facility_metadata)
    else:
        raise ValueError(f"unsupported strategy: {strategy}")

    return np.asarray(selected, dtype=np.int64), metadata


def select_user_indices(
    strategy,
    receiver_positions,
    budget,
    seed=42,
    environment_features=None,
    contextual_features=None,
    pca_variance=0.95,
    transmitter_positions=None,
    facility_neighbors=128,
    facility_query_batch_size=512,
    facility_device=None,
):
    """Select candidate-local indices using a diagnostic or contextual method.

    When ``transmitter_positions`` contains multiple unique transmitters, the
    budget is allocated proportionally across transmitters and each transmitter
    pool is selected independently. This prevents multi-TX scenes with shared
    RX coordinates from starving individual transmitters under spatial k-center.
    """
    if strategy not in SELECTION_STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {SELECTION_STRATEGIES}")
    positions = _validate_features(receiver_positions, "receiver_positions")
    if not 1 <= budget <= len(positions):
        raise ValueError(f"budget must lie in [1, {len(positions)}]")

    if transmitter_positions is not None:
        if len(transmitter_positions) != len(positions):
            raise ValueError("transmitter_positions and receiver_positions must have the same length")
        groups = _group_by_transmitter(transmitter_positions)
    else:
        groups = None

    if groups is None or len(groups) <= 1:
        return _select_single_pool(
            strategy,
            positions,
            budget,
            seed=seed,
            environment_features=environment_features,
            contextual_features=contextual_features,
            pca_variance=pca_variance,
            facility_neighbors=facility_neighbors,
            facility_query_batch_size=facility_query_batch_size,
            facility_device=facility_device,
        )

    group_sizes = [len(indices) for _, indices in groups]
    group_budgets = _allocate_group_budgets(group_sizes, budget)
    child_seeds = np.random.SeedSequence(seed).spawn(len(groups))

    selected_parts = []
    per_tx_meta = []
    for (tx_key, group_indices), group_budget, child_ss in zip(groups, group_budgets, child_seeds):
        if group_budget == 0:
            continue
        child_seed = int(child_ss.generate_state(1)[0])
        group_env = environment_features[group_indices] if environment_features is not None else None
        group_context = (
            contextual_features[group_indices]
            if contextual_features is not None
            else None
        )
        local_sel, group_meta = _select_single_pool(
            strategy,
            positions[group_indices],
            group_budget,
            seed=child_seed,
            environment_features=group_env,
            contextual_features=group_context,
            pca_variance=pca_variance,
            facility_neighbors=facility_neighbors,
            facility_query_batch_size=facility_query_batch_size,
            facility_device=facility_device,
        )
        global_sel = group_indices[local_sel]
        selected_parts.append(global_sel)
        per_tx_meta.append(
            {
                "tx_pos": list(tx_key),
                "candidate_count": int(len(group_indices)),
                "budget_count": int(group_budget),
                "child_seed": child_seed,
                **group_meta,
            }
        )

    selected = np.concatenate(selected_parts).astype(np.int64)
    metadata = {
        "selection_scope": "per_transmitter_proportional",
        "num_transmitters": int(len(groups)),
        "per_tx_selection": per_tx_meta,
    }
    return selected, metadata


def _sparse_facility_location_indices(
    features,
    budget,
    *,
    n_neighbors=128,
    query_batch_size=512,
    device=None,
):
    """Greedily maximize facility location on a sparse cosine k-NN graph.

    The dense user-by-user similarity matrix is never materialized. Each user
    is connected to its ``k`` most similar possible facilities, and greedy
    selection maximizes ``sum_i max_{j in S} similarity(i, j)`` on that graph.
    """
    values = _validate_features(features, "contextual features")
    if not 1 <= budget <= len(values):
        raise ValueError(f"budget must lie in [1, {len(values)}]")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1")
    if query_batch_size < 1:
        raise ValueError("query_batch_size must be at least 1")

    norms = np.linalg.norm(values, axis=1, keepdims=True)
    normalized = values / np.maximum(norms, 1e-8)
    torch_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    database = torch.from_numpy(normalized).to(torch_device)
    k = min(int(n_neighbors), len(values))
    neighbor_parts = []
    similarity_parts = []
    with torch.inference_mode():
        for start in range(0, len(values), query_batch_size):
            query = database[start : start + query_batch_size]
            cosine = query @ database.T
            similarities, neighbors = torch.topk(
                cosine, k=k, dim=1, largest=True, sorted=True
            )
            # Cosine lies in [-1, 1]; map it to a nonnegative submodular
            # similarity while preserving neighbor ordering.
            similarities = ((similarities + 1.0) * 0.5).clamp_(0.0, 1.0)
            neighbor_parts.append(neighbors.cpu().numpy().astype(np.int32))
            similarity_parts.append(similarities.cpu().numpy().astype(np.float32))
    del database

    neighbors = np.concatenate(neighbor_parts, axis=0)
    similarities = np.concatenate(similarity_parts, axis=0)
    covered = np.zeros(len(values), dtype=np.float64)
    selected = np.empty(budget, dtype=np.int64)
    unavailable = np.zeros(len(values), dtype=bool)
    flat_neighbors = neighbors.reshape(-1)
    flat_similarities = similarities.reshape(-1)
    gains = np.bincount(
        flat_neighbors,
        weights=flat_similarities,
        minlength=len(values),
    ).astype(np.float64)

    # Invert client -> neighbor edges once. Selecting a facility then touches
    # only clients connected to it and updates only their neighboring gains.
    inverse_order = np.argsort(flat_neighbors, kind="stable")
    inverse_counts = np.bincount(flat_neighbors, minlength=len(values))
    inverse_offsets = np.concatenate(([0], np.cumsum(inverse_counts)))
    heap = [(-float(gain), facility) for facility, gain in enumerate(gains)]
    heapq.heapify(heap)

    for step in range(budget):
        while True:
            negative_stored_gain, facility = heapq.heappop(heap)
            if unavailable[facility]:
                continue
            current_gain = float(gains[facility])
            if not np.isclose(
                -negative_stored_gain, current_gain, rtol=1e-10, atol=1e-10
            ):
                heapq.heappush(heap, (-current_gain, facility))
                continue
            break
        selected[step] = facility
        unavailable[facility] = True

        start = inverse_offsets[facility]
        stop = inverse_offsets[facility + 1]
        edge_positions = inverse_order[start:stop]
        for edge_position in edge_positions:
            client = int(edge_position // k)
            new_coverage = float(flat_similarities[edge_position])
            old_coverage = covered[client]
            if new_coverage <= old_coverage:
                continue
            row_similarities = similarities[client].astype(np.float64, copy=False)
            decrements = np.maximum(row_similarities - old_coverage, 0.0)
            decrements -= np.maximum(row_similarities - new_coverage, 0.0)
            gains[neighbors[client]] -= decrements
            covered[client] = new_coverage

    metadata = {
        "facility_objective": "sparse_knn_cosine_facility_location",
        "facility_neighbors": int(k),
        "facility_similarity": "(cosine + 1) / 2",
        "facility_final_objective": float(covered.sum()),
        "facility_mean_coverage": float(covered.mean()),
        "facility_graph_device": str(torch_device),
    }
    return selected, metadata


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
