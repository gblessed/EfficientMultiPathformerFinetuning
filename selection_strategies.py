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
    "contextual_d_optimal",
    "contextual_hybrid",
    "contextual_k_center",
)
CONTEXTUAL_STRATEGIES = (
    "contextual_facility_location",
    "contextual_d_optimal",
    "contextual_hybrid",
    "contextual_k_center",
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
    dopt_lambda=1.0,
    hybrid_alpha=0.5,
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
    elif strategy == "contextual_k_center":
        if contextual_features is None:
            raise ValueError("contextual_features are required for contextual_k_center")
        # Euclidean distance between unit vectors is monotone in cosine
        # distance, so this is Gonzalez farthest-first in cosine geometry.
        normalized = _normalize_rows(_validate_features(contextual_features, "contextual features"))
        selected = _farthest_point_indices(normalized, budget, seed)
        cosine_to_selected = 1.0 - (normalized @ normalized[selected].T).max(axis=1)
        metadata.update(
            {
                "k_center_space": "l2_normalized_contextual_embedding",
                "k_center_radius_cosine": float(cosine_to_selected.max()),
                "k_center_mean_cosine_distance": float(cosine_to_selected.mean()),
            }
        )
    elif strategy == "contextual_d_optimal":
        if contextual_features is None:
            raise ValueError("contextual_features are required for contextual_d_optimal")
        selected, dopt_metadata = _d_optimal_indices(
            contextual_features,
            budget,
            lam=dopt_lambda,
            n_neighbors=facility_neighbors,
            query_batch_size=facility_query_batch_size,
            device=facility_device,
        )
        metadata.update(dopt_metadata)
    elif strategy == "contextual_hybrid":
        if contextual_features is None:
            raise ValueError("contextual_features are required for contextual_hybrid")
        selected, hybrid_metadata = _hybrid_fl_d_optimal_indices(
            contextual_features,
            budget,
            alpha=hybrid_alpha,
            lam=dopt_lambda,
            n_neighbors=facility_neighbors,
            query_batch_size=facility_query_batch_size,
            device=facility_device,
        )
        metadata.update(hybrid_metadata)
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
    dopt_lambda=1.0,
    hybrid_alpha=0.5,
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
            dopt_lambda=dopt_lambda,
            hybrid_alpha=hybrid_alpha,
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
            dopt_lambda=dopt_lambda,
            hybrid_alpha=hybrid_alpha,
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


def _resolve_device(device):
    return torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )


def _normalize_rows(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-8)


def _build_sparse_cosine_graph(normalized, n_neighbors, query_batch_size, torch_device):
    """Return each user's top-k cosine neighbors with similarity (cos + 1) / 2."""
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1")
    if query_batch_size < 1:
        raise ValueError("query_batch_size must be at least 1")
    database = torch.from_numpy(np.ascontiguousarray(normalized)).to(torch_device)
    k = min(int(n_neighbors), len(normalized))
    neighbor_parts = []
    similarity_parts = []
    with torch.inference_mode():
        for start in range(0, len(normalized), query_batch_size):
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
    return np.concatenate(neighbor_parts, axis=0), np.concatenate(similarity_parts, axis=0)


class _SparseFacilityLocationState:
    """Incremental marginal gains of sparse facility location.

    ``gains[v]`` always equals F(S + v) - F(S) for the current set S. Accepting
    a facility touches only clients connected to it through the inverted
    facility-to-client adjacency list.
    """

    def __init__(self, neighbors, similarities):
        self.neighbors = neighbors
        self.similarities = similarities
        self.n, self.k = neighbors.shape
        self.covered = np.zeros(self.n, dtype=np.float64)
        self.flat_similarities = similarities.reshape(-1)
        flat_neighbors = neighbors.reshape(-1)
        self.gains = np.bincount(
            flat_neighbors, weights=self.flat_similarities, minlength=self.n
        ).astype(np.float64)
        self.inverse_order = np.argsort(flat_neighbors, kind="stable")
        inverse_counts = np.bincount(flat_neighbors, minlength=self.n)
        self.inverse_offsets = np.concatenate(([0], np.cumsum(inverse_counts)))

    @property
    def objective(self):
        return float(self.covered.sum())

    def add(self, facility):
        start = self.inverse_offsets[facility]
        stop = self.inverse_offsets[facility + 1]
        for edge_position in self.inverse_order[start:stop]:
            client = int(edge_position // self.k)
            new_coverage = float(self.flat_similarities[edge_position])
            old_coverage = self.covered[client]
            if new_coverage <= old_coverage:
                continue
            row_similarities = self.similarities[client].astype(np.float64, copy=False)
            decrements = np.maximum(row_similarities - old_coverage, 0.0)
            decrements -= np.maximum(row_similarities - new_coverage, 0.0)
            self.gains[self.neighbors[client]] -= decrements
            self.covered[client] = new_coverage


class _DOptimalState:
    """Incremental gains of F_D(S) = log det(I + lambda^-1 sum_{v in S} z_v z_v^T).

    ``leverage[u] = z_u^T M(S)^-1 z_u`` is maintained with rank-one
    Sherman--Morrison updates, so each greedy step costs O(N d + d^2).
    """

    def __init__(self, normalized, lam, torch_device):
        if lam <= 0:
            raise ValueError("dopt lambda must be positive")
        self.lam = float(lam)
        self.z = torch.from_numpy(np.ascontiguousarray(normalized)).to(
            torch_device, dtype=torch.float64
        )
        d = self.z.shape[1]
        self.m_inv = torch.eye(d, dtype=torch.float64, device=torch_device)
        self.leverage = (self.z * self.z).sum(dim=1)
        self.objective = 0.0

    def gains(self):
        return torch.log1p(self.leverage.clamp_min(0.0) / self.lam).cpu().numpy()

    def add(self, index):
        z = self.z[index]
        w = self.m_inv @ z
        c = float(z @ w)
        denom = self.lam + c
        self.objective += float(np.log1p(c / self.lam))
        projections = self.z @ w
        self.leverage -= projections.square() / denom
        self.m_inv -= torch.outer(w, w) / denom


def _d_optimal_value(normalized, selected, lam):
    """log det(I_d + Z^T Z / lam) computed as log det(I_b + Z Z^T / lam)."""
    z = np.asarray(normalized[np.asarray(selected)], dtype=np.float64)
    gram = np.eye(len(z)) + (z @ z.T) / lam
    _, logdet = np.linalg.slogdet(gram)
    return float(logdet)


def _facility_value(neighbors, similarities, selected):
    is_selected = np.zeros(len(neighbors), dtype=bool)
    is_selected[np.asarray(selected)] = True
    hit = np.where(is_selected[neighbors], similarities, 0.0)
    coverage = hit.max(axis=1)
    return float(coverage.sum()), float(coverage.mean())


def _lazy_facility_location(state, budget):
    """Exact lazy greedy (CELF) on a facility-location state."""
    selected = np.empty(budget, dtype=np.int64)
    unavailable = np.zeros(state.n, dtype=bool)
    heap = [(-float(gain), facility) for facility, gain in enumerate(state.gains)]
    heapq.heapify(heap)
    for step in range(budget):
        while True:
            negative_stored_gain, facility = heapq.heappop(heap)
            if unavailable[facility]:
                continue
            current_gain = float(state.gains[facility])
            if not np.isclose(
                -negative_stored_gain, current_gain, rtol=1e-10, atol=1e-10
            ):
                heapq.heappush(heap, (-current_gain, facility))
                continue
            break
        selected[step] = facility
        unavailable[facility] = True
        state.add(facility)
    return selected


def _greedy_d_optimal(state, budget):
    selected = np.empty(budget, dtype=np.int64)
    unavailable = np.zeros(state.z.shape[0], dtype=bool)
    for step in range(budget):
        gains = state.gains()
        gains[unavailable] = -np.inf
        index = int(np.argmax(gains))
        selected[step] = index
        unavailable[index] = True
        state.add(index)
    return selected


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
    normalized = _normalize_rows(values)
    torch_device = _resolve_device(device)
    neighbors, similarities = _build_sparse_cosine_graph(
        normalized, n_neighbors, query_batch_size, torch_device
    )
    state = _SparseFacilityLocationState(neighbors, similarities)
    selected = _lazy_facility_location(state, budget)
    metadata = {
        "facility_objective": "sparse_knn_cosine_facility_location",
        "facility_neighbors": int(neighbors.shape[1]),
        "facility_similarity": "(cosine + 1) / 2",
        "facility_final_objective": state.objective,
        "facility_mean_coverage": float(state.covered.mean()),
        "facility_graph_device": str(torch_device),
    }
    return selected, metadata


def _d_optimal_indices(
    features,
    budget,
    *,
    lam=1.0,
    n_neighbors=128,
    query_batch_size=512,
    device=None,
):
    """Greedy D-optimal design on L2-normalized contextual embeddings.

    Maximizes log det(I + lambda^-1 sum_{v in S} z_v z_v^T). The sparse FL
    graph is built only to report the facility-location coverage of the
    chosen set for comparison.
    """
    values = _validate_features(features, "contextual features")
    if not 1 <= budget <= len(values):
        raise ValueError(f"budget must lie in [1, {len(values)}]")
    normalized = _normalize_rows(values)
    torch_device = _resolve_device(device)
    state = _DOptimalState(normalized, lam, torch_device)
    selected = _greedy_d_optimal(state, budget)
    neighbors, similarities = _build_sparse_cosine_graph(
        normalized, n_neighbors, query_batch_size, torch_device
    )
    fl_value, fl_mean = _facility_value(neighbors, similarities, selected)
    metadata = {
        "d_optimal_objective": "logdet(I + sum z z^T / lambda), z = l2-normalized embedding",
        "d_optimal_lambda": float(lam),
        "d_optimal_final_logdet": float(state.objective),
        "facility_neighbors": int(neighbors.shape[1]),
        "facility_final_objective": fl_value,
        "facility_mean_coverage": fl_mean,
        "facility_graph_device": str(torch_device),
    }
    return selected, metadata


def _hybrid_fl_d_optimal_indices(
    features,
    budget,
    *,
    alpha=0.5,
    lam=1.0,
    n_neighbors=128,
    query_batch_size=512,
    device=None,
):
    """Greedy on F = alpha F_FL / F_FL* + (1 - alpha) F_D / F_D*.

    F_FL* and F_D* are the standalone greedy values at the same budget, so
    both terms are on a comparable [0, ~1] scale. A nonnegative combination of
    monotone submodular functions is monotone submodular, so the standard
    (1 - 1/e) greedy guarantee applies.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("hybrid alpha must lie in [0, 1]")
    values = _validate_features(features, "contextual features")
    if not 1 <= budget <= len(values):
        raise ValueError(f"budget must lie in [1, {len(values)}]")
    normalized = _normalize_rows(values)
    torch_device = _resolve_device(device)
    neighbors, similarities = _build_sparse_cosine_graph(
        normalized, n_neighbors, query_batch_size, torch_device
    )

    fl_reference = _SparseFacilityLocationState(neighbors, similarities)
    fl_selected = _lazy_facility_location(fl_reference, budget)
    d_reference = _DOptimalState(normalized, lam, torch_device)
    d_selected = _greedy_d_optimal(d_reference, budget)
    fl_scale = max(fl_reference.objective, 1e-12)
    d_scale = max(d_reference.objective, 1e-12)

    fl_state = _SparseFacilityLocationState(neighbors, similarities)
    d_state = _DOptimalState(normalized, lam, torch_device)
    selected = np.empty(budget, dtype=np.int64)
    unavailable = np.zeros(len(values), dtype=bool)
    for step in range(budget):
        score = alpha * fl_state.gains / fl_scale + (1.0 - alpha) * d_state.gains() / d_scale
        score[unavailable] = -np.inf
        index = int(np.argmax(score))
        selected[step] = index
        unavailable[index] = True
        fl_state.add(index)
        d_state.add(index)

    metadata = {
        "hybrid_objective": "alpha * F_FL / F_FL_greedy + (1 - alpha) * F_D / F_D_greedy",
        "hybrid_alpha": float(alpha),
        "d_optimal_lambda": float(lam),
        "facility_neighbors": int(neighbors.shape[1]),
        "facility_final_objective": fl_state.objective,
        "facility_mean_coverage": float(fl_state.covered.mean()),
        "d_optimal_final_logdet": float(d_state.objective),
        "reference_facility_greedy_objective": float(fl_reference.objective),
        "reference_d_optimal_greedy_logdet": float(d_reference.objective),
        "hybrid_normalized_objective": float(
            alpha * fl_state.objective / fl_scale
            + (1.0 - alpha) * d_state.objective / d_scale
        ),
        "overlap_with_facility_location": int(len(np.intersect1d(selected, fl_selected))),
        "overlap_with_d_optimal": int(len(np.intersect1d(selected, d_selected))),
        "facility_graph_device": str(torch_device),
    }
    return selected, metadata


def voronoi_cell_sizes(features, selected, transmitter_positions=None):
    """Count candidates whose nearest selected user (cosine) is each selection.

    Cells are formed within each transmitter's candidate pool, mirroring the
    per-transmitter selection, so ``counts.sum() == len(features)``. The
    returned counts are aligned with ``selected`` and are the Voronoi weights
    of the first term of the covering bound (Proposition 1).
    """
    values = _normalize_rows(_validate_features(features, "voronoi features"))
    selected = np.asarray(selected, dtype=np.int64)
    counts = np.zeros(len(selected), dtype=np.int64)
    if transmitter_positions is None:
        groups = [(None, np.arange(len(values), dtype=np.int64))]
    else:
        groups = _group_by_transmitter(transmitter_positions)
    for _, group_indices in groups:
        positions = np.nonzero(np.isin(selected, group_indices))[0]
        if len(positions) == 0:
            raise ValueError("a transmitter pool has no selected users for Voronoi weighting")
        centers = values[selected[positions]]
        nearest = np.empty(len(group_indices), dtype=np.int64)
        for start in range(0, len(group_indices), 8192):
            block = values[group_indices[start : start + 8192]]
            nearest[start : start + len(block)] = np.argmax(block @ centers.T, axis=1)
        counts[positions] += np.bincount(nearest, minlength=len(positions))
    return counts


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
