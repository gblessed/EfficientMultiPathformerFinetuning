"""Compare user representations against true multipath geometry.

This is a retrospective diagnostic: multipath labels are used only to assess
whether a representation preserves propagation similarity. They are never used
by a selector in this script. The optional codebook is treated as available,
as assumed by the accompanying analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import deepmimo as dm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from dataset.dataloaders import PreTrainMySeqDataLoader
from multiscenario_direct_training_first_step_residual import (
    FirstStepResidualPathDecoder,
    load_best_checkpoint,
)
from scene_feature_utils import SceneFeatureBank
from selection_strategies import build_environment_feature_matrix


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "weights" / (
    "first_step_residual_corridor_concat_27scenarios_44710a4a_"
    "best_model_checkpoint.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="city_15_indianapolis_3p5")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "deepmimo_scenarios")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "representation_analysis"
    )
    parser.add_argument("--max-users", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-clusters", type=int, default=25)
    parser.add_argument("--nearest-k", type=int, default=5)
    parser.add_argument("--corridor-k", type=int, default=5)
    parser.add_argument("--corridor-bins", type=int, default=8)
    parser.add_argument("--environment-pca-variance", type=float, default=0.95)
    parser.add_argument("--embedding-pca-variance", type=float, default=0.95)
    parser.add_argument("--analysis-k", type=int, default=10)
    parser.add_argument("--pair-count", type=int, default=250)
    parser.add_argument("--random-pairs", type=int, default=100_000)
    parser.add_argument("--embedding-batch-size", type=int, default=512)
    parser.add_argument("--no-material-features", action="store_true")
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Analyze raw representations without loading the checkpoint.",
    )
    return parser.parse_args()


def interaction_vector(code: float) -> np.ndarray:
    result = np.zeros(4, dtype=np.float32)
    if not np.isfinite(code):
        return result
    for digit in str(int(code)):
        if digit in "1234":
            result[int(digit) - 1] = 1.0
    return result


def circular_components(degrees: float) -> tuple[float, float]:
    radians = np.deg2rad(float(degrees))
    return float(np.sin(radians)), float(np.cos(radians))


def propagation_signatures(dataset: PreTrainMySeqDataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return fixed-dimensional target signatures and interaction summaries."""
    signatures = []
    interaction_fractions = []
    first_targets = []
    fields = dataset.dataset_filtered
    angle_keys = ("phase", "aoa_az", "aoa_el", "aod_az", "aod_el")

    for index in range(len(dataset)):
        powers = np.asarray(fields["power"][index], dtype=np.float32)
        delays = np.asarray(fields["delay"][index], dtype=np.float32) * 1e6
        valid = np.isfinite(powers) & np.isfinite(delays)
        valid_indices = np.flatnonzero(valid)
        if len(valid_indices):
            order = valid_indices[np.argsort(-powers[valid_indices])]
            first = int(order[0])
            first_delay = float(delays[first])
            first_power = float(powers[first] * 0.01)
            valid_delays = delays[order]
            valid_powers = powers[order] * 0.01
        else:
            order = np.empty(0, dtype=np.int64)
            first = -1
            first_delay = 0.0
            first_power = 0.0
            valid_delays = np.zeros(1, dtype=np.float32)
            valid_powers = np.zeros(1, dtype=np.float32)

        angle_features = []
        for key in angle_keys:
            value = fields[key][index][first] if first >= 0 else 0.0
            angle_features.extend(circular_components(value))

        interactions = [
            interaction_vector(fields["inter"][index][path_index])
            for path_index in order
        ]
        if interactions:
            interaction_fraction = np.mean(interactions, axis=0).astype(np.float32)
        else:
            interaction_fraction = np.zeros(4, dtype=np.float32)

        los_values = fields.get("los")
        los = float(los_values[index]) if los_values is not None else 0.0
        signature = [
            float(len(order)),
            first_delay,
            first_power,
            float(np.mean(valid_delays)),
            float(np.std(valid_delays)),
            float(np.mean(valid_powers)),
            float(np.std(valid_powers)),
            *angle_features,
            *interaction_fraction.tolist(),
            los,
        ]
        signatures.append(signature)
        interaction_fractions.append(interaction_fraction)
        first_targets.append([first_delay, first_power])

    return (
        np.asarray(signatures, dtype=np.float32),
        np.asarray(interaction_fractions, dtype=np.float32),
        np.asarray(first_targets, dtype=np.float32),
    )


def allocate_sample_indices(
    transmitter_positions: np.ndarray, max_users: int, seed: int
) -> np.ndarray:
    if max_users <= 0 or max_users >= len(transmitter_positions):
        return np.arange(len(transmitter_positions), dtype=np.int64)
    rng = np.random.default_rng(seed)
    rounded = np.round(transmitter_positions, decimals=3)
    _, inverse, counts = np.unique(rounded, axis=0, return_inverse=True, return_counts=True)
    exact = counts * (max_users / counts.sum())
    budgets = np.floor(exact).astype(int)
    for group in np.argsort(-(exact - budgets)):
        if budgets.sum() >= max_users:
            break
        budgets[group] += 1
    parts = []
    for group, budget in enumerate(budgets):
        members = np.flatnonzero(inverse == group)
        parts.append(rng.choice(members, size=budget, replace=False))
    return np.sort(np.concatenate(parts).astype(np.int64))


def codebook_features(
    transmitter_positions: np.ndarray,
    first_targets: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    centers_for_users = np.zeros_like(first_targets, dtype=np.float32)
    stds_for_users = np.zeros_like(first_targets, dtype=np.float32)
    rounded = np.round(transmitter_positions, decimals=3)
    _, inverse = np.unique(rounded, axis=0, return_inverse=True)
    for group in np.unique(inverse):
        indices = np.flatnonzero(inverse == group)
        targets = first_targets[indices]
        k = min(n_clusters, len(indices))
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(targets)
        centers = model.cluster_centers_.astype(np.float32)
        stds = np.zeros_like(centers)
        for cluster in range(k):
            members = targets[labels == cluster]
            if len(members):
                stds[cluster] = members.std(axis=0)
        centers_for_users[indices] = centers[labels]
        stds_for_users[indices] = stds[labels]
    return centers_for_users, stds_for_users


def reduce_representation(
    values: np.ndarray,
    variance: float,
    *,
    l2_normalize: bool = False,
) -> tuple[np.ndarray, dict]:
    standardized = StandardScaler().fit_transform(values).astype(np.float32)
    metadata = {"raw_dimension": int(values.shape[1])}
    if 0.0 < variance < 1.0 and len(standardized) > 1:
        reduced = PCA(n_components=variance, svd_solver="full").fit_transform(standardized)
    else:
        reduced = standardized
    reduced = reduced.astype(np.float32)
    metadata["reduced_dimension"] = int(reduced.shape[1])
    if l2_normalize:
        norms = np.linalg.norm(reduced, axis=1, keepdims=True)
        reduced = reduced / np.maximum(norms, 1e-8)
    return reduced, metadata


@torch.inference_mode()
def contextual_embeddings(
    standardized_prompts: np.ndarray,
    checkpoint: Path,
    batch_size: int,
) -> np.ndarray:
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FirstStepResidualPathDecoder(
        prompt_dim=standardized_prompts.shape[1],
        hidden_dim=1024,
        n_layers=12,
        n_heads=8,
    ).to(device)
    load_best_checkpoint(model, str(checkpoint))
    model.eval()
    chunks = []
    for start in range(0, len(standardized_prompts), batch_size):
        prompt = torch.from_numpy(standardized_prompts[start : start + batch_size]).to(device)
        batch = len(prompt)
        sos_path = torch.zeros((batch, 1, 7), dtype=torch.float32, device=device)
        sos_interaction = torch.full(
            (batch, 1, 4), -1.0, dtype=torch.float32, device=device
        )
        hidden, _ = model.backbone.forward_hidden(prompt, sos_path, sos_interaction)
        chunks.append(hidden[:, 0, :].cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def random_pair_indices(count: int, n_pairs: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    left = rng.integers(0, count, size=n_pairs)
    right = rng.integers(0, count, size=n_pairs)
    same = left == right
    right[same] = (right[same] + 1) % count
    return left, right


def pair_distances(values: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.linalg.norm(values[left] - values[right], axis=1)


def distance_scale(values: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    return float(max(np.median(pair_distances(values, left, right)), 1e-8))


def nearest_pairs(values: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    neighbors = NearestNeighbors(n_neighbors=min(k + 1, len(values)), n_jobs=-1).fit(values)
    _, indices = neighbors.kneighbors(values)
    left = np.repeat(np.arange(len(values)), indices.shape[1] - 1)
    right = indices[:, 1:].reshape(-1)
    keep = left < right
    return left[keep], right[keep]


def empirical_lipschitz(
    name: str,
    representation: np.ndarray,
    targets: np.ndarray,
    random_left: np.ndarray,
    random_right: np.ndarray,
    k: int,
) -> dict:
    rep_scale = distance_scale(representation, random_left, random_right)
    target_scale = distance_scale(targets, random_left, random_right)
    left, right = nearest_pairs(representation, k)
    rep_distance = pair_distances(representation, left, right) / rep_scale
    target_distance = pair_distances(targets, left, right) / target_scale
    ratios = target_distance / np.maximum(rep_distance, 1e-8)
    random_rep = pair_distances(representation, random_left, random_right) / rep_scale
    random_target = pair_distances(targets, random_left, random_right) / target_scale
    correlation = spearmanr(random_rep, random_target).statistic
    return {
        "representation": name,
        "local_pair_count": int(len(ratios)),
        "distance_target_spearman": float(correlation),
        "local_target_distance_mean": float(np.mean(target_distance)),
        "local_target_distance_p95": float(np.quantile(target_distance, 0.95)),
        "lipschitz_p50": float(np.quantile(ratios, 0.50)),
        "lipschitz_p90": float(np.quantile(ratios, 0.90)),
        "lipschitz_p95": float(np.quantile(ratios, 0.95)),
        "lipschitz_p99": float(np.quantile(ratios, 0.99)),
        "lipschitz_max": float(np.max(ratios)),
    }


def top_unique_pairs(
    left: np.ndarray, right: np.ndarray, scores: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores)
    selected = []
    seen = set()
    for position in order:
        pair = tuple(sorted((int(left[position]), int(right[position]))))
        if pair in seen:
            continue
        seen.add(pair)
        selected.append(pair)
        if len(selected) >= count:
            break
    return (
        np.asarray([pair[0] for pair in selected], dtype=np.int64),
        np.asarray([pair[1] for pair in selected], dtype=np.int64),
    )


def mine_boundary_pairs(
    spatial: np.ndarray,
    environment: np.ndarray,
    targets: np.ndarray,
    interactions: np.ndarray,
    k: int,
    count: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    spatial_left, spatial_right = nearest_pairs(spatial, k)
    close_target_distance = pair_distances(targets, spatial_left, spatial_right)
    close_dissimilar = top_unique_pairs(
        spatial_left, spatial_right, close_target_distance, count
    )

    target_left, target_right = nearest_pairs(targets, k)
    similar_spatial_distance = pair_distances(spatial, target_left, target_right)
    distant_similar = top_unique_pairs(
        target_left, target_right, similar_spatial_distance, count
    )

    env_left, env_right = nearest_pairs(environment, k)
    interaction_difference = pair_distances(interactions, env_left, env_right)
    env_distance = pair_distances(environment, env_left, env_right)
    score = interaction_difference / np.maximum(env_distance, 1e-8)
    env_interaction_boundary = top_unique_pairs(env_left, env_right, score, count)
    return {
        "spatial_close_propagation_dissimilar": close_dissimilar,
        "spatial_distant_propagation_similar": distant_similar,
        "environment_close_interaction_different": env_interaction_boundary,
    }


def pair_diagnostic_tables(
    pair_sets: dict[str, tuple[np.ndarray, np.ndarray]],
    representations: dict[str, np.ndarray],
    targets: np.ndarray,
    interactions: np.ndarray,
    rx_positions: np.ndarray,
    original_indices: np.ndarray,
    random_left: np.ndarray,
    random_right: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scales = {
        name: distance_scale(values, random_left, random_right)
        for name, values in representations.items()
    }
    target_scale = distance_scale(targets, random_left, random_right)
    details = []
    summaries = []
    for pair_type, (left, right) in pair_sets.items():
        target_distance = pair_distances(targets, left, right) / target_scale
        interaction_distance = pair_distances(interactions, left, right)
        spatial_meters = pair_distances(rx_positions, left, right)
        per_representation = {}
        for name, values in representations.items():
            per_representation[name] = pair_distances(values, left, right) / scales[name]
            summaries.append(
                {
                    "pair_type": pair_type,
                    "representation": name,
                    "pair_count": int(len(left)),
                    "normalized_distance_mean": float(np.mean(per_representation[name])),
                    "normalized_distance_median": float(np.median(per_representation[name])),
                    "normalized_distance_p90": float(
                        np.quantile(per_representation[name], 0.90)
                    ),
                }
            )
        for row, (a, b) in enumerate(zip(left, right)):
            detail = {
                "pair_type": pair_type,
                "sample_a": int(a),
                "sample_b": int(b),
                "candidate_index_a": int(original_indices[a]),
                "candidate_index_b": int(original_indices[b]),
                "spatial_distance_m": float(spatial_meters[row]),
                "target_distance_normalized": float(target_distance[row]),
                "interaction_distance": float(interaction_distance[row]),
            }
            for axis, label in enumerate(("x", "y", "z")):
                detail[f"rx_a_{label}"] = float(rx_positions[a, axis])
                detail[f"rx_b_{label}"] = float(rx_positions[b, axis])
            for name, distances in per_representation.items():
                detail[f"distance_{name}"] = float(distances[row])
            details.append(detail)
    return pd.DataFrame(details), pd.DataFrame(summaries)


def plot_lipschitz(frame: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(frame))
    axis.bar(x, frame["lipschitz_p95"], color="#4c78a8")
    axis.scatter(x, frame["lipschitz_p99"], color="#e45756", label="99th percentile")
    axis.set_xticks(x, frame["representation"], rotation=20, ha="right")
    axis.set_ylabel("Normalized local target/representation distance")
    axis.set_title("Empirical local Lipschitz ratios (lower is smoother)")
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_pair_summary(frame: pd.DataFrame, path: Path) -> None:
    pair_types = list(frame["pair_type"].drop_duplicates())
    representations = list(frame["representation"].drop_duplicates())
    figure, axes = plt.subplots(1, len(pair_types), figsize=(6 * len(pair_types), 4.2))
    if len(pair_types) == 1:
        axes = [axes]
    for axis, pair_type in zip(axes, pair_types):
        subset = frame[frame["pair_type"] == pair_type].set_index("representation")
        values = [subset.loc[name, "normalized_distance_median"] for name in representations]
        axis.bar(representations, values, color="#72b7b2")
        axis.set_title(pair_type.replace("_", "\n"))
        axis.tick_params(axis="x", rotation=25)
        axis.set_ylabel("Median normalized representation distance")
        axis.grid(axis="y", linestyle="--", alpha=0.35)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dm.config.set("scenarios_folder", str(args.data_dir.resolve()))
    dataset = dm.load(args.scenario)
    candidate = PreTrainMySeqDataLoader(
        dataset,
        train=True,
        split_by="user",
        sort_by="power",
        normalizers=None,
        apply_normalizers=[],
        pad_value=0,
        include_aod=True,
    )
    tx_positions = np.asarray(candidate.dataset_filtered["tx_pos"], dtype=np.float32)
    rx_positions = np.asarray(candidate.dataset_filtered["rx_pos"], dtype=np.float32)
    targets_raw, interactions, first_targets = propagation_signatures(candidate)
    centers, cluster_stds = codebook_features(tx_positions, first_targets, args.n_clusters)

    scene_bank = SceneFeatureBank.from_dataset(
        dataset, use_material_features=not args.no_material_features
    )
    environment_raw = build_environment_feature_matrix(
        candidate,
        scene_bank,
        nearest_k=args.nearest_k,
        corridor_k=args.corridor_k,
        corridor_bins=args.corridor_bins,
    )
    full_prompt_raw = np.concatenate(
        [tx_positions, rx_positions, centers, cluster_stds, environment_raw], axis=1
    ).astype(np.float32)
    prompt_scaler = StandardScaler().fit(full_prompt_raw)
    full_prompt_standardized = prompt_scaler.transform(full_prompt_raw).astype(np.float32)

    sample_indices = allocate_sample_indices(tx_positions, args.max_users, args.seed)
    sampled_tx = tx_positions[sample_indices]
    sampled_rx = rx_positions[sample_indices]
    sampled_environment = environment_raw[sample_indices]
    sampled_prompt = full_prompt_standardized[sample_indices]
    sampled_targets, target_meta = reduce_representation(
        targets_raw[sample_indices], variance=1.0
    )
    sampled_interactions = interactions[sample_indices]

    spatial_raw = np.concatenate(
        [sampled_tx, sampled_rx, sampled_rx - sampled_tx], axis=1
    )
    spatial, spatial_meta = reduce_representation(spatial_raw, variance=1.0)
    environment, environment_meta = reduce_representation(
        sampled_environment, variance=args.environment_pca_variance
    )
    full_prompt, prompt_meta = reduce_representation(
        sampled_prompt, variance=args.embedding_pca_variance
    )
    representations = {
        "spatial": spatial,
        "environment": environment,
        "full_prompt": full_prompt,
    }
    metadata = {
        "scenario": args.scenario,
        "candidate_count": len(candidate),
        "analysis_user_count": len(sample_indices),
        "target": target_meta,
        "spatial": spatial_meta,
        "environment": environment_meta,
        "full_prompt": prompt_meta,
    }

    if not args.skip_model:
        model_raw = contextual_embeddings(
            sampled_prompt, args.checkpoint, args.embedding_batch_size
        )
        model_embedding, model_meta = reduce_representation(
            model_raw,
            variance=args.embedding_pca_variance,
            l2_normalize=True,
        )
        representations["model_sos"] = model_embedding
        metadata["model_sos"] = model_meta

    random_left, random_right = random_pair_indices(
        len(sample_indices), args.random_pairs, args.seed
    )
    lipschitz_rows = [
        empirical_lipschitz(
            name,
            values,
            sampled_targets,
            random_left,
            random_right,
            args.analysis_k,
        )
        for name, values in representations.items()
    ]
    lipschitz = pd.DataFrame(lipschitz_rows)
    lipschitz.to_csv(args.output_dir / "lipschitz_metrics.csv", index=False)

    pair_sets = mine_boundary_pairs(
        spatial,
        environment,
        sampled_targets,
        sampled_interactions,
        args.analysis_k,
        args.pair_count,
    )
    pair_details, pair_summary = pair_diagnostic_tables(
        pair_sets,
        representations,
        sampled_targets,
        sampled_interactions,
        sampled_rx,
        sample_indices,
        random_left,
        random_right,
    )
    pair_details.to_csv(args.output_dir / "diagnostic_pairs.csv", index=False)
    pair_summary.to_csv(args.output_dir / "pair_type_metrics.csv", index=False)
    plot_lipschitz(lipschitz, args.output_dir / "lipschitz_metrics.png")
    plot_pair_summary(pair_summary, args.output_dir / "pair_type_metrics.png")

    metadata["representations"] = list(representations)
    metadata["analysis_k"] = args.analysis_k
    metadata["pair_count"] = args.pair_count
    (args.output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print("\nEmpirical Lipschitz analysis")
    print(lipschitz.to_string(index=False))
    print("\nBoundary-pair representation distances")
    print(pair_summary.to_string(index=False))
    print(f"\nSaved analysis to {args.output_dir}")


if __name__ == "__main__":
    main()
