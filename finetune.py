import argparse
import itertools
import json
import os
import random
import warnings
from pathlib import Path

import deepmimo as dm
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset.dataloaders import PreTrainMySeqDataLoader
from multiscenario_direct_training_first_step_residual import (
    FirstStepResidualDataset,
    FirstStepResidualPathDecoder,
    evaluate_model,
    get_resume_checkpoint_path,
    load_best_checkpoint,
    train_with_interactions,
)
from multiscenario_direct_training_first_step_residual_corridor import (
    build_first_step_assignments_with_corridor,
)
from scene_feature_utils import SceneFeatureBank
from contextual_embedding_selection import (
    extract_contextual_sos_embeddings,
    reduce_contextual_embeddings,
)
from selection_strategies import (
    CONTEXTUAL_STRATEGIES,
    IndexedSequenceDataset,
    SELECTION_STRATEGIES,
    build_environment_feature_matrix,
    resolve_budget,
    save_selection_manifest,
    select_user_indices,
    voronoi_cell_sizes,
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT_DIR / "weights" / "first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth"
csv_log_file = str(ROOT_DIR / "outputs" / "finetune_results.csv")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LimitedLoader:
    """Expose at most ``max_batches`` from a DataLoader for smoke tests."""

    def __init__(self, loader, max_batches):
        self.loader = loader
        self.max_batches = min(max_batches, len(loader))

    def __iter__(self):
        return itertools.islice(iter(self.loader), self.max_batches)

    def __len__(self):
        return self.max_batches


def parse_args():
    parser = argparse.ArgumentParser(
        description="Finetune or evaluate a corridor-aware first-step residual PathDecoder on a single target scenario, starting from a pretrained multi-environment checkpoint."
    )
    parser.add_argument("--scenario", type=str, required=True, help="Target scenario to finetune/evaluate on.")
    parser.add_argument(
        "--pretrained-checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Path to the pretrained multi-environment checkpoint to load before finetuning/evaluation.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(ROOT_DIR / "deepmimo_scenarios"),
        help="Directory containing downloaded DeepMIMO scenarios.",
    )
    parser.add_argument("--csv-log-file", type=str, default=csv_log_file)
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(ROOT_DIR / "outputs" / "checkpoints"),
        help="Directory to store finetuned checkpoints.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional experiment suffix for the finetuned checkpoint name.",
    )
    parser.add_argument("--noise-prob", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--finetune-scope",
        choices=("full", "heads"),
        default="full",
        help="Train the full model or only the prediction heads while keeping the backbone frozen.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Optimizer learning rate. Defaults to 2e-5 for full tuning and 2e-4 for head-only tuning.",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Optional cap on batches per training epoch, useful for smoke tests.",
    )
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
        help="Optional cap on final autoregressive evaluation batches.",
    )
    parser.add_argument("--skip-train", action="store_true", help="Only evaluate the loaded checkpoint on the target scenario.")
    parser.add_argument("--n-clusters", type=int, default=25)
    parser.add_argument("--nearest-k", type=int, default=5)
    parser.add_argument("--corridor-k", type=int, default=5)
    parser.add_argument("--corridor-bins", type=int, default=8)
    parser.add_argument(
        "--selection-strategy",
        choices=("full",) + SELECTION_STRATEGIES,
        default="full",
        help="Label-free subset strategy; 'full' preserves the original all-candidate workflow.",
    )
    parser.add_argument(
        "--budget-fraction",
        type=float,
        default=0.05,
        help="Fraction of the fixed candidate pool to label when a selection strategy is active.",
    )
    parser.add_argument(
        "--budget-count",
        type=int,
        default=None,
        help="Optional absolute labeling budget; overrides --budget-fraction.",
    )
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument(
        "--selection-manifest-dir",
        type=str,
        default=str(ROOT_DIR / "outputs" / "selection_manifests"),
        help="Directory for reproducible selected-index manifests.",
    )
    parser.add_argument(
        "--environment-pca-variance",
        type=float,
        default=0.95,
        help="Variance retained before environmental k-center selection; use 1.0 to disable PCA.",
    )
    parser.add_argument(
        "--embedding-pca-variance",
        type=float,
        default=0.95,
        help="PCA variance retained for contextual embeddings before facility location.",
    )
    parser.add_argument(
        "--embedding-pca-fit-sample-size",
        type=int,
        default=10000,
        help="Maximum candidate sample used to fit contextual-embedding PCA.",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=128,
        help="Inference batch size when extracting contextual SOS embeddings.",
    )
    parser.add_argument(
        "--facility-neighbors",
        type=int,
        default=128,
        help="Neighbors per user in the sparse contextual facility-location graph.",
    )
    parser.add_argument(
        "--facility-query-batch-size",
        type=int,
        default=512,
        help="Query batch size used to construct the sparse similarity graph.",
    )
    parser.add_argument(
        "--dopt-lambda",
        type=float,
        default=1.0,
        help="Ridge lambda in the D-optimal objective log det(I + sum z z^T / lambda).",
    )
    parser.add_argument(
        "--hybrid-alpha",
        type=float,
        default=0.5,
        help="Weight on normalized facility location in the FL/D-optimal hybrid.",
    )
    parser.add_argument(
        "--contextual-cache-dir",
        type=str,
        default=str(ROOT_DIR / "outputs" / "embedding_cache"),
        help="Directory for cached reduced contextual embeddings; use '' to disable.",
    )
    parser.add_argument(
        "--selection-codebook",
        choices=("oracle", "neutral"),
        default="oracle",
        help=(
            "Codebook entries of the prompts used to extract contextual selection "
            "embeddings. 'oracle' fits K-Means on all candidate first-path labels; "
            "'neutral' is strictly label-free (codebook dims fixed at their "
            "standardized mean, i.e. zero)."
        ),
    )
    parser.add_argument(
        "--voronoi-weighting",
        action="store_true",
        help=(
            "Resample training links with probability proportional to their Voronoi "
            "cell size in contextual-embedding space (per transmitter)."
        ),
    )
    parser.add_argument(
        "--train-seed",
        type=int,
        default=None,
        help="Seed for torch/numpy/python RNGs during fine-tuning; defaults to --selection-seed.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Epochs between checkpoint saves (default: 10 for heads, 1 for full). The final epoch is always saved.",
    )
    parser.add_argument(
        "--per-sample-dir",
        type=str,
        default=str(ROOT_DIR / "outputs" / "per_sample"),
        help="Directory for per-link evaluation errors (.npz); use '' to disable.",
    )
    parser.add_argument("--use-material-features", action="store_true")
    parser.add_argument("--no-material-features", dest="use_material_features", action="store_false")
    parser.set_defaults(use_material_features=True)
    return parser.parse_args()


def configure_finetune_scope(model, scope):
    """Set trainable parameters and return a compact parameter-count summary."""
    if scope == "full":
        model.requires_grad_(True)
    elif scope == "heads":
        model.requires_grad_(False)
        head_modules = (
            model.backbone.out,
            model.backbone.out_delay,
            model.backbone.out_power,
            model.backbone.interaction_head,
            model.backbone.pathcount_head,
            model.first_delay_residual_head,
            model.first_power_residual_head,
        )
        for module in head_modules:
            module.requires_grad_(True)
    else:
        raise ValueError(f"Unknown finetune scope: {scope}")

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "finetune_scope": scope,
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "trainable_fraction": float(trainable / total),
    }


def contextual_variant_tag(args):
    """Distinguish D-optimal/hybrid hyperparameters and ablations in file names."""
    tag = ""
    if args.selection_strategy == "contextual_d_optimal":
        tag = f"_lam{args.dopt_lambda:g}"
    elif args.selection_strategy == "contextual_hybrid":
        tag = f"_a{args.hybrid_alpha:g}_lam{args.dopt_lambda:g}"
    if args.selection_strategy in CONTEXTUAL_STRATEGIES and args.selection_codebook != "oracle":
        tag += f"_{args.selection_codebook}cb"
    if args.voronoi_weighting:
        tag += "_voronoi"
    return tag


def contextual_cache_name(
    scenario,
    checkpoint,
    *,
    n_clusters=25,
    nearest_k=5,
    corridor_k=5,
    corridor_bins=8,
    use_material_features=True,
    pca_variance=0.95,
    pca_fit_sample_size=10000,
    seed=42,
    selection_codebook="oracle",
):
    """File name of the cached reduced contextual embeddings."""
    codebook_tag = "" if selection_codebook == "oracle" else f"_cb{selection_codebook}"
    return (
        f"{scenario}_{Path(checkpoint).stem}"
        f"_k{n_clusters}_nk{nearest_k}_ck{corridor_k}"
        f"_cb{corridor_bins}_mat{int(use_material_features)}"
        f"_pca{pca_variance:g}_fit{pca_fit_sample_size}"
        f"_seed{seed}{codebook_tag}.npz"
    )


def build_label_free_selection_prompts(
    base_train,
    scene_bank,
    *,
    nearest_k=5,
    corridor_k=5,
    corridor_bins=8,
    radii=(25.0, 50.0, 100.0),
):
    """Standardized 136-D prompts that never touch multipath labels.

    Layout matches ``build_first_step_assignments_with_corridor``:
    [tx_pos (3), rx_pos (3), codebook center (2), codebook std (2), RAG]. The
    four codebook entries are a constant, so after candidate-pool
    standardization they equal zero: the neutral (pool-average) prior.
    """
    rows = []
    for tx_pos, rx_pos in zip(
        base_train.dataset_filtered["tx_pos"], base_train.dataset_filtered["rx_pos"]
    ):
        tx_pos = np.asarray(tx_pos, dtype=np.float32)
        rx_pos = np.asarray(rx_pos, dtype=np.float32)
        scene_features = scene_bank.build_feature_vector(
            tx_pos=tx_pos,
            rx_pos=rx_pos,
            nearest_k=nearest_k,
            corridor_k=corridor_k,
            radii=radii,
            corridor_bins=corridor_bins,
        )
        rows.append(
            np.concatenate(
                [tx_pos, rx_pos, np.zeros(4, dtype=np.float32), scene_features]
            ).astype(np.float32)
        )
    values = np.stack(rows, axis=0)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std < 1e-6] = 1.0
    standardized = ((values - mean) / std).astype(np.float32)
    return [torch.from_numpy(row) for row in standardized]


def load_or_build_contextual_features(scenario, base_train, base_val, scene_bank, args, config):
    """Return reduced, L2-normalized SOS embeddings for every candidate.

    The reduction depends only on the scenario, prompt settings, checkpoint,
    PCA settings, and seed, so results are cached and shared across the
    contextual selectors.
    """
    cache_path = None
    if args.contextual_cache_dir:
        cache_name = contextual_cache_name(
            scenario,
            args.pretrained_checkpoint,
            n_clusters=args.n_clusters,
            nearest_k=args.nearest_k,
            corridor_k=args.corridor_k,
            corridor_bins=args.corridor_bins,
            use_material_features=args.use_material_features,
            pca_variance=args.embedding_pca_variance,
            pca_fit_sample_size=args.embedding_pca_fit_sample_size,
            seed=args.selection_seed,
            selection_codebook=args.selection_codebook,
        )
        cache_path = Path(args.contextual_cache_dir) / cache_name
        if cache_path.exists():
            cached = np.load(cache_path, allow_pickle=False)
            features = cached["features"]
            if len(features) == len(base_train):
                metadata = json.loads(str(cached["metadata"]))
                metadata["embedding_cache"] = str(cache_path)
                print(f"Contextual selection: loaded cached embeddings {cache_path}", flush=True)
                return features, metadata
            print("Contextual selection: cache size mismatch; rebuilding.", flush=True)

    if args.selection_codebook == "neutral":
        # Strictly label-free: no first-path targets enter the prompts.
        print(
            "Contextual selection: constructing label-free neutral-codebook "
            "standardized prompts...",
            flush=True,
        )
        contextual_prompts = build_label_free_selection_prompts(
            base_train,
            scene_bank,
            nearest_k=args.nearest_k,
            corridor_k=args.corridor_k,
            corridor_bins=args.corridor_bins,
        )
    else:
        # The selection experiment assumes a target codebook is available.
        # We instantiate that assumption using all candidate first-path
        # targets, only for constructing the contextual selection prompts.
        # Training still rebuilds its codebook from the selected subset.
        print(
            "Contextual selection: constructing the assumed available "
            "candidate-pool codebook and standardized prompts...",
            flush=True,
        )
        contextual_prompts, _, _, _ = build_first_step_assignments_with_corridor(
            base_train,
            base_val,
            scene_bank,
            n_clusters=min(args.n_clusters, len(base_train)),
            nearest_k=args.nearest_k,
            corridor_k=args.corridor_k,
            corridor_bins=args.corridor_bins,
        )
    print(
        f"Contextual selection: extracting {len(contextual_prompts):,} "
        "pretrained SOS embeddings...",
        flush=True,
    )
    raw_contextual_features = extract_contextual_sos_embeddings(
        contextual_prompts,
        args.pretrained_checkpoint,
        hidden_dim=config["hidden_dim"],
        n_layers=config["n_layers"],
        n_heads=config["n_heads"],
        batch_size=args.embedding_batch_size,
        device=device,
    )
    del contextual_prompts
    features, metadata = reduce_contextual_embeddings(
        raw_contextual_features,
        pca_variance=args.embedding_pca_variance,
        pca_fit_sample_size=args.embedding_pca_fit_sample_size,
        seed=args.selection_seed,
    )
    del raw_contextual_features
    metadata["selection_codebook"] = args.selection_codebook
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(cache_path.stem + f".tmp{os.getpid()}.npz")
        np.savez(tmp_path, features=features, metadata=json.dumps(metadata))
        os.replace(tmp_path, cache_path)
        metadata = {**metadata, "embedding_cache": str(cache_path)}
        print(f"Contextual selection: cached embeddings -> {cache_path}", flush=True)
    return features, metadata


def build_single_scenario_datasets(scenario, args, config):
    dataset = dm.load(scenario)
    base_train = PreTrainMySeqDataLoader(
        dataset,
        train=True,
        split_by="user",
        sort_by="power",
        normalizers=None,
        apply_normalizers=[],
        pad_value=config["PAD_VALUE"],
        include_aod=True,
    )
    base_val = PreTrainMySeqDataLoader(
        dataset,
        train=False,
        split_by="user",
        sort_by="power",
        normalizers=None,
        apply_normalizers=[],
        pad_value=config["PAD_VALUE"],
        include_aod=True,
    )

    candidate_count = len(base_train)
    evaluation_count = len(base_val)
    selection_manifest = None
    selected_indices = np.arange(candidate_count, dtype=np.int64)
    selection_metadata = {"candidate_split_seed": int(base_train.seed), "candidate_train_ratio": 0.8}

    scene_bank = SceneFeatureBank.from_dataset(dataset, use_material_features=args.use_material_features)
    if args.voronoi_weighting and args.selection_strategy not in CONTEXTUAL_STRATEGIES:
        raise ValueError("--voronoi-weighting requires a contextual selection strategy")
    voronoi_counts = None
    if args.selection_strategy != "full":
        budget = resolve_budget(candidate_count, args.budget_fraction, args.budget_count)
        receiver_positions = np.asarray(base_train.dataset_filtered["rx_pos"], dtype=np.float32)
        transmitter_positions = np.asarray(base_train.dataset_filtered["tx_pos"], dtype=np.float32)
        environment_features = None
        contextual_features = None
        if args.selection_strategy == "environmental_coverage":
            environment_features = build_environment_feature_matrix(
                base_train,
                scene_bank,
                nearest_k=args.nearest_k,
                corridor_k=args.corridor_k,
                corridor_bins=args.corridor_bins,
            )
        elif args.selection_strategy in CONTEXTUAL_STRATEGIES:
            contextual_features, embedding_metadata = load_or_build_contextual_features(
                scenario, base_train, base_val, scene_bank, args, config
            )
            selection_metadata.update(embedding_metadata)
            selection_metadata.update(
                {
                    "selection_codebook_assumption": (
                        "available_target_codebook_instantiated_from_all_candidate_"
                        "first_path_targets"
                        if args.selection_codebook == "oracle"
                        else "neutral_label_free_codebook_dims_fixed_at_standardized_zero"
                    ),
                    "selection_prompt_standardizer_source": "all_candidate_pool",
                    "finetuning_codebook_source": "selected_labeled_subset",
                }
            )
            print(
                f"Contextual selection: running {args.selection_strategy} "
                "per transmitter...",
                flush=True,
            )
        selected_indices, strategy_metadata = select_user_indices(
            args.selection_strategy,
            receiver_positions,
            budget,
            seed=args.selection_seed,
            environment_features=environment_features,
            contextual_features=contextual_features,
            pca_variance=args.environment_pca_variance,
            transmitter_positions=transmitter_positions,
            facility_neighbors=args.facility_neighbors,
            facility_query_batch_size=args.facility_query_batch_size,
            facility_device=device,
            dopt_lambda=args.dopt_lambda,
            hybrid_alpha=args.hybrid_alpha,
        )
        selection_metadata.update(strategy_metadata)
        if args.voronoi_weighting:
            voronoi_counts = voronoi_cell_sizes(
                contextual_features, selected_indices, transmitter_positions
            )
            weights = voronoi_counts / voronoi_counts.sum()
            selection_metadata.update(
                {
                    "voronoi_weighting": "resample_proportional_to_contextual_cell_size",
                    "voronoi_cell_sizes": [int(c) for c in voronoi_counts],
                    "voronoi_effective_sample_size": float(1.0 / np.sum(weights ** 2)),
                    "voronoi_max_cell": int(voronoi_counts.max()),
                    "voronoi_min_cell": int(voronoi_counts.min()),
                }
            )
            print(
                f"Voronoi weighting: cell sizes min={voronoi_counts.min()} "
                f"median={np.median(voronoi_counts):.0f} max={voronoi_counts.max()}, "
                f"effective sample size={1.0 / np.sum(weights ** 2):.1f}/{len(weights)}",
                flush=True,
            )
        selection_metadata.update(
            {
                "nearest_k": int(args.nearest_k),
                "corridor_k": int(args.corridor_k),
                "corridor_bins": int(args.corridor_bins),
                "use_material_features": bool(args.use_material_features),
            }
        )
        manifest_name = (
            f"{scenario}_{args.selection_strategy}{contextual_variant_tag(args)}"
            f"_b{budget}_seed{args.selection_seed}.json"
        )
        selection_manifest = save_selection_manifest(
            Path(args.selection_manifest_dir) / manifest_name,
            scenario=scenario,
            strategy=args.selection_strategy,
            seed=args.selection_seed,
            candidate_count=candidate_count,
            evaluation_count=evaluation_count,
            selected_indices=selected_indices,
            metadata=selection_metadata,
        )
        base_train = IndexedSequenceDataset(base_train, selected_indices)
        print(
            f"Selection: {args.selection_strategy}, {len(base_train)}/{candidate_count} candidate users "
            f"({len(base_train) / candidate_count:.2%}); manifest={selection_manifest}"
        )

    effective_clusters = min(args.n_clusters, len(base_train))
    train_aug_prompts, train_baselines, val_aug_prompts, val_baselines = build_first_step_assignments_with_corridor(
        base_train,
        base_val,
        scene_bank,
        n_clusters=effective_clusters,
        nearest_k=args.nearest_k,
        corridor_k=args.corridor_k,
        corridor_bins=args.corridor_bins,
    )

    prompt_dim = int(train_aug_prompts[0].numel())
    train_data = FirstStepResidualDataset(base_train, train_aug_prompts, train_baselines)
    val_data = FirstStepResidualDataset(base_val, val_aug_prompts, val_baselines)
    if voronoi_counts is not None:
        # Importance resampling: E[loss] equals the Voronoi-weighted loss.
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(voronoi_counts, dtype=torch.double),
            num_samples=len(train_data),
            replacement=True,
        )
        train_loader = DataLoader(train_data, batch_size=config["BATCH_SIZE"], sampler=sampler, collate_fn=train_data.collate_fn)
    else:
        train_loader = DataLoader(train_data, batch_size=config["BATCH_SIZE"], shuffle=True, collate_fn=train_data.collate_fn)
    val_loader = DataLoader(val_data, batch_size=config["BATCH_SIZE"], shuffle=False, collate_fn=val_data.collate_fn)
    selection_info = {
        "selection_strategy": args.selection_strategy,
        "selection_seed": args.selection_seed,
        "candidate_count": candidate_count,
        "selected_count": len(base_train),
        "evaluation_count": evaluation_count,
        "selection_manifest": str(selection_manifest) if selection_manifest is not None else None,
        "dopt_lambda": args.dopt_lambda if args.selection_strategy in ("contextual_d_optimal", "contextual_hybrid") else None,
        "hybrid_alpha": args.hybrid_alpha if args.selection_strategy == "contextual_hybrid" else None,
        "selection_codebook": args.selection_codebook if args.selection_strategy in CONTEXTUAL_STRATEGIES else None,
        "voronoi_weighting": bool(args.voronoi_weighting),
        "voronoi_effective_sample_size": (
            float(voronoi_counts.sum() ** 2 / np.sum(voronoi_counts.astype(np.float64) ** 2))
            if voronoi_counts is not None
            else None
        ),
    }
    return base_train, train_data, val_data, train_loader, val_loader, prompt_dim, selection_info


def run_scenario(args):
    if not os.path.exists(args.pretrained_checkpoint):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {args.pretrained_checkpoint}")

    dm.config.set("scenarios_folder", os.path.abspath(args.data_dir))
    train_seed = args.selection_seed if args.train_seed is None else args.train_seed
    random.seed(train_seed)
    np.random.seed(train_seed)
    torch.manual_seed(train_seed)
    scenario = args.scenario
    if args.selection_strategy == "full":
        budget_tag = "all"
    elif args.budget_count is not None:
        budget_tag = f"n{args.budget_count}"
    else:
        budget_tag = f"p{args.budget_fraction:g}".replace(".", "p")
    selection_tag = (
        f"{args.selection_strategy}{contextual_variant_tag(args)}_{budget_tag}_seed{args.selection_seed}"
    )
    experiment_suffix = args.experiment_name or f"{scenario}_{selection_tag}"
    config = {
        "BATCH_SIZE": args.batch_size,
        "PAD_VALUE": 0,
        "LR": args.learning_rate
        if args.learning_rate is not None
        else (2e-4 if args.finetune_scope == "heads" else 2e-5),
        "epochs": args.epochs,
        "interaction_weight": 0.01,
        "experiment": f"first_step_residual_corridor_finetune_{experiment_suffix}",
        "hidden_dim": 512 * 2,
        "n_layers": 8 + 4,
        "n_heads": 8,
        "time_step_weighted": False,
        "TARGET_NOISE_PROB": args.noise_prob,
        "TARGET_NOISE_PARAMS": None,
        "frozen_backbone_eval": args.finetune_scope == "heads",
        "checkpoint_interval": args.checkpoint_interval
        if args.checkpoint_interval is not None
        else (10 if args.finetune_scope == "heads" else 1),
    }

    base_train, train_data, val_data, train_loader, val_loader, prompt_dim, selection_info = build_single_scenario_datasets(
        scenario,
        args,
        config,
    )
    if args.max_train_batches is not None:
        if args.max_train_batches < 1:
            raise ValueError("--max-train-batches must be at least 1")
        train_loader = LimitedLoader(train_loader, args.max_train_batches)
    if args.max_eval_batches is not None:
        if args.max_eval_batches < 1:
            raise ValueError("--max-eval-batches must be at least 1")
        val_loader = LimitedLoader(val_loader, args.max_eval_batches)

    model = FirstStepResidualPathDecoder(
        prompt_dim=prompt_dim,
        hidden_dim=config["hidden_dim"],
        n_layers=config["n_layers"],
        n_heads=config["n_heads"],
    ).to(device)

    _, pretrained_best_loss = load_best_checkpoint(model, args.pretrained_checkpoint)
    print(
        f"Loaded pretrained multi-environment checkpoint: {args.pretrained_checkpoint} "
        f"(best_val_loss={pretrained_best_loss.item() if hasattr(pretrained_best_loss, 'item') else pretrained_best_loss})"
    )

    parameter_info = configure_finetune_scope(model, args.finetune_scope)
    print(
        f"Finetune scope={args.finetune_scope}: "
        f"{parameter_info['trainable_parameters']:,}/{parameter_info['total_parameters']:,} "
        f"parameters trainable ({parameter_info['trainable_fraction']:.2%}), "
        f"lr={config['LR']:g}"
    )
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=config["LR"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=25, T_mult=1, eta_min=1e-8)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    finetuned_checkpoint_path = os.path.join(
        args.checkpoint_dir,
        f"{config['experiment']}_best_model_checkpoint.pth",
    )
    resume_checkpoint_path = (
        None
        if args.finetune_scope == "heads"
        else get_resume_checkpoint_path(finetuned_checkpoint_path)
    )

    checkpoint_used_for_eval = args.pretrained_checkpoint
    best_loss_for_eval = pretrained_best_loss

    if not args.skip_train:
        train_with_interactions(
            model,
            train_loader,
            val_loader,
            config,
            base_train,
            optimizer,
            scheduler,
            finetuned_checkpoint_path,
            resume_checkpoint_path=resume_checkpoint_path,
        )
        _, best_loss_for_eval = load_best_checkpoint(model, finetuned_checkpoint_path)
        checkpoint_used_for_eval = finetuned_checkpoint_path

    per_sample = {}
    results = evaluate_model(model, val_loader, per_sample=per_sample)
    los = np.asarray(val_data.base_dataset.dataset_filtered["los"], dtype=np.int64)[
        : len(per_sample["power_mae"])
    ]
    nlos_mask = los == 0
    los_mask = los == 1

    def _masked_mean(values, mask):
        return float(values[mask].mean()) if mask.any() else float("nan")

    tail_metrics = {
        "power_mae_p95": float(np.quantile(per_sample["power_mae"], 0.95)),
        "power_mae_p99": float(np.quantile(per_sample["power_mae"], 0.99)),
        "delay_mae_p95": float(np.quantile(per_sample["delay_mae"], 0.95)),
        "power_mae_nlos": _masked_mean(per_sample["power_mae"], nlos_mask),
        "power_mae_los": _masked_mean(per_sample["power_mae"], los_mask),
        "delay_mae_nlos": _masked_mean(per_sample["delay_mae"], nlos_mask),
        "delay_mae_los": _masked_mean(per_sample["delay_mae"], los_mask),
        "nlos_eval_fraction": float(nlos_mask.mean()),
        "train_seed": int(train_seed),
    }
    if args.per_sample_dir:
        os.makedirs(args.per_sample_dir, exist_ok=True)
        per_sample_path = os.path.join(args.per_sample_dir, f"{experiment_suffix}.npz")
        np.savez_compressed(per_sample_path, los=los, **per_sample)
        tail_metrics["per_sample_file"] = per_sample_path
    (
        avg_delay,
        std_delay,
        avg_power,
        std_power,
        avg_phase,
        std_phase,
        avg_az,
        std_az,
        avg_el,
        std_el,
        avg_aod_az,
        std_aod_az,
        avg_aod_el,
        std_aod_el,
        avg_path_length_rmse,
        std_path_length_rmse,
        avg_interaction_accuracy,
        std_interaction_accuracy,
        avg_interaction_f1,
        std_interaction_f1,
        avg_delay_mae,
        std_delay_mae,
        avg_power_mae,
        std_power_mae,
        avg_phase_mae,
        std_phase_mae,
        avg_az_mae,
        std_az_mae,
        avg_el_mae,
        std_el_mae,
        avg_aod_az_mae,
        std_aod_az_mae,
        avg_aod_el_mae,
        std_aod_el_mae,
        avg_path_length_mae,
        std_path_length_mae,
    ) = results

    row = {
        "scenario": scenario,
        "pretrained_checkpoint": args.pretrained_checkpoint,
        "checkpoint_used_for_eval": checkpoint_used_for_eval,
        "skip_train": args.skip_train,
        "n_clusters": args.n_clusters,
        "nearest_k": args.nearest_k,
        "corridor_k": args.corridor_k,
        "corridor_bins": args.corridor_bins,
        "prompt_dim": prompt_dim,
        "use_material_features": args.use_material_features,
        "noise_prob": args.noise_prob,
        "learning_rate": config["LR"],
        **parameter_info,
        **selection_info,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "delay_rmse": avg_delay,
        "delay_rmse_std": std_delay,
        "power_rmse": avg_power,
        "power_rmse_std": std_power,
        "phase_rmse": avg_phase,
        "phase_rmse_std": std_phase,
        "az_rmse": avg_az,
        "az_rmse_std": std_az,
        "el_rmse": avg_el,
        "el_rmse_std": std_el,
        "aod_az_rmse": avg_aod_az,
        "aod_az_rmse_std": std_aod_az,
        "aod_el_rmse": avg_aod_el,
        "aod_el_rmse_std": std_aod_el,
        "path_length_rmse": avg_path_length_rmse,
        "path_length_rmse_std": std_path_length_rmse,
        "interaction_accuracy": avg_interaction_accuracy,
        "interaction_accuracy_std": std_interaction_accuracy,
        "interaction_f1": avg_interaction_f1,
        "interaction_f1_std": std_interaction_f1,
        "delay_mae": avg_delay_mae,
        "delay_mae_std": std_delay_mae,
        "power_mae": avg_power_mae,
        "power_mae_std": std_power_mae,
        "phase_mae": avg_phase_mae,
        "phase_mae_std": std_phase_mae,
        "avg_az_mae": avg_az_mae,
        "avg_az_mae_std": std_az_mae,
        "avg_el_mae": avg_el_mae,
        "avg_el_mae_std": std_el_mae,
        "avg_aod_az_mae": avg_aod_az_mae,
        "avg_aod_az_mae_std": std_aod_az_mae,
        "avg_aod_el_mae": avg_aod_el_mae,
        "avg_aod_el_mae_std": std_aod_el_mae,
        "path_length_mae": avg_path_length_mae,
        "path_length_mae_std": std_path_length_mae,
        "best_val_loss": best_loss_for_eval.item() if hasattr(best_loss_for_eval, "item") else best_loss_for_eval,
        **tail_metrics,
    }

    csv_parent = os.path.dirname(os.path.abspath(args.csv_log_file))
    os.makedirs(csv_parent, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        args.csv_log_file,
        mode="a",
        index=False,
        header=not os.path.exists(args.csv_log_file),
    )
    print(f"✓ Finetune/eval results saved to {args.csv_log_file}")


def main():
    args = parse_args()
    print(f"Target scenario: {args.scenario}")
    if args.skip_train:
        print("skip_train=True: evaluating the loaded pretrained checkpoint directly on the target scenario.")
    else:
        print("Finetuning on the target scenario before evaluation.")
    run_scenario(args)


if __name__ == "__main__":
    main()
