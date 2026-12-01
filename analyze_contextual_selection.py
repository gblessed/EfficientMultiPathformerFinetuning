"""Label-free comparison of contextual selectors before fine-tuning.

Builds (or loads) the cached contextual SOS embeddings exactly as
``finetune.py`` does, then runs facility location, D-optimal design over a
lambda grid, and FL/D-optimal hybrids over an alpha grid with the same
per-transmitter budget allocation. For each selected set it reports both
objectives, overlap with facility location, and spatial covering distance.

Extra arguments are forwarded to ``finetune.parse_args`` (e.g. --scenario,
--budget-fraction, --selection-seed).

Example:
    python analyze_contextual_selection.py --lambdas 0.1 1 --alphas 0.5 \
        -- --scenario city_15_indianapolis_3p5 --budget-fraction 0.01 --selection-seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import deepmimo as dm
import numpy as np
import pandas as pd

import finetune
from dataset.dataloaders import PreTrainMySeqDataLoader
from scene_feature_utils import SceneFeatureBank
from selection_strategies import (
    _build_sparse_cosine_graph,
    _d_optimal_value,
    _facility_value,
    _group_by_transmitter,
    _normalize_rows,
    resolve_budget,
    select_user_indices,
)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--hybrid-lambda", type=float, default=None,
                        help="Lambda used for hybrids; defaults to every lambda in --lambdas.")
    parser.add_argument("--reference-manifest", type=str, default=None,
                        help="Facility-location manifest whose indices should be reproduced.")
    parser.add_argument("--output", type=str,
                        default=str(finetune.ROOT_DIR / "outputs" / "contextual_selection_analysis.csv"))
    own, rest = parser.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    sys.argv = [sys.argv[0]] + rest
    return own, finetune.parse_args()


def main():
    own, args = parse()
    dm.config.set("scenarios_folder", str(Path(args.data_dir).resolve()))
    config = {"hidden_dim": 1024, "n_layers": 12, "n_heads": 8, "PAD_VALUE": 0}
    dataset = dm.load(args.scenario)
    loader_kwargs = dict(split_by="user", sort_by="power", normalizers=None,
                         apply_normalizers=[], pad_value=0, include_aod=True)
    base_train = PreTrainMySeqDataLoader(dataset, train=True, **loader_kwargs)
    base_val = PreTrainMySeqDataLoader(dataset, train=False, **loader_kwargs)
    scene_bank = SceneFeatureBank.from_dataset(dataset, use_material_features=args.use_material_features)
    features, embedding_meta = finetune.load_or_build_contextual_features(
        args.scenario, base_train, base_val, scene_bank, args, config
    )
    print(f"Embeddings: {features.shape}, {json.dumps(embedding_meta)}", flush=True)

    rx = np.asarray(base_train.dataset_filtered["rx_pos"], dtype=np.float32)
    tx = np.asarray(base_train.dataset_filtered["tx_pos"], dtype=np.float32)
    budget = resolve_budget(len(rx), args.budget_fraction, args.budget_count)
    common = dict(
        seed=args.selection_seed,
        contextual_features=features,
        transmitter_positions=tx,
        facility_neighbors=args.facility_neighbors,
        facility_query_batch_size=args.facility_query_batch_size,
        facility_device=finetune.device,
    )

    runs = {}
    fl, _ = select_user_indices("contextual_facility_location", rx, budget, **common)
    runs["facility_location"] = (fl, None, None)
    if own.reference_manifest:
        reference = json.loads(Path(own.reference_manifest).read_text())["selected_candidate_indices"]
        same = np.array_equal(np.asarray(reference), fl)
        print(f"Facility location reproduces reference manifest: {same} "
              f"(overlap {len(np.intersect1d(reference, fl))}/{len(fl)})", flush=True)
    kc, _ = select_user_indices("contextual_k_center", rx, budget, **common)
    runs["k_center"] = (kc, None, None)
    for lam in own.lambdas:
        sel, _ = select_user_indices("contextual_d_optimal", rx, budget, dopt_lambda=lam, **common)
        runs[f"d_optimal_lam{lam:g}"] = (sel, lam, None)
    hybrid_lambdas = [own.hybrid_lambda] if own.hybrid_lambda is not None else own.lambdas
    for lam in hybrid_lambdas:
        for alpha in own.alphas:
            sel, _ = select_user_indices("contextual_hybrid", rx, budget,
                                         dopt_lambda=lam, hybrid_alpha=alpha, **common)
            runs[f"hybrid_a{alpha:g}_lam{lam:g}"] = (sel, lam, alpha)
    rng = np.random.default_rng(args.selection_seed)
    runs["random"] = (rng.choice(len(rx), budget, replace=False), None, None)
    for name in ("spatial_coverage", "environmental_coverage", "random"):
        manifest = (Path(args.selection_manifest_dir)
                    / f"{args.scenario}_{name}_b{budget}_seed{args.selection_seed}.json")
        if manifest.exists():
            runs[name] = (np.asarray(json.loads(manifest.read_text())["selected_candidate_indices"]), None, None)

    # Per-transmitter statistics, summed (objectives) or pooled (distances).
    groups = _group_by_transmitter(tx)
    graphs = []
    for _, idx in groups:
        normalized = _normalize_rows(features[idx])
        graph = _build_sparse_cosine_graph(normalized, args.facility_neighbors,
                                           args.facility_query_batch_size, finetune.device)
        graphs.append((idx, normalized, graph))

    eval_lambdas = sorted(set(own.lambdas) | set(hybrid_lambdas))
    rows = []
    for name, (sel, lam, alpha) in runs.items():
        row = {"selector": name, "lambda": lam, "alpha": alpha, "budget": len(sel),
               "overlap_with_fl": int(len(np.intersect1d(sel, fl)))}
        fl_total = 0.0
        logdets = {lam_e: 0.0 for lam_e in eval_lambdas}
        emb_cover, spatial_cover = [], []
        sel_set = set(sel.tolist())
        for idx, normalized, (neighbors, similarities) in graphs:
            local = np.asarray([i for i, g in enumerate(idx) if int(g) in sel_set])
            fl_value, _ = _facility_value(neighbors, similarities, local)
            fl_total += fl_value
            for lam_e in eval_lambdas:
                logdets[lam_e] += _d_optimal_value(normalized, local, lam_e)
            cos = normalized @ normalized[local].T
            emb_cover.append(1.0 - cos.max(axis=1))
            pos = rx[idx]
            d2 = ((pos[:, None, :] - pos[local][None, :, :]) ** 2).sum(-1)
            spatial_cover.append(np.sqrt(d2.min(axis=1)))
        emb_cover = np.concatenate(emb_cover)
        spatial_cover = np.concatenate(spatial_cover)
        row["fl_mean_coverage"] = fl_total / len(rx)
        for lam_e in eval_lambdas:
            row[f"logdet_lam{lam_e:g}"] = logdets[lam_e]
        row["mean_cosine_distance_to_selected"] = float(emb_cover.mean())
        row["p99_cosine_distance_to_selected"] = float(np.quantile(emb_cover, 0.99))
        row["mean_spatial_distance_m"] = float(spatial_cover.mean())
        row["p99_spatial_distance_m"] = float(np.quantile(spatial_cover, 0.99))
        rows.append(row)

    frame = pd.DataFrame(rows)
    Path(own.output).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(own.output, index=False)
    pd.set_option("display.width", 250)
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Saved -> {own.output}")


if __name__ == "__main__":
    main()
