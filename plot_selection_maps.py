"""
Plot 1x4 top-down selection maps for a single TX on a DeepMIMO scenario.

Draws exact 2D building polygons from obj.footprint or obj.faces (never
axis-aligned bounding boxes that spill over streets/courtyards).
"""

import argparse
import json
from pathlib import Path

import deepmimo as dm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from dataset.dataloaders import PreTrainMySeqDataLoader


STRATEGIES = [
    "clustered",
    "random",
    "spatial_coverage",
    "environmental_coverage",
]

TITLES = {
    "clustered": "Compact Spatial (Clustered)",
    "random": "Uniform Random",
    "spatial_coverage": "Spatial Coverage (k-Center)",
    "environmental_coverage": "Environmental Coverage (RAG k-Center)",
    "contextual_k_center": "Contextual k-Center",
    "contextual_facility_location": "Contextual Facility Location",
    "contextual_d_optimal_lam1": "Contextual D-Optimal ($\\lambda=1$)",
    "contextual_hybrid_a0.75_lam1": "FL/D Hybrid ($\\alpha=0.75$)",
    "contextual_hybrid_a0.5_lam1": "FL/D Hybrid ($\\alpha=0.5$)",
}

COLORS = {
    "clustered": "#d62728",
    "random": "#4b5563",
    "spatial_coverage": "#1f77b4",
    "environmental_coverage": "#2ca02c",
    "contextual_k_center": "#8c564b",
    "contextual_facility_location": "#9467bd",
    "contextual_d_optimal_lam1": "#e377c2",
    "contextual_hybrid_a0.75_lam1": "#ff7f0e",
    "contextual_hybrid_a0.5_lam1": "#17becf",
}


def extract_exact_building_polygons(scene, xmin, xmax, ymin, ymax):
    """Extract exact 2D building polygons without axis-aligned bounding boxes."""
    polys = []
    for obj in scene.objects:
        if str(getattr(obj, "label", "")).lower() != "buildings":
            continue
        b = np.asarray(obj.bounding_box.bounds, dtype=np.float32)
        w, h = float(b[1, 0] - b[0, 0]), float(b[1, 1] - b[0, 1])
        z_height = float(getattr(obj, "height", b[1, 2] - b[0, 2]))
        if z_height < 1.5 or (w * h) > 30000.0:
            continue
        if b[1, 0] < xmin or b[0, 0] > xmax or b[1, 1] < ymin or b[0, 1] > ymax:
            continue

        # 1) Prefer explicit 2D footprint polygon if available
        fp = getattr(obj, "footprint", None)
        if fp is not None and len(fp) >= 3:
            polys.append(np.asarray(fp, dtype=np.float32)[:, :2])
            continue

        # 2) Otherwise project actual mesh faces (exact L-shapes / rotated footprints)
        faces = getattr(obj, "faces", None)
        if faces:
            for face in faces:
                verts = getattr(face, "vertices", face)
                verts = np.asarray(verts, dtype=np.float32)
                if verts.ndim == 2 and len(verts) >= 3 and verts.shape[1] >= 2:
                    # Keep non-degenerate horizontal/roof projections
                    xy = verts[:, :2]
                    if np.ptp(xy[:, 0]) > 0.2 and np.ptp(xy[:, 1]) > 0.2:
                        polys.append(xy)
    return polys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="city_15_indianapolis_3p5")
    parser.add_argument("--data-dir", type=str, default="deepmimo_scenarios")
    parser.add_argument("--manifest-dir", type=str, default="outputs/selection_manifests")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tx-idx", type=int, default=0)
    parser.add_argument("--max-pts", type=int, default=800, help="Subsample cap per panel (0 = show all)")
    parser.add_argument("--panels", nargs="+", default=STRATEGIES,
                        help="Manifest keys (strategy plus variant tag) to plot, one per panel.")
    parser.add_argument("--budget", type=int, default=None,
                        help="Exact manifest budget to plot; defaults to the last matching manifest.")
    parser.add_argument("--out-suffix", type=str, default="")
    args = parser.parse_args()

    dm.config.set("scenarios_folder", str(Path(args.data_dir).resolve()))
    dataset = dm.load(args.scenario)
    base_train = PreTrainMySeqDataLoader(
        dataset,
        train=True,
        split_by="user",
        sort_by="power",
        normalizers=None,
        apply_normalizers=[],
        pad_value=0,
        include_aod=True,
    )

    rx_xy_all = np.asarray(base_train.dataset_filtered["rx_pos"], dtype=np.float32)[:, :2]
    tx_xy_all = np.asarray(base_train.dataset_filtered["tx_pos"], dtype=np.float32)[:, :2]
    unique_tx = np.unique(tx_xy_all, axis=0)
    target_tx = unique_tx[args.tx_idx]
    tx_mask = np.all(np.isclose(tx_xy_all, target_tx, atol=1e-3), axis=1)

    rx_tx = rx_xy_all[tx_mask]
    pad = 12.0
    xmin, ymin = rx_tx.min(axis=0) - pad
    xmax, ymax = rx_tx.max(axis=0) + pad

    polys = extract_exact_building_polygons(dataset["scene"], xmin, xmax, ymin, ymax)
    print(f"TX #{args.tx_idx + 1} at {target_tx.tolist()} | {tx_mask.sum()} candidate RX | {len(polys)} exact building faces")

    fig, axes = plt.subplots(1, len(args.panels), figsize=(4 * len(args.panels), 4.3), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)

    for ax, strategy in zip(axes, args.panels):
        # 1. Background candidate grid (exact white cutouts show real building walls)
        ax.scatter(rx_tx[:, 0], rx_tx[:, 1], s=0.45, color="#e5e7eb", alpha=0.75, rasterized=True, zorder=1)

        # 2. Exact building footprints (if extracted)
        if polys:
            pc = PolyCollection(polys, facecolors="#9ca3af", edgecolors="#6b7280", linewidths=0.25, alpha=0.85, zorder=2)
            ax.add_collection(pc)

        # 3. Selected users for this TX
        budget_glob = f"b{args.budget}" if args.budget is not None else "b*"
        manifests = sorted(Path(args.manifest_dir).glob(f"{args.scenario}_{strategy}_{budget_glob}_seed{args.seed}.json"))
        if manifests:
            data = json.loads(manifests[-1].read_text())
            idx = np.asarray(data["selected_candidate_indices"], dtype=np.int64)
            idx_tx = idx[tx_mask[idx]]
            plot_idx = idx_tx
            if args.max_pts and len(plot_idx) > args.max_pts:
                plot_idx = rng.choice(plot_idx, size=args.max_pts, replace=False)
            ax.scatter(
                rx_xy_all[plot_idx, 0],
                rx_xy_all[plot_idx, 1],
                s=4.0,
                color=COLORS.get(strategy, "#111827"),
                alpha=0.85,
                edgecolors="none",
                rasterized=True,
                zorder=3,
            )
            ax.set_title(f"{TITLES.get(strategy, strategy)}\n({len(idx_tx)} sel. for TX {args.tx_idx + 1})", fontsize=9.5)
        else:
            ax.set_title(f"{TITLES.get(strategy, strategy)}\n(manifest not found)", fontsize=9.5)

        # 4. Active TX star
        ax.scatter([target_tx[0]], [target_tx[1]], s=110, marker="*", color="#f59e0b", edgecolor="black", linewidth=0.7, zorder=4)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")

    axes[0].set_ylabel("y (m)")
    plt.suptitle(f"Selected Users on {args.scenario} (TX {args.tx_idx + 1}, seed={args.seed})", fontsize=12, y=1.02)
    plt.tight_layout()

    out_base = Path(args.out_dir) / f"selection_maps_{args.scenario}_tx{args.tx_idx + 1}_seed{args.seed}{args.out_suffix}"
    out_base.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(f"{out_base}.pdf", bbox_inches="tight")
    plt.savefig(f"{out_base}.png", dpi=220, bbox_inches="tight")
    print(f"Saved {out_base}.pdf and {out_base}.png")
    plt.show()


if __name__ == "__main__":
    main()
