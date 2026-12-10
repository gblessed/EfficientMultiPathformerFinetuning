"""Aggregate the pending-experiment runs into tables and the budget-curve figure.

Reads ``outputs/pending/runs/*.csv`` (one row per fine-tuning run, written by
``run_pending_experiments.py``) and writes, under ``outputs/pending/``:

* ``budget_curve_summary.csv``  mean/std over seeds per selector and budget;
* ``onepct_3seed_summary.csv``  all metrics at the 1% budget (3 seeds);
* ``ablation_1pct_summary.csv`` Table "ablations" rows;
* ``all_runs.csv``              every run, one row each;
* ``figures/budget_scaling_curve.{pdf,png}``;
* ``latex_snippets.tex``        LaTeX rows for the paper's placeholder tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CANDIDATES = 66_875
BUDGETS = (0.0025, 0.005, 0.01, 0.02, 0.05)
FULL_DATA_CSV = ROOT / "outputs" / "runs" / "city_15_indianapolis_3p5_full_all_heads_seed0.csv"

# Fixed categorical order (validated: scripts/validate_palette.js, light mode).
SERIES = (
    ("random", "Uniform random", "#257de0", "o"),
    ("spatial", "Spatial $k$-Center", "#f47230", "s"),
    ("fl", "Contextual FL", "#00b894", "D"),
    ("dopt", "Contextual D-Optimal", "#f2a600", "^"),
    ("hybrid", r"Hybrid ($\alpha=0.75$)", "#ee7fac", "v"),
)
LABELS = {
    "random": "Uniform random",
    "spatial": "Spatial k-Center",
    "fl": "Contextual FL (oracle codebook)",
    "fl_neutral": "Contextual FL (neutral codebook)",
    "dopt": "Contextual D-Optimal (lambda=1)",
    "dopt_voronoi": "Contextual D-Optimal (Voronoi-weighted FT)",
    "hybrid": "Hybrid (alpha=0.75, lambda=1)",
}
METRICS = (
    "delay_mae", "power_mae", "avg_az_mae", "avg_el_mae", "avg_aod_az_mae", "avg_aod_el_mae",
    "interaction_accuracy", "interaction_f1", "power_mae_p95", "power_mae_nlos", "power_mae_los",
    "delay_mae_p95", "delay_mae_nlos",
)


def selector_key(row) -> str:
    strategy = row["selection_strategy"]
    if strategy == "random":
        return "random"
    if strategy == "spatial_coverage":
        return "spatial"
    if strategy == "contextual_facility_location":
        return "fl_neutral" if row.get("selection_codebook") == "neutral" else "fl"
    if strategy == "contextual_d_optimal":
        return "dopt_voronoi" if bool(row.get("voronoi_weighting")) else "dopt"
    if strategy == "contextual_hybrid":
        return "hybrid"
    return strategy


def load_runs(run_dir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(run_dir.glob("*.csv"))]
    frames = [f for f in frames if len(f)]
    if not frames:
        raise SystemExit(f"no finished runs in {run_dir}")
    runs = pd.concat(frames, ignore_index=True)
    runs["selector"] = runs.apply(selector_key, axis=1)
    fraction = runs["selected_count"] / runs["candidate_count"]
    runs["budget"] = [min(BUDGETS, key=lambda b: abs(b - f)) for f in fraction]
    runs["budget_pct"] = runs["budget"] * 100
    return runs


def summarize(runs: pd.DataFrame, keys) -> pd.DataFrame:
    metrics = [m for m in METRICS if m in runs]
    grouped = runs.groupby(keys)
    out = grouped[metrics].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "seeds", grouped["selection_seed"].apply(lambda s: ",".join(str(v) for v in sorted(s))))
    out.insert(0, "n", grouped.size())
    return out.reset_index()


def plot_budget_curve(summary: pd.DataFrame, full: dict | None, path: Path):
    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.edgecolor": muted, "axes.labelcolor": text,
        "xtick.color": muted, "ytick.color": muted, "text.color": text,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 1, figsize=(3.33, 3.55), sharex=True)
    panels = (("delay_mae", r"Delay MAE ($\mu$s)"), ("power_mae", "Power MAE (dB)"))
    offsets = np.linspace(-0.045, 0.045, len(SERIES))  # dodge in log10(x)
    for ax, (metric, ylabel) in zip(axes, panels):
        for (key, label, color, marker), dx in zip(SERIES, offsets):
            part = summary[summary["selector"] == key].sort_values("budget")
            if part.empty:
                continue
            x = part["budget_pct"].to_numpy() * 10 ** dx
            y = part[f"{metric}_mean"].to_numpy()
            err = part[f"{metric}_std"].fillna(0.0).to_numpy()
            ax.errorbar(x, y, yerr=err, color=color, lw=1.2, elinewidth=0.8, capsize=1.8, capthick=0.8,
                        marker=marker, ms=4.2, mfc=color, mec="white", mew=0.8, label=label, zorder=3,
                        solid_capstyle="round", solid_joinstyle="round")
        if full is not None:
            ax.axhline(full[metric], color=muted, lw=0.8, zorder=2)
            ax.annotate(f"All {CANDIDATES:,} links (head-only, seed 0)", xy=(0.0, full[metric]),
                        xycoords=("axes fraction", "data"), xytext=(3, 2), textcoords="offset points",
                        ha="left", va="bottom",
                        fontsize=6, color=muted)
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.grid(True, which="major", axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_linewidth(0.6)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.tick_params(width=0.6, length=2.5)
    axes[1].set_xticks([b * 100 for b in BUDGETS])
    axes[1].set_xticklabels(["0.25", "0.5", "1", "2", "5"])
    axes[1].minorticks_off()
    axes[1].set_xlabel(r"Labeling budget $b$ (% of 66,875 candidate links)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.54, 1.0),
               handlelength=1.8, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.915), h_pad=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def pm(mean, std, digits):
    if pd.isna(std):
        return f"${mean:.{digits}f}$"
    return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"


def latex_snippets(summary_1pct: pd.DataFrame, certificates: dict | None) -> str:
    lines = ["% --- Ablation table rows (1% budget, mean +- std over 3 seeds) ---"]
    order = ("random", "fl", "fl_neutral", "dopt", "dopt_voronoi")
    for key in order:
        row = summary_1pct[summary_1pct["selector"] == key]
        if row.empty:
            continue
        r = row.iloc[0]
        lines.append(
            f"{LABELS[key]} & {pm(r.power_mae_mean, r.power_mae_std, 3)} & {pm(r.delay_mae_mean, r.delay_mae_std, 4)}"
            f" & {pm(r.power_mae_p95_mean, r.power_mae_p95_std, 2)} & {pm(r.power_mae_nlos_mean, r.power_mae_nlos_std, 3)} \\\\"
        )
    lines.append("")
    lines.append("% --- 1% budget, all metrics, mean +- std over 3 seeds ---")
    for key in ("random", "spatial", "fl", "dopt", "hybrid", "fl_neutral", "dopt_voronoi"):
        row = summary_1pct[summary_1pct["selector"] == key]
        if row.empty:
            continue
        r = row.iloc[0]
        lines.append(
            f"{LABELS[key]} & {pm(r.delay_mae_mean, r.delay_mae_std, 4)} & {pm(r.power_mae_mean, r.power_mae_std, 3)}"
            f" & {pm(r.avg_az_mae_mean, r.avg_az_mae_std, 2)} & {pm(r.avg_el_mae_mean, r.avg_el_mae_std, 2)}"
            f" & {pm(r.avg_aod_az_mae_mean, r.avg_aod_az_mae_std, 2)} & {pm(r.avg_aod_el_mae_mean, r.avg_aod_el_mae_std, 2)}"
            f" & {pm(r.interaction_accuracy_mean, r.interaction_accuracy_std, 4)} & {pm(r.interaction_f1_mean, r.interaction_f1_std, 4)} \\\\"
        )
    if certificates:
        rows = certificates["rows"]
        lines += ["", "% --- Certificates table rows ---"]

        def cert(label, r, fmt):
            return (f"{label} & {fmt.format(r['discrete'])} & {fmt.format(r['upper_bound'])} & "
                    f"{100 * r['gap']:.2f}\\% & {r['seconds']:.1f} \\\\")

        lines.append(cert("D-Opt Greedy (full $N$)", rows["dopt_greedy"], "{:.1f}"))
        lines.append(cert("D-Opt Frank--Wolfe + Round", rows["dopt_fw_round"], "{:.1f}"))
        lines.append(cert("FL Lazy Greedy (full $N$, online UB)", rows["fl_greedy_full"], "{:.3f}"))
        lines.append(cert("FL Lazy Greedy ($N{=}1.5\\mathrm{k}$ slice, LP)", rows["fl_greedy_slice_lp"], "{:.3f}"))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "outputs" / "pending"))
    args = parser.parse_args()
    out = Path(args.out_dir)
    runs = load_runs(out / "runs")
    runs.to_csv(out / "all_runs.csv", index=False)
    print(f"{len(runs)} finished runs")

    by_budget = summarize(runs, ["selector", "budget", "budget_pct"])
    by_budget.to_csv(out / "budget_curve_summary.csv", index=False)
    one_pct = by_budget[by_budget["budget"] == 0.01].copy()
    one_pct.to_csv(out / "onepct_3seed_summary.csv", index=False)
    ablation = one_pct[one_pct["selector"].isin(["random", "fl", "fl_neutral", "dopt", "dopt_voronoi"])]
    ablation.to_csv(out / "ablation_1pct_summary.csv", index=False)

    full = None
    if FULL_DATA_CSV.exists():
        row = pd.read_csv(FULL_DATA_CSV).iloc[-1]
        full = {"delay_mae": float(row["delay_mae"]), "power_mae": float(row["power_mae"])}
    plot_budget_curve(by_budget, full, out / "figures" / "budget_scaling_curve")

    cert_path = out / "optimality_certificates.json"
    certificates = json.loads(cert_path.read_text()) if cert_path.exists() else None
    (out / "latex_snippets.tex").write_text(latex_snippets(one_pct, certificates))

    pd.set_option("display.width", 250)
    cols = ["selector", "budget_pct", "n", "delay_mae_mean", "delay_mae_std", "power_mae_mean", "power_mae_std"]
    print(by_budget[cols].sort_values(["budget_pct", "selector"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cols = ["selector", "n", "power_mae_mean", "power_mae_std", "delay_mae_mean", "power_mae_p95_mean",
            "power_mae_p95_std", "power_mae_nlos_mean", "power_mae_nlos_std"]
    print(ablation[[c for c in cols if c in ablation]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
