"""Local equivalent of ``colab_runner_parallel.ipynb``.

The script downloads the pretrained checkpoint and DeepMIMO scenario once,
launches the requested selectors for each seed, and merges their one-row CSV
outputs. Use ``--smoke`` for one train/evaluation batch. Contextual facility
location should normally be run sequentially because embedding extraction and
similarity-graph construction use the GPU before fine-tuning.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import deepmimo as dm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent
DEFAULT_STRATEGIES = (
    "clustered",
    "random",
    "spatial_coverage",
    "environmental_coverage",
)
REPO_ID = "gblessed/multipathformer"
CKPT_NAME = (
    "first_step_residual_corridor_concat_27scenarios_44710a4a_"
    "best_model_checkpoint.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="city_15_indianapolis_3p5")
    parser.add_argument("--budget-fraction", type=float, default=0.05)
    parser.add_argument("--budget-count", type=int)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--finetune-scope", choices=("full", "heads"), default="full"
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 11, 39])
    parser.add_argument("--dopt-lambda", type=float, default=1.0)
    parser.add_argument("--hybrid-alpha", type=float, default=0.5)
    parser.add_argument(
        "--strategies", nargs="+", default=list(DEFAULT_STRATEGIES)
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one epoch with one train and evaluation batch.",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Run strategies one at a time instead of four-way parallel.",
    )
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    return parser.parse_args()


def prepare_assets(scenario: str) -> tuple[Path, Path]:
    weights_dir = ROOT / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = weights_dir / CKPT_NAME
    if not checkpoint.exists():
        print(f"Downloading {CKPT_NAME} from {REPO_ID}...", flush=True)
        hf_hub_download(
            repo_id=REPO_ID,
            filename=CKPT_NAME,
            local_dir=str(weights_dir),
        )
    print(
        f"Checkpoint ready: {checkpoint} ({checkpoint.stat().st_size / 1e9:.2f} GB)",
        flush=True,
    )

    data_dir = ROOT / "deepmimo_scenarios"
    data_dir.mkdir(parents=True, exist_ok=True)
    dm.config.set("scenarios_folder", str(data_dir))
    if not (data_dir / scenario).exists():
        print(f"Downloading DeepMIMO scenario: {scenario}...", flush=True)
        dm.download(scenario)
    _ = dm.load(scenario)
    print(f"Scenario cached and verified: {scenario}", flush=True)
    return checkpoint, data_dir


def build_command(
    args: argparse.Namespace,
    checkpoint: Path,
    data_dir: Path,
    strategy: str,
    seed: int,
    csv_path: Path,
    run_tag: str,
) -> list[str]:
    command = [
        sys.executable,
        "-u",
        str(ROOT / "finetune.py"),
        "--scenario",
        args.scenario,
        "--pretrained-checkpoint",
        str(checkpoint),
        "--data-dir",
        str(data_dir),
        "--selection-strategy",
        strategy,
        "--selection-seed",
        str(seed),
        "--epochs",
        "1" if args.smoke else str(args.epochs),
        "--batch-size",
        "8" if args.smoke else str(args.batch_size),
        "--finetune-scope",
        args.finetune_scope,
        "--csv-log-file",
        str(csv_path),
        "--experiment-name",
        run_tag,
    ]
    if args.budget_count is not None:
        command.extend(["--budget-count", str(args.budget_count)])
    else:
        command.extend(["--budget-fraction", str(args.budget_fraction)])
    if args.learning_rate is not None:
        command.extend(["--learning-rate", str(args.learning_rate)])
    if strategy in ("contextual_d_optimal", "contextual_hybrid"):
        command.extend(["--dopt-lambda", str(args.dopt_lambda)])
    if strategy == "contextual_hybrid":
        command.extend(["--hybrid-alpha", str(args.hybrid_alpha)])
    if args.smoke:
        command.extend(["--max-train-batches", "1", "--max-eval-batches", "1"])
    return command


def run_seed(
    args: argparse.Namespace, checkpoint: Path, data_dir: Path, seed: int
) -> list[Path]:
    log_dir = ROOT / "outputs" / "logs"
    csv_dir = ROOT / "outputs" / "runs"
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    budget_tag = (
        f"n{args.budget_count}"
        if args.budget_count is not None
        else f"p{args.budget_fraction:g}".replace(".", "p")
    )
    pending = list(args.strategies)
    running: dict[str, tuple[subprocess.Popen, object, Path, Path]] = {}
    completed_csvs: list[Path] = []
    failures: list[str] = []
    started = time.time()

    while pending or running:
        parallelism = 1 if args.sequential else len(args.strategies)
        while pending and len(running) < parallelism:
            strategy = pending.pop(0)
            variant = ""
            if strategy == "contextual_d_optimal":
                variant = f"_lam{args.dopt_lambda:g}"
            elif strategy == "contextual_hybrid":
                variant = f"_a{args.hybrid_alpha:g}_lam{args.dopt_lambda:g}"
            run_tag = (
                f"{args.scenario}_{strategy}{variant}_{budget_tag}_"
                f"{args.finetune_scope}_seed{seed}{suffix}"
            )
            csv_path = csv_dir / f"{run_tag}.csv"
            log_path = log_dir / f"{run_tag}.log"
            csv_path.unlink(missing_ok=True)
            command = build_command(
                args, checkpoint, data_dir, strategy, seed, csv_path, run_tag
            )
            log_file = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            running[strategy] = (process, log_file, log_path, csv_path)
            print(
                f"Launched [{strategy}] (PID {process.pid}) -> {log_path}",
                flush=True,
            )

        time.sleep(max(0.2, args.poll_seconds))
        states = []
        for strategy, (process, log_file, log_path, csv_path) in list(
            running.items()
        ):
            return_code = process.poll()
            states.append(
                f"{strategy}={'RUN' if return_code is None else f'EXIT({return_code})'}"
            )
            if return_code is None:
                continue
            log_file.close()
            del running[strategy]
            if return_code == 0 and csv_path.exists():
                completed_csvs.append(csv_path)
            else:
                failures.append(strategy)
                print(
                    f"\n--- ERROR in {strategy}; last 40 lines of {log_path} ---",
                    flush=True,
                )
                lines = log_path.read_text(errors="replace").splitlines()
                print("\n".join(lines[-40:]), flush=True)

        elapsed = time.time() - started
        print(f"[{elapsed:7.1f}s] seed={seed} | {', '.join(states)}", flush=True)

    if failures:
        raise RuntimeError(
            f"Seed {seed} failed for strategies: {', '.join(failures)}"
        )
    return completed_csvs


def merge_and_plot(args: argparse.Namespace, run_csvs: list[Path]) -> Path:
    if not run_csvs:
        raise RuntimeError("No run CSVs were produced")
    frame = pd.concat([pd.read_csv(path) for path in run_csvs], ignore_index=True)
    budget_tag = (
        f"n{args.budget_count}"
        if args.budget_count is not None
        else f"p{args.budget_fraction:g}".replace(".", "p")
    )
    smoke_tag = "_smoke" if args.smoke else ""
    result_name = (
        f"finetune_results_diagnostic_{budget_tag}_"
        f"{args.finetune_scope}{smoke_tag}.csv"
    )
    merged_path = ROOT / "outputs" / result_name
    frame.to_csv(merged_path, index=False)
    print(f"Merged {len(frame)} runs -> {merged_path}", flush=True)

    columns = [
        "selection_strategy",
        "selection_seed",
        "selected_count",
        "finetune_scope",
        "trainable_parameters",
        "delay_mae",
        "power_mae",
        "avg_az_mae",
        "avg_el_mae",
        "interaction_f1",
        "best_val_loss",
    ]
    print(frame[[column for column in columns if column in frame]].to_string(index=False))

    metrics = [metric for metric in ("delay_mae", "power_mae") if metric in frame]
    if metrics:
        summary = frame.groupby("selection_strategy")[metrics].agg(["mean", "std"])
        order = [strategy for strategy in args.strategies if strategy in summary.index]
        summary = summary.loc[order]
        figure, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 3.8))
        if len(metrics) == 1:
            axes = [axes]
        labels = {"delay_mae": "Delay MAE (us)", "power_mae": "Power MAE (dB)"}
        colors = ["#d62728", "#7f7f7f", "#1f77b4", "#2ca02c", "#9467bd"]
        for axis, metric in zip(axes, metrics):
            means = summary[(metric, "mean")]
            stds = summary[(metric, "std")].fillna(0.0)
            axis.bar(order, means, yerr=stds, capsize=4, color=colors[: len(order)])
            axis.set_ylabel(labels[metric])
            axis.set_title(f"{args.scenario} ({args.budget_fraction:.0%} budget)")
            axis.tick_params(axis="x", rotation=20)
            axis.grid(axis="y", linestyle="--", alpha=0.35)
        figure.tight_layout()
        plot_path = merged_path.with_suffix(".png")
        figure.savefig(plot_path, dpi=180)
        plt.close(figure)
        print(f"Saved summary plot -> {plot_path}", flush=True)
    return merged_path


def main() -> None:
    args = parse_args()
    checkpoint, data_dir = prepare_assets(args.scenario)
    run_csvs: list[Path] = []
    for seed in args.seeds:
        run_csvs.extend(run_seed(args, checkpoint, data_dir, seed))
    merge_and_plot(args, run_csvs)


if __name__ == "__main__":
    main()
