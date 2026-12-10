"""Run the pending experiments of Section 5.3 as a parallel GPU job queue.

Experiments (all head-only fine-tuning, 100 epochs, lr 2e-4, Indianapolis):

* ``budget``   -- budget-scaling curve: b in {0.25, 0.5, 1, 2, 5}% x
                  {random, spatial k-center, contextual FL, contextual
                  D-optimal (lambda=1), hybrid (alpha=0.75, lambda=1)} x
                  seeds {0, 11, 39}.
* ``ablation`` -- 1% ablations x seeds {0, 11, 39}: contextual FL with a
                  strictly label-free neutral codebook, and contextual
                  D-optimal (lambda=1) with Voronoi-weighted fine-tuning. The
                  random / oracle-FL / unweighted D-optimal 1% references are
                  shared with ``budget``.

Each job is one ``finetune.py`` process. Up to ``--max-parallel`` jobs run at
once, a new job is launched only when the GPU has ``--min-free-gpu-mb`` free,
and contextual jobs wait until the embedding cache for their (seed, codebook)
exists so that each cache is built exactly once. Finished jobs (a result CSV
with one row) are skipped, so the script can be re-run after an interruption.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SCENARIO = "city_15_indianapolis_3p5"
CHECKPOINT = ROOT / "weights" / "first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth"
SEEDS = (0, 11, 39)
BUDGETS = (0.0025, 0.005, 0.01, 0.02, 0.05)
CANDIDATES = 66_875

# (strategy, extra CLI args, variant tag used in file names)
BUDGET_SELECTORS = (
    ("random", [], ""),
    ("spatial_coverage", [], ""),
    ("contextual_facility_location", [], ""),
    ("contextual_d_optimal", ["--dopt-lambda", "1"], "_lam1"),
    ("contextual_hybrid", ["--hybrid-alpha", "0.75", "--dopt-lambda", "1"], "_a0.75_lam1"),
)
ABLATION_SELECTORS = (
    ("contextual_facility_location", ["--selection-codebook", "neutral"], "_neutralcb"),
    ("contextual_d_optimal", ["--dopt-lambda", "1", "--voronoi-weighting"], "_lam1_voronoi"),
)


@dataclass
class Job:
    name: str
    strategy: str
    seed: int
    budget: float
    extra: list
    group: str
    cache: Path | None = None
    attempts: int = 0
    process: subprocess.Popen | None = field(default=None, repr=False)
    started: float = 0.0
    adopted_pid: int | None = None  # a run already in progress when the launcher started


def budget_tag(fraction: float) -> str:
    return f"p{fraction:g}".replace(".", "p")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=str(ROOT / "outputs" / "pending"))
    parser.add_argument("--experiments", nargs="+", default=["budget", "ablation"], choices=["budget", "ablation"])
    parser.add_argument(
        "--max-parallel", type=int, default=11,
        help="An evaluating run holds ~3.2 GB (training ~1.5 GB); 11 x 3.2 GB fits a 40 GB A100.",
    )
    parser.add_argument("--min-free-gpu-mb", type=int, default=3500)
    parser.add_argument("--stagger-seconds", type=float, default=8.0)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--threads-per-job", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_jobs(args) -> list[Job]:
    from finetune import contextual_cache_name

    def cache_for(strategy, seed, extra):
        if not strategy.startswith("contextual_"):
            return None
        codebook = "neutral" if "neutral" in extra else "oracle"
        return ROOT / "outputs" / "embedding_cache" / contextual_cache_name(
            SCENARIO, CHECKPOINT, seed=seed, pca_fit_sample_size=10000, selection_codebook=codebook
        )

    jobs: dict[str, Job] = {}
    plans = []
    if "budget" in args.experiments:
        plans += [("budget", s, b, BUDGET_SELECTORS) for s in SEEDS for b in BUDGETS]
    if "ablation" in args.experiments:
        plans += [("ablation", s, 0.01, ABLATION_SELECTORS) for s in SEEDS]
    for group, seed, budget, selectors in plans:
        for strategy, extra, tag in selectors:
            name = f"{SCENARIO}_{strategy}{tag}_{budget_tag(budget)}_heads_seed{seed}"
            jobs.setdefault(
                name,
                Job(name, strategy, seed, budget, list(extra), group, cache_for(strategy, seed, extra)),
            )
    # Longest-processing-time first: larger budgets train longer.
    return sorted(jobs.values(), key=lambda j: (-j.budget, j.strategy, j.seed))


def command(job: Job, args, out: Path) -> list[str]:
    return [
        sys.executable, "-u", str(ROOT / "finetune.py"),
        "--scenario", SCENARIO,
        "--pretrained-checkpoint", str(CHECKPOINT),
        "--data-dir", str(ROOT / "deepmimo_scenarios"),
        "--selection-strategy", job.strategy,
        "--selection-seed", str(job.seed),
        "--budget-fraction", str(job.budget),
        "--epochs", str(args.epochs),
        "--batch-size", "128",
        "--finetune-scope", "heads",
        "--checkpoint-interval", str(args.epochs),
        "--csv-log-file", str(out / "runs" / f"{job.name}.csv"),
        "--checkpoint-dir", str(out / "checkpoints"),
        "--selection-manifest-dir", str(out / "selection_manifests"),
        "--per-sample-dir", str(out / "per_sample"),
        "--experiment-name", job.name,
        *job.extra,
    ]


def is_done(job: Job, out: Path) -> bool:
    csv = out / "runs" / f"{job.name}.csv"
    return csv.exists() and sum(1 for _ in csv.open()) >= 2


def free_gpu_mb() -> int:
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
        )
        return int(text.strip().splitlines()[0])
    except Exception:
        return 0


def find_running(jobs) -> dict[str, int]:
    """Map experiment name -> pid for finetune.py runs already in progress."""
    names = {job.name for job in jobs}
    found = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="ignore") for a in argv]
        if not any(a.endswith("finetune.py") for a in argv) or "--experiment-name" not in argv:
            continue
        name = argv[argv.index("--experiment-name") + 1]
        if name in names:
            found[name] = int(proc.name)
    return found


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return Path(f"/proc/{pid}").exists() and b"finetune.py" in Path(f"/proc/{pid}/cmdline").read_bytes()


def log(message: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def main():
    args = parse_args()
    out = Path(args.out_dir)
    for sub in ("runs", "logs", "checkpoints", "selection_manifests", "per_sample"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    jobs = build_jobs(args)
    pending = [j for j in jobs if not is_done(j, out)]
    log(f"{len(jobs)} jobs total, {len(jobs) - len(pending)} already done, {len(pending)} to run")
    if args.dry_run:
        for job in pending:
            print(job.name, "cache=" + (job.cache.name if job.cache else "-"))
        return

    running: list[Job] = []
    failed: list[Job] = []
    # Adopt runs started by an earlier launcher instead of duplicating them.
    for name, pid in find_running(pending).items():
        job = next(j for j in pending if j.name == name)
        pending.remove(job)
        job.adopted_pid, job.started = pid, time.time()
        running.append(job)
        log(f"ADOPT {name} (pid {pid})")
    building: set[Path] = set()  # caches currently being built by a running job
    last_launch = 0.0
    # Each process would otherwise start one BLAS/OpenMP thread per core
    # (128 here), exhausting the container's thread limit (pids.max) and
    # oversubscribing the CPU when many runs share the machine.
    threads = str(args.threads_per_job)
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
        "NUMEXPR_NUM_THREADS": threads,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }

    while pending or running:
        # Reap finished processes.
        for job in list(running):
            if job.adopted_pid is not None:
                if pid_alive(job.adopted_pid):
                    continue
                code = 0 if is_done(job, out) else -1
                job.adopted_pid = None
            else:
                code = job.process.poll()
            if code is None:
                continue
            running.remove(job)
            if job.cache is not None:
                building.discard(job.cache)
            minutes = (time.time() - job.started) / 60
            if code == 0 and is_done(job, out):
                log(f"DONE  {job.name} ({minutes:.1f} min); {len(pending)} pending, {len(running)} running")
            elif job.attempts < args.max_attempts:
                log(f"FAIL  {job.name} (exit {code}, {minutes:.1f} min); retrying")
                pending.insert(0, job)
            else:
                log(f"FAIL  {job.name} (exit {code}); giving up, see logs/{job.name}.log")
                failed.append(job)

        # Launch new jobs while capacity remains.
        while pending and len(running) < args.max_parallel:
            if time.time() - last_launch < args.stagger_seconds:
                break
            free = free_gpu_mb()
            if free < args.min_free_gpu_mb:
                break
            choice = None
            for job in pending:
                if job.cache is None or job.cache.exists():
                    choice = job
                    break
                if job.cache not in building:
                    choice = job  # this job builds the cache; peers wait for it
                    building.add(job.cache)
                    break
            if choice is None:
                break
            pending.remove(choice)
            choice.attempts += 1
            choice.started = time.time()
            log_path = out / "logs" / f"{choice.name}.log"
            csv_path = out / "runs" / f"{choice.name}.csv"
            if csv_path.exists():
                csv_path.unlink()  # never append to a partial result
            with log_path.open("w") as handle:
                choice.process = subprocess.Popen(
                    command(choice, args, out), cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, env=env
                )
            running.append(choice)
            last_launch = time.time()
            log(f"START {choice.name} (pid {choice.process.pid}, free GPU {free} MiB, {len(running)} running)")
        time.sleep(args.poll_seconds)

    log(f"ALL DONE: {len(jobs) - len(failed)} succeeded, {len(failed)} failed")
    if failed:
        (out / "failed_jobs.json").write_text(json.dumps([j.name for j in failed], indent=2))


if __name__ == "__main__":
    main()
