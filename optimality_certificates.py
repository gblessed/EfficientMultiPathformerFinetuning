"""Instance-specific optimality certificates for the 1% contextual selectors.

Reproduces Table "Non-greedy convex optimization and optimality certificates":

* D-optimal (lambda=1), per transmitter, on the full candidate pool:
  - Sherman--Morrison greedy (the selector used for fine-tuning);
  - Frank--Wolfe on the concave relaxation over the capped simplex
    W_b = {w in [0,1]^N : sum w <= b} with exact line search. Every iterate
    gives the upper bound F~(w_t) + g(w_t) (Proposition 3); we keep the best.
  - FW + rounding: top-b of the final weights, and the best of randomized
    roundings that sample b users without replacement with probability
    proportional to w.
* Facility location (sparse k=128 cosine graph), per transmitter, full pool:
  - Lazy greedy (CELF) and the online submodular bound
    F(S*) <= F(S_t) + sum of the top-b marginal gains w.r.t. S_t,
    minimized over all greedy prefixes t.
* Facility location on N=1,500 random slices (one per transmitter, b=15 = 1%):
  - Lazy greedy, LP relaxation (HiGHS), and the exact MIP optimum (HiGHS,
    time-limited) for reference.

Objectives are summed over transmitters exactly as in Table 3 (F_D summed;
FL reported as mean coverage = total / N).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

import finetune
from selection_strategies import (
    _allocate_group_budgets,
    _build_sparse_cosine_graph,
    _d_optimal_value,
    _DOptimalState,
    _facility_value,
    _greedy_d_optimal,
    _group_by_transmitter,
    _lazy_facility_location,
    _normalize_rows,
    _SparseFacilityLocationState,
    resolve_budget,
)

ROOT = Path(__file__).resolve().parent


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------------------------------
# D-optimal: Frank--Wolfe on the concave relaxation
# --------------------------------------------------------------------------
def logdet_spd(matrix):
    return float(2.0 * torch.log(torch.diagonal(torch.linalg.cholesky(matrix))).sum())


def frank_wolfe_d_optimal(z, budget, lam, *, iterations, tol, device, log_every=250):
    """Maximize log det(I + lam^-1 Z^T diag(w) Z) over W_b with exact line search."""
    n, d = z.shape
    eye = torch.eye(d, dtype=torch.float64, device=device)
    w = torch.full((n,), budget / n, dtype=torch.float64, device=device)
    m = eye + (z.T * w) @ z / lam
    best_ub, best_ub_iter, history = float("inf"), 0, []
    for it in range(iterations + 1):
        chol = torch.linalg.cholesky(m)
        m_inv_zt = torch.cholesky_solve(z.T.contiguous(), chol)  # d x n
        grad = (z * m_inv_zt.T).sum(dim=1) / lam  # leverage / lam >= 0
        top = torch.topk(grad, budget).indices
        s = torch.zeros_like(w)
        s[top] = 1.0
        f_val, gap = (
            torch.stack([2.0 * torch.log(torch.diagonal(chol)).sum(), grad @ (s - w)]).cpu().tolist()
        )
        if f_val + gap < best_ub:
            best_ub, best_ub_iter = f_val + gap, it
        if it % log_every == 0:
            history.append({"iter": it, "relaxed_value": f_val, "fw_gap": gap, "upper_bound": f_val + gap})
        if gap <= tol * max(abs(f_val), 1.0) or it == iterations:
            break
        # Exact line search along M(w + g (s - w)) = M + g * delta.
        zs = z[top]
        m_s = eye + zs.T @ zs / lam
        delta = m_s - m
        # Eigenvalues of L^-1 delta L^-T give phi'(g) = sum mu / (1 + g mu).
        left = torch.linalg.solve_triangular(chol, delta, upper=False)
        sym = torch.linalg.solve_triangular(chol, left.T, upper=False)
        mu = torch.linalg.eigvalsh(0.5 * (sym + sym.T)).cpu().numpy()  # one transfer

        def derivative(step):
            return float((mu / (1.0 + step * mu)).sum())

        if derivative(1.0) >= 0:
            step = 1.0
        else:
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if derivative(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            step = 0.5 * (lo + hi)
        w = (1.0 - step) * w + step * s
        m = (1.0 - step) * m + step * m_s
    return {
        "weights": w.cpu().numpy(),
        "relaxed_value": f_val,
        "final_gap": gap,
        "upper_bound": best_ub,
        "upper_bound_iteration": best_ub_iter,
        "iterations": it,
        "history": history,
        "fractional_support": int((w > 1e-6).sum()),
        "integral_ones": int((w > 1 - 1e-6).sum()),
    }


def round_fw_weights(normalized, weights, budget, lam, *, samples, seed):
    top = np.argsort(-weights, kind="stable")[:budget]
    best_value = _d_optimal_value(normalized, top, lam)
    top_value = best_value
    best_set = top
    rng = np.random.default_rng(seed)
    probs = np.clip(weights, 0.0, None)
    probs = probs / probs.sum()
    support = int((probs > 0).sum())
    for _ in range(samples if support >= budget else 0):
        choice = rng.choice(len(weights), size=budget, replace=False, p=probs)
        value = _d_optimal_value(normalized, choice, lam)
        if value > best_value:
            best_value, best_set = value, choice
    return {"top_b_value": top_value, "best_value": best_value, "selected": best_set}


# --------------------------------------------------------------------------
# Facility location: greedy with online bound, LP / MIP on slices
# --------------------------------------------------------------------------
def lazy_greedy_with_online_bound(neighbors, similarities, budget):
    """CELF greedy; returns selection, value and min_t [F(S_t) + top-b gains]."""
    state = _SparseFacilityLocationState(neighbors, similarities)
    best_bound = state.objective + float(np.sort(state.gains)[-budget:].sum())
    # Reuse the exact CELF implementation one element at a time.
    selected = []
    import heapq

    unavailable = np.zeros(state.n, dtype=bool)
    heap = [(-float(g), f) for f, g in enumerate(state.gains)]
    heapq.heapify(heap)
    for _ in range(budget):
        while True:
            neg, facility = heapq.heappop(heap)
            if unavailable[facility]:
                continue
            current = float(state.gains[facility])
            if not np.isclose(-neg, current, rtol=1e-10, atol=1e-10):
                heapq.heappush(heap, (-current, facility))
                continue
            break
        selected.append(facility)
        unavailable[facility] = True
        state.add(facility)
        gains = np.where(unavailable, 0.0, state.gains)
        bound = state.objective + float(np.partition(gains, -budget)[-budget:].sum())
        best_bound = min(best_bound, bound)
    return np.asarray(selected), state.objective, best_bound


def facility_lp(neighbors, similarities, budget, *, integral=False, time_limit=600.0):
    """max sum s_uv x_uv s.t. sum_v x_uv <= 1, x_uv <= y_v, sum y <= b, 0 <= x, y <= 1."""
    n, k = neighbors.shape
    n_edges = n * k
    rows = np.arange(n_edges)
    clients = np.repeat(np.arange(n), k)
    facilities = neighbors.reshape(-1).astype(np.int64)
    weights = similarities.reshape(-1).astype(np.float64)
    c = np.concatenate([-weights, np.zeros(n)])
    a_assign = sp.csr_matrix((np.ones(n_edges), (clients, rows)), shape=(n, n_edges + n))
    a_link = sp.csr_matrix(
        (np.concatenate([np.ones(n_edges), -np.ones(n_edges)]),
         (np.concatenate([rows, rows]), np.concatenate([rows, n_edges + facilities]))),
        shape=(n_edges, n_edges + n),
    )
    a_budget = sp.csr_matrix((np.ones(n), (np.zeros(n, dtype=np.int64), n_edges + np.arange(n))), shape=(1, n_edges + n))
    a_ub = sp.vstack([a_assign, a_link, a_budget]).tocsr()
    b_ub = np.concatenate([np.ones(n), np.zeros(n_edges), [budget]])
    start = time.perf_counter()
    if not integral:
        result = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
        elapsed = time.perf_counter() - start
        y = result.x[n_edges:]
        return {"value": -float(result.fun), "status": result.message, "seconds": elapsed,
                "fractional_y": int(((y > 1e-6) & (y < 1 - 1e-6)).sum())}
    integrality = np.concatenate([np.zeros(n_edges), np.ones(n)])
    result = milp(
        c,
        constraints=LinearConstraint(a_ub, -np.inf, b_ub),
        integrality=integrality,
        bounds=Bounds(0.0, 1.0),
        options={"time_limit": time_limit, "disp": False},
    )
    elapsed = time.perf_counter() - start
    out = {"status": result.message, "seconds": elapsed, "optimal": bool(result.status == 0)}
    if result.x is not None:
        out["value"] = -float(result.fun)
    if getattr(result, "mip_dual_bound", None) is not None:
        out["dual_bound"] = -float(result.mip_dual_bound)
    return out


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fw-iterations", type=int, default=4000)
    parser.add_argument("--fw-tol", type=float, default=1e-5)
    parser.add_argument("--rounding-samples", type=int, default=200)
    parser.add_argument("--slice-size", type=int, default=1500)
    parser.add_argument("--slice-budget-fraction", type=float, default=0.01)
    parser.add_argument("--mip-time-limit", type=float, default=900.0)
    parser.add_argument("--slices-from", default=None,
                        help="Reuse the N=1.5k slice results (LP/MIP) from an earlier output JSON, "
                             "e.g. to re-time the full-N rows on an idle GPU.")
    parser.add_argument("--output", default=str(ROOT / "outputs" / "pending" / "optimality_certificates.json"))
    own, rest = parser.parse_known_args()
    import sys

    if rest and rest[0] == "--":
        rest = rest[1:]
    sys.argv = [sys.argv[0]] + rest
    return own, finetune.parse_args()


def main():
    own, args = parse()
    import deepmimo as dm
    from dataset.dataloaders import PreTrainMySeqDataLoader
    from scene_feature_utils import SceneFeatureBank

    device = finetune.device
    dm.config.set("scenarios_folder", str(Path(args.data_dir).resolve()))
    config = {"hidden_dim": 1024, "n_layers": 12, "n_heads": 8, "PAD_VALUE": 0}
    dataset = dm.load(args.scenario)
    kwargs = dict(split_by="user", sort_by="power", normalizers=None, apply_normalizers=[], pad_value=0, include_aod=True)
    base_train = PreTrainMySeqDataLoader(dataset, train=True, **kwargs)
    base_val = PreTrainMySeqDataLoader(dataset, train=False, **kwargs)
    scene_bank = SceneFeatureBank.from_dataset(dataset, use_material_features=args.use_material_features)
    features, _ = finetune.load_or_build_contextual_features(args.scenario, base_train, base_val, scene_bank, args, config)
    tx = np.asarray(base_train.dataset_filtered["tx_pos"], dtype=np.float32)
    n_total = len(features)
    budget = resolve_budget(n_total, args.budget_fraction, args.budget_count)
    groups = _group_by_transmitter(tx)
    group_budgets = _allocate_group_budgets([len(i) for _, i in groups], budget)
    lam = args.dopt_lambda
    print(f"N={n_total}, b={budget}, per-tx budgets={group_budgets}, lambda={lam}", flush=True)

    per_tx = []
    totals = {k: 0.0 for k in ("dopt_greedy", "dopt_fw_round", "dopt_fw_topb", "dopt_relaxed", "dopt_ub",
                               "dopt_greedy_s", "dopt_fw_s", "fl_greedy", "fl_online_ub", "fl_greedy_s",
                               "fl_bound_s")}
    for g, ((tx_key, idx), b_g) in enumerate(zip(groups, group_budgets)):
        normalized = _normalize_rows(features[idx]).astype(np.float32)
        record = {"tx_pos": list(tx_key), "candidates": int(len(idx)), "budget": int(b_g)}

        # ---- D-optimal greedy (identical to the selector) ----
        sync(device)
        t0 = time.perf_counter()
        state = _DOptimalState(normalized, lam, device)
        greedy_sel = _greedy_d_optimal(state, b_g)
        sync(device)
        record["dopt_greedy_seconds"] = time.perf_counter() - t0
        record["dopt_greedy_value"] = _d_optimal_value(normalized, greedy_sel, lam)

        # ---- Frank--Wolfe relaxation + rounding ----
        z = torch.from_numpy(normalized.astype(np.float64)).to(device)
        sync(device)
        t0 = time.perf_counter()
        fw = frank_wolfe_d_optimal(z, b_g, lam, iterations=own.fw_iterations, tol=own.fw_tol, device=device)
        sync(device)
        fw_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        rounded = round_fw_weights(normalized, fw["weights"], b_g, lam, samples=own.rounding_samples, seed=g)
        round_seconds = time.perf_counter() - t0
        record.update({
            "dopt_fw_seconds": fw_seconds,
            "dopt_round_seconds": round_seconds,
            "dopt_relaxed_value": fw["relaxed_value"],
            "dopt_fw_final_gap": fw["final_gap"],
            "dopt_upper_bound": fw["upper_bound"],
            "dopt_fw_iterations": fw["iterations"],
            "dopt_fw_fractional_support": fw["fractional_support"],
            "dopt_fw_integral_ones": fw["integral_ones"],
            "dopt_fw_topb_value": rounded["top_b_value"],
            "dopt_fw_round_value": rounded["best_value"],
            "dopt_fw_overlap_with_greedy": int(len(np.intersect1d(rounded["selected"], greedy_sel))),
            "dopt_fw_history": fw["history"],
        })
        del z
        print(f"[tx {g}] D-opt greedy {record['dopt_greedy_value']:.3f} | FW relaxed {fw['relaxed_value']:.3f} "
              f"UB {fw['upper_bound']:.3f} (gap {fw['final_gap']:.2e}, {fw['iterations']} it, {fw_seconds:.1f}s) | "
              f"round top-b {rounded['top_b_value']:.3f} best {rounded['best_value']:.3f}", flush=True)

        # ---- Facility location greedy + online bound ----
        sync(device)
        t0 = time.perf_counter()
        neighbors, similarities = _build_sparse_cosine_graph(normalized, args.facility_neighbors,
                                                             args.facility_query_batch_size, device)
        fl_state = _SparseFacilityLocationState(neighbors, similarities)
        fl_sel = _lazy_facility_location(fl_state, b_g)
        record["fl_greedy_seconds"] = time.perf_counter() - t0
        record["fl_greedy_value"] = fl_state.objective
        t0 = time.perf_counter()
        sel2, value2, online_ub = lazy_greedy_with_online_bound(neighbors, similarities, b_g)
        record["fl_bound_seconds"] = time.perf_counter() - t0
        assert np.array_equal(sel2, fl_sel), "greedy with bound must reproduce the selector"
        record["fl_online_upper_bound"] = online_ub
        print(f"[tx {g}] FL greedy {fl_state.objective:.1f} (cov {fl_state.objective / len(idx):.4f}) "
              f"online UB {online_ub:.1f} (cov {online_ub / len(idx):.4f})", flush=True)

        totals["dopt_greedy"] += record["dopt_greedy_value"]
        totals["dopt_fw_round"] += record["dopt_fw_round_value"]
        totals["dopt_fw_topb"] += record["dopt_fw_topb_value"]
        totals["dopt_relaxed"] += record["dopt_relaxed_value"]
        totals["dopt_ub"] += record["dopt_upper_bound"]
        totals["dopt_greedy_s"] += record["dopt_greedy_seconds"]
        totals["dopt_fw_s"] += fw_seconds + round_seconds
        totals["fl_greedy"] += record["fl_greedy_value"]
        totals["fl_online_ub"] += online_ub
        totals["fl_greedy_s"] += record["fl_greedy_seconds"]
        totals["fl_bound_s"] += record["fl_bound_seconds"]
        per_tx.append(record)

    # ---- FL on N=1.5k slices: greedy vs LP vs MIP ----
    slices = []
    rng = np.random.default_rng(args.selection_seed)
    if own.slices_from:
        slices = json.loads(Path(own.slices_from).read_text())["slices"]
        print(f"Reusing {len(slices)} slice results from {own.slices_from}", flush=True)
    for g, (tx_key, idx) in enumerate([] if own.slices_from else groups):
        pick = np.sort(rng.choice(idx, size=min(own.slice_size, len(idx)), replace=False))
        normalized = _normalize_rows(features[pick]).astype(np.float32)
        b_s = max(1, int(round(own.slice_budget_fraction * len(pick))))
        neighbors, similarities = _build_sparse_cosine_graph(normalized, args.facility_neighbors,
                                                             args.facility_query_batch_size, device)
        t0 = time.perf_counter()
        state = _SparseFacilityLocationState(neighbors, similarities)
        sel = _lazy_facility_location(state, b_s)
        greedy_seconds = time.perf_counter() - t0
        lp = facility_lp(neighbors, similarities, b_s)
        mip = facility_lp(neighbors, similarities, b_s, integral=True, time_limit=own.mip_time_limit)
        rec = {"tx_pos": list(tx_key), "slice_size": int(len(pick)), "budget": b_s,
               "greedy_value": state.objective, "greedy_seconds": greedy_seconds,
               "lp_value": lp["value"], "lp_seconds": lp["seconds"], "lp_fractional_y": lp["fractional_y"],
               "mip": mip}
        print(f"[slice {g}] N={len(pick)} b={b_s}: greedy {state.objective:.2f} LP {lp['value']:.2f} "
              f"({lp['seconds']:.1f}s, {lp['fractional_y']} fractional y) MIP {mip.get('value', float('nan')):.2f} "
              f"optimal={mip['optimal']} ({mip['seconds']:.1f}s)", flush=True)
        slices.append(rec)

    slice_greedy = sum(r["greedy_value"] for r in slices)
    slice_lp = sum(r["lp_value"] for r in slices)
    slice_n = sum(r["slice_size"] for r in slices)
    mip_values = [r["mip"].get("value") for r in slices]
    summary = {
        "candidates": n_total,
        "budget": budget,
        "lambda": lam,
        "rows": {
            "dopt_greedy": {"discrete": totals["dopt_greedy"], "upper_bound": totals["dopt_ub"],
                            "gap": 1 - totals["dopt_greedy"] / totals["dopt_ub"], "seconds": totals["dopt_greedy_s"]},
            "dopt_fw_round": {"discrete": totals["dopt_fw_round"], "discrete_top_b": totals["dopt_fw_topb"],
                              "relaxed": totals["dopt_relaxed"], "upper_bound": totals["dopt_ub"],
                              "gap": 1 - totals["dopt_fw_round"] / totals["dopt_ub"], "seconds": totals["dopt_fw_s"]},
            "fl_greedy_full": {"discrete": totals["fl_greedy"] / n_total, "upper_bound": totals["fl_online_ub"] / n_total,
                               "gap": 1 - totals["fl_greedy"] / totals["fl_online_ub"], "seconds": totals["fl_greedy_s"],
                               "bound_seconds": totals["fl_bound_s"]},
            "fl_greedy_slice_lp": {"discrete": slice_greedy / slice_n, "upper_bound": slice_lp / slice_n,
                                   "gap": 1 - slice_greedy / slice_lp,
                                   "seconds": sum(r["greedy_seconds"] + r["lp_seconds"] for r in slices),
                                   "lp_seconds": sum(r["lp_seconds"] for r in slices),
                                   "mip_optimum": (sum(mip_values) / slice_n) if all(v is not None for v in mip_values) else None,
                                   "mip_all_optimal": all(r["mip"]["optimal"] for r in slices)},
        },
        "per_transmitter": per_tx,
        "slices": slices,
    }
    Path(own.output).parent.mkdir(parents=True, exist_ok=True)
    Path(own.output).write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary["rows"], indent=2, default=float))
    print(f"Saved -> {own.output}")


if __name__ == "__main__":
    main()
