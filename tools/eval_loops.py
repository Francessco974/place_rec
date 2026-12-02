"""Evaluate one run_eval output folder against TUM ground truth.

Sprint 1 (no verifier): sweep the retrieval score of the rank-0 candidate.
  python3 eval_loops.py --run out/fr3_loh --gt data/fr3_loh/groundtruth.txt --plot
From v3 (verifier): sweep the inlier count of the verified pairs (one per query: the
verified pair with most inliers).
  python3 eval_loops.py --run runs/bow_... --gt <seq>/groundtruth.txt --sweep inliers --plot
--op-thr is the frozen operating point: choose it on the dev sequence only, then reuse it unchanged.

loops.csv (v3) has one row per verify_pair call, accepted or not. Pairs that stopped early
(TooFewMatches / TooFewDepth) carry inliers = 0 although PnP never ran; their true count is
below the run's --min-inliers, so the inlier sweep only uses thresholds >= that value.
"""
import argparse
import csv
import json
import math
import os

import numpy as np

from gt_labels import POS, NEG, load_tum_trajectory, poses_at, label_matrix


def _num(v):
    """CSV cell -> float; empty -> NaN (pose of a failed PnP); text (status) stays text."""
    if v == "":
        return float("nan")
    try:
        return float(v)
    except ValueError:
        return v


def read_rows(path):
    with open(path, newline="") as f:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def read_run_min_inliers(run):
    """--min-inliers the run was made with (0 for runs without a verifier block)."""
    path = os.path.join(run, "run.json")
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return int(json.load(f).get("verify", {}).get("min_inliers", 0))


def top1(cands):
    """Option A: one proposal per query = its rank-0 candidate."""
    return [r for r in cands if r["rank"] == 0]


def best_verified(loops):
    """One proposal per query = its verified pair with most inliers (ties: lower rank).
    Not the `best` column: that one also requires the run's min_inliers."""
    best = {}
    for r in loops:
        q = int(r["query"])
        b = best.get(q)
        if b is None or (r["inliers"], -r["rank"]) > (b["inliers"], -b["rank"]):
            best[q] = r
    return [best[q] for q in sorted(best)]


def recall_at_k(cands, L, loop_queries, ks=(1, 5, 10)):
    """Fraction of loop queries with at least one POS among their top-k candidates."""
    if not loop_queries:
        return {f"R@{k}": None for k in ks}
    ranked = {}
    for r in cands:
        ranked.setdefault(int(r["query"]), []).append((int(r["rank"]), int(r["cand"])))
    out = {}
    for k in ks:
        hit = sum(any(L[q, c] == POS for rank, c in ranked.get(q, []) if rank < k)
                  for q in loop_queries)
        out[f"R@{k}"] = hit / len(loop_queries)
    return out


def counts(props, L, n_loop_queries, thr, key):
    """TP / FP / neutral among proposals with props[key] >= thr (at most one per query)."""
    tp = fp = neutral = 0
    for r in props:
        if r[key] < thr:
            continue
        lab = L[int(r["query"]), int(r["cand"])]
        if lab == POS: tp += 1
        elif lab == NEG: fp += 1
        else: neutral += 1          # IGNORE band or UNKNOWN (no GT): not judged
    precision = tp / (tp + fp) if tp + fp > 0 else 1.0
    recall = tp / n_loop_queries if n_loop_queries > 0 else None
    return dict(thr=thr, tp=tp, fp=fp, neutral=neutral, precision=precision, recall=recall)


def pr_curve(props, L, n_loop_queries, key, min_thr=-math.inf):
    """Sweep the threshold on `key` from strict to permissive, never below min_thr."""
    thrs = {r[key] for r in props if r[key] >= min_thr} | {10**9}
    if math.isfinite(min_thr):
        thrs.add(min_thr)
    return [counts(props, L, n_loop_queries, t, key) for t in sorted(thrs, reverse=True)]


def summary(curve, n_loop_queries):
    if n_loop_queries == 0:                   # negative control: recall is undefined
        return {"R@100P": None, "AP": None}
    perfect = [p["recall"] for p in curve if p["fp"] == 0]
    r100 = max(perfect) if perfect else 0.0
    ap, prev_r = 0.0, 0.0                     # step-wise area under the PR curve
    for p in curve:                           # recall is non-decreasing along the sweep
        ap += (p["recall"] - prev_r) * p["precision"]
        prev_r = p["recall"]
    return {"R@100P": r100, "AP": ap}


def max_neg(props, L, key):
    """Highest sweep value among NEG proposals: the threshold needed for zero false loops."""
    neg = [r[key] for r in props if L[int(r["query"]), int(r["cand"])] == NEG]
    return max(neg) if neg else None


def min_pos(props, L, key):
    """Lowest sweep value among POS proposals: below max_neg means no clean threshold exists."""
    pos = [r[key] for r in props if L[int(r["query"]), int(r["cand"])] == POS]
    return min(pos) if pos else None


def status_by_label(loops, L):
    """For every VerifyStatus: how many verified pairs were POS / NEG / neutral."""
    out = {}
    for r in loops:
        lab = L[int(r["query"]), int(r["cand"])]
        name = "pos" if lab == POS else "neg" if lab == NEG else "neutral"
        out.setdefault(r["status"], {"pos": 0, "neg": 0, "neutral": 0})[name] += 1
    return out


def rodrigues(rx, ry, rz):
    """Rotation vector (OpenCV rvec) -> 3x3 rotation."""
    v = np.array([rx, ry, rz], dtype=float)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def pose_errors(props, L, T, thr):
    """Error of accepted TRUE loops: E = (T_c_q^gt)^-1 * T_c_q^est.
    PnP gives rvec/tvec with X_q = R X_c + t, i.e. T_q_c: invert it to get T_c_q."""
    errs = []
    for r in props:
        i, j = int(r["query"]), int(r["cand"])
        if r["inliers"] < thr or L[i, j] != POS or math.isnan(r["tx"]):
            continue
        T_q_c = np.eye(4)
        T_q_c[:3, :3] = rodrigues(r["rx"], r["ry"], r["rz"])
        T_q_c[:3, 3] = (r["tx"], r["ty"], r["tz"])
        T_est = np.linalg.inv(T_q_c)
        T_gt = np.linalg.inv(T[j]) @ T[i]     # query pose in candidate frame
        E = np.linalg.inv(T_gt) @ T_est
        ang = np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1)))
        errs.append((np.linalg.norm(E[:3, 3]), ang))
    if not errs:
        return {}
    e = np.array(errs)
    return {"n": len(errs),
            "t_median_m": float(np.median(e[:, 0])), "t_max_m": float(e[:, 0].max()),
            "r_median_deg": float(np.median(e[:, 1])), "r_max_deg": float(e[:, 1].max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--sweep", choices=["score", "inliers"], default="score",
                    help="score: rank-0 candidates (no verifier); inliers: verified pairs (v3)")
    ap.add_argument("--op-thr", type=float, default=None,
                    help="frozen operating point, chosen on the dev sequence")
    ap.add_argument("--t-excl", type=float, default=20.0)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    kf = read_rows(os.path.join(a.run, "keyframes.csv"))
    stamps = np.array([r["stamp"] for r in kf])
    gt_stamps, gt_T = load_tum_trajectory(a.gt)
    T, valid = poses_at(stamps, gt_stamps, gt_T)
    L = label_matrix(stamps, T, valid, t_excl=a.t_excl)
    loop_queries = [i for i in range(len(stamps)) if (L[i] == POS).any()]
    nq = len(loop_queries)

    loops = read_rows(os.path.join(a.run, "loops.csv"))
    cands = read_rows(os.path.join(a.run, "candidates.csv"))
    trows = read_rows(os.path.join(a.run, "timing.csv"))
    tcols = [c for c in ("load_ms", "extract_ms", "depth_ms", "query_ms", "verify_ms")
             if trows and c in trows[0]]
    timing = np.array([[r[c] for c in tcols] for r in trows])

    # The recogniser's exclusion window (run_eval --exclude) must match the labels' t_excl.
    gaps = [stamps[int(r["query"])] - stamps[int(r["cand"])] for r in cands]
    if gaps and min(gaps) < a.t_excl - 1e-6:
        raise SystemExit(f"candidate only {min(gaps):.3f} s older than its query, but "
                         f"--t-excl is {a.t_excl}: run_eval --exclude and --t-excl differ")

    if a.sweep == "score":
        props, min_thr = top1(cands), -math.inf
    else:
        props, min_thr = best_verified(loops), read_run_min_inliers(a.run)
        if a.op_thr is not None and a.op_thr < min_thr:
            raise SystemExit(f"--op-thr {a.op_thr} is below the run's --min-inliers {min_thr}: "
                             "early exits hide the inlier counts there; rerun with a lower "
                             "--min-inliers")
    if not props:
        raise SystemExit(f"no proposals to sweep with --sweep {a.sweep} (is loops.csv empty?)")

    curve = pr_curve(props, L, nq, a.sweep, min_thr)
    res = {
        "keyframes": len(stamps), "with_gt": int(valid.sum()),
        "loop_queries": nq, "proposals": len(props), "sweep": a.sweep,
        **recall_at_k(cands, L, loop_queries),
        **summary(curve, nq),
        "max_neg": max_neg(props, L, a.sweep),
        "min_pos": min_pos(props, L, a.sweep),
        # rank-0 with no threshold at all: what BoW alone would report
        "rank0_unfiltered": counts(top1(cands), L, nq, -math.inf, "score"),
        "operating_point": (counts(props, L, nq, a.op_thr, a.sweep)
                            if a.op_thr is not None else None),
    }
    if a.sweep == "inliers":
        res["run_min_inliers"] = min_thr
        res["status_by_label"] = status_by_label(loops, L)
        res["pose_error"] = (pose_errors(props, L, T, a.op_thr)
                             if a.op_thr is not None else {})
    if len(timing):
        res["p95_ms"] = dict(zip([c[:-3] for c in tcols],
                                 np.percentile(timing, 95, axis=0).round(2).tolist()))
    with open(os.path.join(a.run, "metrics.json"), "w") as f:
        json.dump({**res, "pr_curve": curve}, f, indent=2)
    print(json.dumps(res, indent=2))

    if a.plot and nq > 0:
        import matplotlib.pyplot as plt
        # where="pre": precision of point k covers (r_{k-1}, r_k], the same steps AP sums.
        plt.step([p["recall"] for p in curve], [p["precision"] for p in curve], where="pre")
        plt.xlabel("recall"); plt.ylabel("precision"); plt.ylim(0, 1.05); plt.grid(alpha=.3)
        plt.title(f"{os.path.basename(os.path.normpath(a.run))}  (sweep: {a.sweep})")
        plt.savefig(os.path.join(a.run, f"pr_{a.sweep}.png"), dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()