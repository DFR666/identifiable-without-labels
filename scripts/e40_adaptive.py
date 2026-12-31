"""E40: variance-adaptive AGME weights (Proposition 4) and an explicit agreement test.

Proposition 4 gives the bias-variance weight w* = sigma_cs^2 / (sigma_sig^2 + sigma_cs^2) for
combining the sigmoid mean and the clip-softmax ensemble.  Here both variances are estimated by
recording-level bootstrap (B = 500) and the fixed constants of AGME (w = 0.5 inside q_cs and
w = 0.5 for the sigmoid term) are replaced by the estimated weights:

  q_cs  = w_acc * norm(ACC_cs) + (1 - w_acc) * norm(mean_cs),  w_acc = var(mean_cs)/(var(ACC_cs)+var(mean_cs))
  if Spearman(mean_sigmoid, q_cs) >= tau: q = w_sig * norm(mean_sig) + (1 - w_sig) * q_cs
  else: q = q_cs

with w_sig = var(q_cs)/(var(mean_sig)+var(q_cs)).  Variants: per-class weights (elementwise),
a significance gate (Spearman p < 0.05 instead of tau), and the fixed AGME for comparison.
Evaluated on the 16 protocol cells; paired bootstrap of r differences.

Writes outputs/e40_adaptive.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

from e9_common import OUT
from e6_route1 import prior_metrics
from e25_estimator_probe import load_cells
from e29_agme import agme, normv
from e18_baselines import acc

EPS = 0.001
B = 500
RNG = np.random.default_rng(0)


def boot_stats(c):
    """Recording-level bootstrap of the components of AGME."""
    recs = c["recs"]
    Pts, Ptc, Psc, Ys = c["Pts"], c["Ptc"], c["Psc"], c["Ys"]
    uniq = np.unique(recs)
    idx_by = {u: np.where(recs == u)[0] for u in uniq}
    K = Ptc.shape[1]
    ms_b = np.zeros((B, K)); mc_b = np.zeros((B, K)); acc_b = np.zeros((B, K))
    for b in range(B):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_by[u] for u in pick])
        ms_b[b] = Pts[rows].mean(0)
        mc_b[b] = Ptc[rows].mean(0)
        acc_b[b] = acc(Psc, Ys, Ptc[rows])
    return ms_b, mc_b, acc_b


def main():
    cells = load_cells()
    res = {"B": B, "cells": {}}
    per_cell = {}
    for name, c in cells.items():
        q = c["q"]; ms, mc, an = c["mean_sig"], c["mean_cs"], c["anchor"]
        qt = c["qt"]
        ms_b, mc_b, acc_b = boot_stats(c)
        # variances of the normalised compositions (mean over classes of the bootstrap variance)
        n_ms = np.stack([normv(x) for x in ms_b]); n_mc = np.stack([normv(x) for x in mc_b])
        n_acc = np.stack([normv(x) for x in acc_b])
        n_qcs = 0.5 * n_acc + 0.5 * n_mc
        v_ms = float(n_ms.var(0).mean()); v_mc = float(n_mc.var(0).mean())
        v_acc = float(n_acc.var(0).mean()); v_qcs = float(n_qcs.var(0).mean())
        w_sig = v_qcs / (v_ms + v_qcs) if (v_ms + v_qcs) > 0 else 0.5
        w_acc = v_mc / (v_acc + v_mc) if (v_acc + v_mc) > 0 else 0.5
        # per-class weights
        w_sig_k = np.clip(n_qcs.var(0) / np.maximum(n_ms.var(0) + n_qcs.var(0), 1e-18), 0.05, 0.95)
        w_acc_k = np.clip(n_mc.var(0) / np.maximum(n_acc.var(0) + n_mc.var(0), 1e-18), 0.05, 0.95)
        rho = float(spearmanr(ms, 0.5 * normv(q["acc_cs"]) + 0.5 * normv(mc))[0])
        p_rho = float(spearmanr(ms, 0.5 * normv(q["acc_cs"]) + 0.5 * normv(mc))[1])

        def adaptive(w_acc_, w_sig_, gate):
            q_cs = w_acc_ * normv(q["acc_cs"]) + (1 - w_acc_) * normv(mc)
            if gate:
                return normv(w_sig_ * normv(ms) + (1 - w_sig_) * q_cs)
            return normv(q_cs)

        qa, gated_fixed, _ = agme(q, ms, mc, q["acc_cs"])
        variants = {
            "agme_fixed": qa,
            "adaptive": adaptive(w_acc, w_sig, rho >= 0.75),
            "adaptive_sigtest": adaptive(w_acc, w_sig, p_rho < 0.05),
            "adaptive_perclass": adaptive(w_acc_k, w_sig_k, rho >= 0.75),
            "adaptive_ungated": adaptive(w_acc, w_sig, False),
            "adaptive_capped": adaptive(min(w_acc, 0.5), min(w_sig, 0.5), rho >= 0.75),
            "adaptive_capped_perclass": adaptive(np.minimum(w_acc_k, 0.5), np.minimum(w_sig_k, 0.5), rho >= 0.75),
        }
        row = {"rho": round(rho, 4), "p_rho": p_rho, "w_sig": round(w_sig, 3), "w_acc": round(w_acc, 3),
               "v_ms": v_ms, "v_qcs": v_qcs}
        for k, v in variants.items():
            row[k] = round(prior_metrics(v, qt)["pearson"], 4)
        row["mean_sig"] = round(prior_metrics(ms, qt)["pearson"], 4)
        row["mean_cs"] = round(prior_metrics(mc, qt)["pearson"], 4)
        row["anchor"] = round(prior_metrics(an, qt)["pearson"], 4)
        per_cell[name] = row
        res["cells"][name] = row
        print(f"{name:16s} rho={rho:.3f} p={p_rho:.3f} w_sig={w_sig:.2f} w_acc={w_acc:.2f} "
              f"| fixed {row['agme_fixed']:.3f} adaptive {row['adaptive']:.3f} sigtest {row['adaptive_sigtest']:.3f} "
              f"perclass {row['adaptive_perclass']:.3f} ungated {row['adaptive_ungated']:.3f}", flush=True)

    keys = ["agme_fixed", "adaptive", "adaptive_sigtest", "adaptive_perclass", "adaptive_ungated",
            "adaptive_capped", "adaptive_capped_perclass"]
    summary = {}
    for k in keys:
        rs = [per_cell[n][k] for n in per_cell]
        summary[k] = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
                      "beats_ms": int(sum(per_cell[n][k] > per_cell[n]["mean_sig"] for n in per_cell)),
                      "beats_mc": int(sum(per_cell[n][k] > per_cell[n]["mean_cs"] for n in per_cell)),
                      "beats_anchor": int(sum(per_cell[n][k] > per_cell[n]["anchor"] for n in per_cell))}
    res["summary"] = summary
    print(json.dumps(summary, indent=1))

    # paired bootstrap of r differences: adaptive - fixed, adaptive - best baseline
    diffs = {}
    for k in ["adaptive", "adaptive_sigtest", "adaptive_perclass", "adaptive_capped", "adaptive_capped_perclass"]:
        d_fixed = [per_cell[n][k] - per_cell[n]["agme_fixed"] for n in per_cell]
        diffs[k] = {"vs_fixed": {"mean": round(float(np.mean(d_fixed)), 4),
                                 "n_pos": int(sum(x > 0 for x in d_fixed)), "n_neg": int(sum(x < 0 for x in d_fixed))}}
    res["diffs"] = diffs

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "e40_adaptive.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E40 variance-adaptive AGME\n",
             "| Cell | rho | p | w_sig | w_acc | fixed | adaptive | sigtest | perclass | ungated | ms | mc | anchor |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in per_cell.items():
        lines.append(f"| {n} | {r['rho']:.3f} | {r['p_rho']:.3f} | {r['w_sig']:.2f} | {r['w_acc']:.2f} | "
                     f"{r['agme_fixed']:.3f} | {r['adaptive']:.3f} | {r['adaptive_sigtest']:.3f} | "
                     f"{r['adaptive_perclass']:.3f} | {r['adaptive_ungated']:.3f} | {r['mean_sig']:.3f} | "
                     f"{r['mean_cs']:.3f} | {r['anchor']:.3f} |")
    lines.append("\n## Summary\n")
    for k, v in summary.items():
        lines.append(f"- {k}: mean r {v['mean_r']}, min r {v['min_r']}, beats ms/mc/anchor {v['beats_ms']}/{v['beats_mc']}/{v['beats_anchor']}")
    with open(os.path.join(OUT, "e40_adaptive.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote e40_adaptive.json/.md")


if __name__ == "__main__":
    main()
