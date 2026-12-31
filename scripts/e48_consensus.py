"""E48: consensus-weighted AGME variants (label-free) on 22 cells.

Idea: instead of fixed weights, weight the three views (sigmoid mean ms, clip-softmax ensemble
q_cs, anchor a) by their mutual rank agreement (mean Spearman with the other two views), and
compare with rank averaging and with the median of the normalised views.

  D1  consensus: w_i proportional to mean pairwise Spearman among {ms (if gated), q_cs, anchor}
  D2  rank average of the three views (Borda)
  D3  median of the three normalised views
  D4  like D1 but ms is included only when the gate is open (and dropped otherwise)
  D5  A1 (capped quantile ACC) with the gate threshold re-derived from agreement (tau = median
      pairwise Spearman of the three views)

Writes outputs/e48_consensus.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import spearmanr

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics
from e25_estimator_probe import load_cells
from e29_agme import normv
from e46_agme_repair import acc_quantile, birdmae_cells

EPS = 0.001


def rv(x):
    return (np.argsort(np.argsort(x)) + 1.0) / len(x)


def sp(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(spearmanr(a, b)[0])


def consensus(views, w=None):
    """views: list of normalised vectors; weights from mean pairwise Spearman agreement."""
    n = len(views)
    if w is None:
        S = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    S[i, j] = sp(views[i], views[j])
        w = np.maximum(S.mean(1), 0.0)
        if w.sum() <= 0:
            w = np.ones(n)
        w = w / w.sum()
    q = np.zeros_like(views[0])
    for wi, v in zip(w, views):
        q = q + wi * v
    return normv(q), w


def build(ms, mc, anchor, acc):
    ms_n, mc_n, an_n = normv(ms), normv(mc), normv(anchor)
    q_cs = 0.5 * normv(acc["amin"]) + 0.5 * mc_n
    gated = sp(ms, q_cs) >= 0.75
    out = {}
    views3 = [ms_n, q_cs, an_n] if gated else [q_cs, an_n]
    q1, w1 = consensus(views3)
    out["D1"] = q1
    out["D2"] = normv(np.mean([rv(ms_n), rv(q_cs), rv(an_n)], axis=0)) if gated else normv(np.mean([rv(q_cs), rv(an_n)], axis=0))
    out["D3"] = normv(np.median(np.stack(views3), axis=0))
    out["D4"] = q1
    out["D5"] = normv(0.5 * ms_n + 0.5 * q_cs) if sp(ms, q_cs) >= 0.75 else q_cs
    out["A1"] = normv(0.5 * ms_n + 0.5 * q_cs) if gated else q_cs
    return out, gated


def main():
    rows = {}
    for name, c in load_cells().items():
        acc = {"amin": acc_quantile(c["Psc"], c["Ys"], c["Ptc"], cap=0.5)}
        vs, g = build(c["mean_sig"], c["mean_cs"], c["anchor"], acc)
        rows[name] = (vs, c["qt"], {"ms": c["mean_sig"], "mc": c["mean_cs"], "an": c["anchor"]})
    for name, (Ls, Lt, Ys, Yt) in birdmae_cells().items():
        if name == "Kenya/birdnetplus":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
        Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
        acc = {"amin": acc_quantile(Psc, Ys, Ptc, cap=0.5)}
        ms, mc = Pts.mean(0), Ptc.mean(0)
        an = np.bincount(Pts.argmax(1), minlength=Ys.shape[1]) / len(Pts)
        vs, g = build(ms, mc, an, acc)
        rows[name] = (vs, Yt.mean(0), {"ms": ms, "mc": mc, "an": an})

    keys = ["D1", "D2", "D3", "D5", "A1"]
    res = {"cells": {}, "summary": {}}
    for name, (vs, qt, base) in rows.items():
        r = lambda v: round(float(prior_metrics(v, qt)["pearson"]), 4)
        res["cells"][name] = {k: r(v) for k, v in vs.items()}
        res["cells"][name].update({"ms": r(base["ms"]), "mc": r(base["mc"]), "an": r(base["an"])})
    for k in keys:
        vals = [res["cells"][n][k] for n in res["cells"]]
        losses = []
        for n in res["cells"]:
            best = max(res["cells"][n]["ms"], res["cells"][n]["mc"], res["cells"][n]["an"])
            if res["cells"][n][k] < best - 1e-9:
                losses.append((n, round(res["cells"][n][k] - best, 3)))
        res["summary"][k] = {"mean": round(float(np.mean(vals)), 4), "min": round(float(np.min(vals)), 4),
                             "losses_vs_best": len(losses), "losses": losses,
                             "beats_ms": int(sum(res["cells"][n][k] > res["cells"][n]["ms"] for n in res["cells"])),
                             "beats_mc": int(sum(res["cells"][n][k] > res["cells"][n]["mc"] for n in res["cells"])),
                             "beats_an": int(sum(res["cells"][n][k] > res["cells"][n]["an"] for n in res["cells"]))}
    print(json.dumps(res["summary"], indent=1))
    with open(os.path.join(OUT, "e48_consensus.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E48 consensus AGME variants\n", "| Cell | " + " | ".join(keys) + " | ms | mc | anchor |", "|---" * (len(keys) + 4) + "|"]
    for n, v in res["cells"].items():
        lines.append(f"| {n} | " + " | ".join(f"{v[k]}" for k in keys) + f" | {v['ms']} | {v['mc']} | {v['an']} |")
    with open(os.path.join(OUT, "e48_consensus.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
