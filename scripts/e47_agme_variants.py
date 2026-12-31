"""E47: AGME variants for stability across 22 cells (16 protocol + Kenya 3 + BirdMAE 3).

Builds on E46 (quantile ACC).  Tests a small family of label-free constructions that add the
invariant anchor to the ensemble or switch the ACC threshold by score scale:
  A0  AGME with ACC at 0.5 (original)
  A1  AGME with capped quantile ACC (min(0.5, q_{1-p}))              [E46 best]
  B1  A1 blended with the anchor: 0.5 * A1 + 0.5 * norm(anchor)
  B2  three-way: gate open -> (norm(ms) + q_cs + norm(anchor))/3; closed -> (q_cs + norm(anchor))/2
  B3  B2 with acc from the sigmoid view when the clip-softmax view is "flat"
      (median max clip-softmax < 0.5): ACC on sigmoid at 0.5, else capped quantile ACC
  B4  A1 with q_cs built from ACC on the sigmoid view when clip-softmax is flat
  C1  q = 0.5 * A1 + 0.5 * norm(anchor) when gate closed, A1 when open
Reported: mean, min, wins vs mean_sig / mean_cs / anchor over 22 cells.

Writes outputs/e47_agme_variants.json / .md.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics
from e25_estimator_probe import load_cells
from e29_agme import normv
from e18_baselines import acc as acc_fn
from e20_wus_scores import labels_for_file
from e46_agme_repair import acc_quantile, birdmae_cells

EPS = 0.001


def components(Ps_s, Ps_c, Pt_s, Pt_c, Ys):
    """ACC variants from the sigmoid (s) and clip-softmax (c) views."""
    a05 = acc_fn(Ps_c, Ys, Pt_c)
    aq = acc_quantile(Ps_c, Ys, Pt_c)
    amin = acc_quantile(Ps_c, Ys, Pt_c, cap=0.5)
    a_sig = acc_fn(Ps_s, Ys, Pt_s)
    a_sigq = acc_quantile(Ps_s, Ys, Pt_s, cap=0.5)
    return {"a05": a05, "aq": aq, "amin": amin, "a_sig": a_sig, "a_sigq": a_sigq}


def gate(ms, q_cs, tau=0.75):
    if np.std(ms) == 0 or np.std(q_cs) == 0:
        return False
    return float(spearmanr(ms, q_cs)[0]) >= tau


def variants(ms, mc, anchor, acc):
    ms_n, mc_n, an_n = normv(ms), normv(mc), normv(anchor)
    q_cs_a = 0.5 * normv(acc["a05"]) + 0.5 * mc_n
    q_cs_m = 0.5 * normv(acc["amin"]) + 0.5 * mc_n
    q_cs_s = 0.5 * normv(acc["a_sig"]) + 0.5 * mc_n
    q_cs_sq = 0.5 * normv(acc["a_sigq"]) + 0.5 * mc_n
    flat = float(np.median(np.max(np.stack([mc_n]), axis=0)))  # placeholder (unused)
    out = {}
    # A0
    out["A0"] = normv(0.5 * ms_n + 0.5 * q_cs_a) if gate(ms, q_cs_a) else q_cs_a
    # A1
    out["A1"] = normv(0.5 * ms_n + 0.5 * q_cs_m) if gate(ms, q_cs_m) else q_cs_m
    # B1: A1 blended with anchor
    out["B1"] = normv(0.5 * out["A1"] + 0.5 * an_n)
    # B2: three-way with anchor
    out["B2"] = normv((ms_n + q_cs_m + an_n) / 3.0) if gate(ms, q_cs_m) else normv((q_cs_m + an_n) / 2.0)
    # B3: B2 with sigmoid-view ACC when clip-softmax is flat (max of mc small)
    flat = float(np.max(mc)) < 0.5
    q_cs_b3 = q_cs_s if flat else q_cs_m
    out["B3"] = normv((ms_n + q_cs_b3 + an_n) / 3.0) if gate(ms, q_cs_b3) else normv((q_cs_b3 + an_n) / 2.0)
    # B4: A1 with sigmoid-view ACC when flat
    out["B4"] = normv(0.5 * ms_n + 0.5 * q_cs_b3) if gate(ms, q_cs_b3) else q_cs_b3
    # C1: A1, but average with anchor when the gate is closed
    out["C1"] = out["A1"] if gate(ms, q_cs_m) else normv(0.5 * q_cs_m + 0.5 * an_n)
    # C2: A1 with sigmoid-quantile ACC when flat
    q_cs_c2 = q_cs_sq if flat else q_cs_m
    out["C2"] = normv(0.5 * ms_n + 0.5 * q_cs_c2) if gate(ms, q_cs_c2) else q_cs_c2
    out["C3"] = normv((ms_n + q_cs_c2 + an_n) / 3.0) if gate(ms, q_cs_c2) else normv((q_cs_c2 + an_n) / 2.0)
    return out


def main():
    rows = {}
    for name, c in load_cells().items():
        acc = components(c["Pss"], c["Psc"], c["Pts"], c["Ptc"], c["Ys"])
        rows[name] = (variants(c["mean_sig"], c["mean_cs"], c["anchor"], acc), c["qt"],
                      {"ms": c["mean_sig"], "mc": c["mean_cs"], "an": c["anchor"]})
    for name, (Ls, Lt, Ys, Yt) in birdmae_cells().items():
        if name == "Kenya/birdnetplus":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
        Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
        acc = components(Pss, Psc, Pts, Ptc, Ys)
        ms, mc = Pts.mean(0), Ptc.mean(0)
        an = np.bincount(Pts.argmax(1), minlength=Ys.shape[1]) / len(Pts)
        rows[name] = (variants(ms, mc, an, acc), Yt.mean(0), {"ms": ms, "mc": mc, "an": an})

    keys = ["A0", "A1", "B1", "B2", "B3", "B4", "C1", "C2", "C3"]
    res = {"cells": {}, "summary": {}}
    for name, (vs, qt, base) in rows.items():
        r = lambda v: round(float(prior_metrics(v, qt)["pearson"]), 4)
        res["cells"][name] = {k: r(v) for k, v in vs.items()}
        res["cells"][name].update({"ms": r(base["ms"]), "mc": r(base["mc"]), "an": r(base["an"])})
    for k in keys:
        vals = [res["cells"][n][k] for n in res["cells"]]
        res["summary"][k] = {"mean": round(float(np.mean(vals)), 4), "min": round(float(np.min(vals)), 4),
                             "beats_ms": int(sum(res["cells"][n][k] > res["cells"][n]["ms"] for n in res["cells"])),
                             "beats_mc": int(sum(res["cells"][n][k] > res["cells"][n]["mc"] for n in res["cells"])),
                             "beats_an": int(sum(res["cells"][n][k] > res["cells"][n]["an"] for n in res["cells"])),
                             "losses": [n for n in res["cells"]
                                        if res["cells"][n][k] < min(res["cells"][n]["ms"], res["cells"][n]["mc"], res["cells"][n]["an"])]}
    print(json.dumps(res["summary"], indent=1))
    with open(os.path.join(OUT, "e47_agme_variants.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E47 AGME variants\n", "| Cell | " + " | ".join(keys) + " | ms | mc | anchor |", "|---" * (len(keys) + 4) + "|"]
    for n, v in res["cells"].items():
        lines.append(f"| {n} | " + " | ".join(f"{v[k]}" for k in keys) + f" | {v['ms']} | {v['mc']} | {v['an']} |")
    lines.append("\n## Summary\n")
    for k, v in res["summary"].items():
        lines.append(f"- {k}: mean {v['mean']}, min {v['min']}, wins ms/mc/an {v['beats_ms']}/{v['beats_mc']}/{v['beats_an']}, losses {v['losses']}")
    with open(os.path.join(OUT, "e47_agme_variants.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
