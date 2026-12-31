"""E50: final attempt - smooth gate, two-ACC ensemble, and anchor blend.

  G1  smooth gate: w = clip(0.5 * rho, 0, 0.5), q = w*ms + (1-w)*q_cs (rho = Spearman(ms, q_cs))
  G2  G1 blended with the anchor by agreement alpha = clip(2*(Spearman(q_cs, a) - 0.5), 0, 0.5)
  G3  q_cs from two ACC views: 1/3 norm(acc_cs_capped) + 1/3 norm(acc_sig) + 1/3 norm(mean_cs),
      gate as in AGME (rho >= 0.75)
  G4  G3 blended with the anchor by the same alpha

Writes outputs/e50_final.json / .md.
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
from e18_baselines import acc as acc_fn
from e46_agme_repair import acc_quantile, birdmae_cells

EPS = 0.001


def sp(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(spearmanr(a, b)[0])


def build(Ps_s, Ps_c, Pt_s, Pt_c, Ys, ms, mc, anchor):
    ms_n, mc_n, an_n = normv(ms), normv(mc), normv(anchor)
    a_c = acc_quantile(Ps_c, Ys, Pt_c, cap=0.5)
    a_s = acc_fn(Ps_s, Ys, Pt_s)
    q_cs = 0.5 * normv(a_c) + 0.5 * mc_n
    q_cs3 = (normv(a_c) + normv(a_s) + mc_n) / 3.0
    rho = sp(ms, q_cs)
    out = {}
    w = float(np.clip(0.5 * rho, 0.0, 0.5))
    out["G1"] = normv(w * ms_n + (1 - w) * q_cs)
    alpha = float(np.clip(2.0 * (sp(q_cs, an_n) - 0.5), 0.0, 0.5))
    out["G2"] = normv((1 - alpha) * out["G1"] + alpha * an_n)
    out["G3"] = normv(0.5 * ms_n + 0.5 * q_cs3) if sp(ms, q_cs3) >= 0.75 else q_cs3
    alpha3 = float(np.clip(2.0 * (sp(q_cs3, an_n) - 0.5), 0.0, 0.5))
    out["G4"] = normv((1 - alpha3) * out["G3"] + alpha3 * an_n)
    return out


def main():
    rows = {}
    for name, c in load_cells().items():
        vs = build(c["Pss"], c["Psc"], c["Pts"], c["Ptc"], c["Ys"], c["mean_sig"], c["mean_cs"], c["anchor"])
        rows[name] = (vs, c["qt"], {"ms": c["mean_sig"], "mc": c["mean_cs"], "an": c["anchor"]})
    for name, (Ls, Lt, Ys, Yt) in birdmae_cells().items():
        if name == "Kenya/birdnetplus":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
        Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
        ms, mc = Pts.mean(0), Ptc.mean(0)
        an = np.bincount(Pts.argmax(1), minlength=Ys.shape[1]) / len(Pts)
        vs = build(Pss, Psc, Pts, Ptc, Ys, ms, mc, an)
        rows[name] = (vs, Yt.mean(0), {"ms": ms, "mc": mc, "an": an})

    keys = ["G1", "G2", "G3", "G4"]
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
    with open(os.path.join(OUT, "e50_final.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E50 final AGME attempt\n", "| Cell | " + " | ".join(keys) + " | ms | mc | anchor |", "|---" * (len(keys) + 4) + "|"]
    for n, v in res["cells"].items():
        lines.append(f"| {n} | " + " | ".join(f"{v[k]}" for k in keys) + f" | {v['ms']} | {v['mc']} | {v['an']} |")
    with open(os.path.join(OUT, "e50_final.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
