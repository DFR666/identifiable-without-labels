"""E49: three further label-free attempts to stabilise AGME across the 22 cells.

Views: ms = mean sigmoid, q_cs = 0.5*norm(ACC_capped) + 0.5*norm(mean clip-softmax), a = anchor.

  F1  agreement-selected pair: among {ms (if gated), q_cs, a} pick the pair with the highest
      pairwise Spearman and average the two.
  F2  anchor blended in by agreement: q = (1 - alpha) * A1 + alpha * a with
      alpha = clip(2*(Spearman(q_cs, a) - 0.5), 0, 0.5)  (anchor enters only when it agrees).
  F3  medoid: the view with the highest mean Spearman with the other two, averaged with the
      runner-up (equal weights).
  F4  like F2 but alpha from Spearman(A1, a).

Writes outputs/e49_attempts.json / .md.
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


def sp(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(spearmanr(a, b)[0])


def build(ms, mc, anchor, acc_min):
    ms_n, mc_n, an_n = normv(ms), normv(mc), normv(anchor)
    q_cs = 0.5 * normv(acc_min) + 0.5 * mc_n
    gated = sp(ms, q_cs) >= 0.75
    A1 = normv(0.5 * ms_n + 0.5 * q_cs) if gated else q_cs
    views = {"ms": ms_n, "q_cs": q_cs, "a": an_n}
    names = ["ms", "q_cs", "a"] if gated else ["q_cs", "a"]
    out = {"A1": A1}
    # F1: best-agreeing pair
    best = None
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s = sp(views[names[i]], views[names[j]])
            if best is None or s > best[0]:
                best = (s, names[i], names[j])
    out["F1"] = normv(0.5 * views[best[1]] + 0.5 * views[best[2]])
    # F2: anchor blended by agreement with q_cs
    alpha = float(np.clip(2.0 * (sp(q_cs, an_n) - 0.5), 0.0, 0.5))
    out["F2"] = normv((1 - alpha) * A1 + alpha * an_n)
    # F3: medoid + runner-up
    score = {}
    for n in names:
        score[n] = float(np.mean([sp(views[n], views[m]) for m in names if m != n]))
    order = sorted(names, key=lambda n: -score[n])
    out["F3"] = normv(0.5 * views[order[0]] + 0.5 * views[order[1]])
    # F4: alpha from Spearman(A1, a)
    alpha4 = float(np.clip(2.0 * (sp(A1, an_n) - 0.5), 0.0, 0.5))
    out["F4"] = normv((1 - alpha4) * A1 + alpha4 * an_n)
    return out


def main():
    rows = {}
    for name, c in load_cells().items():
        vs = build(c["mean_sig"], c["mean_cs"], c["anchor"], acc_quantile(c["Psc"], c["Ys"], c["Ptc"], cap=0.5))
        rows[name] = (vs, c["qt"], {"ms": c["mean_sig"], "mc": c["mean_cs"], "an": c["anchor"]})
    for name, (Ls, Lt, Ys, Yt) in birdmae_cells().items():
        if name == "Kenya/birdnetplus":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
        Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
        ms, mc = Pts.mean(0), Ptc.mean(0)
        an = np.bincount(Pts.argmax(1), minlength=Ys.shape[1]) / len(Pts)
        vs = build(ms, mc, an, acc_quantile(Psc, Ys, Ptc, cap=0.5))
        rows[name] = (vs, Yt.mean(0), {"ms": ms, "mc": mc, "an": an})

    keys = ["A1", "F1", "F2", "F3", "F4"]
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
    with open(os.path.join(OUT, "e49_attempts.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E49 further AGME attempts\n", "| Cell | " + " | ".join(keys) + " | ms | mc | anchor |", "|---" * (len(keys) + 4) + "|"]
    for n, v in res["cells"].items():
        lines.append(f"| {n} | " + " | ".join(f"{v[k]}" for k in keys) + f" | {v['ms']} | {v['mc']} | {v['an']} |")
    with open(os.path.join(OUT, "e49_attempts.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
