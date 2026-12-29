"""E29: Agreement-gated mean ensemble (AGME) estimator, 16-cell evaluation and bootstrap.

AGME:
  q_cs  = 0.5 * norm(ACC_cs) + 0.5 * norm(mean_clip_softmax)
  if Spearman(mean_sigmoid, q_cs) >= tau: q = w * norm(mean_sigmoid) + (1-w) * q_cs
  else: q = q_cs
with default tau = 0.75, w = 0.5. No target labels; ACC uses source labels only.
Writes outputs/e29_agme.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

from e9_common import OUT
from e6_route1 import prior_metrics
from e25_estimator_probe import load_cells, norm

EPS = 0.001
B = 1000


def normv(x):
    x = np.clip(np.asarray(x, float), 0, None)
    s = x.sum()
    return x / s if s > 0 else x


def agme(q, ms, mc, acc_cs, tau=0.75, w=0.5):
    q_cs = 0.5 * normv(acc_cs) + 0.5 * normv(mc)
    rho = float(spearmanr(ms, q_cs)[0]) if np.std(ms) > 0 and np.std(q_cs) > 0 else 0.0
    if rho >= tau:
        return normv(w * normv(ms) + (1 - w) * q_cs), True, rho
    return normv(q_cs), False, rho


def main():
    cells = load_cells()
    rows = {}
    # sensitivity grid
    grid = []
    for tau in [0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
        for w in [0.3, 0.5, 0.7]:
            rs = []; beats = {"ms": 0, "mc": 0, "an": 0}
            for name, c in cells.items():
                q = c["q"]; ms, mc, an = c["mean_sig"], c["mean_cs"], c["anchor"]
                qa, _, _ = agme(q, ms, mc, q["acc_cs"], tau=tau, w=w)
                r = prior_metrics(qa, c["qt"])["pearson"]
                rs.append(r)
                beats["ms"] += r > prior_metrics(ms, c["qt"])["pearson"]
                beats["mc"] += r > prior_metrics(mc, c["qt"])["pearson"]
                beats["an"] += r > prior_metrics(an, c["qt"])["pearson"]
            grid.append({"tau": tau, "w": w, "mean_r": round(float(np.mean(rs)), 4),
                         "min_r": round(float(np.min(rs)), 4), "beats_ms": beats["ms"],
                         "beats_mc": beats["mc"], "beats_an": beats["an"]})
    # default per cell
    for name, c in cells.items():
        q = c["q"]; ms, mc, an = c["mean_sig"], c["mean_cs"], c["anchor"]
        qa, gated, rho = agme(q, ms, mc, q["acc_cs"])
        m = prior_metrics(qa, c["qt"])
        rows[name] = {"gated": gated, "rho_ms_cs": round(rho, 4),
                      "agme": {"r": round(m["pearson"], 4), "rho": round(m["spearman"], 4),
                               "tv": round(m["tv_norm"], 4), "mass": round(m["sum_q"], 3)},
                      "mean_sig": round(prior_metrics(ms, c["qt"])["pearson"], 4),
                      "mean_cs": round(prior_metrics(mc, c["qt"])["pearson"], 4),
                      "anchor": round(prior_metrics(an, c["qt"])["pearson"], 4)}
        print(f"{name:16s} gate={gated} rho={rho:.3f} agme={rows[name]['agme']['r']:.3f} "
              f"ms={rows[name]['mean_sig']:.3f} mc={rows[name]['mean_cs']:.3f} an={rows[name]['anchor']:.3f}", flush=True)
    # summary
    base = {n: max(rows[n]["mean_sig"], rows[n]["mean_cs"], rows[n]["anchor"]) for n in rows}
    rs = [rows[n]["agme"]["r"] for n in rows]
    summary = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
               "beats_best": int(sum(rows[n]["agme"]["r"] > base[n] + 1e-9 for n in rows)),
               "beats_ms": int(sum(rows[n]["agme"]["r"] > rows[n]["mean_sig"] for n in rows)),
               "beats_mc": int(sum(rows[n]["agme"]["r"] > rows[n]["mean_cs"] for n in rows)),
               "beats_anchor": int(sum(rows[n]["agme"]["r"] > rows[n]["anchor"] for n in rows))}
    # cluster bootstrap of r differences vs mean_sig, mean_cs, anchor
    diffs = {"ms": {}, "mc": {}, "an": {}}
    for name, c in cells.items():
        q = c["q"]; ms, mc, an = c["mean_sig"], c["mean_cs"], c["anchor"]
        qa, gated, rho = agme(q, ms, mc, q["acc_cs"])
        recs = c["recs"]; urec, ridx = np.unique(recs, return_inverse=True); R = len(urec); n = len(c["Yt"])
        M = np.zeros((R, n)); M[ridx, np.arange(n)] = 1.0
        Psc, Ptc, Pts, Pss, Ys = c["Psc"], c["Ptc"], c["Pts"], c["Pss"], c["Ys"]
        SP_ms = M @ Pts; SP_mc = M @ Ptc; SY = M @ c["Yt"]; nrec = M.sum(1)
        A = np.zeros((n, c["K"])); A[np.arange(n), np.argmax(Pts, 1)] = 1.0; SA = M @ A
        # per-recording target rate above 0.5 on clip-softmax
        I = (Ptc >= 0.5).astype(float); SI = M @ I
        # source TPR/FPR at 0.5 for ACC
        K = c["K"]; ps = c["ps"]
        tpr = np.zeros(K); fpr = np.zeros(K)
        for k in range(K):
            m1 = Ys[:, k] > 0.5
            if m1.sum() == 0 or (~m1).sum() == 0:
                tpr[k] = fpr[k] = 0.0
            else:
                tpr[k] = (Psc[m1, k] >= 0.5).mean(); fpr[k] = (Psc[~m1, k] >= 0.5).mean()
        rng = np.random.RandomState(13)
        C = rng.multinomial(R, np.ones(R) / R, size=B).astype(float)
        nb = C @ nrec
        msb = (C @ SP_ms) / nb[:, None]; mcb = (C @ SP_mc) / nb[:, None]; qtb = (C @ SY) / nb[:, None]
        ab = (C @ SA) / nb[:, None]; rb_rate = (C @ SI) / nb[:, None]
        sep = tpr - fpr
        accb = np.where(sep[None, :] < 0.05, ps[None, :], (rb_rate - fpr[None, :]) / np.maximum(sep[None, :], 1e-9))
        accb = np.clip(accb, EPS, 1 - EPS)
        qcsb = 0.5 * accb / accb.sum(1, keepdims=True) + 0.5 * mcb / mcb.sum(1, keepdims=True)
        if gated:
            qab = 0.5 * msb / msb.sum(1, keepdims=True) + 0.5 * qcsb
        else:
            qab = qcsb
        qab = np.clip(qab, EPS, 1 - EPS)
        rb = np.array([pearsonr(qab[i], qtb[i])[0] for i in range(B)])
        rms = np.array([pearsonr(msb[i], qtb[i])[0] for i in range(B)])
        rmc = np.array([pearsonr(mcb[i], qtb[i])[0] for i in range(B)])
        ran = np.array([pearsonr(ab[i], qtb[i])[0] for i in range(B)])
        for key, rbase in [("ms", rms), ("mc", rmc), ("an", ran)]:
            d = rb - rbase
            diffs[key][name] = {"ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                                "p_one_sided": round(float((d <= 0).mean()), 4)}
    for key in diffs:
        items = sorted(diffs[key].items(), key=lambda kv: kv[1]["p_one_sided"])
        m = len(items); run = 0.0; out = {}
        for i, (k, v) in enumerate(items):
            adj = min(1.0, max(run, (m - i) * v["p_one_sided"])); run = adj
            out[k] = {"ci": v["ci"], "p": v["p_one_sided"], "p_holm": round(adj, 4), "reject": bool(adj <= 0.05)}
        diffs[key] = out
    res = {"tau": 0.75, "w": 0.5, "B": B, "cells": rows, "summary": summary, "grid": grid,
           "bootstrap": diffs}
    json.dump(res, open(os.path.join(OUT, "e29_agme.json"), "w"), indent=1)
    print("\n=== summary ===", summary)
    print("grid:")
    for g in grid:
        print(g)
    for key in diffs:
        print(key, "reject", sum(v["reject"] for v in diffs[key].values()), "/16",
              {k: (v["ci"], v["p_holm"]) for k, v in diffs[key].items() if not v["reject"]})
    # markdown
    L = ["# E29 一致性门控均值集成（AGME）", "",
         f"默认 tau={0.75}, w={0.5}；q_cs=0.5*norm(ACC_cs)+0.5*norm(mean_cs)；若 Spearman(mean_sig,q_cs)>=tau 则 q=0.5*norm(mean_sig)+0.5*q_cs，否则 q=q_cs。", "",
         "| Cell | gated | rho(ms,qcs) | AGME r | mean_sig | mean_cs | anchor |", "|---|---|---|---|---|---|---|"]
    for n, r in rows.items():
        L.append(f"| {n} | {r['gated']} | {r['rho_ms_cs']} | {r['agme']['r']} | {r['mean_sig']} | {r['mean_cs']} | {r['anchor']} |")
    L += ["", f"Summary: {summary}", "", "| tau | w | mean r | min r | beats ms | beats mc | beats anchor |", "|---|---|---|---|---|---|---|"]
    for g in grid:
        L.append(f"| {g['tau']} | {g['w']} | {g['mean_r']} | {g['min_r']} | {g['beats_ms']} | {g['beats_mc']} | {g['beats_an']} |")
    for key, lab in [("ms", "mean_sig"), ("mc", "mean_cs"), ("an", "anchor")]:
        L += ["", f"## Bootstrap AGME − {lab} (r)"] + [f"- {k}: {v['ci']} p_holm {v['p_holm']} {'+' if v['reject'] else 'n.s.'}" for k, v in diffs[key].items()]
    open(os.path.join(OUT, "e29_agme.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()
