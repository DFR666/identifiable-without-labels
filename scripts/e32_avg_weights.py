"""E32: weight sensitivity of the protocol average and paired bootstrap of r (average vs clip-softmax BBSE)."""
import json
import os

import numpy as np
from scipy.stats import pearsonr

from e9_common import OUT
from e6_route1 import prior_metrics, pmt_thresholds
from e25_estimator_probe import load_cells, norm
from e23_protocol_robust import select_avg, select_anchor
from e17_ceb_eval import f1s

EPS = 0.001
B = 1000


def pmt_macro(P, Y, q):
    thr = pmt_thresholds(P, np.clip(q, EPS, 1 - EPS))
    return f1s((P >= thr[None, :]).astype(int), Y)[0]


def params(Ps, Ys, Pt):
    K = Ys.shape[1]; ps = Ys.mean(0); mu1 = np.zeros(K); mu0 = np.zeros(K)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            mu1[k] = mu0[k] = ps[k]
        else:
            mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean()
    sep = mu1 - mu0
    q = np.where(sep < 0.05, ps, (Pt.mean(0) - mu0) / np.maximum(sep, 1e-9))
    return np.clip(q, EPS, 1 - EPS), mu1, mu0, sep


def main():
    cells = load_cells()
    rows = {}; boot = {}
    W = {"eq": (1/3, 1/3, 1/3), "442": (0.4, 0.4, 0.2), "550": (0.5, 0.5, 0.0), "225": (0.25, 0.25, 0.5)}
    for name, c in cells.items():
        Pss, Psc, Pts, Ptc, Ys = c["Pss"], c["Psc"], c["Pts"], c["Ptc"], c["Ys"]
        qs, mu1s, mu0s, seps = params(Pss, Ys, Pts)
        qc, mu1c, mu0c, sepc = params(Psc, Ys, Ptc)
        an = c["anchor"]; qt = c["qt"]
        acc = json.load(open(os.path.join(OUT, "e23_protocol_robust.json")))["cells"]
        accepted = acc[name]["accepted"] if name in acc else (["clip_softmax"] if name == "WUS/perch" else [])
        row = {"anchor_rule_r": round(prior_metrics(qc, qt)["pearson"], 4),
               "anchor_rule_pmt": round(pmt_macro(Ptc, c["Yt"], qc), 4)}
        for wn, (a, b, d) in W.items():
            if len(accepted) == 2:
                q = np.clip(a * qs + b * qc + d * an, EPS, 1 - EPS)
            elif accepted == ["sigmoid"]:
                q = qs
            else:
                q = qc
            m = prior_metrics(q, qt)
            row[wn] = {"r": round(m["pearson"], 4), "tv": round(m["tv_norm"], 4),
                       "pmt": round(pmt_macro(Ptc, c["Yt"], q), 4)}
        rows[name] = row
        # bootstrap r difference equal-avg minus clip-softmax BBSE (anchor rule)
        recs = c["recs"]; urec, ridx = np.unique(recs, return_inverse=True); R = len(urec); n = len(c["Yt"])
        M = np.zeros((R, n)); M[ridx, np.arange(n)] = 1.0
        SPs = M @ Pts; SPc = M @ Ptc; SY = M @ c["Yt"]; nrec = M.sum(1)
        A = np.zeros((n, c["K"])); A[np.arange(n), np.argmax(Pts, 1)] = 1.0; SA = M @ A
        rng = np.random.RandomState(17); C = rng.multinomial(R, np.ones(R) / R, size=B).astype(float)
        nb = C @ nrec
        msb = (C @ SPs) / nb[:, None]; mcb = (C @ SPc) / nb[:, None]; qtb = (C @ SY) / nb[:, None]
        ab = (C @ SA) / nb[:, None]; ps = c["ps"]
        qsb = np.clip(np.where(seps[None, :] < 0.05, ps[None, :], (msb - mu0s[None, :]) / np.maximum(seps[None, :], 1e-9)), EPS, 1 - EPS)
        qcb = np.clip(np.where(sepc[None, :] < 0.05, ps[None, :], (mcb - mu0c[None, :]) / np.maximum(sepc[None, :], 1e-9)), EPS, 1 - EPS)
        if len(accepted) == 2:
            qab = np.clip((qsb + qcb + ab) / 3.0, EPS, 1 - EPS)
        elif accepted == ["sigmoid"]:
            qab = qsb
        else:
            qab = qcb
        rb = np.array([pearsonr(qab[i], qtb[i])[0] for i in range(B)])
        rcb = np.array([pearsonr(qcb[i], qtb[i])[0] for i in range(B)])
        d = rb - rcb
        boot[name] = {"ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                      "p_one_sided": round(float((d <= 0).mean()), 4)}
    keys = list(W)
    summ = {}
    for wn in keys:
        rs = [rows[n][wn]["r"] for n in rows]; pm = [rows[n][wn]["pmt"] for n in rows]; tvs = [rows[n][wn]["tv"] for n in rows]
        summ[wn] = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
                    "mean_tv": round(float(np.mean(tvs)), 4), "mean_pmt": round(float(np.mean(pm)), 4),
                    "beats_cs": int(sum(rows[n][wn]["r"] > rows[n]["anchor_rule_r"] for n in rows))}
    ar = [rows[n]["anchor_rule_r"] for n in rows]; ap = [rows[n]["anchor_rule_pmt"] for n in rows]
    summ["anchor_rule"] = {"mean_r": round(float(np.mean(ar)), 4), "min_r": round(float(np.min(ar)), 4),
                           "mean_pmt": round(float(np.mean(ap)), 4)}
    # Holm over 16 for eq - cs
    items = sorted(boot.items(), key=lambda kv: kv[1]["p_one_sided"]); m = len(items); run = 0.0; holm = {}
    for i, (k, v) in enumerate(items):
        adj = min(1.0, max(run, (m - i) * v["p_one_sided"])); run = adj
        holm[k] = {"ci": v["ci"], "p": v["p_one_sided"], "p_holm": round(adj, 4), "reject": bool(adj <= 0.05)}
    res = {"cells": rows, "summary": summ, "bootstrap_eq_minus_cs": holm}
    json.dump(res, open(os.path.join(OUT, "e32_avg_weights.json"), "w"), indent=1)
    print("summary:", json.dumps(summ, indent=1))
    print("holm reject:", sum(v["reject"] for v in holm.values()), "/16")
    for k, v in holm.items():
        print(k, v)


if __name__ == "__main__":
    main()
