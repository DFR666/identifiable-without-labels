"""E46: repairing AGME for softmax-head models (threshold-free ACC).

On BirdMAE-XCL (9,736-way softmax) clip-softmax probabilities are O(1/K) and never reach 0.5, so
ACC at the fixed threshold 0.5 collapses and AGME with it.  This script replaces the fixed
threshold by a source-prevalence-matched quantile threshold:
    t_k = quantile_{1 - p_k}(P_s,k)   (p_k = source prevalence of class k)
    TPR_k = P_s(P_k >= t_k | Y_k = 1), FPR_k = P_s(P_k >= t_k | Y_k = 0), r_k = P_t(P_k >= t_k)
    q_k = (r_k - FPR_k) / (TPR_k - FPR_k),  fallback p_k when TPR - FPR < 0.05
("quantile ACC", ACC-q), which is invariant to the scale of the scores.  AGME is then rebuilt
with ACC-q in place of ACC at 0.5 and evaluated on the 16 protocol cells plus the three
BirdMAE-XCL cells (CEB, WUS, Kenya).

Writes outputs/e46_agme_repair.json / .md.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics
from e25_estimator_probe import load_cells
from e29_agme import agme, normv
from e20_wus_scores import labels_for_file

EPS = 0.001


def acc_quantile(Ps, Ys, Pt, cap=None, floor=None):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    q = np.zeros(K)
    for k in range(K):
        pk = ps[k]
        if pk <= 1e-6 or pk >= 1 - 1e-6:
            q[k] = pk
            continue
        t = float(np.quantile(Ps[:, k], 1.0 - pk))
        if cap is not None:
            t = min(t, cap)
        if floor is not None:
            t = max(t, floor)
        pos = Ys[:, k] > 0.5
        tpr = float((Ps[pos, k] >= t).mean()) if pos.any() else 0.0
        fpr = float((Ps[~pos, k] >= t).mean()) if (~pos).any() else 0.0
        r = float((Pt[:, k] >= t).mean())
        q[k] = (r - fpr) / (tpr - fpr) if (tpr - fpr) > 0.05 else pk
    return np.clip(q, EPS, 1 - EPS)


def agme_variants(ms, mc, acc_old, acc_q, qt, tau=0.75, w=0.5):
    out = {}
    qa, g, rho = agme({"acc_cs": acc_old}, ms, mc, acc_old, tau=tau, w=w)
    out["agme_orig"] = qa
    q_cs = 0.5 * normv(acc_q) + 0.5 * normv(mc)
    rho2 = float(spearmanr(ms, q_cs)[0]) if np.std(ms) > 0 and np.std(q_cs) > 0 else 0.0
    out["agme_accq"] = normv(w * normv(ms) + (1 - w) * q_cs) if rho2 >= tau else normv(q_cs)
    out["agme_accq_nogate"] = normv(q_cs)
    out["acc_q"] = acc_q
    return out, rho2


def birdmae_cells():
    cells = {}
    z = np.load(os.path.join(OUT, "e42_ceb_birdmae.npz"), allow_pickle=True)
    cells["CEB/birdmae"] = (z["bm_s"].astype(float), z["bm_t"].astype(float), z["Ys"].astype(float), z["Yt"].astype(float))
    z = np.load(os.path.join(OUT, "e42_wus_birdmae.npz"), allow_pickle=True)
    files = [str(f) for f in z["files"]]; counts = z["counts"]; X = z["logits"].astype(float)
    codes = [str(c) for c in z["species"]]
    ann = pd.read_csv(os.path.join(os.path.dirname(OUT), "data", "wus", "annotations.csv"))
    Y = np.vstack([labels_for_file(ann, f, codes)[:int(c)] for f, c in zip(files, counts)])
    hour = np.array([int(f.split("_")[3][:2]) for f in files]); morn = hour < 12
    rm = np.concatenate([np.arange(sum(counts[:i]), sum(counts[:i + 1])) for i, m in enumerate(morn) if m])
    re = np.concatenate([np.arange(sum(counts[:i]), sum(counts[:i + 1])) for i, m in enumerate(morn) if not m])
    Ys, Yt = Y[rm], Y[re]; keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
    cells["WUS/birdmae"] = (X[rm][:, keep], X[re][:, keep], Ys[:, keep], Yt[:, keep])
    z = np.load(os.path.join(OUT, "e42_kenya_birdmae.npz"), allow_pickle=True)
    z34 = np.load(os.path.join(OUT, "e34_kenya_scores.npz"), allow_pickle=True)
    c34 = [str(c) for c in z34["codes"]]; kept = [str(c) for c in z["species"]]
    Y = z34["Ys"].astype(float)[:, [c34.index(c) for c in kept]]
    X = z["logits"].astype(float); cut = int(sum(z["counts"][:15]))
    Ys, Yt = Y[:cut], Y[cut:]; keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
    cells["Kenya/birdmae"] = (X[:cut][:, keep], X[cut:][:, keep], Ys[:, keep], Yt[:, keep])
    # Kenya with the three original backbones (BirdNET, Perch, BirdNET+)
    Yall = z34["Ys"].astype(float)
    for key, nm in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus")]:
        X = z34[f"{key}_s"].astype(float)
        Ys, Yt = Yall[:cut], Yall[cut:]; keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
        cells[f"Kenya/{nm}"] = (X[:cut][:, keep], X[cut:][:, keep], Ys[:, keep], Yt[:, keep])
    return cells


def main():
    cells = load_cells()
    extra = birdmae_cells()
    res = {"cells": {}}
    rows = []
    for name, c in cells.items():
        Ls = None
        Pss, Pts, Psc, Ptc = c["Pss"], c["Pts"], c["Psc"], c["Ptc"]
        Ys, qt = c["Ys"], c["qt"]
        ms, mc, an = c["mean_sig"], c["mean_cs"], c["anchor"]
        acc_old = c["q"]["acc_cs"]
        acc_q = acc_quantile(Psc, Ys, Ptc)
        acc_min = acc_quantile(Psc, Ys, Ptc, cap=0.5)
        acc_max = acc_quantile(Psc, Ys, Ptc, floor=0.5)
        var, rho = agme_variants(ms, mc, acc_old, acc_q, qt)
        r = lambda v: round(float(prior_metrics(v, qt)["pearson"]), 4)
        row = {"rho": round(rho, 3), "agme_orig": r(var["agme_orig"]), "agme_accq": r(var["agme_accq"]),
               "agme_accq_nogate": r(var["agme_accq_nogate"]), "acc_old_r": r(acc_old), "acc_q_r": r(acc_q),
               "agme_min": r(agme({"acc_cs": acc_min}, ms, mc, acc_min)[0]),
               "agme_max": r(agme({"acc_cs": acc_max}, ms, mc, acc_max)[0]),
               "ms": r(ms), "mc": r(mc), "an": r(an)}
        res["cells"][name] = row; rows.append(row)
        print(name, row, flush=True)
    for name, (Ls, Lt, Ys, Yt) in extra.items():
        if name == "Kenya/birdnetplus":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
        Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
        ms, mc = Pts.mean(0), Ptc.mean(0)
        an = np.bincount(Pts.argmax(1), minlength=Ys.shape[1]) / len(Pts)
        qt = Yt.mean(0)
        from e18_baselines import acc as acc_fn
        acc_old = acc_fn(Psc, Ys, Ptc)
        acc_q = acc_quantile(Psc, Ys, Ptc)
        acc_min = acc_quantile(Psc, Ys, Ptc, cap=0.5)
        acc_max = acc_quantile(Psc, Ys, Ptc, floor=0.5)
        var, rho = agme_variants(ms, mc, acc_old, acc_q, qt)
        r = lambda v: round(float(prior_metrics(v, qt)["pearson"]), 4)
        row = {"rho": round(rho, 3), "agme_orig": r(var["agme_orig"]), "agme_accq": r(var["agme_accq"]),
               "agme_accq_nogate": r(var["agme_accq_nogate"]), "acc_old_r": r(acc_old), "acc_q_r": r(acc_q),
               "agme_min": r(agme({"acc_cs": acc_min}, ms, mc, acc_min)[0]),
               "agme_max": r(agme({"acc_cs": acc_max}, ms, mc, acc_max)[0]),
               "ms": r(ms), "mc": r(mc), "an": r(an)}
        res["cells"][name] = row; rows.append(row)
        print(name, row, flush=True)

    summary = {}
    for k in ["agme_orig", "agme_accq", "agme_min", "agme_max", "ms", "mc", "an"]:
        vals = [x[k] for x in rows]
        summary[k] = {"mean": round(float(np.mean(vals)), 4), "min": round(float(np.min(vals)), 4),
                      "beats_ms": int(sum(x[k] > x["ms"] for x in rows)),
                      "beats_mc": int(sum(x[k] > x["mc"] for x in rows)),
                      "beats_an": int(sum(x[k] > x["an"] for x in rows))}
    res["summary"] = summary
    print(json.dumps(summary, indent=1))
    with open(os.path.join(OUT, "e46_agme_repair.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E46 AGME repair (quantile ACC)\n", "| Cell | rho | AGME orig | AGME accq | AGME min | AGME max | acc 0.5 | acc q | ms | mc | anchor |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in res["cells"].items():
        lines.append(f"| {n} | {v['rho']} | {v['agme_orig']} | {v['agme_accq']} | {v['agme_min']} | {v['agme_max']} | {v['acc_old_r']} | {v['acc_q_r']} | {v['ms']} | {v['mc']} | {v['an']} |")
    with open(os.path.join(OUT, "e46_agme_repair.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
