"""E58: order-statistic (anchor) estimators under monotone score distortion: theory check and a
condition-number selector for top-1 confusion deconvolution.

Proposition 5 (stated in the manuscript):
  (i) Within-clip strictly increasing score maps leave the within-clip ordering unchanged, so
      order-statistic estimators (anchor, top-m) are invariant, whereas magnitude-based estimators
      (mean score, threshold counts) can be driven to arbitrary values (worst-case TV risk 1).
  (ii) Under stability of the top-1 conditional distribution, a = C q with C[k, j] = P_S(argmax=k |
       Y=j); if C is nonsingular, q = C^{-1} a and TV(q_hat, q) <= (sqrt(K)/2) ||C^{-1}||_2 ||a_hat - a||_2,
       with a matching lower bound scaling with ||C^{-1}||_2; deconvolution is therefore stable only
       when C is well conditioned.
  (iii) Selector: use the non-negative deconvolution when kappa(C) is below a threshold and the
        anchor otherwise.

The script evaluates anchor, NNLS deconvolution, pinv deconvolution and the selector on all 30
cells (22 protocol cells + ENA/WGH x 4 backbones) and checks the finite-sample bound for pinv.
Writes outputs/e58_anchor_theory.json / .md.
"""
import json
import os

import numpy as np
from scipy.optimize import nnls
from scipy.stats import pearsonr

from e9_common import OUT
from e25_estimator_probe import load_cells, make_cell
from e46_agme_repair import birdmae_cells

THRESH = [2, 3, 5, 10, 20]


def stats(q, qt):
    if q.std() == 0 or qt.std() == 0:
        return 0.0, 1.0
    return float(pearsonr(q, qt)[0]), float(0.5 * np.abs(q / max(q.sum(), 1e-12) - qt / max(qt.sum(), 1e-12)).sum())


def main():
    cells = {}
    for k, c in load_cells().items():
        cells[k] = c
    for k, (Ls, Lt, Ys, Yt) in birdmae_cells().items():
        if k == "Kenya/birdnetplus":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        cells[k] = make_cell(Ls.astype(float), Lt.astype(float), Ys.astype(float), Yt.astype(float))
    for ds, coll in [("ena", "ENA"), ("wgh", "WGH")]:
        z = np.load(os.path.join(OUT, f"e53_{ds}_scores.npz"), allow_pickle=True)
        names = [str(s) for s in z["species"]]
        mask = z["bm_mapped"].astype(bool) if "bm_mapped" in z else np.ones(len(names), bool)
        ct = z["counts_tgt"].astype(int); recs = np.repeat(np.arange(len(ct)), ct)
        for key, nm in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus"), ("bm", "birdmae")]:
            if f"{key}_s" not in z:
                continue
            m = mask if key == "bm" else np.ones(len(names), bool)
            Ls = z[f"{key}_s"].astype(float)[:, m]; Lt = z[f"{key}_t"].astype(float)[:, m]
            if key == "bp":
                Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
                Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
            cells[f"{coll}/{nm}"] = make_cell(Ls, Lt, z["Ys"].astype(float)[:, m], z["Yt"].astype(float)[:, m], recs)
    res = {"thresholds": THRESH, "cells": {}}
    for name, c in cells.items():
        Pss, Pts, Ys, Yt, K, qt = c["Pss"], c["Pts"], c["Ys"], c["Yt"], c["K"], c["qt"]
        as_ = Pss.argmax(1); at = Pts.argmax(1)
        C = np.zeros((K, K))
        for j in range(K):
            m = Ys[:, j] > 0.5
            if m.sum() > 0:
                C[:, j] = np.bincount(as_[m], minlength=K) / m.sum()
        a = np.bincount(at, minlength=K) / len(at)
        sv = np.linalg.svd(C, compute_uv=False)
        cond = float(sv[0] / max(sv[-1], 1e-12))
        q_nnls, _ = nnls(C, a)
        q_pinv = np.linalg.pinv(C) @ a
        ra, ta = stats(a, qt); rn, tn = stats(q_nnls, qt); rp, tp = stats(q_pinv, qt)
        row = {"K": K, "cond": round(cond, 2), "anchor_r": round(ra, 4), "anchor_tv": round(ta, 4),
               "deconv_nnls_r": round(rn, 4), "deconv_nnls_tv": round(tn, 4),
               "deconv_pinv_r": round(rp, 4), "deconv_pinv_tv": round(tp, 4),
               "selector": {}}
        # finite-sample bound check for pinv: ||q_hat - q||_2 <= ||C^{-1}||_2 ||a - C q||_2
        q_true = qt / max(qt.sum(), 1e-12)
        lhs = float(np.linalg.norm(q_pinv - q_true))
        rhs = float(sv[0] / max(sv[-1], 1e-12) * np.linalg.norm(a - C @ q_true))
        row["bound_lhs"] = round(lhs, 4); row["bound_rhs"] = round(rhs, 4); row["bound_holds"] = bool(lhs <= rhs + 1e-9)
        for th in THRESH:
            sel = q_nnls if cond <= th else a
            rs, ts = stats(sel, qt)
            row["selector"][str(th)] = {"r": round(rs, 4), "tv": round(ts, 4), "used": "deconv" if cond <= th else "anchor"}
        res["cells"][name] = row
        print(name, row["cond"], row["anchor_r"], row["deconv_nnls_r"], row["selector"]["5"]["r"], flush=True)
    # summaries
    names = list(res["cells"])
    res["summary"] = {
        "anchor_mean_r": round(float(np.mean([res["cells"][k]["anchor_r"] for k in names])), 4),
        "deconv_nnls_mean_r": round(float(np.mean([res["cells"][k]["deconv_nnls_r"] for k in names])), 4),
        "deconv_pinv_mean_r": round(float(np.mean([res["cells"][k]["deconv_pinv_r"] for k in names])), 4),
        "bound_holds": sum(res["cells"][k]["bound_holds"] for k in names),
        "n_cells": len(names),
        "selector_mean_r": {str(th): round(float(np.mean([res["cells"][k]["selector"][str(th)]["r"] for k in names])), 4) for th in THRESH},
        "selector_n_deconv": {str(th): int(sum(res["cells"][k]["selector"][str(th)]["used"] == "deconv" for k in names)) for th in THRESH},
        "deconv_beats_anchor": int(sum(res["cells"][k]["deconv_nnls_r"] > res["cells"][k]["anchor_r"] for k in names)),
    }
    json.dump(res, open(os.path.join(OUT, "e58_anchor_theory.json"), "w"), indent=1)
    L = ["# E58 order-statistic anchor: condition-number selector and bound check", "",
         f"Cells: {len(names)}. Anchor mean r {res['summary']['anchor_mean_r']}; NNLS deconvolution {res['summary']['deconv_nnls_mean_r']}; pinv {res['summary']['deconv_pinv_mean_r']}; deconvolution beats anchor in {res['summary']['deconv_beats_anchor']}/{len(names)} cells; bound holds in {res['summary']['bound_holds']}/{len(names)} cells.", "",
         "| Selector threshold kappa(C) | mean r | cells using deconvolution |", "|---|---|---|"]
    for th in THRESH:
        L.append(f"| {th} | {res['summary']['selector_mean_r'][str(th)]} | {res['summary']['selector_n_deconv'][str(th)]} |")
    L += ["", "| Cell | K | cond(C) | anchor r | deconv NNLS r | deconv pinv r | selector(5) r |", "|---|---|---|---|---|---|---|"]
    for k in names:
        c = res["cells"][k]
        L.append(f"| {k} | {c['K']} | {c['cond']} | {c['anchor_r']} | {c['deconv_nnls_r']} | {c['deconv_pinv_r']} | {c['selector']['5']['r']} |")
    open(os.path.join(OUT, "e58_anchor_theory.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("saved e58", res["summary"], flush=True)


if __name__ == "__main__":
    main()
