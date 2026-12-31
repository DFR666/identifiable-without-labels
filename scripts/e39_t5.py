"""E39: T5 - joint partial identification from marginal intervals.

T2 gives per-class intervals [q_L,k, q_U,k] under |mu1_t - mu1| <= delta, |mu0_t - mu0| <= delta.
T5 asks what these marginal intervals imply for *joint* functionals of the label vector
Y = (Y_1..Y_K): expected richness E[L] with L = sum_k Y_k, P(L >= 1), P(L >= 2), and pairwise
co-occurrence P(Y_i = 1, Y_j = 1).

Sharp bounds (given only the marginal intervals):
  E[L]            in [sum q_L, sum q_U]
  P(L >= 1)       in [max_k q_L,k, min(1, sum q_U)]
  P(L >= 2)       in [max(0, (sum q_L - 1)/(K - 1)), min(1, sum q_U / 2)]
  P(Y_i=Y_j=1)    in [max(0, q_L,i + q_L,j - 1), min(q_U,i, q_U,j)]
The first three follow from the LP over the count distribution p_0..p_K with sum p = 1 and
sum l p_l = S (S = sum q in [sum q_L, sum q_U]); the LP is solved here to confirm the closed
forms.  All are attained (sharp) by suitable couplings.

Evaluated on the eight BirdSet dataset x model cells at delta = 0.1 and 0.2.
Writes outputs/e39_t5.json / .md.
"""
import json
import os

import numpy as np
from scipy.optimize import linprog

from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid
from e13_theory import bounds_from_corners

EPS = 0.001


def mu_from(P, Y):
    K = Y.shape[1]
    m = P.mean(0)
    mu1 = np.array([P[Y[:, k] > 0.5, k].mean() if (Y[:, k] > 0.5).any() else 0.0 for k in range(K)])
    mu0 = np.array([P[Y[:, k] < 0.5, k].mean() if (Y[:, k] < 0.5).any() else 0.0 for k in range(K)])
    return m, mu1, mu0


def count_lp(K, S, t, maximize=True):
    """max/min P(L >= t) over distributions p_0..p_K with mean S."""
    c = np.zeros(K + 1)
    c[t:] = -1.0 if maximize else 1.0
    A_eq = np.vstack([np.ones(K + 1), np.arange(K + 1, dtype=float)])
    b_eq = np.array([1.0, S])
    r = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=[(0, 1)] * (K + 1), method="highs")
    if not r.success:
        return None
    return float(-r.fun if maximize else r.fun)


def bounds_joint(qL, qU, t):
    K = len(qL)
    lo = max(0.0, (qL.sum() - (t - 1)) / (K - (t - 1)))
    hi = min(1.0, qU.sum() / t)
    return lo, hi


def main():
    res = {"deltas": [0.1, 0.2], "cells": {}}
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode)
            mask = d["mask"]
            Lt = d["Lt"][:, mask].astype(np.float64)
            Yt = d["Yt"][:, mask].astype(np.float64)
            Pt = apply_sigmoid(Lt)
            K = Yt.shape[1]
            m, mu1, mu0 = mu_from(Pt, Yt)
            qt = Yt.mean(0)
            L = Yt.sum(1)
            true = {"richness": float(L.mean()), "p_ge1": float((L >= 1).mean()),
                    "p_ge2": float((L >= 2).mean())}
            # mean pairwise co-occurrence over all pairs with positive co-occurrence
            C = (Yt.T @ Yt) / len(Yt)
            iu = np.triu_indices(K, 1)
            true["pair_mean"] = float(C[iu].mean())
            cell = {"K": K, "true": true, "delta": {}}
            for delta in res["deltas"]:
                qL, qU = bounds_from_corners(m, mu1, mu0, delta, clip=False)
                lo_e = np.maximum(qL, 0.0)
                hi_e = np.minimum(qU, 1.0)
                out = {}
                # richness
                rlo, rhi = float(lo_e.sum()), float(hi_e.sum())
                out["richness"] = {"lo": rlo, "hi": rhi, "width": rhi - rlo,
                                   "cover": bool(rlo - 1e-9 <= true["richness"] <= rhi + 1e-9)}
                # P(L>=1)
                p1lo, p1hi = float(lo_e.max()), float(min(1.0, hi_e.sum()))
                out["p_ge1"] = {"lo": p1lo, "hi": p1hi, "width": p1hi - p1lo,
                                "cover": bool(p1lo - 1e-9 <= true["p_ge1"] <= p1hi + 1e-9)}
                # P(L>=2) closed form and LP check
                p2lo, p2hi = bounds_joint(lo_e, hi_e, 2)
                lp_lo = count_lp(K, float(lo_e.sum()), 2, maximize=False)
                lp_hi = count_lp(K, float(hi_e.sum()), 2, maximize=True)
                out["p_ge2"] = {"lo": p2lo, "hi": p2hi, "width": p2hi - p2lo,
                                "cover": bool(p2lo - 1e-9 <= true["p_ge2"] <= p2hi + 1e-9),
                                "lp_lo": lp_lo, "lp_hi": lp_hi}
                # pairwise co-occurrence
                plo = np.maximum(0.0, lo_e[:, None] + lo_e[None, :] - 1.0)
                phi = np.minimum(hi_e[:, None], hi_e[None, :])
                plo_u, phi_u = plo[iu], phi[iu]
                out["pair"] = {"mean_lo": float(plo_u.mean()), "mean_hi": float(phi_u.mean()),
                               "mean_width": float((phi_u - plo_u).mean()),
                               "cover_frac": float(np.mean((C[iu] >= plo_u - 1e-9) & (C[iu] <= phi_u + 1e-9))),
                               "frac_lower_zero": float(np.mean(plo_u <= 1e-12))}
                cell["delta"][str(delta)] = out
            res["cells"][f"{ds}/{mode}"] = cell
            print(f"{ds}/{mode}: true rich {true['richness']:.2f} p>=1 {true['p_ge1']:.3f} p>=2 {true['p_ge2']:.3f} "
                  f"| d=0.1 rich [{cell['delta']['0.1']['richness']['lo']:.2f},{cell['delta']['0.1']['richness']['hi']:.2f}] "
                  f"p>=1 [{cell['delta']['0.1']['p_ge1']['lo']:.2f},{cell['delta']['0.1']['p_ge1']['hi']:.2f}] "
                  f"pair cover {cell['delta']['0.1']['pair']['cover_frac']:.2f}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "e39_t5.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    L = ["# E39 T5 joint bounds\n",
         "| Cell | true richness | richness interval (d=0.1) | width | true P(L>=1) | interval | true P(L>=2) | interval | pair cover | pair width |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        t = c["true"]; o = c["delta"]["0.1"]
        L.append(f"| {k} | {t['richness']:.2f} | [{o['richness']['lo']:.2f}, {o['richness']['hi']:.2f}] | "
                 f"{o['richness']['width']:.2f} | {t['p_ge1']:.3f} | [{o['p_ge1']['lo']:.2f}, {o['p_ge1']['hi']:.2f}] | "
                 f"{t['p_ge2']:.3f} | [{o['p_ge2']['lo']:.2f}, {o['p_ge2']['hi']:.2f}] | "
                 f"{o['pair']['cover_frac']:.2f} | {o['pair']['mean_width']:.2f} |")
    with open(os.path.join(OUT, "e39_t5.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote e39_t5.json/.md")


if __name__ == "__main__":
    main()
