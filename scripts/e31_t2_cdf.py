"""E31: tightened partial identification under a CDF-shift (Kolmogorov) bound.

Assumption: for every threshold t, |F1_t(t) - F1_s(t)| <= delta and |F0_t(t) - F0_s(t)| <= delta.
For each threshold the tail rate r_t = q (1-F1_t) + (1-q)(1-F0_t) bounds q over the rectangle of
allowed tail probabilities; intersecting over thresholds gives a valid (conservative) interval.
Compares coverage/width with the mean-shift interval T2 on BirdNET sigmoid scores.
"""
import gc
import json
import os

import numpy as np

from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid


def cdf_interval(Ps, Ys, Pt, delta, ngrid=60, eps=0.01):
    K = Ys.shape[1]
    L = np.zeros(K); U = np.ones(K)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() < 5 or (~m1).sum() < 5:
            continue
        a = Ps[m1, k]; b = Ps[~m1, k]; t = Pt[:, k]
        g = np.unique(np.quantile(t, np.linspace(0.05, 0.95, ngrid)))
        F1s = (a[None, :] <= g[:, None]).mean(1); F0s = (b[None, :] <= g[:, None]).mean(1)
        rt = (t[None, :] >= g[:, None]).mean(1)
        lo_t = np.zeros(len(g)); hi_t = np.ones(len(g))
        for i in range(len(g)):
            a1l = max(0.0, 1 - F1s[i] - delta); a1h = min(1.0, 1 - F1s[i] + delta)
            a0l = max(0.0, 1 - F0s[i] - delta); a0h = min(1.0, 1 - F0s[i] + delta)
            vals = []
            for a1 in (a1l, a1h):
                for a0 in (a0l, a0h):
                    if a1 - a0 > 1e-6:
                        vals.append((rt[i] - a0) / (a1 - a0))
            if vals:
                lo_t[i] = max(0.0, min(vals)); hi_t[i] = min(1.0, max(vals))
        L[k] = max(0.0, lo_t.max()); U[k] = min(1.0, hi_t.min())
        if L[k] > U[k]:
            L[k], U[k] = 0.0, 1.0
    return L, U


def main():
    res = {}
    for ds in DS:
        d = load_logits(ds, "birdnet"); mask = d["mask"]
        Ps = apply_sigmoid(d["Ls"][:, mask].astype(np.float64)); Pt = apply_sigmoid(d["Lt"][:, mask].astype(np.float64))
        Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
        del d; gc.collect()
        qt = Yt.mean(0); valid = np.array([((Ys[:, k] > 0.5).sum() >= 5 and (Ys[:, k] <= 0.5).sum() >= 5) for k in range(Ys.shape[1])])
        out = {}
        for delta in [0.05, 0.10, 0.15, 0.20]:
            L, U = cdf_interval(Ps, Ys, Pt, delta)
            cov = float(np.mean((qt[valid] >= L[valid] - 1e-12) & (qt[valid] <= U[valid] + 1e-12)))
            width = float(np.mean((U - L)[valid]))
            out[str(delta)] = {"coverage": round(cov, 4), "mean_width": round(width, 4),
                               "median_width": round(float(np.median((U - L)[valid])), 4),
                               "mass_interval": [round(float(L.sum()), 3), round(float(U.sum()), 3)],
                               "true_mass": round(float(qt.sum()), 3)}
        res[ds] = out
        print(ds, out, flush=True)
        del Ps, Pt, Ys, Yt; gc.collect()
    json.dump(res, open(os.path.join(OUT, "e31_t2_cdf.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
