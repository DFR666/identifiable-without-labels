"""E33: partial identification under bounded exponential-tilt shift of class-conditional score densities."""
import gc, json, os
import numpy as np
from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid

def tilt_means(x, thetas):
    # x: source scores; returns mean of tilted distribution for each theta
    out = []
    for th in thetas:
        w = np.exp(np.clip(th * x, -50, 50)); out.append(float((x * w).sum() / max(w.sum(), 1e-12)))
    return np.array(out)

def main():
    res = {}
    etas = [0.5, 1.0, 2.0, 4.0]
    for ds in DS:
        d = load_logits(ds, "birdnet"); mask = d["mask"]
        Ps = apply_sigmoid(d["Ls"][:, mask].astype(np.float64)); Pt = apply_sigmoid(d["Lt"][:, mask].astype(np.float64))
        Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
        del d; gc.collect()
        qt = Yt.mean(0); m = Pt.mean(0); K = Ps.shape[1]
        valid = np.array([((Ys[:, k] > 0.5).sum() >= 5 and (Ys[:, k] <= 0.5).sum() >= 5) for k in range(K)])
        out = {}
        for eta in etas:
            th = np.linspace(-eta, eta, 21)
            L = np.zeros(K); U = np.ones(K)
            for k in range(K):
                if not valid[k]:
                    continue
                a = Ps[Ys[:, k] > 0.5, k]; b = Ps[Ys[:, k] <= 0.5, k]
                m1 = tilt_means(a, th); m0 = tilt_means(b, th)
                qs = []
                for i in range(len(th)):
                    for j in range(len(th)):
                        den = m1[i] - m0[j]
                        if den > 1e-4:
                            qs.append((m[k] - m0[j]) / den)
                if qs:
                    L[k] = max(0.0, min(qs)); U[k] = min(1.0, max(qs))
                    if L[k] > U[k]:
                        L[k], U[k] = 0.0, 1.0
            cov = float(np.mean((qt[valid] >= L[valid] - 1e-12) & (qt[valid] <= U[valid] + 1e-12)))
            w = (U - L)[valid]
            out[str(eta)] = {"coverage": round(cov, 4), "mean_width": round(float(w.mean()), 4),
                             "median_width": round(float(np.median(w)), 4),
                             "mass_interval": [round(float(L.sum()), 3), round(float(U.sum()), 3)],
                             "true_mass": round(float(qt.sum()), 3)}
        res[ds] = out
        print(ds, out, flush=True)
        del Ps, Pt, Ys, Yt; gc.collect()
    json.dump(res, open(os.path.join(OUT, "e33_tilt.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
