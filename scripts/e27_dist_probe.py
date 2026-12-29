"""E27 probe: distribution-matching estimators (CvM-BBSE, quantile matching) on 16 cells."""
import json
import os

import numpy as np

from e9_common import OUT
from e6_route1 import prior_metrics
from e25_estimator_probe import load_cells, norm


def cvm_bbse(Ps, Ys, Pt, grid_n=80, eps=0.001):
    K = Ys.shape[1]; q = np.zeros(K); ps = Ys.mean(0)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() < 3 or (~m1).sum() < 3:
            q[k] = ps[k]; continue
        a = Ps[m1, k]; b = Ps[~m1, k]; t = Pt[:, k]
        g = np.unique(np.quantile(np.concatenate([a, b, t]), np.linspace(0, 1, grid_n)))
        F1 = (a[None, :] <= g[:, None]).mean(1); F0 = (b[None, :] <= g[:, None]).mean(1)
        Ft = (t[None, :] <= g[:, None]).mean(1)
        d = F1 - F0; den = float((d * d).sum())
        q[k] = ps[k] if den < 1e-6 else float(((Ft - F0) * d).sum() / den)
    return np.clip(q, eps, 1 - eps)


def qmatch_bbse(Ps, Ys, Pt, qs=(0.25, 0.5, 0.75), eps=0.001):
    K = Ys.shape[1]; out = np.zeros((len(qs), K)); ps = Ys.mean(0)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() < 3 or (~m1).sum() < 3:
            out[:, k] = ps[k]; continue
        a = Ps[m1, k]; b = Ps[~m1, k]; t = Pt[:, k]
        for j, u in enumerate(qs):
            ft = np.quantile(t, u); f1 = (a <= ft).mean(); f0 = (b <= ft).mean()
            out[j, k] = ps[k] if abs(f1 - f0) < 0.05 else (u - f0) / (f1 - f0)
    return np.clip(out, eps, 1 - eps)


def main():
    cells = load_cells()
    rows = {}
    for name, c in cells.items():
        Pss, Psc, Pts, Ptc, Ys = c["Pss"], c["Psc"], c["Pts"], c["Ptc"], c["Ys"]
        q = c["q"]; ms, mc, an = c["mean_sig"], c["mean_cs"], c["anchor"]
        qcvm_sig = cvm_bbse(Pss, Ys, Pts); qcvm_cs = cvm_bbse(Psc, Ys, Ptc)
        qm_cs = qmatch_bbse(Psc, Ys, Ptc)
        E = {"mean_sig": ms, "mean_cs": mc, "anchor": an, "acc_cs": q["acc_cs"], "ta_cs": q["ta_cs"],
             "bbse_cs": q["bbse_cs"], "cvm_sig": qcvm_sig, "cvm_cs": qcvm_cs,
             "qm25_cs": qm_cs[0], "qm50_cs": qm_cs[1], "qm75_cs": qm_cs[2],
             "qm_mean_cs": qm_cs.mean(0)}
        E["ens_cvm_acc_cs"] = (norm(qcvm_cs) + norm(q["acc_cs"])) / 2
        E["ens_cvm_mean_cs"] = (norm(qcvm_cs) + norm(mc)) / 2
        E["ens_cvm_acc_mean"] = (norm(qcvm_cs) + norm(q["acc_cs"]) + norm(mc)) / 3
        E["ens_qm_acc_cs"] = (norm(qm_cs.mean(0)) + norm(q["acc_cs"])) / 2
        E["ens_3_cs"] = (norm(q["acc_cs"]) + norm(q["bbse_cs"]) + norm(mc)) / 3
        rows[name] = {k: round(prior_metrics(v, c["qt"])["pearson"], 4) for k, v in E.items()}
        print(name, {k: rows[name][k] for k in ["mean_sig", "mean_cs", "anchor", "acc_cs", "bbse_cs", "cvm_sig", "cvm_cs", "qm_mean_cs", "ens_cvm_acc_cs", "ens_cvm_acc_mean", "ens_3_cs"]}, flush=True)
    keys = list(next(iter(rows.values())).keys())
    base = {n: max(rows[n]["mean_sig"], rows[n]["mean_cs"], rows[n]["anchor"]) for n in rows}
    summ = {}
    for k in keys:
        rs = [rows[n][k] for n in rows]
        summ[k] = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
                   "beats_best": int(sum(rows[n][k] > base[n] + 1e-9 for n in rows)),
                   "beats_msig": int(sum(rows[n][k] > rows[n]["mean_sig"] for n in rows)),
                   "beats_mcs": int(sum(rows[n][k] > rows[n]["mean_cs"] for n in rows)),
                   "beats_anchor": int(sum(rows[n][k] > rows[n]["anchor"] for n in rows))}
    json.dump({"rows": rows, "summary": summ}, open(os.path.join(OUT, "e27_dist_probe.json"), "w"), indent=1)
    print("\n=== summary ===")
    for k, v in sorted(summ.items(), key=lambda kv: -kv[1]["mean_r"]):
        print(k, v)


if __name__ == "__main__":
    main()
