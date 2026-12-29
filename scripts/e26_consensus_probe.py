"""E26 probe 2: consensus/agreement-weighted ensembles and gate-adaptive estimators."""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

from e9_common import OUT
from e6_route1 import prior_metrics
from e25_estimator_probe import load_cells, norm, rankvec


def gate_accept(Pss, Psc, Ys, Pts, Ptc):
    def g(Ps, Pt):
        K = Ys.shape[1]
        neg = float(np.mean([Ps[Ys[:, k] < 0.5, k].mean() for k in range(K) if (Ys[:, k] < 0.5).sum() > 0]))
        tpred = float((Pt >= 0.5).sum(1).mean()); s_true = float(Ys.sum(1).mean())
        return bool(neg <= 0.1 and (tpred / max(s_true, 1e-9)) <= 2.0)
    return g(Pss, Pts), g(Psc, Ptc)


def main():
    cells = load_cells()
    rows = {}
    for name, c in cells.items():
        ms, mc, an = c["mean_sig"], c["mean_cs"], c["anchor"]
        q = c["q"]
        # gate from source/target probabilities is not stored in e25 cells; use e23 accepted lists instead
        acc = json.load(open(os.path.join(OUT, "e23_protocol_robust.json")))["cells"]
        key = name
        accepted = acc[key]["accepted"] if key in acc else (["clip_softmax"] if name == "WUS/perch" else [])
        E = {"mean_sig": ms, "mean_cs": mc, "anchor": an, "acc_cs": q["acc_cs"], "acc_sig": q["acc_sig"],
             "bbse_cs": q["bbse_cs"], "bbse_sig": q["bbse_sig"], "ta_cs": q["ta_cs"]}
        # consensus weights over a candidate pool (Spearman agreement with the other pool members)
        def consensus(pool, power=1.0, topk=None):
            X = [norm(E[k]) for k in pool]
            M = np.array([[spearmanr(X[i], X[j])[0] for j in range(len(pool))] for i in range(len(pool))])
            s = (M.sum(1) - 1.0) / (len(pool) - 1)
            if topk:
                keep = np.argsort(-s)[:topk]
                w = np.zeros_like(s); w[keep] = np.maximum(s[keep], 0) ** power
            else:
                w = np.maximum(s, 0) ** power
            if w.sum() <= 0:
                w = np.ones(len(pool))
            w = w / w.sum()
            return sum(wi * xi for wi, xi in zip(w, X)), s
        pools = {
            "cons_all": ["mean_sig", "mean_cs", "anchor", "acc_cs", "acc_sig", "bbse_cs", "ta_cs"],
            "cons_core": ["mean_sig", "mean_cs", "anchor", "acc_cs", "ta_cs"],
            "cons_cs": ["mean_cs", "anchor", "acc_cs", "bbse_cs", "ta_cs"],
            "cons_mean_acc": ["mean_sig", "mean_cs", "acc_cs", "acc_sig"],
        }
        out = {}
        for pn, pool in pools.items():
            for power in [1.0, 2.0]:
                qc, s = consensus(pool, power)
                out[f"{pn}_p{int(power)}"] = qc
            qt, s = consensus(pool, 1.0, topk=3)
            out[f"{pn}_top3"] = qt
        # medoid of core pool
        pool = ["mean_sig", "mean_cs", "anchor", "acc_cs", "ta_cs"]
        X = [norm(E[k]) for k in pool]
        M = np.array([[spearmanr(X[i], X[j])[0] for j in range(len(pool))] for i in range(len(pool))])
        med = pool[int(np.argmax((M.sum(1) - 1.0) / (len(pool) - 1)))]
        out["medoid_core"] = E[med]
        # gate-adaptive consensus: accepted sigmoid -> sigmoid-leaning pool, else clip-softmax-leaning
        if "sigmoid" in accepted and "clip_softmax" in accepted:
            pool_g = ["mean_sig", "mean_cs", "acc_cs", "acc_sig", "ta_cs", "anchor"]
        elif "sigmoid" in accepted:
            pool_g = ["mean_sig", "acc_sig", "anchor"]
        else:
            pool_g = ["mean_cs", "acc_cs", "bbse_cs", "ta_cs", "anchor"]
        qg, _ = consensus(pool_g, 1.0)
        out["gate_cons"] = qg
        # simple ensembles
        out["acc_mean_cs"] = 0.5 * norm(q["acc_cs"]) + 0.5 * norm(mc)
        out["acc_mean_sig"] = 0.5 * norm(q["acc_cs"]) + 0.5 * norm(ms)
        out["acc_mean_anchor"] = (norm(q["acc_cs"]) + norm(mc) + norm(an)) / 3.0
        out["acc_ta_mean"] = (norm(q["acc_cs"]) + norm(q["ta_cs"]) + norm(mc)) / 3.0
        row = {"accepted": accepted, "medoid": med, "best_single": max([(k, prior_metrics(v, c["qt"])["pearson"]) for k, v in E.items()], key=lambda kv: kv[1])[0]}
        for k, v in out.items():
            m = prior_metrics(v, c["qt"])
            row[k] = {"r": round(m["pearson"], 4), "rho": round(m["spearman"], 4), "tv": round(m["tv_norm"], 4)}
        rows[name] = row
        print(name, "best", row["best_single"], {k: round(row[k]["r"], 3) for k in ["cons_all_p1", "cons_core_p1", "cons_cs_p1", "cons_mean_acc_p1", "medoid_core", "gate_cons", "acc_mean_cs"]}, flush=True)
    keys = [k for k in rows[next(iter(rows))] if k not in ("accepted", "medoid", "best_single")]
    base = {n: max(rows[n]["mean_sig"]["r"], rows[n]["mean_cs"]["r"], rows[n]["anchor"]["r"]) for n in rows}
    summ = {}
    for k in keys:
        rs = [rows[n][k]["r"] for n in rows]; rhos = [rows[n][k]["rho"] for n in rows]
        summ[k] = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
                   "mean_rho": round(float(np.mean(rhos)), 4),
                   "beats_best": int(sum(rows[n][k]["r"] > base[n] + 1e-9 for n in rows)),
                   "beats_msig": int(sum(rows[n][k]["r"] > rows[n]["mean_sig"]["r"] for n in rows)),
                   "beats_mcs": int(sum(rows[n][k]["r"] > rows[n]["mean_cs"]["r"] for n in rows)),
                   "beats_anchor": int(sum(rows[n][k]["r"] > rows[n]["anchor"]["r"] for n in rows))}
    json.dump({"rows": rows, "summary": summ}, open(os.path.join(OUT, "e26_consensus_probe.json"), "w"), indent=1)
    print("\n=== summary ===")
    for k, v in sorted(summ.items(), key=lambda kv: -kv[1]["mean_r"]):
        print(k, v)


if __name__ == "__main__":
    main()
