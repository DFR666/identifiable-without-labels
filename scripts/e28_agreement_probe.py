"""E28 probe: agreement-weighted combination of sigmoid-family and clip-softmax-family estimators."""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

from e9_common import OUT
from e6_route1 import prior_metrics
from e25_estimator_probe import load_cells, norm
from e18_baselines import acc


def main():
    cells = load_cells()
    rows = {}
    for name, c in cells.items():
        Pss, Psc, Pts, Ptc, Ys = c["Pss"], c["Psc"], c["Pts"], c["Ptc"], c["Ys"]
        q = c["q"]; ms, mc, an = c["mean_sig"], c["mean_cs"], c["anchor"]
        acc_sig = acc(Pss, Ys, Pts)
        q_sig = {"mean_sig": ms, "acc_sig": acc_sig, "avg_sig": 0.5 * norm(ms) + 0.5 * norm(acc_sig)}
        q_cs = {"ens3": (norm(q["acc_cs"]) + norm(q["bbse_cs"]) + norm(mc)) / 3.0,
                "ens2": 0.5 * norm(q["acc_cs"]) + 0.5 * norm(mc),
                "ens4": (norm(q["acc_cs"]) + norm(q["bbse_cs"]) + norm(mc) + norm(q["ta_cs"])) / 4.0}
        E = {"mean_sig": ms, "mean_cs": mc, "anchor": an}
        for cn, qc in q_cs.items():
            E[f"cs_{cn}"] = qc
            for sn, qs in q_sig.items():
                # agreement weights
                for wname, w in [("corr", max(0.0, float(spearmanr(qs, qc)[0]))),
                                 ("corr2", max(0.0, float(spearmanr(qs, qc)[0])) ** 2)]:
                    E[f"mix_{cn}_{sn}_{wname}"] = w * norm(qs) + (1 - w) * norm(qc)
                # thresholded
                w = max(0.0, float(spearmanr(qs, qc)[0]))
                E[f"mix_{cn}_{sn}_thr"] = 0.5 * norm(qs) + 0.5 * norm(qc) if w >= 0.75 else norm(qc)
            # anchor-weighted cs
            wa = max(0.0, float(spearmanr(an, qc)[0]))
            E[f"cs_{cn}_anchormix"] = 0.5 * norm(an) * wa + (1 - 0.5 * wa) * norm(qc)
        # 3-way with agreement weights among cs family and mean_sig
        qc = q_cs["ens3"]
        w_s = max(0.0, float(spearmanr(ms, qc)[0])); w_a = max(0.0, float(spearmanr(an, qc)[0]))
        E["mix3"] = (w_s * norm(ms) + w_a * norm(an) + norm(qc)) / (w_s + w_a + 1.0)
        E["mix3_acc"] = (w_s * norm(0.5 * norm(ms) + 0.5 * norm(acc_sig)) + w_a * norm(an) + norm(qc)) / (w_s + w_a + 1.0)
        rows[name] = {k: {"r": round(prior_metrics(v, c["qt"])["pearson"], 4),
                          "rho": round(prior_metrics(v, c["qt"])["spearman"], 4),
                          "tv": round(prior_metrics(v, c["qt"])["tv_norm"], 4)} for k, v in E.items()}
        print(name, "corr ms-cs", round(float(spearmanr(ms, qc)[0]), 3), "corr an-cs", round(float(spearmanr(an, qc)[0]), 3),
              {k: rows[name][k]["r"] for k in ["cs_ens3", "mix_ens3_mean_sig_corr", "mix_ens3_avg_sig_corr", "mix_ens3_avg_sig_thr", "mix3_acc"]}, flush=True)
    keys = list(next(iter(rows.values())).keys())
    base = {n: max(rows[n]["mean_sig"]["r"], rows[n]["mean_cs"]["r"], rows[n]["anchor"]["r"]) for n in rows}
    summ = {}
    for k in keys:
        rs = [rows[n][k]["r"] for n in rows]
        summ[k] = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
                   "beats_best": int(sum(rows[n][k]["r"] > base[n] + 1e-9 for n in rows)),
                   "beats_msig": int(sum(rows[n][k]["r"] > rows[n]["mean_sig"]["r"] for n in rows)),
                   "beats_mcs": int(sum(rows[n][k]["r"] > rows[n]["mean_cs"]["r"] for n in rows)),
                   "beats_anchor": int(sum(rows[n][k]["r"] > rows[n]["anchor"]["r"] for n in rows))}
    json.dump({"rows": rows, "summary": summ}, open(os.path.join(OUT, "e28_agreement_probe.json"), "w"), indent=1)
    print("\n=== summary ===")
    for k, v in sorted(summ.items(), key=lambda kv: -kv[1]["mean_r"])[:20]:
        print(k, v)


if __name__ == "__main__":
    main()
