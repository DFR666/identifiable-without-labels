"""E30 probe: AGME variants with anchor, and weight sensitivity of the three-way average."""
import json
import os

import numpy as np
from scipy.stats import spearmanr

from e9_common import OUT
from e6_route1 import prior_metrics, pmt_thresholds
from e25_estimator_probe import load_cells, norm
from e17_ceb_eval import f1s


def pmt_macro(P, Y, q):
    thr = pmt_thresholds(P, np.clip(q, 0.001, 0.999))
    return f1s((P >= thr[None, :]).astype(int), Y)[0]


def main():
    cells = load_cells()
    rows = {}
    for name, c in cells.items():
        q = c["q"]; ms, mc, an = c["mean_sig"], c["mean_cs"], c["anchor"]
        qcs = 0.5 * norm(c["q"]["acc_cs"]) + 0.5 * norm(mc)
        rho = float(spearmanr(ms, qcs)[0])
        gated = rho >= 0.75
        E = {}
        E["agme"] = 0.5 * norm(ms) + 0.5 * qcs if gated else qcs
        # anchor-augmented cs ensembles
        qcs_a = (norm(c["q"]["acc_cs"]) + norm(mc) + norm(an)) / 3.0
        E["agme_csa"] = 0.5 * norm(ms) + 0.5 * qcs_a if gated else qcs_a
        qcs_a2 = 0.4 * norm(c["q"]["acc_cs"]) + 0.4 * norm(mc) + 0.2 * norm(an)
        E["agme_csa2"] = 0.5 * norm(ms) + 0.5 * qcs_a2 if gated else qcs_a2
        E["agme_anchor_mix"] = 0.85 * E["agme"] + 0.15 * norm(an)
        E["agme_csa_anchor_mix"] = 0.85 * E["agme_csa"] + 0.15 * norm(an)
        # include ACC_sig in gated branch
        E["agme_accsig"] = 0.5 * (0.5 * norm(ms) + 0.5 * norm(c["q"]["acc_sig"])) + 0.5 * qcs if gated else qcs
        # weights of three-way average (protocol avg_anchor)
        qs_, qc_ = norm(q["bbse_sig"]), norm(q["bbse_cs"])
        W = {"eq": (1/3, 1/3, 1/3), "442": (0.4, 0.4, 0.2), "550": (0.5, 0.5, 0.0), "225": (0.25, 0.25, 0.5)}
        for wn, (a, b, d) in W.items():
            E[f"avg_{wn}"] = a * qs_ + b * qc_ + d * norm(an)
        row = {"rho": round(rho, 4), "gated": gated}
        for k, v in E.items():
            m = prior_metrics(v, c["qt"])
            row[k] = {"r": round(m["pearson"], 4), "tv": round(m["tv_norm"], 4),
                      "pmt": round(pmt_macro(c["Ptc"], c["Yt"], v), 4)}
        row["mean_sig"] = round(prior_metrics(ms, c["qt"])["pearson"], 4)
        row["mean_cs"] = round(prior_metrics(mc, c["qt"])["pearson"], 4)
        row["anchor"] = round(prior_metrics(an, c["qt"])["pearson"], 4)
        rows[name] = row
        print(name, {k: row[k]["r"] for k in ["agme", "agme_csa", "agme_csa2", "agme_anchor_mix", "agme_csa_anchor_mix", "agme_accsig", "avg_eq", "avg_442", "avg_550", "avg_225"]}, flush=True)
    keys = [k for k in rows[next(iter(rows))] if k not in ("rho", "gated", "mean_sig", "mean_cs", "anchor")]
    base = {n: max(rows[n]["mean_sig"], rows[n]["mean_cs"], rows[n]["anchor"]) for n in rows}
    summ = {}
    for k in keys:
        rs = [rows[n][k]["r"] for n in rows]; pm = [rows[n][k]["pmt"] for n in rows]
        summ[k] = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
                   "beats_best": int(sum(rows[n][k]["r"] > base[n] + 1e-9 for n in rows)),
                   "beats_ms": int(sum(rows[n][k]["r"] > rows[n]["mean_sig"] for n in rows)),
                   "beats_mc": int(sum(rows[n][k]["r"] > rows[n]["mean_cs"] for n in rows)),
                   "beats_an": int(sum(rows[n][k]["r"] > rows[n]["anchor"] for n in rows)),
                   "mean_pmt": round(float(np.mean(pm)), 4)}
    json.dump({"rows": rows, "summary": summ}, open(os.path.join(OUT, "e30_variants.json"), "w"), indent=1)
    print("\n=== summary ===")
    for k, v in sorted(summ.items(), key=lambda kv: -kv[1]["mean_r"]):
        print(k, v)


if __name__ == "__main__":
    main()
