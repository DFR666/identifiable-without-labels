"""E41: ecological readouts - turnover tracking and community indices.

(A) Turnover on the Western US diel control (3 backbones).  The morning half is the labelled
    source (prior p), the evening half the unlabelled target.  For the evening community we
    compare the label-free AGME composition q_hat with the true composition q, and we ask
    whether the *change* from morning to evening is recovered:
        Delta_true = q_evening - p,   Delta_hat = q_hat - p
    by Pearson/Spearman correlation over species, sign accuracy for the species with the
    largest true change, and the total-variation distance between the normalised changes.
(B) Community indices on the 16 protocol cells: Shannon entropy H = -sum p log p of the
    normalised composition (true vs AGME) and the estimated richness (mass) vs true mass.

Writes outputs/e41_ecology.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

from e9_common import OUT
from e25_estimator_probe import load_cells
from e29_agme import agme, normv

EPS = 0.001


def ent(p):
    p = normv(p)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def main():
    cells = load_cells()
    res = {"turnover": {}, "indices": {}}

    # (A) turnover on WUS
    for name in ["WUS/birdnet", "WUS/birdnetplus", "WUS/perch"]:
        c = cells[name]
        q, ms, mc = c["q"], c["mean_sig"], c["mean_cs"]
        qa, gated, rho = agme(q, ms, mc, q["acc_cs"])
        p = c["ps"]
        qt = c["qt"]
        dt = qt - p
        dh = qa - p
        pr = float(pearsonr(dh, dt)[0])
        sr = float(spearmanr(dh, dt)[0])
        k = int(np.ceil(0.25 * len(dt)))
        idx = np.argsort(-np.abs(dt))[:k]
        sign_acc = float(np.mean(np.sign(dh[idx]) == np.sign(dt[idx])))
        tv = float(0.5 * np.abs(normv(np.clip(dh, 0, None)) - normv(np.clip(dt, 0, None))).sum())
        res["turnover"][name] = {"r_evening": round(pearsonr(qa, qt)[0], 4),
                                 "rho_delta": round(sr, 4), "r_delta": round(pr, 4),
                                 "sign_acc_top_quarter": round(sign_acc, 3), "tv_delta": round(tv, 3),
                                 "n_top": k, "gated": bool(gated)}
        print(f"{name}: r_eve {res['turnover'][name]['r_evening']:.3f} rho_delta {sr:.3f} r_delta {pr:.3f} "
              f"sign {sign_acc:.2f} TV_delta {tv:.3f}", flush=True)

    # (B) community indices on the 16 cells
    for name, c in cells.items():
        q, ms, mc = c["q"], c["mean_sig"], c["mean_cs"]
        qa, gated, rho = agme(q, ms, mc, q["acc_cs"])
        qt = c["qt"]
        Ht, Hh = ent(qt), ent(qa)
        res["indices"][name] = {"H_true": round(Ht, 3), "H_agme": round(Hh, 3), "H_err": round(Hh - Ht, 3),
                                "rich_true": round(float(qt.sum()), 2), "rich_agme": round(float(qa.sum()), 2),
                                "mass_ratio": round(float(qa.sum() / max(qt.sum(), 1e-9)), 3),
                                "gated": bool(gated)}
        print(f"{name:16s} H {Ht:.2f} -> {Hh:.2f} ({Hh-Ht:+.2f}) richness {qt.sum():.2f} -> {qa.sum():.2f}", flush=True)

    hs = [abs(v["H_err"]) for v in res["indices"].values()]
    res["summary"] = {"H_abs_err_mean": round(float(np.mean(hs)), 3), "H_abs_err_max": round(float(np.max(hs)), 3),
                      "turnover_rho_mean": round(float(np.mean([v["rho_delta"] for v in res["turnover"].values()])), 3),
                      "turnover_sign_mean": round(float(np.mean([v["sign_acc_top_quarter"] for v in res["turnover"].values()])), 3)}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "e41_ecology.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E41 ecological readouts\n", "## Turnover (WUS morning -> evening)\n",
             "| Cell | r evening | rho(Delta) | r(Delta) | sign acc (top quarter) | TV(Delta) |",
             "|---|---|---|---|---|---|"]
    for n, v in res["turnover"].items():
        lines.append(f"| {n} | {v['r_evening']:.3f} | {v['rho_delta']:.3f} | {v['r_delta']:.3f} | {v['sign_acc_top_quarter']:.2f} | {v['tv_delta']:.3f} |")
    lines += ["\n## Community indices (AGME)\n", "| Cell | H true | H AGME | error | richness true | richness AGME | mass ratio |",
              "|---|---|---|---|---|---|---|"]
    for n, v in res["indices"].items():
        lines.append(f"| {n} | {v['H_true']:.2f} | {v['H_agme']:.2f} | {v['H_err']:+.2f} | {v['rich_true']:.2f} | {v['rich_agme']:.2f} | {v['mass_ratio']:.2f} |")
    with open(os.path.join(OUT, "e41_ecology.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("summary", res["summary"])


if __name__ == "__main__":
    main()
