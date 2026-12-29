"""E9 (item 6): bootstrap confidence intervals, paired tests for screening gains, and k-shot summary.

Author: Fengrui Dong

For each BirdNET soundscape cell (4 datasets):
  - bootstrap (B=1000, resampling target clips) 95% CIs for prior-estimation metrics (Pearson r, TV, MAE, mass);
  - paired bootstrap 95% CIs and one-sided p-values for macro/micro-F1 gains of PMT-BBSE and prior-corrected
    0.5 over raw 0.5 (thresholds fixed on the full target sample);
  - k-shot summary from outputs/e7_kshot.json (10 repeats): mean, 95% CI, paired difference vs label-free.
Writes outputs/e9_stats.json / .md.
"""
import json
import os

import numpy as np
from sklearn.metrics import f1_score

from e9_common import OUT, DS, load_logits, sigmoid
from e6_route1 import bbse, logit, pmt_thresholds

EPS = 0.01
B = 1000
RNG = np.random.RandomState(0)


def f1_pair(P, Y, thr, idx):
    Yb = (Y[idx] > 0.5).astype(int)
    pred = (P[idx] >= thr[None, :]).astype(int)
    return (float(f1_score(Yb, pred, average="macro", zero_division=0)),
            float(f1_score(Yb, pred, average="micro", zero_division=0)))


def ci(a, lo=2.5, hi=97.5):
    return [round(float(np.percentile(a, lo)), 4), round(float(np.percentile(a, hi)), 4)]


def main():
    res = {"B": B, "cells": {}}
    for ds in DS:
        d = load_logits(ds, "birdnet")
        mask = d["mask"]
        Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, sigmoid(d["Ls"][:, mask])).astype(np.float64)
        Pt = np.where(np.isnan(d["Lt"][:, mask]), 0.0, sigmoid(d["Lt"][:, mask])).astype(np.float64)
        Ys = d["Ys"][:, mask].astype(np.float64)
        Yt = d["Yt"][:, mask].astype(np.float64)
        K = int(mask.sum())
        ps, qt = Ys.mean(0), Yt.mean(0)
        # source class-conditional means
        mu1 = np.zeros(K); mu0 = np.zeros(K); sep = np.zeros(K)
        for k in range(K):
            m1 = Ys[:, k] > 0.5
            if m1.sum() == 0 or (~m1).sum() == 0:
                mu1[k] = mu0[k] = ps[k]; sep[k] = 0.0
            else:
                mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean(); sep[k] = mu1[k] - mu0[k]

        def q_from_mean(m):
            q = np.where(sep < 0.05, ps, (m - mu0) / np.maximum(sep, 1e-9))
            return np.clip(q, EPS, 1 - EPS)

        q_hat = q_from_mean(Pt.mean(0))

        def prior_metrics(q):
            qn = q / max(q.sum(), 1e-12); qtn = qt / max(qt.sum(), 1e-12)
            r = float(np.corrcoef(q, qt)[0, 1]) if q.std() > 0 else 0.0
            return r, float(0.5 * np.abs(qn - qtn).sum()), float(np.mean(np.abs(q - qt))), float(q.sum())

        r0, tv0, mae0, mass0 = prior_metrics(q_hat)
        Pc = sigmoid(logit(Pt) + (logit(q_hat) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :])
        thr_raw = np.full(K, 0.5)
        thr_pmt = pmt_thresholds(Pt, q_hat)
        n = len(Pt)
        boots = {k: [] for k in ["r", "tv", "mae", "mass", "d_pmt_macro", "d_pmt_micro", "d_pc_macro", "d_pc_micro"]}
        for b in range(B):
            idx = RNG.randint(0, n, n)
            qb = q_from_mean(Pt[idx].mean(0))
            r_b, tv_b, mae_b, mass_b = prior_metrics(qb)
            boots["r"].append(r_b); boots["tv"].append(tv_b); boots["mae"].append(mae_b); boots["mass"].append(mass_b)
            rm, rmi = f1_pair(Pt, Yt, thr_raw, idx)
            pm, pmi = f1_pair(Pt, Yt, thr_pmt, idx)
            cm, cmi = f1_pair(Pc, Yt, np.full(K, 0.5), idx)
            boots["d_pmt_macro"].append(pm - rm); boots["d_pmt_micro"].append(pmi - rmi)
            boots["d_pc_macro"].append(cm - rm); boots["d_pc_micro"].append(cmi - rmi)
        pt_raw = f1_pair(Pt, Yt, thr_raw, np.arange(n))
        pt_pmt = f1_pair(Pt, Yt, thr_pmt, np.arange(n))
        pt_pc = f1_pair(Pc, Yt, np.full(K, 0.5), np.arange(n))

        def pval(a, one_sided=True):
            a = np.array(a)
            if one_sided:
                return round(float((a <= 0).mean()), 4)
            p = float((a <= 0).mean())
            return round(min(1.0, 2 * min(p, 1 - p)), 4)

        cell = {
            "K": K, "n_target": int(n),
            "prior": {"r": round(r0, 4), "r_ci": ci(boots["r"]),
                      "tv": round(tv0, 4), "tv_ci": ci(boots["tv"]),
                      "mae": round(mae0, 4), "mae_ci": ci(boots["mae"]),
                      "mass": round(mass0, 3), "mass_ci": ci(boots["mass"]),
                      "true_mass": round(float(qt.sum()), 3)},
            "screening": {
                "raw_macro_f1": round(pt_raw[0], 4), "raw_micro_f1": round(pt_raw[1], 4),
                "pmt_macro_f1": round(pt_pmt[0], 4), "pmt_micro_f1": round(pt_pmt[1], 4),
                "pc_macro_f1": round(pt_pc[0], 4), "pc_micro_f1": round(pt_pc[1], 4),
                "pmt_minus_raw_macro": {"point": round(pt_pmt[0] - pt_raw[0], 4),
                                        "ci": ci(boots["d_pmt_macro"]), "p_one_sided": pval(boots["d_pmt_macro"])},
                "pmt_minus_raw_micro": {"point": round(pt_pmt[1] - pt_raw[1], 4),
                                        "ci": ci(boots["d_pmt_micro"]), "p_one_sided": pval(boots["d_pmt_micro"])},
                "pc_minus_raw_macro": {"point": round(pt_pc[0] - pt_raw[0], 4),
                                       "ci": ci(boots["d_pc_macro"]), "p_one_sided": pval(boots["d_pc_macro"])},
                "pc_minus_raw_micro": {"point": round(pt_pc[1] - pt_raw[1], 4),
                                       "ci": ci(boots["d_pc_micro"]), "p_one_sided": pval(boots["d_pc_micro"])},
            },
        }
        res["cells"][ds] = cell
        print(f"[{ds}] r {cell['prior']['r']} {cell['prior']['r_ci']} | TV {cell['prior']['tv']} {cell['prior']['tv_ci']} | "
              f"d_pmt_macro {cell['screening']['pmt_minus_raw_macro']['point']} "
              f"{cell['screening']['pmt_minus_raw_macro']['ci']} p={cell['screening']['pmt_minus_raw_macro']['p_one_sided']} | "
              f"d_pmt_micro p={cell['screening']['pmt_minus_raw_micro']['p_one_sided']}", flush=True)

    # k-shot summary (10 repeats)
    e7 = json.load(open(os.path.join(OUT, "e7_kshot.json"), encoding="utf-8"))
    reps = e7.get("repeats", 0)
    ks = {"repeats": reps, "budgets": e7["budgets"], "cells": {}}
    for ds in DS:
        x = e7["datasets"][ds]["signals"]["zeroshot_birdnet"]
        cell = {"label_free": {"raw_macro_f1": x["label_free"]["raw_0.5"]["macro_f1"],
                               "pc_macro_f1": x["label_free"]["prior_corrected_0.5"]["macro_f1"],
                               "pmt_macro_f1": x["label_free"]["pmt_bbse"]["macro_f1"]},
                "in_domain_macro_f1": x["in_domain_head"]["macro_f1"], "kshot": {}}
        lf_pc = [r["macro_f1"] for r in x.get("label_free_half", {}).get("prior_corrected_0.5", [])]
        for n in e7["budgets"]:
            for kind in ["tuned", "head"]:
                vals = [r["macro_f1"] for r in x["kshot"][str(n)][kind]]
                m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                half = 1.96 * sd / max(np.sqrt(len(vals)), 1)
                entry = {"mean": round(m, 4), "sd": round(sd, 4),
                         "ci": [round(m - half, 4), round(m + half, 4)], "n_repeats": len(vals)}
                if kind == "tuned" and len(lf_pc) == len(vals) and len(vals) > 0:
                    d = np.array(vals) - np.array(lf_pc)
                    entry["paired_minus_label_free_pc"] = {
                        "mean": round(float(d.mean()), 4), "sd": round(float(d.std(ddof=1)), 4) if len(d) > 1 else 0.0,
                        "ci": [round(float(d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(len(d))), 4),
                               round(float(d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d))), 4)] if len(d) > 1 else None}
                cell["kshot"][str(n) + "_" + kind] = entry
        ks["cells"][ds] = cell
    res["kshot"] = ks
    with open(os.path.join(OUT, "e9_stats.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    # markdown
    L = ["# E9 统计检验与置信区间（bootstrap B=1000，目标片段重采样）", ""]
    L.append("| 数据集 | BBSE r [95% CI] | TV [95% CI] | MAE [95% CI] | 总量 [95% CI]（真值） | Δmacro-F1 PMT−raw [95% CI], p | Δmicro-F1 PMT−raw [95% CI], p | Δmacro-F1 pc−raw [95% CI], p | Δmicro-F1 pc−raw [95% CI], p |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for ds in DS:
        c = res["cells"][ds]
        p = c["prior"]; s = c["screening"]
        L.append(f"| {ds} | {p['r']} [{p['r_ci'][0]}, {p['r_ci'][1]}] | {p['tv']} [{p['tv_ci'][0]}, {p['tv_ci'][1]}] | "
                 f"{p['mae']} [{p['mae_ci'][0]}, {p['mae_ci'][1]}] | {p['mass']} [{p['mass_ci'][0]}, {p['mass_ci'][1]}] ({p['true_mass']}) | "
                 f"{s['pmt_minus_raw_macro']['point']} [{s['pmt_minus_raw_macro']['ci'][0]}, {s['pmt_minus_raw_macro']['ci'][1]}], p={s['pmt_minus_raw_macro']['p_one_sided']} | "
                 f"{s['pmt_minus_raw_micro']['point']} [{s['pmt_minus_raw_micro']['ci'][0]}, {s['pmt_minus_raw_micro']['ci'][1]}], p={s['pmt_minus_raw_micro']['p_one_sided']} | "
                 f"{s['pc_minus_raw_macro']['point']} [{s['pc_minus_raw_macro']['ci'][0]}, {s['pc_minus_raw_macro']['ci'][1]}], p={s['pc_minus_raw_macro']['p_one_sided']} | "
                 f"{s['pc_minus_raw_micro']['point']} [{s['pc_minus_raw_micro']['ci'][0]}, {s['pc_minus_raw_micro']['ci'][1]}], p={s['pc_minus_raw_micro']['p_one_sided']} |")
    L.append("")
    L.append(f"## k-shot（{reps} 次重复，BirdNET，macro-F1 均值 [95% CI]；Δ 为同重复内 k-shot 阈值调优 − 无标签先验校正）")
    L.append("")
    L.append("| 数据集 | 无标签 pc | n=25 tuned | n=100 tuned | n=500 tuned | n=25 head | n=100 head | n=500 head | in-domain 70% |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for ds in DS:
        c = ks["cells"][ds]
        row = [f"| {ds} | {c['label_free']['pc_macro_f1']}"]
        for n in e7["budgets"]:
            e = c["kshot"][str(n) + "_tuned"]
            extra = ""
            if "paired_minus_label_free_pc" in e and e["paired_minus_label_free_pc"].get("ci"):
                d = e["paired_minus_label_free_pc"]
                extra = f" (Δ {d['mean']} [{d['ci'][0]}, {d['ci'][1]}])"
            row.append(f"{e['mean']} [{e['ci'][0]}, {e['ci'][1]}] ±sd {e['sd']}{extra}")
        for n in e7["budgets"]:
            e = c["kshot"][str(n) + "_head"]
            row.append(f"{e['mean']} [{e['ci'][0]}, {e['ci'][1]}]")
        row.append(f"{c['in_domain_macro_f1']}")
        L.append(" | ".join(row) + " |")
    L.append("")
    with open(os.path.join(OUT, "e9_stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e9_stats.json/.md", flush=True)


if __name__ == "__main__":
    main()
