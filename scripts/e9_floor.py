"""E9 (item 10 correction): effect of the clipping floor eps on BBSE mass and PMT-BBSE screening.

Author: Fengrui Dong

Per-label BBSE clips q_hat to [eps, 1-eps]. With K classes this creates a floor K*eps on the estimated
total mass, which inflates the estimated prevalence of absent species and the number of labels predicted
by PMT-BBSE. We compare eps in {0.01 (default), 0.005, 0.002, 0.001, 1e-4} on the labelled target and on
the full-clip target (labelled + unlabelled clips) for BirdNET and Perch.
Writes outputs/e9_floor.json / .md.
"""
import json
import os

import numpy as np

from e9_common import OUT, DS, load_logits, sigmoid, _e6_parts
from e6_route1 import prior_metrics, screen_metrics, pmt_thresholds

EPS_LIST = [0.01, 0.005, 0.002, 0.001, 1e-4]


def bbse_eps(Ps, Ys, Pt, eps):
    K = Ys.shape[1]
    prior = Ys.mean(0)
    q = np.zeros(K)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            q[k] = prior[k]
            continue
        mu1 = Ps[m1, k].mean(); mu0 = Ps[~m1, k].mean(); m = Pt[:, k].mean()
        d = mu1 - mu0
        q[k] = prior[k] if d < 0.05 else (m - mu0) / d
    return np.clip(q, eps, 1 - eps)


def main():
    res = {"eps_list": EPS_LIST, "cells": {}}
    for ds in DS:
        res["cells"][ds] = {}
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode)
            mask = d["mask"]
            Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, sigmoid(d["Ls"][:, mask])).astype(np.float64)
            Pt = np.where(np.isnan(d["Lt"][:, mask]), 0.0, sigmoid(d["Lt"][:, mask])).astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64)
            Yt = d["Yt"][:, mask].astype(np.float64)
            _, Lu, Yu = _e6_parts(ds, "unlab", mode)
            Pt_u = np.where(np.isnan(Lu[:, mask]), 0.0, sigmoid(Lu[:, mask])).astype(np.float64)
            Yt_u = Yu[:, mask].astype(np.float64)
            targets = {"labelled": (Pt, Yt), "full": (np.vstack([Pt, Pt_u]), np.vstack([Yt, Yt_u]))}
            cell = {}
            for tname, (P, Y) in targets.items():
                qt = Y.mean(0)
                one = np.ones(P.shape[1], bool)
                rows = {}
                for eps in EPS_LIST:
                    q = bbse_eps(Ps, Ys, P, eps)
                    pmt = screen_metrics(P, Y, pmt_thresholds(P, q), one)
                    rows[str(eps)] = {
                        "prior": prior_metrics(q, qt),
                        "pmt_macro_f1": pmt["macro_f1"], "pmt_micro_f1": pmt["micro_f1"],
                        "pred_labels_per_clip": pmt["pred_labels_per_clip"],
                    }
                cell[tname] = {"true_mass": round(float(qt.sum()), 3), "n_clips": int(len(P)), "eps": rows}
            res["cells"][ds][mode] = cell
            a = cell["labelled"]["eps"]["0.01"]; b = cell["labelled"]["eps"]["0.001"]
            c = cell["full"]["eps"]["0.01"]; e = cell["full"]["eps"]["0.001"]
            print(f"[{ds}/{mode}] labelled: eps0.01 r {a['prior']['pearson']} mass {a['prior']['sum_q']} pmt {a['pmt_macro_f1']} | "
                  f"eps0.001 r {b['prior']['pearson']} mass {b['prior']['sum_q']} pmt {b['pmt_macro_f1']} || "
                  f"full: eps0.01 mass {c['prior']['sum_q']} pmt {c['pmt_macro_f1']} | eps0.001 mass {e['prior']['sum_q']} pmt {e['pmt_macro_f1']} "
                  f"(true {cell['full']['true_mass']})", flush=True)
    with open(os.path.join(OUT, "e9_floor.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    L = ["# E9 补充：裁剪底 ε 对 BBSE 总量与 PMT-BBSE 筛选的影响（BirdNET）", "",
         "| 数据集 | 目标 | ε | 真值总量 | BBSE 总量 | r | TV | PMT macro-F1 | PMT micro-F1 | 标签/片段 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DS:
        for tname in ["labelled", "full"]:
            c = res["cells"][ds]["birdnet"][tname]
            for eps in EPS_LIST:
                r = c["eps"][str(eps)]
                L.append(f"| {ds} | {tname} | {eps} | {c['true_mass']} | {r['prior']['sum_q']} | {r['prior']['pearson']} | "
                         f"{r['prior']['tv_norm']} | {r['pmt_macro_f1']} | {r['pmt_micro_f1']} | {r['pred_labels_per_clip']} |")
    with open(os.path.join(OUT, "e9_floor.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e9_floor.json/.md", flush=True)


if __name__ == "__main__":
    main()
