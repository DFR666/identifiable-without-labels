"""E9 (item 10 supplement): decompose BBSE mass overestimation into the clipping floor (K * eps) and
the source-vs-target class-conditional score shift; compute unclipped and oracle-confusion estimates.

Author: Fengrui Dong
Writes outputs/e9_mass.json / .md.
"""
import json
import os

import numpy as np

from e9_common import OUT, DS, load_logits, sigmoid, _e6_parts

EPS = 0.01


def bbse_parts(Ps, Ys, Pt):
    K = Ys.shape[1]
    prior = Ys.mean(0)
    mu1 = np.zeros(K); mu0 = np.zeros(K); m = Pt.mean(0)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            mu1[k] = mu0[k] = prior[k]
        else:
            mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean()
    d = mu1 - mu0
    q_raw = np.where(d < 0.05, prior, (m - mu0) / np.maximum(d, 1e-9))
    q_clip = np.clip(q_raw, EPS, 1 - EPS)
    return q_raw, q_clip, mu1, mu0, d


def main():
    res = {"eps": EPS, "cells": {}}
    for ds in DS:
        res["cells"][ds] = {}
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode)
            mask = d["mask"]
            K = int(mask.sum())
            Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, sigmoid(d["Ls"][:, mask])).astype(np.float64)
            Pt = np.where(np.isnan(d["Lt"][:, mask]), 0.0, sigmoid(d["Lt"][:, mask])).astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64)
            Yt = d["Yt"][:, mask].astype(np.float64)
            qt = Yt.mean(0)
            q_raw, q_clip, mu1, mu0, sep = bbse_parts(Ps, Ys, Pt)
            # oracle-confusion (target class-conditional means) unclipped and clipped
            K_ = K
            mu1t = np.zeros(K_); mu0t = np.zeros(K_)
            for k in range(K_):
                m1 = Yt[:, k] > 0.5
                if m1.sum() == 0 or (~m1).sum() == 0:
                    mu1t[k] = mu0t[k] = qt[k]
                else:
                    mu1t[k] = Pt[m1, k].mean(); mu0t[k] = Pt[~m1, k].mean()
            dt = mu1t - mu0t
            m = Pt.mean(0)
            qoc_raw = np.where(dt < 0.05, qt, (m - mu0t) / np.maximum(dt, 1e-9))
            qoc_clip = np.clip(qoc_raw, EPS, 1 - EPS)
            rec = {
                "K": K, "true_mass": round(float(qt.sum()), 3),
                "bbse_mass_raw": round(float(np.clip(q_raw, 0, 1).sum()), 3),
                "bbse_mass_clipped": round(float(q_clip.sum()), 3),
                "clipping_floor": round(float(K * EPS), 3),
                "bbse_mass_excess_over_floor": round(float(q_clip.sum() - K * EPS), 3),
                "oracle_conf_mass_raw": round(float(np.clip(qoc_raw, 0, 1).sum()), 3),
                "oracle_conf_mass_clipped": round(float(qoc_clip.sum()), 3),
                "n_raw_below_eps": int((q_raw < EPS).sum()),
                "n_raw_above_1meps": int((q_raw > 1 - EPS).sum()),
                "mean_sep_source": round(float(sep.mean()), 4),
                "mean_sep_target": round(float(dt.mean()), 4),
                "frac_mass_from_floor": round(float(K * EPS / max(q_clip.sum(), 1e-9)), 3),
            }
            res["cells"][ds][mode] = rec
            print(f"[{ds}/{mode}] true {rec['true_mass']} | bbse raw {rec['bbse_mass_raw']} clipped {rec['bbse_mass_clipped']} "
                  f"floor {rec['clipping_floor']} excess {rec['bbse_mass_excess_over_floor']} | "
                  f"oracle-conf raw {rec['oracle_conf_mass_raw']} clipped {rec['oracle_conf_mass_clipped']} | "
                  f"sep S {rec['mean_sep_source']} T {rec['mean_sep_target']}", flush=True)
    with open(os.path.join(OUT, "e9_mass.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    L = ["# E9 补充：BBSE 总量高估的裁剪底与类条件分数漂移分解", "",
         "| 数据集 | 模型 | 真值总量 | BBSE 总量（未裁剪） | BBSE 总量（裁剪） | 裁剪底 K·ε | 扣底后总量 | oracle-confusion 总量（未裁剪/裁剪） | 源/目标分离度 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            r = res["cells"][ds][mode]
            L.append(f"| {ds} | {mode} | {r['true_mass']} | {r['bbse_mass_raw']} | {r['bbse_mass_clipped']} | {r['clipping_floor']} | "
                     f"{r['bbse_mass_excess_over_floor']} | {r['oracle_conf_mass_raw']} / {r['oracle_conf_mass_clipped']} | "
                     f"{r['mean_sep_source']} / {r['mean_sep_target']} |")
    with open(os.path.join(OUT, "e9_mass.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e9_mass.json/.md", flush=True)


if __name__ == "__main__":
    main()
