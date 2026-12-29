"""E9 (items 7-8): fair calibration / score-transform comparison for the Perch negative control and
for the score-quality gate.

Author: Fengrui Dong

For every dataset (PER/NES/UHH/HSN) and frozen model (BirdNET/Perch), we evaluate five score
representations: raw sigmoid, global temperature scaling, per-class temperature scaling (both fitted
on source focal data by minimizing BCE), within-clip softmax over the mapped classes, and within-clip
rank normalization. For each representation we recompute per-label BBSE prior estimation, score
diagnostics (source negative mean probability, saturation index) and label-free screening
(raw 0.5, prior-corrected 0.5, PMT-BBSE). The gate rule (source negative mean probability <= 0.1 and
saturation index <= 2 -> trust BBSE) is then checked across all cells as a fixed rule, not a fitted
threshold.
Writes outputs/e9_transforms.json / .md.
"""
import json
import os

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from e9_common import OUT, DS, load_logits, sigmoid

EPS = 0.01


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def bce_for_T(L, y, T):
    p = sigmoid(L / T)
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_global_T(L, y):
    valid = ~np.isnan(L)
    Lv, yv = L[valid], y[valid]

    def f(x):
        return bce_for_T(Lv, yv, float(np.exp(x)))

    r = minimize_scalar(f, bounds=(-3.0, 5.5), method="bounded", options={"xatol": 1e-3})
    return float(np.exp(r.x))


def fit_class_T(L, y):
    K = L.shape[1]
    T = np.ones(K)
    for k in range(K):
        lk, yk = L[:, k], y[:, k]
        valid = ~np.isnan(lk)
        if valid.sum() < 2 or yk[valid].sum() == 0 or yk[valid].sum() == valid.sum():
            continue
        lv, yv = lk[valid], yk[valid]

        def f(x):
            return bce_for_T(lv, yv, float(np.exp(x)))

        r = minimize_scalar(f, bounds=(-3.0, 6.0), method="bounded", options={"xatol": 1e-3})
        T[k] = float(np.clip(np.exp(r.x), 0.05, 200.0))
    return T


def apply_sigmoid(L, T=1.0):
    if np.isscalar(T):
        out = sigmoid(L / T)
    else:
        out = sigmoid(L / T[None, :])
    return np.where(np.isnan(L), 0.0, out).astype(np.float64)


def apply_clip_softmax(L):
    Z = np.where(np.isnan(L), -1e9, L)
    Z = Z - np.max(Z, axis=1, keepdims=True)
    E = np.exp(Z)
    E = np.where(np.isnan(L), 0.0, E)
    s = E.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return (E / s).astype(np.float64)


def apply_clip_rank(L):
    n, K = L.shape
    out = np.zeros((n, K), dtype=np.float64)
    for i in range(n):
        row = L[i]
        valid = ~np.isnan(row)
        kv = int(valid.sum())
        if kv <= 1:
            continue
        order = np.argsort(np.argsort(row[valid]))  # 0..kv-1
        out[i, valid] = order / (kv - 1.0)
    return out


def bbse(Ps, Ys, Pt):
    K = Ys.shape[1]
    q = np.zeros(K)
    prior = Ys.mean(0)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            q[k] = prior[k]
            continue
        mu1 = Ps[m1, k].mean()
        mu0 = Ps[~m1, k].mean()
        m = Pt[:, k].mean()
        d = mu1 - mu0
        q[k] = prior[k] if d < 0.05 else (m - mu0) / d
    return np.clip(q, EPS, 1 - EPS)


def metrics(q, qt):
    qn = q / max(q.sum(), 1e-12)
    qtn = qt / max(qt.sum(), 1e-12)
    r = float(np.corrcoef(q, qt)[0, 1]) if q.std() > 0 and qt.std() > 0 else 0.0
    rho = float(spearmanr(q, qt)[0]) if q.std() > 0 and qt.std() > 0 else 0.0
    return {"pearson": round(r, 4), "spearman": round(rho, 4),
            "tv_norm": round(float(0.5 * np.abs(qn - qtn).sum()), 4),
            "mae": round(float(np.mean(np.abs(q - qt))), 4),
            "sum_q": round(float(q.sum()), 3)}


def pmt_thresholds(P, q):
    return np.array([np.quantile(P[:, k], 1.0 - q[k]) for k in range(P.shape[1])])


def f1s(P, Y, thr):
    pred = (P >= thr[None, :]).astype(int)
    Yb = (Y > 0.5).astype(int)
    return round(float(f1_score(Yb, pred, average="macro", zero_division=0)), 4), \
           round(float(f1_score(Yb, pred, average="micro", zero_division=0)), 4)


def main():
    res = {"eps": EPS, "cells": [], "gate": {}}
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode)
            mask = d["mask"]
            Ls = d["Ls"][:, mask].astype(np.float64)
            Lt = d["Lt"][:, mask].astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64)
            Yt = d["Yt"][:, mask].astype(np.float64)
            ps, qt = Ys.mean(0), Yt.mean(0)
            Tg = fit_global_T(Ls, Ys)
            Tk = fit_class_T(Ls, Ys)
            transforms = {
                "sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt), None),
                "temp_global": (apply_sigmoid(Ls, Tg), apply_sigmoid(Lt, Tg), {"T": round(Tg, 3)}),
                "temp_class": (apply_sigmoid(Ls, Tk), apply_sigmoid(Lt, Tk),
                               {"T_median": round(float(np.median(Tk)), 3), "T_min": round(float(Tk.min()), 3),
                                "T_max": round(float(Tk.max()), 3)}),
                "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt), None),
                "clip_rank": (apply_clip_rank(Ls), apply_clip_rank(Lt), None),
            }
            for tname, (Ps, Pt, info) in transforms.items():
                q = bbse(Ps, Ys, Pt)
                rec = {"dataset": ds, "model": mode, "transform": tname,
                       "n_classes_eval": int(mask.sum()),
                       "bbse": metrics(q, qt), "true_mass": round(float(qt.sum()), 3),
                       "source_prior_r": round(float(np.corrcoef(ps, qt)[0, 1]) if ps.std() > 0 and qt.std() > 0 else 0.0, 4)}
                neg = [Ps[Ys[:, k] < 0.5, k].mean() for k in range(Ps.shape[1]) if (Ys[:, k] < 0.5).sum() > 0]
                sep = []
                for k in range(Ps.shape[1]):
                    m1 = Ys[:, k] > 0.5
                    if m1.sum() > 0 and (~m1).sum() > 0:
                        sep.append(Ps[m1, k].mean() - Ps[~m1, k].mean())
                rec["diag"] = {
                    "source_neg_mean_prob": round(float(np.mean(neg)), 4) if neg else 0.0,
                    "source_sep_mean": round(float(np.mean(sep)), 4) if sep else 0.0,
                    "target_mean_prob": round(float(Pt.mean()), 4),
                    "saturation_index": round(float((Pt >= 0.5).sum(1).mean() / max(Yt.sum(1).mean(), 1e-6)), 2),
                    "source_pred_labels_at_0.5": round(float((Ps >= 0.5).sum(1).mean()), 3),
                }
                if info:
                    rec["fit"] = info
                # screening
                raw_m, raw_mi = f1s(Pt, Yt, np.full(Pt.shape[1], 0.5))
                Pc = sigmoid(logit(Pt) + (logit(q) - logit(ps))[None, :])
                pc_m, pc_mi = f1s(Pc, Yt, np.full(Pt.shape[1], 0.5))
                pmt_m, pmt_mi = f1s(Pt, Yt, pmt_thresholds(Pt, q))
                rec["screening"] = {"raw_macro_f1": raw_m, "raw_micro_f1": raw_mi,
                                    "pc_macro_f1": pc_m, "pc_micro_f1": pc_mi,
                                    "pmt_macro_f1": pmt_m, "pmt_micro_f1": pmt_mi}
                res["cells"].append(rec)
                print(f"[{ds}/{mode}/{tname}] bbse r {rec['bbse']['pearson']} TV {rec['bbse']['tv_norm']} "
                      f"mass {rec['bbse']['sum_q']} (true {rec['true_mass']}) | neg {rec['diag']['source_neg_mean_prob']} "
                      f"sat {rec['diag']['saturation_index']} | pmt mF1 {pmt_m} raw {raw_m}", flush=True)

    # gate validation across all cells (fixed rule)
    cells = res["cells"]
    y = np.array([c["bbse"]["pearson"] >= 0.7 for c in cells])
    g = np.array([(c["diag"]["source_neg_mean_prob"] <= 0.1) and (c["diag"]["saturation_index"] <= 2.0) for c in cells])
    tp = int((y & g).sum()); tn = int(((~y) & (~g)).sum())
    fp = int(((~y) & g).sum()); fn = int((y & (~g)).sum())
    sat = np.array([c["diag"]["saturation_index"] for c in cells])
    neg = np.array([c["diag"]["source_neg_mean_prob"] for c in cells])
    rr = np.array([c["bbse"]["pearson"] for c in cells])
    res["gate"] = {"n_cells": int(len(cells)), "rule": "trust BBSE if source_neg_mean_prob <= 0.1 and saturation_index <= 2",
                   "reliable_defined_as_pearson_ge_0.7": True,
                   "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
                   "accuracy": round((tp + tn) / max(len(cells), 1), 4),
                   "spearman_log_sat_vs_r": round(float(spearmanr(np.log10(sat + 1), rr)[0]), 4),
                   "spearman_neg_vs_r": round(float(spearmanr(neg, rr)[0]), 4)}
    with open(os.path.join(OUT, "e9_transforms.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    # markdown
    L = ["# E9 分数变换 / 校准对照（Perch 公平负对照 + 门控证据）", ""]
    L.append("| 数据集 | 模型 | 变换 | BBSE r | BBSE TV | 总量（真值） | 源负例均值概率 | 饱和指数 | raw macro-F1 | 先验校正 macro-F1 | PMT-BBSE macro-F1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        L.append(f"| {c['dataset']} | {c['model']} | {c['transform']} | {c['bbse']['pearson']} | {c['bbse']['tv_norm']} | "
                 f"{c['bbse']['sum_q']} ({c['true_mass']}) | {c['diag']['source_neg_mean_prob']} | {c['diag']['saturation_index']} | "
                 f"{c['screening']['raw_macro_f1']} | {c['screening']['pc_macro_f1']} | {c['screening']['pmt_macro_f1']} |")
    L.append("")
    gt = res["gate"]
    L.append(f"门控规则（固定规则，非拟合）：信任 BBSE iff 源负例均值概率 ≤ 0.1 且 饱和指数 ≤ 2；BBSE 可信定义为 Pearson r ≥ 0.7。")
    L.append(f"跨 {gt['n_cells']} 个格子：TP {gt['confusion']['tp']} / TN {gt['confusion']['tn']} / FP {gt['confusion']['fp']} / FN {gt['confusion']['fn']}，"
             f"准确率 {gt['accuracy']}；log10(饱和指数+1) 与 r 的 Spearman {gt['spearman_log_sat_vs_r']}；源负例均值概率与 r 的 Spearman {gt['spearman_neg_vs_r']}。")
    with open(os.path.join(OUT, "e9_transforms.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e9_transforms.json/.md", flush=True)


if __name__ == "__main__":
    main()
