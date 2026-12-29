"""E10 (item 11): is the score-quality gate a validated reliability predictor?

Author: Fengrui Dong

Reads the 40 dataset x model x score-representation cells of outputs/e9_transforms.json and asks whether
the fixed gate (source negative mean probability <= 0.1 and saturation index <= 2) can be replaced or
matched by a fitted reliability predictor using the same score-only diagnostics. Evaluates
leave-one-dataset-out (LODO), leave-one-model-out (LOMO) and leave-one-representation-out (LORO)
cross-validation for (a) binary reliability (BBSE Pearson r >= 0.7), and (b) continuous r (linear).
Writes outputs/e10_gate.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

from e9_common import OUT

FEATS = {
    "2diag": ["lneg", "lsat"],
    "2diag_sep": ["lneg", "lsat", "sep"],
    "diag_neg": ["lneg"],
    "diag_sat": ["lsat"],
}
NAMES = {"lneg": "log10(source negative mean prob + 1e-6)", "lsat": "log10(saturation index + 1)",
         "sep": "source separation (mean mu1 - mu0)"}


def load_cells():
    j = json.load(open(os.path.join(OUT, "e9_transforms.json"), encoding="utf-8"))
    rows = []
    for c in j["cells"]:
        rows.append({
            "dataset": c["dataset"], "model": c["model"], "transform": c["transform"],
            "r": float(c["bbse"]["pearson"]),
            "lneg": float(np.log10(c["diag"]["source_neg_mean_prob"] + 1e-6)),
            "lsat": float(np.log10(c["diag"]["saturation_index"] + 1.0)),
            "sep": float(c["diag"]["source_sep_mean"]),
            "neg": float(c["diag"]["source_neg_mean_prob"]),
            "sat": float(c["diag"]["saturation_index"]),
        })
    return j, rows


def confusion(y, pred):
    y = np.asarray(y, int); pred = np.asarray(pred, int)
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": round((tp + tn) / max(len(y), 1), 3),
            "balanced_accuracy": round(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)), 3)}


def cv_eval(rows, y, cols, group_key, C=1.0, kind="logistic"):
    groups = sorted({r[group_key] for r in rows})
    pred = np.zeros(len(rows))
    for g in groups:
        te = np.array([r[group_key] == g for r in rows])
        tr = ~te
        X = np.array([[r[c] for c in cols] for r in rows])
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        if kind == "logistic":
            m = LogisticRegression(C=C, max_iter=2000).fit(Xtr, y[tr])
            pred[te] = m.predict_proba(Xte)[:, 1]
        else:
            m = Ridge(alpha=1.0).fit(Xtr, y[tr])
            pred[te] = m.predict(Xte)
    return pred


def main():
    j, rows = load_cells()
    y = np.array([1 if r["r"] >= 0.7 else 0 for r in rows])
    r = np.array([r["r"] for r in rows])
    res = {"n_cells": len(rows), "n_reliable": int(y.sum()), "n_unreliable": int((1 - y).sum()),
           "fixed_rule": {"rule": j["gate"]["rule"], "reliable_defined_as": "Pearson r >= 0.7",
                          "confusion": confusion(y, [(rr["neg"] <= 0.1) and (rr["sat"] <= 2) for rr in rows])},
           "models": {}}
    for fname, cols in FEATS.items():
        X = np.array([[rr[c] for c in cols] for rr in rows])
        # in-sample fit (for coefficients)
        sc = StandardScaler().fit(X)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
        coef = {c: round(float(w), 3) for c, w in zip(cols, m.coef_[0])}
        entry = {"features": cols, "coef_standardized": coef, "intercept": round(float(m.intercept_[0]), 3)}
        for gname, gkey in [("LODO", "dataset"), ("LOMO", "model"), ("LORO", "transform")]:
            p = cv_eval(rows, y, cols, gkey)
            entry[gname] = {
                "confusion": confusion(y, (p >= 0.5).astype(int)),
                "auc": round(float(roc_auc_score(y, p)), 3),
                "brier": round(float(brier_score_loss(y, p)), 3),
            }
            if gname == "LODO":
                entry["LODO"]["pred_prob"] = [round(float(v), 3) for v in p]
        # continuous r with Ridge (LODO / LOMO)
        for gname, gkey in [("LODO", "dataset"), ("LOMO", "model")]:
            pr = cv_eval(rows, r, cols, gkey, kind="ridge")
            ss_res = float(np.sum((r - pr) ** 2)); ss_tot = float(np.sum((r - r.mean()) ** 2))
            entry["ridge_" + gname] = {
                "r2": round(1 - ss_res / max(ss_tot, 1e-12), 3),
                "mae": round(float(np.mean(np.abs(r - pr))), 3),
                "spearman": round(float(spearmanr(pr, r)[0]), 3),
            }
        res["models"][fname] = entry
    # per-cell table (for inspection)
    res["cells"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in rr.items()} for rr in rows]

    with open(os.path.join(OUT, "e10_gate.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    L = ["# E10 门控可靠性预测器（40 格交叉验证）", "",
         f"40 格 = 4 数据集 × 2 模型 × 5 种分数表示；可信 = BBSE Pearson r ≥ 0.7（{int(y.sum())} 可信 / {int((1 - y).sum())} 不可信）。",
         "", "## 固定规则 vs 拟合预测器", "",
         "| 规则/模型 | 特征 | 评估 | TP | TN | FP | FN | 准确率 | 平衡准确率 | AUC | Brier |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    cf = res["fixed_rule"]["confusion"]
    L.append(f"| 固定规则 | neg≤0.1 且 sat≤2 | — | {cf['tp']} | {cf['tn']} | {cf['fp']} | {cf['fn']} | {cf['accuracy']:.3f} | {cf['balanced_accuracy']:.3f} | — | — |")
    for fname, e in res["models"].items():
        for gname in ["LODO", "LOMO", "LORO"]:
            c = e[gname]["confusion"]
            L.append(f"| logistic ({fname}) | {', '.join(e['features'])} | {gname} | {c['tp']} | {c['tn']} | {c['fp']} | {c['fn']} | {c['accuracy']:.3f} | {c['balanced_accuracy']:.3f} | {e[gname]['auc']:.3f} | {e[gname]['brier']:.3f} |")
    L += ["", "## 标准化系数（全数据拟合，仅作解释）", ""]
    for fname, e in res["models"].items():
        L.append(f"- {fname}: " + ", ".join(f"{k}={v}" for k, v in e["coef_standardized"].items()) + f"; intercept={e['intercept']}")
    L += ["", "## 连续 r 的岭回归（交叉验证）", "",
          "| 特征 | 评估 | R² | MAE | Spearman |", "|---|---|---|---|---|"]
    for fname, e in res["models"].items():
        for gname in ["LODO", "LOMO"]:
            d = e["ridge_" + gname]
            L.append(f"| {fname} | {gname} | {d['r2']:.3f} | {d['mae']:.3f} | {d['spearman']:.3f} |")
    with open(os.path.join(OUT, "e10_gate.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("saved e10_gate.json/.md")
    print("\n".join(L[:14]))


if __name__ == "__main__":
    main()
