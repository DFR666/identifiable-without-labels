"""E18: additional label-shift baselines (ACC, Beta-MLLS), target-anchored BBSE (TA-BBSE),
conservative PMT under partial identification, and a self-consistency remark (Q-BBSE).

Author: Fengrui Dong

Evaluated on the 13 protocol cells: 8 BirdSet dataset x model cells (sigmoid and clip-softmax
representations), 3 CEB backbones (BirdNET v2.4, Perch v2, BirdNET+ V3.0) and 2 XCM models.
Estimators: source prior, mean score, EM, anchor (argmax frequency), BBSE (sigmoid, clip-softmax),
ACC (classify-and-count, Forman 2008), Beta-MLLS (maximum-likelihood label shift with Beta
score densities, after Alexandari et al. 2020), TA-BBSE (BBSE with target-side pseudo-label
conditionals, shrinkage lambda = 0.5), Q-BBSE (self-consistent quantile BBSE; any q is a fixed
point), and conservative PMT using the lower partial-identification bound at delta = 0.1.
Writes outputs/e18_baselines.json / .md.
"""
import gc
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln, expit
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid, apply_clip_softmax, bbse
from e6_route1 import em_prior, prior_metrics, pmt_thresholds
from e13_theory import bounds_from_corners

EPS = 0.001


def bbse_final(Ps, Ys, Pt, eps=EPS):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    mu1 = np.zeros(K); mu0 = np.zeros(K)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            mu1[k] = mu0[k] = ps[k]
        else:
            mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean()
    sep = mu1 - mu0
    q = np.where(sep < 0.05, ps, (Pt.mean(0) - mu0) / np.maximum(sep, 1e-9))
    return np.clip(q, eps, 1 - eps)


def acc(Ps, Ys, Pt, eps=EPS, thr=0.5):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    q = np.zeros(K)
    rt = (Pt >= thr).mean(0)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            q[k] = ps[k]; continue
        tpr = (Ps[m1, k] >= thr).mean(); fpr = (Ps[~m1, k] >= thr).mean()
        q[k] = ps[k] if (tpr - fpr) < 0.05 else (rt[k] - fpr) / (tpr - fpr)
    return np.clip(q, eps, 1 - eps)


def fit_beta(x):
    x = np.clip(x, 1e-4, 1 - 1e-4)
    m = float(x.mean()); v = float(x.var())
    if v <= 1e-8 or m <= 0 or m >= 1:
        return 1.0, 1.0
    c = max(m * (1 - m) / v - 1.0, 0.1)
    return float(np.clip(m * c, 0.05, 60.0)), float(np.clip((1 - m) * c, 0.05, 60.0))


def beta_logpdf(x, a, b):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return (a - 1) * np.log(x) + (b - 1) * np.log(1 - x) - betaln(a, b)


def beta_mlls(Ps, Ys, Pt, eps=EPS):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    q = np.zeros(K)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() < 5 or (~m1).sum() < 5:
            q[k] = ps[k]; continue
        a1, b1 = fit_beta(Ps[m1, k]); a0, b0 = fit_beta(Ps[~m1, k])
        l1 = beta_logpdf(Pt[:, k], a1, b1); l0 = beta_logpdf(Pt[:, k], a0, b0)

        def nll(u):
            qq = np.clip(u, 1e-4, 1 - 1e-4)
            return -float(np.sum(np.logaddexp(np.log(qq) + l1, np.log(1 - qq) + l0)))

        r = minimize_scalar(nll, bounds=(1e-3, 1 - 1e-3), method="bounded", options={"xatol": 1e-3})
        q[k] = float(r.x)
    return np.clip(q, eps, 1 - eps)


def tabbse(Ps, Ys, Pt, lam=0.5, eps=EPS):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    mu1s = np.zeros(K); mu0s = np.zeros(K)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            mu1s[k] = mu0s[k] = ps[k]
        else:
            mu1s[k] = Ps[m1, k].mean(); mu0s[k] = Ps[~m1, k].mean()
    a = Pt.argmax(1)
    mu1t = mu1s.copy(); mu0t = mu0s.copy()
    for k in range(K):
        pos = a == k
        if pos.sum() >= 3:
            mu1t[k] = Pt[pos, k].mean()
        neg = ~pos
        if neg.sum() >= 3:
            thr = np.quantile(Pt[neg, k], 0.5)
            sel = neg & (Pt[:, k] <= thr)
            if sel.sum() >= 3:
                mu0t[k] = Pt[sel, k].mean()
    mu1 = (1 - lam) * mu1s + lam * mu1t
    mu0 = (1 - lam) * mu0s + lam * mu0t
    sep = mu1 - mu0
    q = np.where(sep < 0.05, ps, (Pt.mean(0) - mu0) / np.maximum(sep, 1e-9))
    return np.clip(q, eps, 1 - eps)


def qbbse_vacuity(Pt, q, eps=EPS):
    """One step of self-consistent quantile BBSE: returns (m - mu0)/(mu1 - mu0) with quantile split at 1-q."""
    K = Pt.shape[1]; m = Pt.mean(0); out = np.zeros(K)
    for k in range(K):
        t = np.quantile(Pt[:, k], 1 - np.clip(q[k], eps, 1 - eps))
        hi = Pt[:, k] >= t; lo = ~hi
        if hi.sum() == 0 or lo.sum() == 0:
            out[k] = q[k]; continue
        mu1 = Pt[hi, k].mean(); mu0 = Pt[lo, k].mean()
        out[k] = q[k] if (mu1 - mu0) < 1e-9 else (m[k] - mu0) / (mu1 - mu0)
    return out


def f1s(pred, Y):
    Yb = (Y > 0.5).astype(int)
    tp = (pred * Yb).sum(0); fp = (pred * (1 - Yb)).sum(0); fn = ((1 - pred) * Yb).sum(0)
    f1k = 2.0 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    return round(float(np.mean(f1k)), 4), round(float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1e-12)), 4)


def eval_cell(Pss, Pts, Psc, Ptc, Ys, Yt, label, rows, scr):
    K = Ys.shape[1]
    ps = Ys.mean(0); qt = Yt.mean(0)
    anchor_s = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
    anchor_c = np.bincount(Ptc.argmax(1), minlength=K) / len(Ptc)
    ests = {
        "source_prior": ps,
        "mean_score": Pts.mean(0),
        "em": np.clip(em_prior(Ys, Pts), EPS, 1 - EPS),
        "anchor": anchor_s,
        "bbse_sig": bbse_final(Pss, Ys, Pts),
        "bbse_cs": bbse_final(Psc, Ys, Ptc),
        "acc_sig": acc(Pss, Ys, Pts),
        "acc_cs": acc(Psc, Ys, Ptc),
        "beta_mlls_sig": beta_mlls(Pss, Ys, Pts),
        "beta_mlls_cs": beta_mlls(Psc, Ys, Ptc),
        "tabbse_cs": tabbse(Psc, Ys, Ptc, 0.5),
        "tabbse_sig": tabbse(Pss, Ys, Pts, 0.5),
    }
    qs = {}
    for nm, q in ests.items():
        m = prior_metrics(q, qt)
        rows.append({"cell": label, "method": nm, "r": m["pearson"], "rho": m["spearman"], "tv": m["tv_norm"],
                     "mae": m["mae"], "mass": m["sum_q"], "true_mass": round(float(qt.sum()), 3)})
        qs[nm] = q
    # screening with PMT on clip-softmax (the protocol representation): which prior gives best PMT?
    for nm in ["bbse_cs", "anchor", "acc_cs", "beta_mlls_cs", "tabbse_cs", "mean_score"]:
        q = qs[nm]
        pr = (Ptc >= pmt_thresholds(Ptc, q)[None, :]).astype(int)
        mf, mi = f1s(pr, Yt)
        scr.append({"cell": label, "prior": nm, "macro_f1": mf, "micro_f1": mi, "mass": round(float(q.sum()), 3)})
    # conservative PMT using the lower partial-identification bound (delta=0.1) from source sigmoid conditionals
    Kk = Ys.shape[1]
    mu1 = np.zeros(Kk); mu0 = np.zeros(Kk)
    for k in range(Kk):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            mu1[k] = mu0[k] = ps[k]
        else:
            mu1[k] = Pss[m1, k].mean(); mu0[k] = Pss[~m1, k].mean()
    lo, hi = bounds_from_corners(Pts.mean(0), mu1, mu0, 0.1, clip=True)
    for nm, q in [("pmt_lower_bound_d0.1", lo), ("pmt_midpoint_d0.1", 0.5 * (lo + hi))]:
        pr = (Ptc >= pmt_thresholds(Ptc, q)[None, :]).astype(int)
        mf, mi = f1s(pr, Yt)
        scr.append({"cell": label, "prior": nm, "macro_f1": mf, "micro_f1": mi, "mass": round(float(q.sum()), 3)})
    # Q-BBSE vacuity check on the sigmoid representation: one-step map from anchor vs from uniform
    for nm, q0 in [("qbbse_from_anchor", np.clip(anchor_s, EPS, 1 - EPS)), ("qbbse_from_uniform", np.full(K, 1.0 / K))]:
        q1 = qbbse_vacuity(Pts, q0)
        rows.append({"cell": label, "method": nm, "r": round(float(pearsonr(q1, qt)[0]), 4) if q1.std() > 0 else 0.0,
                     "rho": 0.0, "tv": round(float(prior_metrics(q1, qt)["tv_norm"]), 4),
                     "mae": round(float(prior_metrics(q1, qt)["mae"]), 4), "mass": round(float(q1.sum()), 3),
                     "true_mass": round(float(qt.sum()), 3),
                     "max_abs_diff_from_start": round(float(np.abs(q1 - q0).max()), 6)})


def main():
    rows = []; scr = []
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode)
            mask = d["mask"]
            Ls = d["Ls"][:, mask].astype(np.float64); Lt = d["Lt"][:, mask].astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
            del d; gc.collect()
            eval_cell(apply_sigmoid(Ls), apply_sigmoid(Lt), apply_clip_softmax(Ls), apply_clip_softmax(Lt),
                      Ys, Yt, f"{ds}/{mode[:2]}", rows, scr)
            print(f"[{ds}/{mode}] done", flush=True)
            del Ls, Lt, Ys, Yt; gc.collect()
    z = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    Ys = z["Ys"].astype(np.float64); Yt = z["Yt"].astype(np.float64)
    for key, name in [("bn", "CEB/BI"), ("pc", "CEB/PE"), ("bp", "CEB/BP")]:
        Ls = z[f"{key}_s"].astype(np.float64); Lt = z[f"{key}_t"].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        eval_cell(apply_sigmoid(Ls), apply_sigmoid(Lt), apply_clip_softmax(Ls), apply_clip_softmax(Lt), Ys, Yt, name, rows, scr)
        print(f"[{name}] done", flush=True)
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species, spdir = meta["species"], meta["spdir"]
    K = len(species)
    labs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    cols = []
    for c in species:
        sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
        cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
    cols = np.array(cols)
    z5 = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    Yall = np.eye(K)[z5["species_idx"]]
    src = z5["realm"] == "Nearctic"; tgt = z5["realm"] == "Neotropical"
    zp = np.load(os.path.join(OUT, "e10_xcm_perch.npz"), allow_pickle=True)
    for key, name in [("bn", "XCM/BI"), ("pc", "XCM/PE")]:
        L = z5["bn_logits"][:, cols].astype(np.float64) if key == "bn" else zp["logits"].astype(np.float64)
        eval_cell(apply_sigmoid(L[src]), apply_sigmoid(L[tgt]), apply_clip_softmax(L[src]), apply_clip_softmax(L[tgt]),
                  Yall[src], Yall[tgt], name, rows, scr)
        print(f"[{name}] done", flush=True)

    with open(os.path.join(OUT, "e18_baselines.json"), "w") as f:
        json.dump({"rows": rows, "screening": scr}, f, indent=1)

    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    cells = []
    for r in rows:
        if r["cell"] not in cells:
            cells.append(r["cell"])
    L = ["# E18 额外 label-shift 基线（ACC、Beta-MLLS）、TA-BBSE、部分识别保守 PMT 与 Q-BBSE 自一致性", "",
         "## 13 格平均（r / TV / MAE / |质量比-1|）", "", "| 方法 | 平均 r | 平均 TV | 平均 MAE | 平均质量误差 |", "|---|---|---|---|---|"]
    for m in methods:
        rs = [x["r"] for x in rows if x["method"] == m]
        tvs = [x["tv"] for x in rows if x["method"] == m]
        maes = [x["mae"] for x in rows if x["method"] == m]
        mr = [abs(x["mass"] / x["true_mass"] - 1) for x in rows if x["method"] == m]
        L.append(f"| {m} | {np.mean(rs):.3f} | {np.mean(tvs):.3f} | {np.mean(maes):.4f} | {np.mean(mr):.2f} |")
    L += ["", "## 逐格 r / TV / MAE（bbse_sig、bbse_cs、anchor、acc_sig、acc_cs、beta_mlls_sig、beta_mlls_cs、tabbse_cs）", "",
          "| 格子 | bbse_sig | bbse_cs | anchor | acc_sig | acc_cs | beta_sig | beta_cs | tabbse_cs |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        def g(m, f):
            for x in rows:
                if x["cell"] == c and x["method"] == m:
                    return x[f]
            return float("nan")
        ms = ["bbse_sig", "bbse_cs", "anchor", "acc_sig", "acc_cs", "beta_mlls_sig", "beta_mlls_cs", "tabbse_cs"]
        L.append(f"| {c} | " + " | ".join(f"{g(m,'r'):.3f}/{g(m,'tv'):.3f}/{g(m,'mae'):.3f}" for m in ms) + " |")
    L += ["", "## PMT 筛选（clip-softmax 表示）所用先验的 macro-F1 / micro-F1", "",
          "| 格子 | bbse_cs | anchor | acc_cs | beta_mlls_cs | tabbse_cs | mean_score | lower-bound δ=0.1 | midpoint δ=0.1 |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        d = {x["prior"]: x for x in scr if x["cell"] == c}
        L.append(f"| {c} | " + " | ".join(f"{d[p]['macro_f1']}/{d[p]['micro_f1']}" for p in
                 ["bbse_cs", "anchor", "acc_cs", "beta_mlls_cs", "tabbse_cs", "mean_score", "pmt_lower_bound_d0.1", "pmt_midpoint_d0.1"]) + " |")
    L += ["", "## Q-BBSE 自一致性检验（sigmoid 表示，一步映射）", "",
          "| 格子 | 起点 | 一步后 r | 一步后 TV | 与起点最大差 |", "|---|---|---|---|---|"]
    for r in rows:
        if r["method"].startswith("qbbse_"):
            L.append(f"| {r['cell']} | {r['method']} | {r['r']} | {r['tv']} | {r['max_abs_diff_from_start']} |")
    with open(os.path.join(OUT, "e18_baselines.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e18_baselines.json/.md", flush=True)


if __name__ == "__main__":
    main()
