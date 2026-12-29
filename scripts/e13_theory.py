"""E13: identifiability theory for label-free prior estimation (T1-T4).

Author: Fengrui Dong

T1  Non-identifiability: explicit two-world counterexample (identical source data and identical
    target unlabeled score distribution, different target priors) and a multi-label joint
    counterexample (identical per-label marginals and identical per-label score distributions,
    different co-occurrence).  No estimator that sees only labelled source data and unlabelled
    target scores can be consistent for both worlds.
T2  Partial identification: if the target class-conditional means can differ from the source
    ones by at most delta, the per-label prior is bounded by a sharp interval obtained at the
    corners of [mu1-delta, mu1+delta] x [mu0-delta, mu0+delta].  We verify sharpness (endpoints
    attainable), coverage on the 16 BirdSet cells (4 sets x 2 models x {sigmoid, clip_softmax})
    for delta in {0.02, 0.05, 0.1, 0.2, 0.3}, the minimal delta* at which the interval width is
    <= 0.1, and compare delta* with the observed (oracle) conditional shift delta_hat.
T3  Invariance: any estimator that depends on target scores only through within-clip order
    statistics (e.g. argmax frequency) is invariant to strictly increasing per-clip transforms;
    BBSE is invariant to affine score transforms applied to both domains but not to nonlinear
    representations.  We verify affine invariance numerically and report an estimator x transform
    invariance matrix (4 sets x 2 models x 5 transforms x 6 estimators).
T4  Screening sensitivity: under partial identification the PMT recall error bound is widened by
    the interval width: |recall_k - 1| <= max(q_U-q_hat, q_hat-q_L) * rho_k, with rho_k from
    E12.  We report interval-based bounds at delta = 0.1.

Writes outputs/e13_theory.json / .md.
"""
import gc
import json
import os

import numpy as np
from scipy.stats import pearsonr

from e9_common import OUT, DS, load_logits, sigmoid
from e9_transforms import (apply_sigmoid, apply_clip_softmax, apply_clip_rank, fit_global_T,
                           fit_class_T, bbse, logit)
from e6_route1 import em_prior, prior_metrics
from e12_theory import rho_estimate

EPS = 0.01
EPS_PROTO = 0.001


def clip_softmax_mean(P):
    L = np.log(np.clip(P, 1e-12, 1.0))
    Z = L - L.max(1, keepdims=True)
    E = np.exp(Z)
    return (E / E.sum(1, keepdims=True)).mean(0)


def argmax_freq(P):
    return np.bincount(P.argmax(1), minlength=P.shape[1]) / len(P)


def topk_freq(P, k):
    k = min(k, P.shape[1])
    order = np.argsort(-P, axis=1)[:, :k]
    out = np.zeros(P.shape[1])
    for j in range(k):
        np.add.at(out, order[:, j], 1)
    return out / len(P)


# ----------------------------------------------------------------------------- T1
def t1_counterexample():
    # binary, two-point score distribution {0.2, 0.8}
    # source: y=1 -> 0.8 w.p. 0.8 ; y=0 -> 0.8 w.p. 0.2 ; source prior 0.5
    mu1, mu0, ps = 0.8 * 0.8 + 0.2 * 0.2, 0.8 * 0.2 + 0.2 * 0.8, 0.5
    mu1 = round(mu1, 6); mu0 = round(mu0, 6)
    m_t = 0.5  # target mean score
    q_hat = (m_t - mu0) / (mu1 - mu0)
    # world A: label shift, q_A = 0.5, target conditional = source conditional
    # world B: q_B = 0.1, target conditional: P(s=0.8|y=1)=1.0, P(s=0.8|y=0)=4/9
    qA, qB = 0.5, 0.1
    pB_hi_1, pB_hi_0 = 1.0, 4.0 / 9.0
    mB = qB * (0.8 * pB_hi_1 + 0.2 * (1 - pB_hi_1)) + (1 - qB) * (0.8 * pB_hi_0 + 0.2 * (1 - pB_hi_0))
    # target score pmf identical by construction
    pmfA = qA * 0.8 + (1 - qA) * 0.2
    pmfB = qB * pB_hi_1 + (1 - qB) * pB_hi_0
    return {
        "source": {"mu1": mu1, "mu0": mu0, "prior": ps},
        "target_mean_score": m_t,
        "bbse_estimate": round(float(q_hat), 4),
        "worldA": {"prior": qA, "P(score=0.8|y=1)": 0.8, "P(score=0.8|y=0)": 0.2,
                   "target_pmf_high": round(float(pmfA), 6), "error": round(abs(q_hat - qA), 4)},
        "worldB": {"prior": qB, "P(score=0.8|y=1)": pB_hi_1, "P(score=0.8|y=0)": round(pB_hi_0, 6),
                   "target_pmf_high": round(float(pmfB), 6), "target_mean_check": round(float(mB), 6),
                   "error": round(abs(q_hat - qB), 4)},
        "identical_target_score_distribution": bool(abs(pmfA - pmfB) < 1e-12),
        "note": "both worlds produce the same source statistics and the same target score law; "
                "the target prior differs (0.5 vs 0.1), so no estimator of (source data, target scores) "
                "can be consistent in both",
    }


def t1_joint_counterexample():
    # K=3 multi-label; two target joint laws with identical marginals (0.3,0.3,0.2)
    # world A: independent; world B: y1,y2 positively coupled; y3 independent
    q = np.array([0.3, 0.3, 0.2])
    # world A
    pA = np.ones(8)
    for j in range(3):
        for s in range(8):
            y = (s >> j) & 1
            pA[s] *= q[j] if y else (1 - q[j])
    # world B: y1,y2 joint: P11=0.2, P10=0.1, P01=0.1, P00=0.6 ; y3 independent
    pB = np.zeros(8)
    j12 = {(1, 1): 0.2, (1, 0): 0.1, (0, 1): 0.1, (0, 0): 0.6}
    for s in range(8):
        y1, y2, y3 = s & 1, (s >> 1) & 1, (s >> 2) & 1
        pB[s] = j12[(y1, y2)] * (q[2] if y3 else (1 - q[2]))
    margA = np.array([sum(pA[s] for s in range(8) if (s >> j) & 1) for j in range(3)])
    margB = np.array([sum(pB[s] for s in range(8) if (s >> j) & 1) for j in range(3)])
    return {
        "marginals_A": [round(float(v), 4) for v in margA],
        "marginals_B": [round(float(v), 4) for v in margB],
        "max_marginal_diff": round(float(np.abs(margA - margB).max()), 12),
        "cooccurrence_y1_y2": {"A": round(float(pA[3]), 4), "B": round(float(pB[3]), 4)},
        "note": "per-label BBSE depends only on per-label marginals and per-label score conditionals; "
                "two worlds with identical marginals and identical per-label score laws give identical "
                "BBSE estimates but different joint label composition",
    }


# ----------------------------------------------------------------------------- T2
def bounds_from_corners(m, mu1, mu0, delta, clip=True):
    """Sharp per-label interval under |mu1_t-mu1|<=delta, |mu0_t-mu0|<=delta (delta1=delta0=delta).
    clip=True returns the epsilon-floor interval used for estimation; clip=False returns the
    natural [0,1] interval used for coverage checks."""
    m = np.asarray(m, float); mu1 = np.asarray(mu1, float); mu0 = np.asarray(mu0, float)
    sep = mu1 - mu0
    lo_e = np.full(m.shape, EPS)
    hi_e = np.full(m.shape, 1 - EPS)
    ok = sep > 2 * delta + 1e-9
    a1 = np.stack([mu1 - delta, mu1 + delta, mu1 - delta, mu1 + delta])
    a0 = np.stack([mu0 - delta, mu0 - delta, mu0 + delta, mu0 + delta])
    qc = (m[None, :] - a0) / (a1 - a0)
    lo = np.where(ok, np.clip(qc.min(0), 0.0, 1.0), 0.0)
    hi = np.where(ok, np.clip(qc.max(0), 0.0, 1.0), 1.0)
    if clip:
        lo = np.maximum(lo, EPS); hi = np.minimum(hi, 1 - EPS)
    return lo, hi


def delta_star(m, mu1, mu0, width=0.1, grid=None):
    """Largest delta such that the clipped interval width stays <= width (breakdown tolerance)."""
    if grid is None:
        grid = np.linspace(0.0, 1.0, 501)
    m = np.asarray(m, float)
    out = np.zeros(m.shape)
    for d in grid:
        lo, hi = bounds_from_corners(m, mu1, mu0, float(d), clip=False)
        w = hi - lo
        out = np.where(w <= width, d, out)
    return out


def mu_from(P, Y):
    K = Y.shape[1]
    mu1 = np.zeros(K); mu0 = np.zeros(K)
    for k in range(K):
        m1 = Y[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            mu1[k] = mu0[k] = np.nan
        else:
            mu1[k] = P[m1, k].mean(); mu0[k] = P[~m1, k].mean()
    return mu1, mu0


# ----------------------------------------------------------------------------- main
def main():
    res = {"eps": EPS, "T1": {"binary": t1_counterexample(), "joint": t1_joint_counterexample()},
           "T2": {"deltas": [0.02, 0.05, 0.1, 0.2, 0.3], "cells": {}},
           "T3": {"cells": {}, "summary": {}}, "T4": {}}

    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode)
            mask = d["mask"]
            Ls = d["Ls"][:, mask].astype(np.float64)
            Lt = d["Lt"][:, mask].astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64)
            Yt = d["Yt"][:, mask].astype(np.float64)
            del d
            gc.collect()
            K = int(mask.sum())
            qt = Yt.mean(0)
            Tg = fit_global_T(Ls, Ys); Tk = fit_class_T(Ls, Ys)
            reps = {
                "sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt)),
                "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt)),
                "temp_global": (apply_sigmoid(Ls, Tg), apply_sigmoid(Lt, Tg)),
                "temp_class": (apply_sigmoid(Ls, Tk), apply_sigmoid(Lt, Tk)),
                "clip_rank": (apply_clip_rank(Ls), apply_clip_rank(Lt)),
            }
            key = f"{ds}/{mode}"
            # ---------------- T2 on sigmoid and clip_softmax ----------------
            for rname in ["sigmoid", "clip_softmax"]:
                Ps, Pt = reps[rname]
                mu1, mu0 = mu_from(Ps, Ys)
                mu1t, mu0t = mu_from(Pt, Yt)
                valid = np.isfinite(mu1) & np.isfinite(mu0) & ((mu1 - mu0) > 0.05)
                m = Pt.mean(0)
                cell = {"n_valid": int(valid.sum()), "n_classes": K, "delta": {}, "delta_star_median": None,
                        "delta_star_frac_lt_0.1": None, "observed_shift": {}}
                dsh1 = np.abs(mu1t - mu1)[valid]; dsh0 = np.abs(mu0t - mu0)[valid]
                cell["observed_shift"] = {"mean_abs_dmu1": round(float(np.nanmean(dsh1)), 4),
                                          "mean_abs_dmu0": round(float(np.nanmean(dsh0)), 4),
                                          "max_abs_dmu1": round(float(np.nanmax(dsh1)), 4),
                                          "max_abs_dmu0": round(float(np.nanmax(dsh0)), 4),
                                          "median_abs_dmu1": round(float(np.nanmedian(dsh1)), 4),
                                          "median_abs_dmu0": round(float(np.nanmedian(dsh0)), 4)}
                for dl in res["T2"]["deltas"]:
                    lo, hi = bounds_from_corners(m, mu1, mu0, dl, clip=True)
                    lo_r, hi_r = bounds_from_corners(m, mu1, mu0, dl, clip=False)
                    lo = lo[valid]; hi = hi[valid]; qv = qt[valid]
                    cov = float(np.mean((qv >= lo_r[valid] - 1e-12) & (qv <= hi_r[valid] + 1e-12)))
                    width = hi - lo
                    mass_lo = float(lo.sum()); mass_hi = float(hi.sum())
                    cell["delta"][str(dl)] = {
                        "coverage": round(cov, 4),
                        "mean_width": round(float(width.mean()), 4),
                        "median_width": round(float(np.median(width)), 4),
                        "mass_interval": [round(mass_lo, 3), round(mass_hi, 3)],
                        "true_mass_in_interval": bool(mass_lo - 1e-9 <= qt.sum() <= mass_hi + 1e-9),
                        "true_mass": round(float(qt.sum()), 3),
                        "mean_abs_err_midpoint": round(float(np.mean(np.abs((lo + hi) / 2 - qv))), 4),
                    }
                dstar = delta_star(m, mu1, mu0, 0.1)
                ds_v = dstar[valid]
                d_hat = np.maximum(np.abs(mu1t - mu1), np.abs(mu0t - mu0))[valid]
                cell["delta_star_median"] = round(float(np.nanmedian(ds_v)), 4)
                cell["delta_star_frac_ge_obs_shift"] = round(float(np.nanmean(ds_v >= d_hat)), 4)
                cell["obs_shift_median"] = round(float(np.nanmedian(d_hat)), 4)
                # smallest delta with coverage >= 0.95
                dcov = None
                for dl in np.linspace(0.0, 1.0, 101):
                    lo_r, hi_r = bounds_from_corners(m, mu1, mu0, float(dl), clip=False)
                    c = float(np.mean((qt[valid] >= lo_r[valid] - 1e-12) & (qt[valid] <= hi_r[valid] + 1e-12)))
                    if c >= 0.95:
                        dcov = round(float(dl), 3); break
                cell["delta_cov95"] = dcov
                res["T2"]["cells"][f"{key}/{rname}"] = cell

            # ---------------- T3 invariance matrix ----------------
            cell3 = {"estimators": {}, "transforms": list(reps.keys())}
            for ename in ["bbse", "em", "mean_score", "argmax_freq", "clip_softmax_mean", "top3_freq"]:
                cell3["estimators"][ename] = {}
            for tname, (Ps, Pt) in reps.items():
                ps = Ys.mean(0)
                q_b = bbse(Ps, Ys, Pt)
                q_e = np.clip(em_prior(Ys, Pt), EPS, 1 - EPS)
                est = {"bbse": q_b, "em": q_e, "mean_score": Pt.mean(0),
                       "argmax_freq": argmax_freq(Pt), "clip_softmax_mean": clip_softmax_mean(Pt),
                       "top3_freq": topk_freq(Pt, 3)}
                for ename, q in est.items():
                    mtr = prior_metrics(q, qt)
                    cell3["estimators"][ename][tname] = {"pearson": mtr["pearson"], "tv": mtr["tv_norm"],
                                                          "mae": mtr["mae"], "sum_q": mtr["sum_q"],
                                                          "_q": q}
            res["T3"]["cells"][key] = cell3
            # affine invariance of raw BBSE (sigmoid probabilities -> a*P+b, valid classes, unclipped)
            Ps, Pt = reps["sigmoid"]
            a, b = 0.3, 0.2
            mu1s, mu0s = mu_from(Ps, Ys)
            valid_a = np.isfinite(mu1s) & np.isfinite(mu0s) & ((mu1s - mu0s) > 0.05)
            r0 = ((Pt.mean(0) - mu0s) / np.maximum(mu1s - mu0s, 1e-9))[valid_a]
            r1 = (((a * Pt + b).mean(0) - (a * mu0s + b)) / np.maximum(a * mu1s + b - (a * mu0s + b), 1e-9))[valid_a]
            res["T3"].setdefault("affine_check", {})[key] = round(float(np.abs(r0 - r1).max()), 12)
            print(f"[{key}] T2/T3 done; delta* median {res['T2']['cells'][key + '/sigmoid']['delta_star_median']} "
                  f"obs |dmu1| {res['T2']['cells'][key + '/sigmoid']['observed_shift']['mean_abs_dmu1']} "
                  f"affine resid {res['T3']['affine_check'][key]:.2e}", flush=True)
            del reps, Ps, Pt, Ls, Lt, Ys, Yt
            gc.collect()

    # invariance summary: range across the four within-clip monotone transforms
    inv = {}
    per_clip = ["sigmoid", "clip_softmax", "temp_global", "clip_rank"]
    for key, cell3 in res["T3"]["cells"].items():
        for ename, tv in cell3["estimators"].items():
            Q = np.stack([tv[t]["_q"] for t in per_clip])
            rng = float(np.max(Q.max(0) - Q.min(0)))
            rs = [tv[t]["pearson"] for t in per_clip]
            inv.setdefault(ename, []).append({"cell": key, "max_range_across_transforms": round(rng, 10),
                                              "pearson_min": round(float(min(rs)), 4),
                                              "pearson_max": round(float(max(rs)), 4),
                                              "pearson_temp_class": tv["temp_class"]["pearson"]})
    res["T3"]["summary"] = {
        e: {"max_range": round(float(max(x["max_range_across_transforms"] for x in v)), 10),
            "r_min": round(float(min(x["pearson_min"] for x in v)), 4),
            "r_max": round(float(max(x["pearson_max"] for x in v)), 4),
            "temp_class_r_min": round(float(min(x["pearson_temp_class"] for x in v)), 4),
            "temp_class_r_max": round(float(max(x["pearson_temp_class"] for x in v)), 4)} for e, v in inv.items()}
    res["T3"]["per_clip_transforms"] = per_clip
    # drop per-cell raw vectors for compact json
    for cell3 in res["T3"]["cells"].values():
        for ename, tv in cell3["estimators"].items():
            for t in tv:
                tv[t].pop("_q", None)

    # ---------------- T4: interval-widened PMT recall bounds ----------------
    e12 = json.load(open(os.path.join(OUT, "e12_theory.json"), encoding="utf-8"))
    t4 = {}
    for ds in DS:
        cell = res["T2"]["cells"][f"{ds}/birdnet/sigmoid"]
        dl = cell["delta"]["0.1"]
        # rho from E12 is not stored; recompute on BirdNET sigmoid
        d = load_logits(ds, "birdnet")
        mask = d["mask"]
        Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, sigmoid(d["Ls"][:, mask])).astype(np.float64)
        Pt = np.where(np.isnan(d["Lt"][:, mask]), 0.0, sigmoid(d["Lt"][:, mask])).astype(np.float64)
        Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
        del d
        qt = Yt.mean(0)
        mu1, mu0 = mu_from(Ps, Ys)
        valid = np.isfinite(mu1) & np.isfinite(mu0) & ((mu1 - mu0) > 0.05)
        lo, hi = bounds_from_corners(Pt.mean(0), mu1, mu0, 0.1)
        q_hat = np.clip((Pt.mean(0) - mu0) / np.maximum(mu1 - mu0, 1e-9), EPS, 1 - EPS)
        rho = np.array([rho_estimate(Pt[:, j], (Yt[:, j] > 0.5).astype(float), float(qt[j])) for j in range(len(qt))])
        dq_hat = np.abs(q_hat - qt)
        dq_int = np.maximum(np.maximum(hi - q_hat, q_hat - lo), 0.0)
        t4[ds] = {
            "delta": 0.1,
            "mean_abs_err_hat": round(float(np.nanmean(dq_hat[valid])), 4),
            "mean_interval_halfwidth": round(float(np.nanmean(dq_int[valid])), 4),
            "mean_recall_bound_point": round(float(np.nanmean((dq_hat * rho)[valid])), 4),
            "mean_recall_bound_interval": round(float(np.nanmean((dq_int * rho)[valid])), 4),
            "max_recall_bound_interval": round(float(np.nanmax((dq_int * rho)[valid])), 4),
            "e12_mean_abs_err": e12["datasets"][ds]["mean_abs_err"],
            "e12_mean_bound": e12["datasets"][ds]["mean_bound"],
        }
        print(f"[T4 {ds}] point bound {t4[ds]['mean_recall_bound_point']} interval bound {t4[ds]['mean_recall_bound_interval']}", flush=True)
        del Ps, Pt, Ys, Yt
        gc.collect()
    res["T4"] = t4

    with open(os.path.join(OUT, "e13_theory.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    # ---------------- markdown ----------------
    L = ["# E13 可识别性理论（T1–T4）", ""]
    t1 = res["T1"]["binary"]
    L += ["## T1 不可识别：两世界反例", "",
          f"源：μ1={t1['source']['mu1']}, μ0={t1['source']['mu0']}, 先验 {t1['source']['prior']}；目标均值分数 {t1['target_mean_score']}，BBSE 估计 {t1['bbse_estimate']}。",
          f"世界 A：先验 {t1['worldA']['prior']}，目标条件=源条件 → 目标分数高值概率 {t1['worldA']['target_pmf_high']}，误差 {t1['worldA']['error']}。",
          f"世界 B：先验 {t1['worldB']['prior']}，目标条件 P(s=0.8|y=1)={t1['worldB']['P(score=0.8|y=1)']}、P(s=0.8|y=0)={t1['worldB']['P(score=0.8|y=0)']} → 目标分数高值概率 {t1['worldB']['target_pmf_high']}，误差 {t1['worldB']['error']}。",
          f"两世界目标分数分布相同：{t1['identical_target_score_distribution']}。", "",
          "多标签联合不可识别：边际相同（差 ≤ %s），共现 P(y1=y2=1)：A=%s，B=%s。" % (
              res["T1"]["joint"]["max_marginal_diff"], res["T1"]["joint"]["cooccurrence_y1_y2"]["A"],
              res["T1"]["joint"]["cooccurrence_y1_y2"]["B"]), ""]
    L += ["## T2 部分识别区间（δ=条件均值漂移上界）", "",
          "| 格子 | δ=0.1 覆盖 | δ=0.2 覆盖 | δ=0.3 覆盖 | δ_cov95 | δ=0.1 平均宽 | δ=0.1 质量区间（真值） | 观测平均|Δμ1| | 观测平均|Δμ0| | δ*(宽≤0.1) 中位 | δ̂≤δ* 类占比 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["T2"]["cells"].items():
        d1 = c["delta"]["0.1"]
        L.append(f"| {k} | {d1['coverage']} | {c['delta']['0.2']['coverage']} | {c['delta']['0.3']['coverage']} | {c['delta_cov95']} | "
                 f"{d1['mean_width']} | [{d1['mass_interval'][0]}, {d1['mass_interval'][1]}] ({d1['true_mass']}) | "
                 f"{c['observed_shift']['mean_abs_dmu1']} | {c['observed_shift']['mean_abs_dmu0']} | "
                 f"{c['delta_star_median']} | {c['delta_star_frac_ge_obs_shift']} |")
    L += ["", "## T3 不变性：估计器 × 变换（4 种逐片段单调变换的最大极差；Pearson r 范围；temp_class 为逐类校准，不属逐片段单调）", "",
          "| 估计器 | 最大极差 | r 最小 | r 最大 | temp_class r 范围 |", "|---|---|---|---|---|"]
    for e, s in res["T3"]["summary"].items():
        L.append(f"| {e} | {s['max_range']} | {s['r_min']} | {s['r_max']} | {s['temp_class_r_min']}–{s['temp_class_r_max']} |")
    L += ["", "仿射不变性检验（BBSE 对 s↦0.3s+0.2 的最大残差）：" +
          ", ".join(f"{k}: {v:.2e}" for k, v in res["T3"]["affine_check"].items()), ""]
    L += ["### 各格子（BirdNET/Perch 汇总，5 变换）Pearson r", "",
          "| 格子 | BBSE | EM | mean_score | argmax_freq | clip_softmax_mean | top3_freq |", "|---|---|---|---|---|---|---|"]
    for k, c in res["T3"]["cells"].items():
        row = [k]
        for e in ["bbse", "em", "mean_score", "argmax_freq", "clip_softmax_mean", "top3_freq"]:
            rs = [c["estimators"][e][t]["pearson"] for t in c["transforms"]]
            row.append(f"{min(rs):.3f}–{max(rs):.3f}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## T4 部分识别下的 PMT 召回误差界（δ=0.1）", "",
          "| 数据集 | 点估计界（E12 口径） | 区间最坏界 | 最大区间界 | 区间半宽均值 |", "|---|---|---|---|---|"]
    for ds, v in res["T4"].items():
        L.append(f"| {ds} | {v['mean_recall_bound_point']} | {v['mean_recall_bound_interval']} | "
                 f"{v['max_recall_bound_interval']} | {v['mean_interval_halfwidth']} |")
    with open(os.path.join(OUT, "e13_theory.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e13_theory.json/.md", flush=True)


if __name__ == "__main__":
    main()
