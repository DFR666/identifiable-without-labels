"""E12 (item 13): error bounds for label-free prior estimation and prior-matched screening.

Author: Fengrui Dong

Verifies, on the four BirdSet soundscape datasets (BirdNET zero-shot, labelled target), the propositions
stated in Methods 2.11 / Appendix S2:
  P1  exact per-class decomposition and bound:
        q_hat_k - q_k = [q_k (mu1T - mu1S) + (1 - q_k)(mu0T - mu0S)] / (mu1S - mu0S)
        |q_hat_k - q_k| <= [q_k |dmu1_k| + (1 - q_k) |dmu0_k|] / s_k
  P2  clipping at [eps, 1-eps] is a projection: per-class error does not increase for q in [eps, 1-eps],
        the clipped total mass is >= K eps, and the floor increment is sum_{q_hat<eps} (eps - q_hat)
  P3  PMT screening: the predicted positive rate of the PMT threshold equals q_hat_k (up to 1/n), and
        |Recall_k(q_hat_k) - Recall_k(q_k)| <= |q_hat_k - q_k| * rho_k,
        rho_k = sup_t P(Y_k=1 | p_k = t) / q_k <= 1 / q_k.
Also reads outputs/e10_multilabel.json for the CM-BBSE perturbation identity/bound if present.
Writes outputs/e12_theory.json / .md.
"""
import json
import os

import numpy as np

from e9_common import OUT, DS, load_logits, sigmoid
from e6_route1 import bbse, prior_metrics

EPS = 0.01


def pmt_rate_recall(P, Y, q, mask=None):
    """For each class: threshold at quantile 1-q, predicted positive rate, recall, threshold."""
    n, K = P.shape
    rate = np.zeros(K); rec = np.zeros(K); thr = np.zeros(K)
    y = (Y > 0.5)
    for k in range(K):
        t = np.quantile(P[:, k], 1.0 - q[k])
        thr[k] = t
        pred = P[:, k] >= t
        rate[k] = pred.mean()
        pos = y[:, k]
        rec[k] = (pred & pos).sum() / max(pos.sum(), 1)
    return rate, rec, thr


def rho_estimate(p, y, qk, nbins=100):
    """Empirical sup_bin P(Y=1 | p in bin) / q_k using equal-mass bins of p."""
    order = np.argsort(p)
    bins = np.array_split(order, nbins)
    vals = []
    for b in bins:
        if len(b) >= 5:
            vals.append(y[b].mean())
    if not vals:
        return 1.0 / max(qk, 1e-6)
    return float(max(vals) / max(qk, 1e-6))


def main():
    res = {"eps": EPS, "datasets": {}}
    for ds in DS:
        d = load_logits(ds, "birdnet")
        mask = d["mask"]
        Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, sigmoid(d["Ls"][:, mask])).astype(np.float64)
        Pt = np.where(np.isnan(d["Lt"][:, mask]), 0.0, sigmoid(d["Lt"][:, mask])).astype(np.float64)
        Ys = d["Ys"][:, mask].astype(np.float64)
        Yt = d["Yt"][:, mask].astype(np.float64)
        K = Ys.shape[1]
        ps, qt = Ys.mean(0), Yt.mean(0)
        mu1s = np.zeros(K); mu0s = np.zeros(K); mu1t = np.zeros(K); mu0t = np.zeros(K)
        for k in range(K):
            a = Ys[:, k] > 0.5; b = Yt[:, k] > 0.5
            mu1s[k] = Ps[a, k].mean() if a.sum() > 0 else np.nan
            mu0s[k] = Ps[~a, k].mean() if (~a).sum() > 0 else np.nan
            mu1t[k] = Pt[b, k].mean() if b.sum() > 0 else np.nan
            mu0t[k] = Pt[~b, k].mean() if (~b).sum() > 0 else np.nan
        m = Pt.mean(0)
        s = mu1s - mu0s
        q_raw = ps.copy(); valid = []
        for k in range(K):
            if not np.isfinite(mu1s[k]) or not np.isfinite(mu0s[k]) or not np.isfinite(mu1t[k]) or not np.isfinite(mu0t[k]):
                continue
            if s[k] < 0.05:
                continue
            q_raw[k] = (m[k] - mu0s[k]) / s[k]
            valid.append(k)
        valid = np.array(valid)
        q_hat = np.clip(q_raw, EPS, 1 - EPS)
        q_bbse = bbse(Ps, Ys, Pt)

        k = valid
        d1 = mu1t[k] - mu1s[k]; d0 = mu0t[k] - mu0s[k]; sk = s[k]
        err = q_raw[k] - qt[k]
        pred = (qt[k] * d1 + (1 - qt[k]) * d0) / sk
        B = (qt[k] * np.abs(d1) + (1 - qt[k]) * np.abs(d0)) / sk
        identity_resid = float(np.max(np.abs(err - pred)))
        cover = float(np.mean(np.abs(err) <= B + 1e-12))
        tight_sum = float(B.sum() / max(np.abs(err).sum(), 1e-12))
        tight_mean = float(B.mean() / max(np.abs(err).mean(), 1e-12))
        tv_unnorm = float(0.5 * np.abs(err).sum())
        tv_bound = float(0.5 * B.sum())
        # signed mass decomposition
        mass_unclipped = float(q_raw.sum())
        mass_raw01 = float(np.clip(q_raw, 0.0, 1.0).sum())
        mass_clipped = float(q_hat.sum())
        term_d1 = float(np.sum(qt[k] * d1 / sk))
        term_d0 = float(np.sum((1 - qt[k]) * d0 / sk))
        mass_excess_actual = float(mass_unclipped - qt.sum())
        mass_excess_pred = term_d1 + term_d0
        floor_inc = float(np.sum(np.maximum(EPS - q_raw, 0.0)))
        ceil_dec = float(np.sum(np.maximum(q_raw - (1 - EPS), 0.0)))
        n_floor = int(np.sum(q_raw < EPS)); n_ceil = int(np.sum(q_raw > 1 - EPS))
        inside = (qt >= EPS) & (qt <= 1 - EPS)
        clip_viol_inside = int(np.sum((np.abs(q_hat - qt) > np.abs(q_raw - qt) + 1e-12) & inside))
        clip_viol = int(np.sum(np.abs(q_hat - qt) > np.abs(q_raw - qt) + 1e-12))
        n_outside = int(np.sum(~inside))
        # P3: PMT rate and recall
        rate_q, rec_q, thr_q = pmt_rate_recall(Pt, Yt, np.clip(qt, EPS, 1 - EPS))
        rate_h, rec_h, thr_h = pmt_rate_recall(Pt, Yt, q_hat)
        # classes with enough positives for recall comparison
        pos_counts = Yt.sum(0)
        kk = [j for j in valid if pos_counts[j] >= max(20, 0.02 * len(Pt))]
        drec = np.abs(rec_h[kk] - rec_q[kk])
        dq = np.abs(q_hat[kk] - qt[kk])
        rho = np.array([rho_estimate(Pt[:, j], (Yt[:, j] > 0.5).astype(float), qt[j]) for j in kk])
        B3 = dq * rho
        B3_univ = dq / np.maximum(qt[kk], 1e-6)
        cover3 = float(np.mean(drec <= B3 + 1e-9))
        cover3u = float(np.mean(drec <= B3_univ + 1e-9))
        # CM-BBSE bound pulled from e10_multilabel.json (plain form, labelled target)
        cm = None
        p_cm = os.path.join(OUT, "e10_multilabel.json")
        if os.path.exists(p_cm):
            cmj = json.load(open(p_cm, encoding="utf-8"))["cells"].get(f"{ds}/birdnet/labelled")
            if cmj:
                cm = cmj["cm_bound"]
        rec = {
            "K": int(K), "n_valid": int(len(k)), "n_classes": int(K),
            "identity_max_resid": identity_resid,
            "bound_cover_frac": round(cover, 4),
            "mean_abs_err": round(float(np.abs(err).mean()), 4),
            "mean_bound": round(float(B.mean()), 4),
            "sum_err": round(float(np.abs(err).sum()), 3),
            "sum_bound": round(float(B.sum()), 3),
            "tightness_sum": round(tight_sum, 2), "tightness_mean": round(tight_mean, 2),
            "tv_unnorm": round(tv_unnorm, 3), "tv_bound": round(tv_bound, 3),
            "mass_true": round(float(qt.sum()), 3), "mass_unclipped": round(mass_unclipped, 3),
            "mass_raw01": round(mass_raw01, 3),
            "mass_clipped": round(mass_clipped, 3),
            "mass_excess_actual": round(mass_excess_actual, 3),
            "mass_excess_predicted": round(mass_excess_pred, 3),
            "mass_term_mu1_drop": round(term_d1, 3), "mass_term_mu0_rise": round(term_d0, 3),
            "floor_increment": round(floor_inc, 3), "ceiling_decrement": round(ceil_dec, 3),
            "n_at_floor": n_floor, "n_at_ceiling": n_ceil,
            "K_eps": round(float(K * EPS), 3),
            "clip_violations": clip_viol, "clip_violations_inside": clip_viol_inside,
            "n_q_outside_eps_interval": n_outside,
            "pmt_max_rate_gap": round(float(np.max(np.abs(rate_h - q_hat))), 4),
            "pmt_recall_err_mean": round(float(drec.mean()), 4),
            "pmt_recall_bound_mean": round(float(B3.mean()), 4),
            "pmt_recall_bound_cover": round(cover3, 4),
            "pmt_universal_bound_cover": round(cover3u, 4),
            "pmt_universal_bound_mean": round(float(B3_univ.mean()), 4),
            "cm_bound": cm,
        }
        res["datasets"][ds] = rec
        print(f"[{ds}] ident_resid {identity_resid:.1e} cover {cover:.3f} tight {tight_sum:.2f} "
              f"mass true {qt.sum():.2f} raw {mass_unclipped:.2f} clip {mass_clipped:.2f} "
              f"pred {mass_excess_pred:.2f} act {mass_excess_actual:.2f} floor {floor_inc:.2f} "
              f"recall err {drec.mean():.3f} bound {B3.mean():.3f} cover {cover3:.2f}/{cover3u:.2f}", flush=True)

    with open(os.path.join(OUT, "e12_theory.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    L = ["# E12 理论界与数值验证（BirdNET 零样本，有标签目标）", "",
         "P1 精确分解：q̂_k − q_k = [q_k Δμ1_k + (1−q_k) Δμ0_k] / s_k；界 B_k = [q_k|Δμ1_k| + (1−q_k)|Δμ0_k|] / s_k。",
         "P2 截断投影：逐类误差不增；总量下界 Kε；底部位移 Σ_{q̂<ε}(ε−q̂)。",
         "P3 PMT：预测正例率 = q̂_k（±1/n）；召回误差 ≤ |q̂_k−q_k|·ρ_k，ρ_k = sup_t P(Y_k=1|p_k=t)/q_k ≤ 1/q_k。", "",
         "## P1 精确分解与界", "",
         "| 数据集 | 有效类 | 恒等式最大残差 | 界覆盖 | 平均|误差| | 平均界 | Σ界/Σ|误差| | TV（未归一） | TV 界 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for ds, r in res["datasets"].items():
        L.append(f"| {ds} | {r['n_valid']} | {r['identity_max_resid']:.1e} | {r['bound_cover_frac']:.3f} | {r['mean_abs_err']:.4f} | {r['mean_bound']:.4f} | {r['tightness_sum']:.2f} | {r['tv_unnorm']:.3f} | {r['tv_bound']:.3f} |")
    L += ["", "## P1/P2 总量偏差分解与截断底", "",
          "| 数据集 | 真值总量 | 原始总量（无界） | 0–1 截断总量 | 裁剪总量 [ε,1−ε] | 实际超额（原始） | 分解预测（μ1 项 + μ0 项） | 底部位移 | 顶部削减 | 底部类数 | 顶部类数 | Kε | 区间内逐类不增违反 | q 在区间外类数 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds, r in res["datasets"].items():
        L.append(f"| {ds} | {r['mass_true']:.2f} | {r['mass_unclipped']:.2f} | {r['mass_raw01']:.2f} | {r['mass_clipped']:.2f} | {r['mass_excess_actual']:.2f} | {r['mass_excess_predicted']:.2f} ({r['mass_term_mu1_drop']:.2f} + {r['mass_term_mu0_rise']:.2f}) | {r['floor_increment']:.2f} | {r['ceiling_decrement']:.2f} | {r['n_at_floor']} | {r['n_at_ceiling']} | {r['K_eps']:.2f} | {r['clip_violations_inside']} | {r['n_q_outside_eps_interval']} |")
    L += ["", "## P3 PMT 召回误差界", "",
          "| 数据集 | PMT 预测率最大偏差 | 平均召回误差 | 平均界（ρ_k 估计） | 界覆盖 | 平均普适界（1/q_k） | 普适界覆盖 |",
          "|---|---|---|---|---|---|---|"]
    for ds, r in res["datasets"].items():
        L.append(f"| {ds} | {r['pmt_max_rate_gap']:.4f} | {r['pmt_recall_err_mean']:.4f} | {r['pmt_recall_bound_mean']:.4f} | {r['pmt_recall_bound_cover']:.3f} | {r['pmt_universal_bound_mean']:.4f} | {r['pmt_universal_bound_cover']:.3f} |")
    if any(r["cm_bound"] for r in res["datasets"].values()):
        L += ["", "## CM-BBSE 扰动恒等式（来自 e10_multilabel）", "",
              "| 数据集 | ||A_S⁺||₂ | ||q̂−q|| 实际 | ||A_S⁺ r|| 预测 | 比值 | 上界 ||A_S⁺||₂||r|| |", "|---|---|---|---|---|---|"]
        for ds, r in res["datasets"].items():
            c = r["cm_bound"]
            if c:
                L.append(f"| {ds} | {c['norm_Aplus']:.1f} | {c['norm_dq_actual']:.3f} | {c['norm_dq_predicted']:.3f} | {c['ratio']:.2f} | {c['bound_val']:.3f} |")
    with open(os.path.join(OUT, "e12_theory.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("saved e12_theory.json/.md")


if __name__ == "__main__":
    main()
