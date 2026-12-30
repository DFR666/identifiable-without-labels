"""E4d pilot: per-detection (r,k) "decided" rule with per-species FNR/FPR budgets.

Author: Fengrui Dong

Rule: pair (r,k) is auto-decided iff p_{r,k} >= b_k (decide present) or p_{r,k} <= a_k (decide absent);
otherwise the pair is abstained. Prediction: present iff p_{r,k} >= b_k.
Per-species calibration on source cal: a_k = alpha-quantile of p_k among positives (controls FNR),
b_k = (1-alpha)-quantile of p_k among negatives (controls FPR).
Metrics: pair coverage (overall / on positives / on negatives), per-species FNR and FPR among accepted pairs
(mean, max, violation fraction), abstained pairs per clip, clip-level review cost (any abstained pair).
Arms: focal-calibrated -> soundscape (shift) and soundscape-calibrated -> soundscape (in-domain 70/15/15).
Writes outputs/e4d_per_detection.json / .md.
"""
import glob
import json
import os

import numpy as np

from e2b_per_shift import predict, train_mlp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
ALPHAS = [0.05, 0.10, 0.20]
MIN_POS = 10


def calibrate(P, Y, alpha, beta=None, iters=6):
    """Per-species (a_k, b_k) solving FNR <= alpha and FPR <= beta on the calibration set.

    FNR_k = P(p<=a|y=1) / [P(p<=a|y=1) + P(p>=b|y=1)]  ->  set P(p<=a|y=1) = alpha/(1-alpha) * recall(b)
    FPR_k = P(p>=b|y=0) / [P(p<=a|y=0) + P(p>=b|y=0)]  ->  set P(p>=b|y=0) = beta/(1-beta) * P(p<=a|y=0)
    """
    beta = alpha if beta is None else beta
    K = P.shape[1]
    a = np.zeros(K)
    b = np.ones(K)
    Yb = Y > 0.5
    for k in range(K):
        pk = P[:, k]
        pos = pk[Yb[:, k]]
        neg = pk[~Yb[:, k]]
        if len(pos) == 0 or len(neg) == 0:
            continue
        bk = 0.5
        ak = 0.0
        for _ in range(iters):
            r = float(np.mean(pos >= bk))
            target_a = min(alpha / (1.0 - alpha) * r, 0.49)
            ak = float(np.quantile(pos, target_a)) if target_a > 0 else 0.0
            frac_le = float(np.mean(neg <= ak))
            tail = min(beta / (1.0 - beta) * frac_le, 0.49)
            bk = float(np.quantile(neg, 1.0 - tail)) if tail > 0 else 1.0
            bk = max(bk, ak)
        # final a update for the converged b (makes FNR <= alpha on cal)
        r = float(np.mean(pos >= bk))
        target_a = min(alpha / (1.0 - alpha) * r, 0.49)
        ak = float(np.quantile(pos, target_a)) if target_a > 0 else 0.0
        a[k] = ak
        b[k] = max(bk, ak)
    return a, b


def evaluate(P, Y, a, b, alpha):
    Yb = Y > 0.5
    abstain = (P > a[None, :]) & (P < b[None, :])
    accept = ~abstain
    pred = P >= b[None, :]
    # per-species FNR / FPR among accepted pairs
    fnr = np.full(P.shape[1], np.nan)
    fpr = np.full(P.shape[1], np.nan)
    for k in range(P.shape[1]):
        acc_pos = Yb[:, k] & accept[:, k]
        acc_neg = (~Yb[:, k]) & accept[:, k]
        if acc_pos.sum() >= MIN_POS:
            fnr[k] = float((~pred[acc_pos, k]).mean())
        if acc_neg.sum() >= MIN_POS:
            fpr[k] = float(pred[acc_neg, k].mean())
    ok_fnr = ~np.isnan(fnr)
    ok_fpr = ~np.isnan(fpr)
    # all-accept reference: no abstention, prediction present iff p >= b_k
    fnr_all = np.where(Yb.sum(0) >= MIN_POS, ((~pred) & Yb).sum(0) / np.maximum(Yb.sum(0), 1), np.nan)
    fpr_all = np.where((~Yb).sum(0) >= MIN_POS, (pred & (~Yb)).sum(0) / np.maximum((~Yb).sum(0), 1), np.nan)
    out = {
        "pair_coverage": round(float(accept.mean()), 4),
        "pair_coverage_pos": round(float((Yb & accept).sum() / max(Yb.sum(), 1)), 4),
        "pair_coverage_neg": round(float(((~Yb) & accept).sum() / max((~Yb).sum(), 1)), 4),
        "abstained_pairs_per_clip": round(float(abstain.sum(1).mean()), 2),
        "clip_review_cost": round(float(abstain.any(1).mean()), 4),
        "clip_auto_report": round(float((~abstain.any(1)).mean()), 4),
        "n_species_fnr": int(ok_fnr.sum()), "n_species_fpr": int(ok_fpr.sum()),
        "fnr_mean": round(float(np.nanmean(fnr)), 4) if ok_fnr.any() else None,
        "fnr_max": round(float(np.nanmax(fnr)), 4) if ok_fnr.any() else None,
        "fnr_viol_frac": round(float(np.mean(fnr[ok_fnr] > alpha)), 4) if ok_fnr.any() else None,
        "fpr_mean": round(float(np.nanmean(fpr)), 4) if ok_fpr.any() else None,
        "fpr_max": round(float(np.nanmax(fpr)), 4) if ok_fpr.any() else None,
        "fpr_viol_frac": round(float(np.mean(fpr[ok_fpr] > alpha)), 4) if ok_fpr.any() else None,
        "all_accept_fnr_mean": round(float(np.nanmean(fnr_all)), 4),
        "all_accept_fpr_mean": round(float(np.nanmean(fpr_all)), 4),
    }
    return out


def main():
    lm = json.load(open(os.path.join(OUT, "e1b_label_map.json"), encoding="utf-8"))
    te_bn = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
    te_pc = np.load(os.path.join(OUT, "e1b_test_perch.npz"), allow_pickle=True)
    tr = np.load(os.path.join(OUT, "e1b_train_birdnet.npz"), allow_pickle=True)
    trp = np.load(os.path.join(OUT, "e1b_train_perch.npz"), allow_pickle=True)
    Yte = te_bn["y"].astype(np.float32)
    K = Yte.shape[1]
    files_bn = np.array([str(f) for f in te_bn["files"]])
    idxp = {str(f): i for i, f in enumerate(te_pc["files"])}
    op = np.array([idxp[f] for f in files_bn])
    Xte_bn = te_bn["emb"].astype(np.float32)
    bn_idx = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
    L = np.full((len(Yte), K), np.nan, np.float32)
    for k, c in enumerate(bn_idx):
        if c >= 0:
            L[:, k] = te_bn["logits"][:, c]
    Pt_bn = np.where(np.isnan(L), 0.0, 1.0 / (1.0 + np.exp(-np.clip(L, -30, 30)))).astype(np.float32)
    Lp = te_pc["logits"][op].astype(np.float32)
    Pt_pc = np.where(np.isnan(Lp), 0.0, 1.0 / (1.0 + np.exp(-np.clip(Lp, -30, 30)))).astype(np.float32)

    rec_p = np.array([str(f).split("#")[0] for f in trp["files"]])

    def zs_src(mode):
        parts = sorted(glob.glob(os.path.join(OUT, "e2b_zs_parts", f"zs_{mode}_s*.npz")))
        Ls, Fs = [], []
        for p in parts:
            z = np.load(p, allow_pickle=True)
            Ls.append(z["logits"]); Fs.append(z["files"])
        Ls = np.concatenate(Ls); Fs = np.array([str(f) for f in np.concatenate(Fs)])
        o = np.array([{f: i for i, f in enumerate(Fs)}[f] for f in rec_p])
        Ls = Ls[o]
        return np.where(np.isnan(Ls), 0.0, 1.0 / (1.0 + np.exp(-np.clip(Ls, -30, 30)))).astype(np.float32)

    Ps_bn, Ps_pc = zs_src("birdnet"), zs_src("perch")

    # focal split (60/25/15)
    rec = np.array([str(f).split("#")[0] for f in tr["files"]])
    urec = np.unique(rec)
    perm = np.random.RandomState(0).permutation(urec)
    n_cal, n_test = int(0.25 * len(urec)), int(0.15 * len(urec))
    cal_rec = set(perm[:n_cal]); test_rec = set(perm[n_cal:n_cal + n_test])
    is_cal = np.array([r in cal_rec for r in rec])
    is_test = np.array([r in test_rec for r in rec])
    is_fit = ~is_cal & ~is_test
    is_cal_p = np.array([r in cal_rec for r in rec_p])
    X, Y = tr["emb"].astype(np.float32), tr["y"].astype(np.float32)
    model, mu, sd = train_mlp(X[is_fit], Y[is_fit], seed=0)
    Ph = predict(model, mu, sd, X)
    focal = {
        "head_birdnet": (Ph[is_cal], Y[is_cal], Pt_bn, Yte),
        "zeroshot_birdnet": (Ps_bn[is_cal_p], trp["y"][is_cal_p].astype(np.float32), Pt_bn, Yte),
        "zeroshot_perch": (Ps_pc[is_cal_p], trp["y"][is_cal_p].astype(np.float32), Pt_pc, Yte),
    }
    # soundscape split 70/15/15
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(Yte))
    ntr, nva = int(0.55 * len(Yte)), int(0.15 * len(Yte))
    itr, iva, ite = idx[:ntr], idx[ntr:ntr + nva], idx[ntr + nva:]
    model2, mu2, sd2 = train_mlp(Xte_bn[itr], Yte[itr], seed=0)
    Ph2 = predict(model2, mu2, sd2, Xte_bn)
    indomain = {
        "head_birdnet_soundscape": (Ph2[iva], Yte[iva], Ph2[ite], Yte[ite]),
        "zeroshot_birdnet": (Pt_bn[iva], Yte[iva], Pt_bn[ite], Yte[ite]),
        "zeroshot_perch": (Pt_pc[iva], Yte[iva], Pt_pc[ite], Yte[ite]),
    }
    res = {"alphas": ALPHAS, "rule": "per-pair decided (p<=a_k or p>=b_k), present iff p>=b_k",
           "arms": {"focal_calibrated_to_soundscape": {}, "soundscape_calibrated": {}}}
    for arm, d in [("focal_calibrated_to_soundscape", focal), ("soundscape_calibrated", indomain)]:
        for sname, (Pc, Yc, Pe, Ye) in d.items():
            out = {"by_alpha": {}}
            for alpha in ALPHAS:
                a, b = calibrate(Pc, Yc, alpha)
                m = evaluate(Pe, Ye, a, b, alpha)
                m.update({"cal_pair_coverage": round(float(((Pc <= a[None, :]) | (Pc >= b[None, :])).mean()), 4),
                          "a_quantiles": [round(float(v), 4) for v in np.quantile(a, [0.25, 0.5, 0.75])],
                          "b_quantiles": [round(float(v), 4) for v in np.quantile(b, [0.25, 0.5, 0.75])]})
                out["by_alpha"][str(alpha)] = m
                print(f"[{arm}/{sname}] alpha={alpha}: pair_cov={m['pair_coverage']} (pos {m['pair_coverage_pos']}, neg {m['pair_coverage_neg']}) "
                      f"abstain_pairs/clip={m['abstained_pairs_per_clip']} clip_review={m['clip_review_cost']} "
                      f"FNR mean/max/viol={m['fnr_mean']}/{m['fnr_max']}/{m['fnr_viol_frac']} "
                      f"FPR mean/max/viol={m['fpr_mean']}/{m['fpr_max']}/{m['fpr_viol_frac']} "
                      f"all-accept FNR {m['all_accept_fnr_mean']}", flush=True)
            res["arms"][arm][sname] = out
    with open(os.path.join(OUT, "e4d_per_detection.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E4d pilot：逐检测 (r,k) '已决'规则（每物种 FNR/FPR 预算）", "",
             "- 规则：p_k ≤ a_k（决为无）或 p_k ≥ b_k（决为有）才自动决定该对，否则该对弃答送审；预测 = {k: p_k ≥ b_k}。",
             "- 校准（源校准集每物种分位）：a_k = p_k | y_k=1 的 α 分位（控 FNR），b_k = p_k | y_k=0 的 1−α 分位（控 FPR）。",
             "- 指标：对级覆盖（总体/正/负）、每物种 FNR/FPR（接受对中，均值/最大/违反比例）、每片段弃答对数、片段级复核成本（含任一弃答对的片段比例）。", ""]
    for arm, d in res["arms"].items():
        lines.append(f"## {arm}")
        lines.append("")
        lines.append("| 信号 | α | 对覆盖 | 正对覆盖 | 负对覆盖 | 弃答对/片段 | 片段复核成本 | FNR 均值/最大/违反 | FPR 均值/最大/违反 | 全接受 FNR |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for sname, s in d.items():
            for alpha in ALPHAS:
                m = s["by_alpha"][str(alpha)]
                lines.append(f"| {sname} | {alpha} | {m['pair_coverage']} | {m['pair_coverage_pos']} | {m['pair_coverage_neg']} | "
                             f"{m['abstained_pairs_per_clip']} | {m['clip_review_cost']} | "
                             f"{m['fnr_mean']}/{m['fnr_max']}/{m['fnr_viol_frac']} | "
                             f"{m['fpr_mean']}/{m['fpr_max']}/{m['fpr_viol_frac']} | {m['all_accept_fnr_mean']} |")
        lines.append("")
    with open(os.path.join(OUT, "e4d_per_detection.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
