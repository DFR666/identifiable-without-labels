"""E4c: GC-CRC with the revised "all-species decided" acceptance rule.

Author: Fengrui Dong

Rule (v2.8 proposal): clip r is auto-reported iff for every species k the score is decided, i.e.
p_{r,k} >= b_k (confident presence) or p_{r,k} <= a_k (confident absence); otherwise the clip is reviewed.
Prediction = {k: p_{r,k} >= 0.5}. Per-species selective FNR R_k = P(y_k=1, A, p_k < 0.5) / P(y_k=1, A).
Thresholds: per-species (a_k, b_k) from source quantiles at a common level tau (b_k = Q_{1-tau}(p_k | y_k=1),
a_k = Q_tau(p_k | y_k=0)); tau calibrated on source cal for max per-species risk <= alpha.
Two arms: focal-calibrated -> soundscape target (shift), and soundscape-calibrated -> soundscape test (in-domain).
Signals: BirdNET head (6clip, focal-trained for the shift arm; soundscape-trained for the in-domain arm),
BirdNET zero-shot sigmoid, Perch zero-shot sigmoid.
Writes outputs/e4c_decided.json / .md.
"""
import json
import os

import numpy as np

from e2b_per_shift import predict, train_mlp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
ALPHAS = [0.05, 0.10, 0.20]
MIN_POS = 10
MIN_DEN_CAL = 5


def accept_decided(P, a, b):
    return np.all((P >= b[None, :]) | (P <= a[None, :]), axis=1)


def thresholds(P, Y, tau):
    K = P.shape[1]
    a = np.zeros(K)
    b = np.ones(K)
    Yb = Y > 0.5
    for k in range(K):
        pk = P[:, k]
        if Yb[:, k].any():
            b[k] = float(np.quantile(pk[Yb[:, k]], max(1.0 - tau, 0.0)))
        if (~Yb[:, k]).any():
            a[k] = float(np.quantile(pk[~Yb[:, k]], min(max(tau, 0.0), 1.0)))
    return a, b


def risks(P, Y, A):
    Yb = Y > 0.5
    pred = P >= 0.5
    acc = Yb & A[:, None]
    den = acc.sum(0)
    num = (acc & (~pred)).sum(0)
    return num, den


def calibrate(Pc, Yc, alpha):
    taus = np.concatenate([[0.0], np.linspace(0.01, 1.0, 40)])
    for tau in taus[::-1]:
        a, b = thresholds(Pc, Yc, tau)
        A = accept_decided(Pc, a, b)
        if A.sum() == 0:
            continue
        num, den = risks(Pc, Yc, A)
        ok = (den < MIN_DEN_CAL) | (num / np.maximum(den, 1) <= alpha)
        if ok.all():
            return float(tau), a, b, True
    a, b = thresholds(Pc, Yc, 0.0)
    A = accept_decided(Pc, a, b)
    num, den = risks(Pc, Yc, A)
    ok = (den < MIN_DEN_CAL) | (num / np.maximum(den, 1) <= alpha)
    return 0.0, a, b, bool(ok.all())


def metrics(P, Y, A, alpha):
    num, den = risks(P, Y, A)
    ok = den >= MIN_POS
    R = np.where(ok, num / np.maximum(den, 1), np.nan)
    Yb = Y > 0.5
    w = Yb.mean(0)
    cov = np.where(Yb.sum(0) > 0, (Yb & A[:, None]).sum(0) / np.maximum(Yb.sum(0), 1), 0.0)
    pred = P >= 0.5
    out = {"auto_accept": round(float(A.mean()), 4), "review_cost": round(float(1 - A.mean()), 4),
           "coverage_pos": round(float(np.sum(w * cov) / np.sum(w)), 4),
           "n_species_eval": int(ok.sum()),
           "mean_pred_labels_accepted": round(float(pred[A].sum(1).mean()), 3) if A.any() else None}
    if ok.any():
        out.update({"mean_R": round(float(np.nanmean(R)), 4), "max_R": round(float(np.nanmax(R)), 4),
                    "n_violating": int(np.sum(R[ok] > alpha)), "viol_frac": round(float(np.mean(R[ok] > alpha)), 4)})
    else:
        out.update({"mean_R": None, "max_R": None, "n_violating": 0, "viol_frac": None})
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
    Xte_pc = te_pc["emb"][op].astype(np.float32)

    # zero-shot target probabilities
    bn_idx = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
    L = np.full((len(Yte), K), np.nan, np.float32)
    for k, c in enumerate(bn_idx):
        if c >= 0:
            L[:, k] = te_bn["logits"][:, c]
    Pt_bn = np.where(np.isnan(L), 0.0, 1.0 / (1.0 + np.exp(-np.clip(L, -30, 30)))).astype(np.float32)
    Lp = te_pc["logits"][op].astype(np.float32)
    Pt_pc = np.where(np.isnan(Lp), 0.0, 1.0 / (1.0 + np.exp(-np.clip(Lp, -30, 30)))).astype(np.float32)

    # zero-shot focal probabilities (first 5 s clip per recording)
    import glob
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

    # splits: focal recordings (60/25/15) for the shift arm
    rec = np.array([str(f).split("#")[0] for f in tr["files"]])
    urec = np.unique(rec)
    perm = np.random.RandomState(0).permutation(urec)
    n_cal, n_test = int(0.25 * len(urec)), int(0.15 * len(urec))
    cal_rec = set(perm[:n_cal]); test_rec = set(perm[n_cal:n_cal + n_test])
    is_cal = np.array([r in cal_rec for r in rec])
    is_test = np.array([r in test_rec for r in rec])
    is_fit = ~is_cal & ~is_test
    is_cal_p = np.array([r in cal_rec for r in rec_p])
    is_test_p = np.array([r in test_rec for r in rec_p])
    X, Y = tr["emb"].astype(np.float32), tr["y"].astype(np.float32)
    model, mu, sd = train_mlp(X[is_fit], Y[is_fit], seed=0)
    focal = {
        "head_birdnet": {"Pcal": predict(model, mu, sd, X[is_cal]), "Ycal": Y[is_cal],
                         "Pfoc": predict(model, mu, sd, X[is_test]), "Yfoc": Y[is_test],
                         "Pt": predict(model, mu, sd, Xte_bn), "Yt": Yte},
        "zeroshot_birdnet": {"Pcal": Ps_bn[is_cal_p], "Ycal": trp["y"][is_cal_p].astype(np.float32),
                             "Pfoc": Ps_bn[is_test_p], "Yfoc": trp["y"][is_test_p].astype(np.float32),
                             "Pt": Pt_bn, "Yt": Yte},
        "zeroshot_perch": {"Pcal": Ps_pc[is_cal_p], "Ycal": trp["y"][is_cal_p].astype(np.float32),
                           "Pfoc": Ps_pc[is_test_p], "Yfoc": trp["y"][is_test_p].astype(np.float32),
                           "Pt": Pt_pc, "Yt": Yte},
    }
    # in-domain arm: soundscape 70/15/15
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(Yte))
    ntr, nva = int(0.7 * len(Yte)), int(0.15 * len(Yte))
    itr, iva, ite = idx[:ntr], idx[ntr:ntr + nva], idx[ntr + nva:]
    model2, mu2, sd2 = train_mlp(Xte_bn[itr], Yte[itr], seed=0)
    Ph = predict(model2, mu2, sd2, Xte_bn)
    indomain = {
        "head_birdnet_soundscape": {"Pcal": Ph[iva], "Ycal": Yte[iva], "Pt": Ph[ite], "Yt": Yte[ite]},
        "zeroshot_birdnet": {"Pcal": Pt_bn[iva], "Ycal": Yte[iva], "Pt": Pt_bn[ite], "Yt": Yte[ite]},
        "zeroshot_perch": {"Pcal": Pt_pc[iva], "Ycal": Yte[iva], "Pt": Pt_pc[ite], "Yt": Yte[ite]},
    }
    res = {"alphas": ALPHAS, "rule": "all species decided (p>=b_k or p<=a_k), per-species quantile thresholds",
           "arms": {"focal_calibrated_to_soundscape": {}, "soundscape_calibrated": {}}}
    for arm, d in [("focal_calibrated_to_soundscape", focal), ("soundscape_calibrated", indomain)]:
        for sname, s in d.items():
            out = {"by_alpha": {}}
            for alpha in ALPHAS:
                tau, a, b, feas = calibrate(s["Pcal"], s["Ycal"], alpha)
                A = accept_decided(s["Pt"], a, b)
                m = metrics(s["Pt"], s["Yt"], A, alpha)
                m.update({"tau": round(tau, 3), "feasible_on_cal": feas,
                          "cal_auto_accept": round(float(accept_decided(s["Pcal"], a, b).mean()), 4)})
                if "Pfoc" in s:
                    m["focal_test"] = metrics(s["Pfoc"], s["Yfoc"], accept_decided(s["Pfoc"], a, b), alpha)
                out["by_alpha"][str(alpha)] = m
                print(f"[{arm}/{sname}] alpha={alpha}: tau={tau:.2f} cal_auto={m['cal_auto_accept']} "
                      f"target_auto={m['auto_accept']} meanR={m['mean_R']} maxR={m['max_R']} viol={m['viol_frac']} "
                      f"nsp={m['n_species_eval']} predlab={m['mean_pred_labels_accepted']}", flush=True)
            res["arms"][arm][sname] = out
    with open(os.path.join(OUT, "e4c_decided.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E4c GC-CRC 修订规则（全物种已决）", "",
             "- 规则：对每个物种 k 满足 p_k ≥ b_k（确信有）或 p_k ≤ a_k（确信无）才自动上报，否则整段送审；预测 = {k: p_k ≥ 0.5}；",
             "- 阈值：b_k = Q_{1−τ}(p_k | y_k=1)、a_k = Q_τ(p_k | y_k=0)（源校准集分位），τ 在源校准集上取满足全部 R_k ≤ α 的最大值。", ""]
    for arm, d in res["arms"].items():
        lines.append(f"## {arm}")
        lines.append("")
        lines.append("| 信号 | α | τ | 校准自动上报 | 目标自动上报 | 正样本覆盖 | 平均 R_k | 最大 R_k | 违反比例 | 每片段预测标签 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for sname, s in d.items():
            for alpha in ALPHAS:
                m = s["by_alpha"][str(alpha)]
                lines.append(f"| {sname} | {alpha} | {m['tau']} | {m['cal_auto_accept']} | {m['auto_accept']} | {m['coverage_pos']} | "
                             f"{m['mean_R']} | {m['max_R']} | {m['viol_frac']} | {m['mean_pred_labels_accepted']} |")
        lines.append("")
    with open(os.path.join(OUT, "e4c_decided.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
