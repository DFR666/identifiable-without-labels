"""E4: group-cost selective risk control (GC-CRC) on PER focal -> soundscape.

Author: Fengrui Dong

Rule: clip r is auto-reported iff D_r (predicted set at p >= 0.5) is non-empty and every k in D_r has
u_{r,k} = 1 - p_{r,k} <= lambda_k (per-species thresholds, intersection); otherwise the whole clip is reviewed.
Per-species selective risk: R_k = P(y_k=1, A_r, pred_k=0) / P(y_k=1, A_r).
Methods: all-auto, all-review, source-calibrated msp gate (RRC-like), pooled prior-weighted GC-CRC (oracle / estimated
weights), per-species GC-CRC (Bonferroni alpha/K and alpha), prior-adjusted gate, target-oracle per-species thresholds.
Signals: focal-trained BirdNET head (6 clips), BirdNET zero-shot sigmoid, Perch zero-shot sigmoid.
Writes outputs/e4_gc_crc.json / .md and outputs/figs/fig_e4_frontier.png, fig_e4_violation.png.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from e2b_per_shift import predict, train_mlp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIGS = os.path.join(OUT, "figs")
os.makedirs(FIGS, exist_ok=True)
ALPHAS = [0.05, 0.10, 0.20]
TAU_DET = 0.5
MIN_POS_EVAL = 10
MIN_DEN_CAL = 5
REPS = 20


def load_signals():
    tr = np.load(os.path.join(OUT, "e1b_train_birdnet.npz"), allow_pickle=True)
    te_bn = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
    te_pc = np.load(os.path.join(OUT, "e1b_test_perch.npz"), allow_pickle=True)
    lm = json.load(open(os.path.join(OUT, "e1b_label_map.json"), encoding="utf-8"))
    Yte = te_bn["y"].astype(np.float32)
    files_bn = np.array([str(f) for f in te_bn["files"]])
    idxp = {str(f): i for i, f in enumerate(te_pc["files"])}
    op = np.array([idxp[f] for f in files_bn])

    # splits by recording (same scheme as E2b)
    rec = np.array([str(f).split("#")[0] for f in tr["files"]])
    urec = np.unique(rec)
    perm = np.random.RandomState(0).permutation(urec)
    n_cal, n_test = int(0.25 * len(urec)), int(0.15 * len(urec))
    cal_rec = set(perm[:n_cal]); test_rec = set(perm[n_cal:n_cal + n_test])
    is_cal = np.array([r in cal_rec for r in rec])
    is_test = np.array([r in test_rec for r in rec])
    is_fit = ~is_cal & ~is_test

    X, Y = tr["emb"].astype(np.float32), tr["y"].astype(np.float32)
    model, mu, sd = train_mlp(X[is_fit], Y[is_fit], seed=0)
    sig = {}
    sig["head_birdnet"] = {"Pcal": predict(model, mu, sd, X[is_cal]), "Ycal": Y[is_cal],
                           "Pfoc": predict(model, mu, sd, X[is_test]), "Yfoc": Y[is_test],
                           "Pt": predict(model, mu, sd, te_bn["emb"].astype(np.float32)), "Yt": Yte}

    # zero-shot source logits (first 5 s clip per recording, 1 clip per recording)
    trp = np.load(os.path.join(OUT, "e1b_train_perch.npz"), allow_pickle=True)
    rec_p = np.array([str(f).split("#")[0] for f in trp["files"]])
    is_cal_p = np.array([r in cal_rec for r in rec_p])
    is_test_p = np.array([r in test_rec for r in rec_p])
    lm_bn = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
    import glob
    def zs_src(mode):
        parts = sorted(glob.glob(os.path.join(OUT, "e2b_zs_parts", f"zs_{mode}_s*.npz")))
        L, F = [], []
        for p in parts:
            z = np.load(p, allow_pickle=True); L.append(z["logits"]); F.append(z["files"])
        L = np.concatenate(L); F = np.array([str(f) for f in np.concatenate(F)])
        o = np.array([{f: i for i, f in enumerate(F)}[f] for f in rec_p])
        L = L[o]
        return np.where(np.isnan(L), 0.0, 1.0 / (1.0 + np.exp(-np.clip(L, -30, 30)))).astype(np.float32)
    Ls_bn = zs_src("birdnet"); Ls_pc = zs_src("perch")
    K = Yte.shape[1]
    Lt_bn = np.full((len(Yte), K), np.nan, dtype=np.float32)
    for k, c in enumerate(lm_bn):
        if c >= 0:
            Lt_bn[:, k] = te_bn["logits"][:, c]
    Pt_bn = np.where(np.isnan(Lt_bn), 0.0, 1.0 / (1.0 + np.exp(-np.clip(Lt_bn, -30, 30)))).astype(np.float32)
    Lt_pc = te_pc["logits"][op].astype(np.float32)
    Pt_pc = np.where(np.isnan(Lt_pc), 0.0, 1.0 / (1.0 + np.exp(-np.clip(Lt_pc, -30, 30)))).astype(np.float32)
    sig["zeroshot_birdnet"] = {"Pcal": Ls_bn[is_cal_p], "Ycal": trp["y"][is_cal_p].astype(np.float32),
                               "Pfoc": Ls_bn[is_test_p], "Yfoc": trp["y"][is_test_p].astype(np.float32),
                               "Pt": Pt_bn, "Yt": Yte}
    sig["zeroshot_perch"] = {"Pcal": Ls_pc[is_cal_p], "Ycal": trp["y"][is_cal_p].astype(np.float32),
                             "Pfoc": Ls_pc[is_test_p], "Yfoc": trp["y"][is_test_p].astype(np.float32),
                             "Pt": Pt_pc, "Yt": Yte}
    return sig


def accept_mask(P, lam):
    D = P >= TAU_DET
    u = 1.0 - P
    return D.any(1) & np.all((~D) | (u <= lam[None, :]), axis=1)


def species_risk(P, Y, A):
    Yb = Y > 0.5
    pred = P >= TAU_DET
    acc = Yb & A[:, None]
    den = acc.sum(0)
    num = (acc & (~pred)).sum(0)
    return num, den


def eval_metrics(P, Y, A, alpha_vec):
    num, den = species_risk(P, Y, A)
    ok = den >= MIN_POS_EVAL
    R = np.where(ok, num / np.maximum(den, 1), np.nan)
    Yb = Y > 0.5
    cov_k = np.where(Yb.sum(0) > 0, (Yb & A[:, None]).sum(0) / np.maximum(Yb.sum(0), 1), np.nan)
    w = Yb.mean(0)
    out = {"auto_accept": round(float(A.mean()), 4), "review_cost": round(float(1 - A.mean()), 4),
           "n_species_eval": int(ok.sum()),
           "coverage_pos": round(float(np.nansum(w * np.nan_to_num(cov_k)) / np.nansum(w)), 4)}
    if ok.any():
        out.update({"mean_R": round(float(np.nanmean(R)), 4), "median_R": round(float(np.nanmedian(R)), 4),
                    "max_R": round(float(np.nanmax(R)), 4),
                    "n_violating": int(np.sum(R[ok] > alpha_vec[ok])),
                    "viol_frac": round(float(np.mean(R[ok] > alpha_vec[ok])), 4),
                    "worst_violation": round(float(np.max(R[ok] - alpha_vec[ok])), 4)})
    else:
        out.update({"mean_R": None, "median_R": None, "max_R": None, "n_violating": 0,
                    "viol_frac": None, "worst_violation": None})
    pred = P >= TAU_DET
    out["mean_pred_labels_accepted"] = round(float(pred[A].sum(1).mean()), 3) if A.any() else None
    return out


def calibrate_shared(Pc, Yc, alpha, weights=None):
    D = Pc >= TAU_DET
    u = 1.0 - Pc
    vals = np.unique(np.concatenate([[0.0, 1.0], u[D]]))
    if len(vals) > 121:
        vals = np.unique(np.quantile(vals, np.linspace(0, 1, 121)))
    for lam_val in vals[::-1]:
        A = accept_mask(Pc, np.full(Pc.shape[1], lam_val))
        if A.sum() == 0:
            continue
        num, den = species_risk(Pc, Yc, A)
        if weights is None:
            ok = (den < MIN_DEN_CAL) | (num / np.maximum(den, 1) <= alpha)
            if ok.all():
                return float(lam_val)
        else:
            num_w = float(np.sum(weights * num)); den_w = float(np.sum(weights * den))
            if den_w > 0 and num_w / den_w <= alpha:
                return float(lam_val)
    return 0.0


def per_species_lambda(Pc, tau):
    """Per-species thresholds lambda_k = tau-quantile of u_k among clips where k is predicted."""
    D = Pc >= TAU_DET
    u = 1.0 - Pc
    lam = np.ones(Pc.shape[1])
    for k in range(Pc.shape[1]):
        if D[:, k].any():
            lam[k] = float(np.quantile(u[D[:, k], k], min(max(tau, 0.0), 1.0)))
    return lam


def calibrate_perspecies(Pc, Yc, alpha_vec):
    """Largest common level tau (per-species quantile thresholds) with all per-species risks <= alpha_k on cal."""
    taus = np.concatenate([[0.0], np.linspace(0.02, 1.0, 50)])
    for tau in taus[::-1]:
        lam = per_species_lambda(Pc, tau)
        A = accept_mask(Pc, lam)
        if A.sum() == 0:
            continue
        num, den = species_risk(Pc, Yc, A)
        ok = (den < MIN_DEN_CAL) | (num / np.maximum(den, 1) <= alpha_vec)
        if ok.all():
            return float(tau), lam, True
    lam = per_species_lambda(Pc, 0.0)
    A = accept_mask(Pc, lam)
    num, den = species_risk(Pc, Yc, A)
    ok = (den < MIN_DEN_CAL) | (num / np.maximum(den, 1) <= alpha_vec)
    return 0.0, lam, bool(ok.all())


def prior_adjusted_mask(P, p_s, q_hat):
    tau = np.clip(0.5 * p_s / np.maximum(q_hat, 1e-4), 0.02, 0.99)
    D = P >= TAU_DET
    return D.any(1) & np.all((~D) | (P >= tau[None, :]), axis=1)


def run_signal(sname, s, q_est, res):
    Pc, Yc, Pf, Yf, Pt, Yt = s["Pcal"], s["Ycal"], s["Pfoc"], s["Yfoc"], s["Pt"], s["Yt"]
    K = Pc.shape[1]
    p_s = Yc.mean(0)
    q_true = Yt.mean(0)
    w_oracle = q_true / np.maximum(p_s, 1e-6)
    w_est = np.asarray(q_est, dtype=np.float64) / np.maximum(p_s, 1e-6)
    out = {"n_cal": int(len(Pc)), "n_focal_test": int(len(Pf)), "n_target": int(len(Pt)),
           "frac_nonempty_D_target": round(float((Pt >= TAU_DET).any(1).mean()), 4),
           "frac_nonempty_D_cal": round(float((Pc >= TAU_DET).any(1).mean()), 4),
           "q_est_source": q_est is not None, "by_alpha": {}}
    msp_cal = Pc.max(1)
    theta = float(np.quantile(msp_cal, 0.10))
    for alpha in ALPHAS:
        a1 = np.full(K, alpha)
        ab = np.full(K, alpha / K)
        meth = {}
        meth["all_auto"] = eval_metrics(Pt, Yt, np.ones(len(Pt), bool), a1)
        meth["all_auto"]["focal_test"] = eval_metrics(Pf, Yf, np.ones(len(Pf), bool), a1)
        meth["all_review"] = eval_metrics(Pt, Yt, np.zeros(len(Pt), bool), a1)
        A = Pt.max(1) >= theta
        meth["msp_gate"] = eval_metrics(Pt, Yt, A, a1)
        meth["msp_gate"].update({"theta": round(theta, 4), "cal_auto_accept": round(float((Pc.max(1) >= theta).mean()), 4),
                                 "focal_test": eval_metrics(Pf, Yf, Pf.max(1) >= theta, a1)})
        lam_po = calibrate_shared(Pc, Yc, alpha, weights=w_oracle)
        meth["pooled_gc_oracle_w"] = eval_metrics(Pt, Yt, accept_mask(Pt, np.full(K, lam_po)), a1)
        meth["pooled_gc_oracle_w"].update({"lambda": round(lam_po, 4),
                                           "cal_auto_accept": round(float(accept_mask(Pc, np.full(K, lam_po)).mean()), 4)})
        lam_pe = calibrate_shared(Pc, Yc, alpha, weights=w_est)
        meth["pooled_gc_est_w"] = eval_metrics(Pt, Yt, accept_mask(Pt, np.full(K, lam_pe)), a1)
        meth["pooled_gc_est_w"].update({"lambda": round(lam_pe, 4),
                                        "cal_auto_accept": round(float(accept_mask(Pc, np.full(K, lam_pe)).mean()), 4)})
        tau_ps, lam_ps, feas_ps = calibrate_perspecies(Pc, Yc, a1)
        A_ps = accept_mask(Pt, lam_ps)
        meth["perspecies_gc"] = eval_metrics(Pt, Yt, A_ps, a1)
        meth["perspecies_gc"].update({"tau": round(tau_ps, 3), "feasible_on_cal": feas_ps,
                                      "cal_auto_accept": round(float(accept_mask(Pc, lam_ps).mean()), 4),
                                      "focal_test": eval_metrics(Pf, Yf, accept_mask(Pf, lam_ps), a1),
                                      "lambda_quantiles": [round(float(v), 4) for v in np.quantile(lam_ps, [0, .25, .5, .75, 1])]})
        tau_pb, lam_pb, feas_pb = calibrate_perspecies(Pc, Yc, ab)
        meth["perspecies_gc_bonferroni"] = eval_metrics(Pt, Yt, accept_mask(Pt, lam_pb), ab)
        meth["perspecies_gc_bonferroni"].update({"tau": round(tau_pb, 3), "feasible_on_cal": feas_pb,
                                                 "cal_auto_accept": round(float(accept_mask(Pc, lam_pb).mean()), 4)})
        if q_est is not None:
            meth["prior_adjusted_gate"] = eval_metrics(Pt, Yt, prior_adjusted_mask(Pt, p_s, np.asarray(q_est)), a1)
            meth["prior_adjusted_gate"].update({"cal_auto_accept": round(float(prior_adjusted_mask(Pc, p_s, np.asarray(q_est)).mean()), 4)})
        tau_or, lam_or, feas_or = calibrate_perspecies(Pt, Yt, a1)
        meth["oracle_target_perspecies"] = eval_metrics(Pt, Yt, accept_mask(Pt, lam_or), a1)
        meth["oracle_target_perspecies"].update({"tau": round(tau_or, 3), "feasible_on_cal": feas_or,
                                                 "note": "thresholds calibrated on target labels (in-sample upper bound)"})
        out["by_alpha"][str(alpha)] = meth
        print(f"[{sname}] alpha={alpha}: auto all={meth['all_auto']['auto_accept']} msp={meth['msp_gate']['auto_accept']} "
              f"pool_or={meth['pooled_gc_oracle_w']['auto_accept']} pool_est={meth['pooled_gc_est_w']['auto_accept']} "
              f"ps={meth['perspecies_gc']['auto_accept']} ps_bonf={meth['perspecies_gc_bonferroni']['auto_accept']} "
              f"oracle={meth['oracle_target_perspecies']['auto_accept']} | viol ps={meth['perspecies_gc']['viol_frac']} "
              f"msp={meth['msp_gate']['viol_frac']} oracle={meth['oracle_target_perspecies']['viol_frac']}", flush=True)
    # violation-rate replicates at alpha=0.10
    alpha = 0.10
    a1 = np.full(K, alpha)
    rng = np.random.RandomState(1)
    reps = {"perspecies_gc": [], "msp_gate": [], "pooled_gc_oracle_w": []}
    n_cal = len(Pc)
    for r in range(REPS):
        idx = rng.choice(n_cal, size=int(0.6 * n_cal), replace=False)
        Pcs, Ycs = Pc[idx], Yc[idx]
        _, lam, _ = calibrate_perspecies(Pcs, Ycs, a1)
        m = eval_metrics(Pt, Yt, accept_mask(Pt, lam), a1)
        reps["perspecies_gc"].append({"viol_any": bool(m["n_violating"] > 0), "auto_accept": m["auto_accept"],
                                      "viol_frac": m["viol_frac"], "max_R": m["max_R"]})
        th = float(np.quantile(Pcs.max(1), 0.10))
        m2 = eval_metrics(Pt, Yt, Pt.max(1) >= th, a1)
        reps["msp_gate"].append({"viol_any": bool(m2["n_violating"] > 0), "auto_accept": m2["auto_accept"],
                                 "viol_frac": m2["viol_frac"], "max_R": m2["max_R"]})
        l2 = calibrate_shared(Pcs, Ycs, alpha, weights=w_oracle)
        m3 = eval_metrics(Pt, Yt, accept_mask(Pt, np.full(K, l2)), a1)
        reps["pooled_gc_oracle_w"].append({"viol_any": bool(m3["n_violating"] > 0), "auto_accept": m3["auto_accept"],
                                           "viol_frac": m3["viol_frac"], "max_R": m3["max_R"]})
    rep_sum = {}
    for mname, rows in reps.items():
        rep_sum[mname] = {"violation_rate": round(float(np.mean([r["viol_any"] for r in rows])), 3),
                          "mean_auto_accept": round(float(np.mean([r["auto_accept"] for r in rows])), 4),
                          "mean_viol_frac": round(float(np.nanmean([np.nan if r["viol_frac"] is None else r["viol_frac"] for r in rows])), 4),
                          "mean_max_R": round(float(np.nanmean([np.nan if r["max_R"] is None else r["max_R"] for r in rows])), 4)}
    out["violation_replicates_alpha_0.10"] = {"reps": REPS, "cal_subsample_frac": 0.6, "summary": rep_sum}
    print(f"[{sname}] violation replicates: {rep_sum}", flush=True)
    res[sname] = out


def main():
    sig = load_signals()
    e3 = json.load(open(os.path.join(OUT, "e3_prior_estimation.json"), encoding="utf-8"))
    res = {"alphas": ALPHAS, "tau_det": TAU_DET, "min_pos_eval": MIN_POS_EVAL, "signals": {}}
    for sname, s in sig.items():
        q_hat = None
        q_src = None
        try:
            q_hat = e3["grids"]["per"]["signals"][sname]["q_hat"]["bbse"]
            q_src = "bbse"
        except KeyError:
            pass
        res["signals"].setdefault(sname, {})
        run_signal(sname, s, q_hat, res["signals"])
        res["signals"][sname]["q_hat_source"] = q_src
    with open(os.path.join(OUT, "e4_gc_crc.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    lines = ["# E4 GC-CRC：PER focal→soundscape 组成本选择性风险控制", "",
             f"- 规则：p≥{TAU_DET} 为预测集合 D_r；D_r 非空且每个 k∈D_r 满足 1−p_k ≤ λ_k 才自动上报，否则整段送审；按类选择性风险 R_k = P(y_k=1, A, ŷ_k=0)/P(y_k=1, A)。",
             f"- 评估：目标域 PER soundscape 13,557 片段；仅统计接受正样本 ≥{MIN_POS_EVAL} 的物种；α ∈ {ALPHAS}（每物种预算 α_k=α；Bonferroni 用 α/K）。", ""]
    for sname, s in res["signals"].items():
        lines.append(f"## {sname}")
        lines.append("")
        lines.append("| α | 方法 | 目标自动上报 | 审阅成本 | 正样本覆盖 | 平均 R_k | 最大 R_k | 违反物种数 | 违反比例 | 最差超出 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for alpha in ALPHAS:
            m = s["by_alpha"][str(alpha)]
            for mname, r in m.items():
                lines.append(f"| {alpha} | {mname} | {r['auto_accept']} | {r['review_cost']} | {r['coverage_pos']} | "
                             f"{r['mean_R']} | {r['max_R']} | {r['n_violating']} | {r['viol_frac']} | {r['worst_violation']} |")
        vr = s["violation_replicates_alpha_0.10"]["summary"]
        lines.append("")
        lines.append(f"- 违反率重复（α=0.10，{REPS} 次 60% 校准重采样）：" + "；".join(
            f"{k}: 违反率 {v['violation_rate']}、平均自动上报 {v['mean_auto_accept']}、平均最大 R_k {v['mean_max_R']}" for k, v in vr.items()))
        lines.append("")
    with open(os.path.join(OUT, "e4_gc_crc.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # frontier figure: auto-accept vs mean_R for methods across alphas
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    show = ["all_auto", "msp_gate", "pooled_gc_oracle_w", "perspecies_gc", "perspecies_gc_bonferroni", "oracle_target_perspecies"]
    for ax, sname in zip(axes, res["signals"]):
        s = res["signals"][sname]
        for mname in show:
            xs, ys = [], []
            for alpha in ALPHAS:
                r = s["by_alpha"][str(alpha)].get(mname)
                if r and r["mean_R"] is not None:
                    xs.append(r["auto_accept"]); ys.append(r["mean_R"])
            if xs:
                ax.plot(xs, ys, "o-", label=mname)
        for alpha in ALPHAS:
            ax.axhline(alpha, color="grey", ls=":", lw=0.6)
        ax.set_xlabel("auto-accept fraction (target)"); ax.set_ylabel("mean per-species selective FNR")
        ax.set_title(sname, fontsize=9); ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e4_frontier.png"), dpi=150)
    plt.close(fig)

    # violation figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, sname in zip(axes, res["signals"]):
        s = res["signals"][sname]
        vr = s["violation_replicates_alpha_0.10"]["summary"]
        names = list(vr.keys())
        ax.bar(names, [vr[n]["violation_rate"] for n in names], color=["#4C72B0", "#C44E52", "#55A868"])
        ax.set_ylim(0, 1.05); ax.set_ylabel("violation rate (any species R_k > alpha)")
        ax.set_title(f"{sname} (alpha=0.10, {REPS} reps)", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e4_violation.png"), dpi=150)
    plt.close(fig)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
