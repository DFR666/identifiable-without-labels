"""E2b: focal -> soundscape double-shift diagnosis on PER (multi-label, 132 classes).

Author: Fengrui Dong

Source-style = held-out focal recordings (PER train); target-style = PER soundscape test 5s clips.
Metrics: per-label / shared LAC conformal coverage (nominal 1-alpha), per-label coverage range + binomial
noise floor, exact decomposition of marginal coverage change into prior term + style term,
source-calibrated msp gate auto-accept fraction and per-label selective FNR, oracle target recalibration.
Writes outputs/e2b_per_shift.json / .md and outputs/figs/fig_e2b_coverage.png.
"""
import argparse
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIGS = os.path.join(OUT, "figs")
os.makedirs(FIGS, exist_ok=True)
ALPHA = 0.10


def classes():
    txt = open(os.path.join(ROOT, "data", "birdset_classes.py"), encoding="utf-8").read()
    m = re.search(r"^BIRD_NAMES_AMAZON_BASIN\s*=\s*\[", txt, re.M)
    s = m.end()
    e = txt.find("]", s)
    return [x.strip().strip("'\"") for x in txt[s:e].split(",") if x.strip()]


def conformal_quantile(scores, level):
    s = np.sort(np.asarray(scores))
    n = len(s)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * level))
    if k > n:
        return np.inf
    return float(s[k - 1])


def train_mlp(Xtr, Ytr, seed=0, hidden=256, epochs=20, lr=1e-3, dropout=0.2):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xn = (Xtr - mu) / sd
    K = Ytr.shape[1]
    model = nn.Sequential(nn.Linear(Xn.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, K))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xt, Yt = torch.from_numpy(Xn.astype(np.float32)), torch.from_numpy(Ytr.astype(np.float32))
    bs, n = 256, len(Xt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), Yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model, mu, sd


def predict(model, mu, sd, X):
    Xn = (X - mu) / sd
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(Xn.astype(np.float32)))).numpy()


def coverage_stats(P, Y, t_per_label, t_shared):
    """per-label coverage of LAC sets (label k in set iff p_k >= 1 - t)."""
    K = Y.shape[1]
    cov_lab = np.full(K, np.nan)
    cov_shared = np.full(K, np.nan)
    npos = np.zeros(K, int)
    for k in range(K):
        m = Y[:, k] > 0.5
        npos[k] = int(m.sum())
        if npos[k] == 0:
            continue
        cov_lab[k] = float((P[m, k] >= 1.0 - t_per_label[k]).mean())
        cov_shared[k] = float((P[m, k] >= 1.0 - t_shared).mean())
    return cov_lab, cov_shared, npos


def noise_floor(npos, p=1 - ALPHA, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    ok = npos > 0
    n = npos[ok]
    sims = []
    for _ in range(reps):
        d = rng.binomial(n, p) / n
        sims.append(d.max() - d.min())
    return {"mean_range_under_null": round(float(np.mean(sims)), 4),
            "q95_range_under_null": round(float(np.quantile(sims, 0.95)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-emb", default=os.path.join(OUT, "e1a_train_emb.npz"))
    ap.add_argument("--test-emb", default=os.path.join(OUT, "e1a_test_emb.npz"))
    ap.add_argument("--out", default="e2b_per_shift")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--first-clip", action="store_true")
    args = ap.parse_args()

    cls = classes()
    K = len(cls)
    tr = np.load(args.train_emb, allow_pickle=True)
    te = np.load(args.test_emb, allow_pickle=True)
    X, Y = tr["emb"].astype(np.float32), tr["y"].astype(np.float32)
    files = tr["files"]
    if args.first_clip:
        m0 = np.array([str(f).endswith("#0") for f in files])
        X, Y, files = X[m0], Y[m0], files[m0]
    rec = np.array([str(f).split("#")[0] for f in files])
    Xte, Yte = te["emb"].astype(np.float32), te["y"].astype(np.float32)

    urec = np.unique(rec)
    rng = np.random.RandomState(0)
    perm = rng.permutation(urec)
    n_cal = int(0.25 * len(urec))
    n_test = int(0.15 * len(urec))
    cal_rec = set(perm[:n_cal])
    test_rec = set(perm[n_cal:n_cal + n_test])
    is_cal = np.array([r in cal_rec for r in rec])
    is_test = np.array([r in test_rec for r in rec])
    is_fit = ~is_cal & ~is_test

    p_s = Y[is_fit].mean(0)
    p_s = p_s / p_s.sum()
    q_t = Yte.mean(0)
    q_t = q_t / q_t.sum()
    tv = float(0.5 * np.abs(q_t - p_s).sum())

    seed_results = []
    for seed in range(args.seeds):
        model, mu, sd = train_mlp(X[is_fit], Y[is_fit], seed=seed)
        P_cal = predict(model, mu, sd, X[is_cal])
        P_foc = predict(model, mu, sd, X[is_test])
        P_tgt = predict(model, mu, sd, Xte)
        Y_cal, Y_foc = Y[is_cal], Y[is_test]

        # thresholds on calib (focal)
        t_lab = np.full(K, np.inf)
        all_pos_scores = []
        for k in range(K):
            m = Y_cal[:, k] > 0.5
            if m.sum() == 0:
                continue
            sc = 1.0 - P_cal[m, k]
            t_lab[k] = conformal_quantile(sc, 1 - ALPHA)
            all_pos_scores.append(sc)
        t_shared = conformal_quantile(np.concatenate(all_pos_scores), 1 - ALPHA)

        cov_foc_lab, cov_foc_sh, npos_foc = coverage_stats(P_foc, Y_foc, t_lab, t_shared)
        cov_tgt_lab, cov_tgt_sh, npos_tgt = coverage_stats(P_tgt, Yte, t_lab, t_shared)
        finite = np.isfinite(t_lab)
        n_uncal = int((~finite).sum())

        def set_stats(P, Y, t):
            inc = P >= (1.0 - t)[None, :]
            return round(float(inc.sum(1).mean()), 3), round(float((inc * Y).sum() / max(inc.sum(), 1)), 4)
        ss_foc, pr_foc = set_stats(P_foc, Y_foc, t_lab)
        ss_tgt, pr_tgt = set_stats(P_tgt, Yte, t_lab)

        def wmean(v, q, mask=None):
            ok = ~np.isnan(v)
            if mask is not None:
                ok = ok & mask
            return float(np.sum(q[ok] * v[ok]) / np.sum(q[ok]))

        def decomp(cf, ct):
            ok = ~np.isnan(cf) & ~np.isnan(ct) & finite
            ps, pt = p_s[ok], q_t[ok]
            ps = ps / ps.sum()
            pt = pt / pt.sum()
            cf0, ct0 = cf[ok], ct[ok]
            total = float(np.sum(pt * ct0) - np.sum(ps * cf0))
            prior_term = float(np.sum((pt - ps) * cf0))
            style_term = float(np.sum(pt * (ct0 - cf0)))
            return {"total": round(total, 4), "prior_term": round(prior_term, 4), "style_term": round(style_term, 4),
                    "source_marginal": round(float(np.sum(ps * cf0)), 4), "target_marginal": round(float(np.sum(pt * ct0)), 4)}

        # msp gate calibrated to 90% source coverage (on calib), evaluated on focal test & target
        msp_cal = P_cal.max(1)
        theta = float(np.quantile(msp_cal, ALPHA))
        acc_foc = P_foc.max(1) >= theta
        acc_tgt = P_tgt.max(1) >= theta
        # per-label selective FNR among accepted (prediction = p >= 0.5)
        def sel_fnr(P, Yy, acc):
            pred = (P >= 0.5)
            out = np.full(K, np.nan)
            for k in range(K):
                m = (Yy[:, k] > 0.5) & acc
                if m.sum() == 0:
                    continue
                out[k] = float((~pred[m, k]).mean())
            return out

        fnr_foc = sel_fnr(P_foc, Y_foc, acc_foc)
        fnr_tgt = sel_fnr(P_tgt, Yte, acc_tgt)

        def sel_fpr(P, Yy, acc):
            pred = (P >= 0.5)
            out = np.full(K, np.nan)
            for k in range(K):
                m = (Yy[:, k] < 0.5) & acc
                if m.sum() == 0:
                    continue
                out[k] = float(pred[m, k].mean())
            return out
        fpr_foc = sel_fpr(P_foc, Y_foc, acc_foc)
        fpr_tgt = sel_fpr(P_tgt, Yte, acc_tgt)

        # oracle recalibration on target (upper bound): per-label thresholds from target positives
        t_oracle = np.full(K, np.inf)
        for k in range(K):
            m = Yte[:, k] > 0.5
            if m.sum() == 0:
                continue
            t_oracle[k] = conformal_quantile(1.0 - P_tgt[m, k], 1 - ALPHA)
        cov_tgt_oracle, _, _ = coverage_stats(P_tgt, Yte, t_oracle, t_shared)
        fin_ok = finite & (npos_tgt >= 10)

        seed_results.append({
            "seed": seed,
            "n_labels_uncalibratable": n_uncal,
            "target_pos_mass_finite": round(float(q_t[finite].sum() / q_t.sum()), 4),
            "coverage": {
                "focal_test_per_label": wmean(cov_foc_lab, p_s, finite),
                "focal_test_shared": wmean(cov_foc_sh, p_s, finite),
                "soundscape_target_per_label": wmean(cov_tgt_lab, q_t, finite),
                "soundscape_target_shared": wmean(cov_tgt_sh, q_t, finite),
                "oracle_target_per_label": wmean(cov_tgt_oracle, q_t, finite),
                "decomp_per_label": decomp(cov_foc_lab, cov_tgt_lab),
                "decomp_shared": decomp(cov_foc_sh, cov_tgt_sh),
                "range_target_per_label": round(float(np.nanmax(cov_tgt_lab[fin_ok]) - np.nanmin(cov_tgt_lab[fin_ok])), 4) if fin_ok.any() else None,
                "range_target_shared": round(float(np.nanmax(cov_tgt_sh[fin_ok]) - np.nanmin(cov_tgt_sh[fin_ok])), 4) if fin_ok.any() else None,
                "range_focal_per_label": round(float(np.nanmax(cov_foc_lab[fin_ok]) - np.nanmin(cov_foc_lab[fin_ok])), 4) if fin_ok.any() else None,
                "noise_floor_target": noise_floor(npos_tgt[fin_ok]),
                "noise_floor_focal": noise_floor(npos_foc[fin_ok]),
                "mean_set_size_focal_test": ss_foc, "set_precision_focal_test": pr_foc,
                "mean_set_size_target": ss_tgt, "set_precision_target": pr_tgt,
                "cov_tgt_lab": [None if np.isnan(v) else round(float(v), 4) for v in cov_tgt_lab],
                "cov_foc_lab": [None if np.isnan(v) else round(float(v), 4) for v in cov_foc_lab],
            },
            "gate": {
                "theta_msp": round(theta, 4),
                "auto_accept_focal": round(float(acc_foc.mean()), 4),
                "auto_accept_target": round(float(acc_tgt.mean()), 4),
                "macro_sel_fnr_focal": round(float(np.nanmean(fnr_foc)), 4),
                "macro_sel_fnr_target": round(float(np.nanmean(fnr_tgt)), 4),
                "median_sel_fnr_target": round(float(np.nanmedian(fnr_tgt)), 4),
                "macro_sel_fpr_focal": round(float(np.nanmean(fpr_foc)), 4),
                "macro_sel_fpr_target": round(float(np.nanmean(fpr_tgt)), 4),
                "mean_pred_labels_focal_test": round(float((P_foc >= 0.5).sum(1).mean()), 3),
                "mean_pred_labels_target": round(float((P_tgt >= 0.5).sum(1).mean()), 3),
            },
        })
        print(f"seed {seed}: cov focal(per-label) {seed_results[-1]['coverage']['focal_test_per_label']}, "
              f"target {seed_results[-1]['coverage']['soundscape_target_per_label']}, "
              f"oracle {seed_results[-1]['coverage']['oracle_target_per_label']}, "
              f"gate auto-accept focal {seed_results[-1]['gate']['auto_accept_focal']} target {seed_results[-1]['gate']['auto_accept_target']}",
              flush=True)

    # aggregate over seeds (mean/std) for scalar fields
    def agg(path):
        vals = []
        for r in seed_results:
            cur = r
            for k in path:
                cur = cur[k]
            vals.append(cur)
        return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)

    cov0 = seed_results[0]["coverage"]
    gate0 = seed_results[0]["gate"]
    res = {
        "alpha": ALPHA, "n_classes": K, "n_train_clips": int(is_fit.sum()), "n_cal_clips": int(is_cal.sum()),
        "n_focal_test_clips": int(is_test.sum()), "n_target_clips": int(len(Yte)),
        "prior_tv_train_test": round(tv, 4), "seeds": args.seeds,
        "n_labels_uncalibratable": seed_results[0]["n_labels_uncalibratable"],
        "target_pos_mass_finite": seed_results[0]["target_pos_mass_finite"],
        "coverage_mean": {
            "focal_test_per_label": agg(["coverage", "focal_test_per_label"]),
            "focal_test_shared": agg(["coverage", "focal_test_shared"]),
            "soundscape_target_per_label": agg(["coverage", "soundscape_target_per_label"]),
            "soundscape_target_shared": agg(["coverage", "soundscape_target_shared"]),
            "oracle_target_per_label": agg(["coverage", "oracle_target_per_label"]),
        },
        "decomp_per_label": cov0["decomp_per_label"],
        "decomp_shared": cov0["decomp_shared"],
        "range_target_per_label": cov0["range_target_per_label"],
        "range_target_shared": cov0["range_target_shared"],
        "range_focal_per_label": cov0["range_focal_per_label"],
        "mean_set_size_focal_test": cov0["mean_set_size_focal_test"], "set_precision_focal_test": cov0["set_precision_focal_test"],
        "mean_set_size_target": cov0["mean_set_size_target"], "set_precision_target": cov0["set_precision_target"],
        "noise_floor_target": cov0["noise_floor_target"],
        "noise_floor_focal": cov0["noise_floor_focal"],
        "gate": gate0,
        "per_label_target_coverage": {cls[k]: cov0["cov_tgt_lab"][k] for k in range(K)},
    }
    with open(os.path.join(OUT, f"{args.out}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    cm = res["coverage_mean"]
    lines = [f"# E2b PER focal→soundscape 双重偏移诊断（多标签，132 类，α={ALPHA}）", "",
             f"- 片段数：训练 {res['n_train_clips']}，校准 {res['n_cal_clips']}，focal 测试 {res['n_focal_test_clips']}，soundscape 测试 {res['n_target_clips']}；"
             f"先验 TV(train vs test) = {res['prior_tv_train_test']}；seeds={res['seeds']}；"
             f"校准正样本不足、阈值无法有限化的类 {res['n_labels_uncalibratable']} 个（覆盖目标正样本质量 {res['target_pos_mass_finite']}）。",
             f"- **按类 LAC 保形覆盖（名义 0.90）**：focal 测试 {cm['focal_test_per_label'][0]} → soundscape 目标 **{cm['soundscape_target_per_label'][0]}**；"
             f"共享阈值：{cm['focal_test_shared'][0]} → {cm['soundscape_target_shared'][0]}；目标域 oracle 重校准上界 {cm['oracle_target_per_label'][0]}。",
             f"- 分解（按类阈值，目标 vs 源）：总变化 {res['decomp_per_label']['total']} = 先验项 {res['decomp_per_label']['prior_term']} + 风格项 {res['decomp_per_label']['style_term']}；"
             f"共享阈值：总变化 {res['decomp_shared']['total']} = 先验项 {res['decomp_shared']['prior_term']} + 风格项 {res['decomp_shared']['style_term']}。",
             f"- 按类覆盖极差（目标）{res['range_target_per_label']}（噪声底均值 {res['noise_floor_target']['mean_range_under_null']} / 95% {res['noise_floor_target']['q95_range_under_null']}）；"
             f"focal {res['range_focal_per_label']}（噪声底 {res['noise_floor_focal']['mean_range_under_null']}）。",
             f"- 预测集合大小/精度：focal {res['mean_set_size_focal_test']} 类 / {res['set_precision_focal_test']} → 目标 {res['mean_set_size_target']} 类 / {res['set_precision_target']}。",
             f"- 源校准 msp 门控（θ={res['gate']['theta_msp']}）：自动上报比例 focal {res['gate']['auto_accept_focal']} → 目标 {res['gate']['auto_accept_target']}；"
             f"接受片段上按类选择性 FNR：focal {res['gate']['macro_sel_fnr_focal']} → 目标 {res['gate']['macro_sel_fnr_target']}（中位 {res['gate']['median_sel_fnr_target']}）；"
             f"选择性 FPR：focal {res['gate']['macro_sel_fpr_focal']} → 目标 {res['gate']['macro_sel_fpr_target']}；每片段平均预测标签数：focal {res['gate']['mean_pred_labels_focal_test']} → 目标 {res['gate']['mean_pred_labels_target']}。",
             ""]
    with open(os.path.join(OUT, f"{args.out}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

    # figure
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    labels = ["focal test\n(per-label)", "soundscape\n(per-label)", "focal test\n(shared)", "soundscape\n(shared)", "oracle target\n(per-label)"]
    vals = [cm["focal_test_per_label"][0], cm["soundscape_target_per_label"][0],
            cm["focal_test_shared"][0], cm["soundscape_target_shared"][0], cm["oracle_target_per_label"][0]]
    ax.bar(labels, vals, color=["#4C72B0", "#C44E52", "#4C72B0", "#C44E52", "#55A868"])
    ax.axhline(1 - ALPHA, color="k", ls=":", lw=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("empirical coverage")
    ax.set_title("E2b PER: focal -> soundscape CP coverage")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e2b_coverage.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
