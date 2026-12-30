"""E2b (zero-shot score variant): focal -> soundscape coverage / selective risk using frozen zero-shot logits.

Author: Fengrui Dong

Scores p_k = sigmoid(z_k) restricted to the 132 PER classes (NaN -> 0). Focal calibration / test come from
the first 5 s clip of PER train recordings (e2b_zs_logits.py); target = PER test 5 s soundscape clips.
Outputs outputs/e2b_zs_<mode>.json / .md.
"""
import argparse
import json
import os

import numpy as np

from e2b_per_shift import ALPHA, conformal_quantile, coverage_stats, noise_floor
from e2b_per_shift import classes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["birdnet", "perch"])
    args = ap.parse_args()
    lm = json.load(open(os.path.join(OUT, "e1b_label_map.json"), encoding="utf-8"))
    cls = classes()
    K = len(cls)
    import glob
    parts = sorted(glob.glob(os.path.join(OUT, "e2b_zs_parts", f"zs_{args.mode}_s*.npz")))
    Ls, Fs, Ys = [], [], []
    for p in parts:
        z = np.load(p, allow_pickle=True)
        Ls.append(z["logits"]); Fs.append(z["files"]); Ys.append(z["y"])
    Lf, Ff, Yf = np.concatenate(Ls), np.concatenate(Fs), np.concatenate(Ys)
    # order focal rows as in e1b_train_perch.npz for stable splits
    tr = np.load(os.path.join(OUT, "e1b_train_perch.npz"), allow_pickle=True)
    ref = [str(f).split("#")[0] for f in tr["files"]]
    idx = {str(f): i for i, f in enumerate(Ff)}
    order = np.array([idx[f] for f in ref])
    Lf, Yf = Lf[order], Yf[order]
    files = ref
    assert np.array_equal(Yf, tr["y"].astype(np.float32)), "focal label order mismatch"

    te_bn = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
    te_pc = np.load(os.path.join(OUT, "e1b_test_perch.npz"), allow_pickle=True)
    Yte = te_bn["y"].astype(np.float32)
    if args.mode == "birdnet":
        idxb = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
        Lte = np.full((len(Yte), K), np.nan, dtype=np.float32)
        for k, c in enumerate(idxb):
            if c >= 0:
                Lte[:, k] = te_bn["logits"][:, c]
    else:
        idxp = {str(f): i for i, f in enumerate(te_pc["files"])}
        o = np.array([idxp[str(f)] for f in te_bn["files"]])
        Lte = te_pc["logits"][o].astype(np.float32)

    Pf = np.where(np.isnan(Lf), 0.0, sigmoid(Lf)).astype(np.float32)
    Pt = np.where(np.isnan(Lte), 0.0, sigmoid(Lte)).astype(np.float32)

    rng = np.random.RandomState(0)
    urec = np.unique(files)
    perm = rng.permutation(urec)
    n_cal = int(0.25 * len(urec)); n_test = int(0.15 * len(urec))
    cal = set(perm[:n_cal]); tst = set(perm[n_cal:n_cal + n_test])
    is_cal = np.array([f in cal for f in files])
    is_test = np.array([f in tst for f in files])
    is_fit = ~is_cal & ~is_test

    p_s = Yf[is_fit].mean(0); p_s = p_s / p_s.sum()
    q_t = Yte.mean(0); q_t = q_t / q_t.sum()
    tv = float(0.5 * np.abs(q_t - p_s).sum())

    t_lab = np.full(K, np.inf)
    all_pos = []
    for k in range(K):
        m = Yf[is_cal, k] > 0.5
        if m.sum() == 0:
            continue
        sc = 1.0 - Pf[is_cal][m, k]
        t_lab[k] = conformal_quantile(sc, 1 - ALPHA)
        all_pos.append(sc)
    t_shared = conformal_quantile(np.concatenate(all_pos), 1 - ALPHA)
    finite = np.isfinite(t_lab)
    cov_f, cov_fs, npos_f = coverage_stats(Pf[is_test], Yf[is_test], t_lab, t_shared)
    cov_t, cov_ts, npos_t = coverage_stats(Pt, Yte, t_lab, t_shared)

    def set_stats(P, Y, t):
        inc = P >= (1.0 - t)[None, :]
        size = inc.sum(1).mean()
        prec = float((inc * Y).sum() / max(inc.sum(), 1))
        return round(float(size), 3), round(prec, 4)
    ss_f, pr_f = set_stats(Pf[is_test], Yf[is_test], t_lab)
    ss_t, pr_t = set_stats(Pt, Yte, t_lab)

    def wmean(v, q):
        ok = ~np.isnan(v) & finite
        return float(np.sum(q[ok] * v[ok]) / np.sum(q[ok]))

    def decomp(cf, ct):
        ok = ~np.isnan(cf) & ~np.isnan(ct) & finite
        ps, pt = p_s[ok], q_t[ok]
        ps, pt = ps / ps.sum(), pt / pt.sum()
        cf0, ct0 = cf[ok], ct[ok]
        return {"total": round(float(np.sum(pt * ct0) - np.sum(ps * cf0)), 4),
                "prior_term": round(float(np.sum((pt - ps) * cf0)), 4),
                "style_term": round(float(np.sum(pt * (ct0 - cf0))), 4)}

    t_or = np.full(K, np.inf)
    for k in range(K):
        m = Yte[:, k] > 0.5
        if m.sum() > 0:
            t_or[k] = conformal_quantile(1.0 - Pt[m, k], 1 - ALPHA)
    cov_or, _, _ = coverage_stats(Pt, Yte, t_or, t_shared)

    theta = float(np.quantile(Pf[is_cal].max(1), ALPHA))
    acc_f = Pf[is_test].max(1) >= theta
    acc_t = Pt.max(1) >= theta

    def sel_fnr(P, Y, acc):
        pred = P >= 0.5
        out = np.full(K, np.nan)
        for k in range(K):
            m = (Y[:, k] > 0.5) & acc
            if m.sum() > 0:
                out[k] = float((~pred[m, k]).mean())
        return out

    def sel_fpr(P, Y, acc):
        pred = P >= 0.5
        out = np.full(K, np.nan)
        for k in range(K):
            m = (Y[:, k] < 0.5) & acc
            if m.sum() > 0:
                out[k] = float(pred[m, k].mean())
        return out
    fnr_f = sel_fnr(Pf[is_test], Yf[is_test], acc_f)
    fnr_t = sel_fnr(Pt, Yte, acc_t)
    fpr_f = sel_fpr(Pf[is_test], Yf[is_test], acc_f)
    fpr_t = sel_fpr(Pt, Yte, acc_t)
    fin_ok = finite & (npos_t >= 10)
    res = {
        "mode": args.mode, "alpha": ALPHA, "n_classes": K,
        "n_cal_clips": int(is_cal.sum()), "n_focal_test_clips": int(is_test.sum()),
        "n_target_clips": int(len(Yte)), "prior_tv_train_test": round(tv, 4),
        "n_labels_uncalibratable": int((~finite).sum()),
        "coverage": {
            "focal_test_per_label": round(wmean(cov_f, p_s), 4),
            "focal_test_shared": round(wmean(cov_fs, p_s), 4),
            "target_per_label": round(wmean(cov_t, q_t), 4),
            "target_shared": round(wmean(cov_ts, q_t), 4),
            "oracle_target_per_label": round(wmean(cov_or, q_t), 4),
            "decomp_per_label": decomp(cov_f, cov_t),
            "decomp_shared": decomp(cov_fs, cov_ts),
            "range_target_per_label": round(float(np.nanmax(cov_t[fin_ok]) - np.nanmin(cov_t[fin_ok])), 4),
            "noise_floor_target": noise_floor(npos_t[fin_ok]),
            "mean_set_size_focal_test": ss_f, "set_precision_focal_test": pr_f,
            "mean_set_size_target": ss_t, "set_precision_target": pr_t,
        },
        "gate": {"theta_msp": round(theta, 4),
                 "auto_accept_focal": round(float(acc_f.mean()), 4),
                 "auto_accept_target": round(float(acc_t.mean()), 4),
                 "macro_sel_fnr_focal": round(float(np.nanmean(fnr_f)), 4),
                 "macro_sel_fnr_target": round(float(np.nanmean(fnr_t)), 4),
                 "median_sel_fnr_target": round(float(np.nanmedian(fnr_t)), 4),
                 "macro_sel_fpr_focal": round(float(np.nanmean(fpr_f)), 4),
                 "macro_sel_fpr_target": round(float(np.nanmean(fpr_t)), 4),
                 "mean_pred_labels_focal_test": round(float((Pf[is_test] >= 0.5).sum(1).mean()), 3),
                 "mean_pred_labels_target": round(float((Pt >= 0.5).sum(1).mean()), 3)},
    }
    with open(os.path.join(OUT, f"e2b_zs_{args.mode}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    c = res["coverage"]; g = res["gate"]
    lines = [f"# E2b zero-shot 分数（{args.mode}）：focal→soundscape 覆盖与选择性风险（132 类，α={ALPHA}）", "",
             f"- 片段数：校准 {res['n_cal_clips']}，focal 测试 {res['n_focal_test_clips']}，soundscape 测试 {res['n_target_clips']}；"
             f"先验 TV = {res['prior_tv_train_test']}；无法校准的类 {res['n_labels_uncalibratable']} 个。",
             f"- 按类 LAC 覆盖（名义 0.90）：focal {c['focal_test_per_label']} → 目标 **{c['target_per_label']}**；"
             f"共享阈值：{c['focal_test_shared']} → {c['target_shared']}；目标 oracle 上界 {c['oracle_target_per_label']}。",
             f"- 分解（按类）：总变化 {c['decomp_per_label']['total']} = 先验项 {c['decomp_per_label']['prior_term']} + 风格项 {c['decomp_per_label']['style_term']}；"
             f"共享：{c['decomp_shared']['total']} = {c['decomp_shared']['prior_term']} + {c['decomp_shared']['style_term']}。",
             f"- 按类覆盖极差（目标）{c['range_target_per_label']}（噪声底均值 {c['noise_floor_target']['mean_range_under_null']} / 95% {c['noise_floor_target']['q95_range_under_null']}）。",
             f"- 预测集合大小/精度：focal {c['mean_set_size_focal_test']} 类 / {c['set_precision_focal_test']} → 目标 {c['mean_set_size_target']} 类 / {c['set_precision_target']}。",
             f"- 源校准 msp 门控（θ={g['theta_msp']}）：自动上报 focal {g['auto_accept_focal']} → 目标 {g['auto_accept_target']}；"
             f"接受片段上按类选择性 FNR：focal {g['macro_sel_fnr_focal']} → 目标 {g['macro_sel_fnr_target']}（中位 {g['median_sel_fnr_target']}）；"
             f"选择性 FPR：focal {g['macro_sel_fpr_focal']} → 目标 {g['macro_sel_fpr_target']}；每片段平均预测标签数：focal {g['mean_pred_labels_focal_test']} → 目标 {g['mean_pred_labels_target']}。", ""]
    with open(os.path.join(OUT, f"e2b_zs_{args.mode}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
