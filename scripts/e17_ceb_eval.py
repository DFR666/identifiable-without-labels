"""E17: external multi-label soundscape evaluation on CEB (Central Europe; Zenodo 21821133) with
three frozen backbones (BirdNET v2.4, Perch v2, BirdNET+ V3.0): gate, protocol, screening, triage.

Author: Fengrui Dong

Reads outputs/e16_ceb_scores.npz (scores for 55 species; 5,439 target clips from 147 recordings;
focal source recordings) and evaluates:
  - prior estimators (source prior, mean score, anchor, clip-softmax mean, top-3, EM, BBSE sigmoid,
    BBSE clip-softmax at eps 0.01 and 0.001);
  - label-free gate (source negative mean probability <= 0.1 and label-free saturation index <= 2)
    for the sigmoid and clip-softmax candidates;
  - the protocol (anchor -> gate -> anchored representation selection with 0.5 guard -> eps 0.001);
  - screening rules (raw 0.5, PMT-BBSE, top-1, top-m, mass-conditional, regime = PMT for this
    multi-label target, oracle target-tuned) with recording-level cluster bootstrap (B = 1,000,
    resampling the 147 recordings) and Holm correction over 3 models x 2 metrics = 6 comparisons
    per family (PMT-raw, PMT-top1);
  - stratified screening on single-label vs multi-label clips;
  - triage vs random review (20 repeats) at b = 0.1 / 0.3 / 0.5;
  - sensitivity: clips with at least one true label (4,936) vs all clips (5,439).
Writes outputs/e17_ceb_eval.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score

from e9_common import OUT, sigmoid
from e9_transforms import apply_sigmoid, apply_clip_softmax, bbse, logit
from e6_route1 import em_prior, prior_metrics, pmt_thresholds, tune_thresholds

EPS = 0.001
B = 1000


def f1s(pred, Y):
    Yb = (Y > 0.5).astype(int)
    tp = (pred * Yb).sum(0); fp = (pred * (1 - Yb)).sum(0); fn = ((1 - pred) * Yb).sum(0)
    f1k = 2.0 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    macro = float(np.mean(f1k))
    micro = float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1e-12))
    return round(macro, 4), round(micro, 4)


def top_m_pred(P, m):
    n, K = P.shape
    pred = np.zeros((n, K), dtype=int)
    m = int(max(1, min(m, K)))
    order = np.argsort(-P, axis=1)[:, :m]
    pred[np.repeat(np.arange(n), m), order.ravel()] = 1
    return pred


def gate_diag(Ps, Ys, Pt):
    K = Ys.shape[1]
    neg = float(np.mean([Ps[Ys[:, k] < 0.5, k].mean() for k in range(K) if (Ys[:, k] < 0.5).sum() > 0]))
    sep = float(np.mean([Ps[Ys[:, k] > 0.5, k].mean() - Ps[Ys[:, k] < 0.5, k].mean()
                         for k in range(K) if (Ys[:, k] > 0.5).sum() > 0 and (Ys[:, k] < 0.5).sum() > 0]))
    tpred = float((Pt >= 0.5).sum(1).mean())
    s_true = float(Ys.sum(1).mean())
    return {"source_neg_mean_prob": round(neg, 4), "source_sep_mean": round(sep, 4),
            "target_pred_labels_at_0.5": round(tpred, 3), "source_true_labels_per_clip": round(s_true, 3),
            "saturation_index_lf": round(tpred / max(s_true, 1e-9), 3),
            "target_mean_prob": round(float(Pt.mean()), 4),
            "accept": bool(neg <= 0.1 and (tpred / max(s_true, 1e-9)) <= 2.0)}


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
    return np.clip(q, eps, 1 - eps), mu1, mu0, sep


def cluster_boot(P, Y, recs, rules, pairs, n_boot=B):
    urec, ridx = np.unique(recs, return_inverse=True)
    R = len(urec); n = len(P)
    M = np.zeros((R, n)); M[ridx, np.arange(n)] = 1.0
    SP = M @ P; SY = M @ Y; nrec = M.sum(1)
    Yb = (Y > 0.5).astype(int)
    rng = np.random.RandomState(7)
    C = rng.multinomial(R, np.ones(R) / R, size=n_boot).astype(float)
    stats = {}
    for rn, pr in rules.items():
        TPr = M @ (pr * Yb); FPr = M @ (pr * (1 - Yb)); FNr = M @ ((1 - pr) * Yb)
        tp = C @ TPr; fp = C @ FPr; fn = C @ FNr
        f1k = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
        stats[rn] = (f1k.mean(1), 2 * tp.sum(1) / np.maximum(2 * tp.sum(1) + fp.sum(1) + fn.sum(1), 1e-12))
    out = {"n_recordings": int(R)}
    for a, b in pairs:
        for j, met in [(0, "macro"), (1, "micro")]:
            d = stats[a][j] - stats[b][j]
            out[f"{a}_minus_{b}_{met}"] = {
                "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                "p_one_sided": round(float((d <= 0).mean()), 4)}
    return out, C, M, SP, SY, nrec


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(run, (m - i) * p)); run = adj
        out[k] = {"p": p, "p_holm": round(adj, 4), "reject": bool(adj <= 0.05)}
    return out


def main():
    z = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    species = [str(s) for s in z["species"]]
    Ys = z["Ys"].astype(np.float64); Yt = z["Yt"].astype(np.float64)
    tgt_files = np.array([str(f) for f in z["tgt_files"]])
    tgt_start = z["tgt_start"].astype(float)
    res = {"eps": EPS, "B": B, "n_target_clips": int(len(Yt)), "n_target_recordings": int(len(set(tgt_files))),
           "n_source": int(len(Ys)), "K": len(species), "species": species,
           "target_labelled_clips": int((Yt.sum(1) > 0).sum()),
           "labels_per_clip": round(float(Yt.sum(1).mean()), 3),
           "multilabel_frac": round(float((Yt.sum(1) >= 2).mean()), 3),
           "true_mass": round(float(Yt.sum(1).mean()), 3), "models": {}}
    pvals = {"pmt_raw": {}, "pmt_top1": {}}
    for key, name in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus")]:
        if f"{key}_t" not in z:
            continue
        Ls = z[f"{key}_s"].astype(np.float64); Lt = z[f"{key}_t"].astype(np.float64)
        if key == "bp":
            # BirdNET+ V3.0 outputs sigmoid probabilities; convert to log-odds so that the
            # downstream code (apply_sigmoid / apply_clip_softmax on logits) is identical
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        ok = np.isfinite(Ls).all(0) & np.isfinite(Lt).all(0)
        Ls = Ls[:, ok]; Lt = Lt[:, ok]; Ys_ = Ys[:, ok]; Yt_ = Yt[:, ok]
        K = Ls.shape[1]
        ps = Ys_.mean(0); qt = Yt_.mean(0)
        reps = {"sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt)),
                "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt))}
        anchor = np.bincount(reps["sigmoid"][1].argmax(1), minlength=K) / len(Lt)
        out = {"K": K, "n_target": int(len(Lt)), "estimators": {}, "candidates": {}}
        # estimators
        Pts = reps["sigmoid"][1]; Pss = reps["sigmoid"][0]
        Pcs = reps["clip_softmax"][1]
        est = {"source_prior": ps, "mean_score": Pts.mean(0), "anchor": anchor,
               "clip_softmax_mean": Pcs.mean(0),
               "top3_freq": np.bincount(np.argsort(-Pts, axis=1)[:, :3].ravel(), minlength=K).astype(float) / len(Pts) / 3.0,
               "em": np.clip(em_prior(Ys_, Pts), 0.01, 0.99),
               "bbse_sigmoid": bbse(Pss, Ys_, Pts), "bbse_cs_eps01": bbse(reps["clip_softmax"][0], Ys_, Pcs),
               "bbse_cs_eps001": bbse_final(reps["clip_softmax"][0], Ys_, Pcs)[0]}
        for en, q in est.items():
            m = prior_metrics(q, qt)
            out["estimators"][en] = {"pearson": m["pearson"], "spearman": m["spearman"], "tv": m["tv_norm"],
                                     "mae": m["mae"], "sum_q": m["sum_q"]}
        # candidates + gate
        cands = {}
        for rn, (Ps_, Pt_) in reps.items():
            q, mu1, mu0, sep = bbse_final(Ps_, Ys_, Pt_)
            dg = gate_diag(Ps_, Ys_, Pt_)
            rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
            m = prior_metrics(q, qt)
            cands[rn] = {"q": q, "P": Pt_, "mu1": mu1, "mu0": mu0, "sep": sep, "diag": dg, "r_anchor": rc,
                         "r": m["pearson"], "tv": m["tv_norm"], "mae": m["mae"], "sum_q": m["sum_q"]}
            out["candidates"][rn] = {"diag": dg, "pearson": m["pearson"], "tv": m["tv_norm"], "mae": m["mae"],
                                     "sum_q": m["sum_q"], "r_vs_anchor": round(rc, 4)}
        accepted = [rn for rn in cands if cands[rn]["diag"]["accept"]]
        if len(accepted) == 0:
            sel = None; reason = "no_accepted_candidate_anchor_fallback"
        else:
            sel = max(accepted, key=lambda rn: cands[rn]["r_anchor"])
            if cands[sel]["r_anchor"] < 0.5:
                reason = "anchor_guard_corr_below_0.5"; sel = None
            else:
                reason = "selected_by_anchor_correlation"
        if sel is None:
            q_final = anchor.copy(); P_final = reps["sigmoid"][1]; rep = "anchor"
            mu1, mu0, sep = cands["sigmoid"]["mu1"], cands["sigmoid"]["mu0"], cands["sigmoid"]["sep"]
        else:
            q_final = cands[sel]["q"].copy(); P_final = cands[sel]["P"]; rep = sel
            mu1, mu0, sep = cands[sel]["mu1"], cands[sel]["mu0"], cands[sel]["sep"]
        m = prior_metrics(q_final, qt)
        out["selection"] = {"accepted": accepted, "selected": rep, "reason": reason,
                            "q_pearson": m["pearson"], "q_tv": m["tv_norm"], "q_mae": m["mae"],
                            "q_sum": m["sum_q"], "mass_ratio": round(float(m["sum_q"] / max(qt.sum(), 1e-9)), 3)}
        # rules
        rules = {}
        rules["raw_0.5"] = (P_final >= 0.5).astype(int)
        rules["pmt_bbse"] = (P_final >= pmt_thresholds(P_final, q_final)[None, :]).astype(int)
        top1 = np.zeros_like(rules["raw_0.5"]); top1[np.arange(len(P_final)), P_final.argmax(1)] = 1
        rules["top_1"] = top1
        mtop = int(max(1, round(float(q_final.sum()))))
        rules["top_m"] = top_m_pred(P_final, mtop)
        rules["conditional"] = rules["top_m"] if float(q_final.sum()) <= 1.5 else rules["pmt_bbse"]
        rules["regime"] = rules["pmt_bbse"]  # CEB target is a multi-label soundscape
        rules["oracle_target_tuned"] = (P_final >= tune_thresholds(P_final, Yt_)[None, :]).astype(int)
        out["screening"] = {rn: dict(zip(["macro_f1", "micro_f1"], f1s(pr, Yt_))) for rn, pr in rules.items()}
        out["top_m_m"] = mtop
        # prior-corrected scores for triage
        Pc = sigmoid(logit(P_final) + (logit(q_final) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :])
        Yb = (Yt_ > 0.5).astype(int)
        conf = Pc.max(1); pred = (Pc >= 0.5).astype(int); tp_clip = (pred * Yb).sum(1); tot = Yb.sum()
        tri = {}
        rng = np.random.RandomState(1)
        for b in [0.1, 0.2, 0.3, 0.5]:
            c0 = np.quantile(conf, b); rev = conf <= c0; acc = ~rev
            tv_ = float((tp_clip[acc].sum() + Yb[rev].sum()) / max(tot, 1))
            rnd = []
            for _ in range(20):
                rv = rng.rand(len(Pc)) < b
                rnd.append((tp_clip[~rv].sum() + Yb[rv].sum()) / max(tot, 1))
            tri[str(b)] = {"triage_recall": round(tv_, 4), "random_mean": round(float(np.mean(rnd)), 4),
                           "random_sd": round(float(np.std(rnd, ddof=1)), 4),
                           "gain_pp": round(100 * (tv_ - float(np.mean(rnd))), 2)}
        out["triage"] = tri
        # stratified
        nl = Yt_.sum(1); strat = {}
        for sname, sm in [("single_label", nl == 1), ("multi_label", nl >= 2)]:
            if sm.sum() < 20:
                continue
            strat[sname] = {"n_clips": int(sm.sum())}
            for rn in ["raw_0.5", "pmt_bbse", "top_1", "top_m"]:
                strat[sname][rn] = dict(zip(["macro_f1", "micro_f1"], f1s(rules[rn][sm], Yt_[sm])))
        out["stratified"] = strat
        # cluster bootstrap
        pairs = [("pmt_bbse", "raw_0.5"), ("pmt_bbse", "top_1"), ("regime", "raw_0.5"), ("top_1", "raw_0.5")]
        cb, C, M, SP, SY, nrec = cluster_boot(P_final, Yt_, tgt_files, rules, pairs)
        # prior metrics cluster bootstrap (source conditionals fixed)
        rng = np.random.RandomState(11)
        Cb = rng.multinomial(len(nrec), np.ones(len(nrec)) / len(nrec), size=B).astype(float)
        nb = Cb @ nrec
        mb = (Cb @ SP) / nb[:, None]
        qtb = (Cb @ SY) / nb[:, None]
        qb = np.where(sep[None, :] < 0.05, ps[None, :], (mb - mu0[None, :]) / np.maximum(sep[None, :], 1e-9))
        qb = np.clip(qb, EPS, 1 - EPS)
        qn = qb / qb.sum(1, keepdims=True); qtn = qtb / np.maximum(qtb.sum(1, keepdims=True), 1e-12)
        rb = np.array([pearsonr(qb[i], qtb[i])[0] if qb[i].std() > 0 and qtb[i].std() > 0 else 0.0 for i in range(B)])
        tvb = 0.5 * np.abs(qn - qtn).sum(1); maeb = np.abs(qb - qtb).mean(1); massb = qb.sum(1)
        cb["prior"] = {"r_ci": [round(float(np.percentile(rb, 2.5)), 4), round(float(np.percentile(rb, 97.5)), 4)],
                       "tv_ci": [round(float(np.percentile(tvb, 2.5)), 4), round(float(np.percentile(tvb, 97.5)), 4)],
                       "mae_ci": [round(float(np.percentile(maeb, 2.5)), 4), round(float(np.percentile(maeb, 97.5)), 4)],
                       "mass_ci": [round(float(np.percentile(massb, 2.5)), 3), round(float(np.percentile(massb, 97.5)), 3)]}
        out["cluster_bootstrap"] = cb
        for met in ["macro", "micro"]:
            pvals["pmt_raw"][f"{name}/{met}"] = cb[f"pmt_bbse_minus_raw_0.5_{met}"]["p_one_sided"]
            pvals["pmt_top1"][f"{name}/{met}"] = cb[f"pmt_bbse_minus_top_1_{met}"]["p_one_sided"]
        res["models"][name] = out
        print(f"[{name}] K {K} sel {rep} r {out['selection']['q_pearson']} TV {out['selection']['q_tv']} mass {out['selection']['q_sum']} "
              f"| anchor r {out['estimators']['anchor']['pearson']} | bbse_sig r {out['estimators']['bbse_sigmoid']['pearson']} "
              f"bbse_cs r {out['estimators']['bbse_cs_eps001']['pearson']} | gate sig {out['candidates']['sigmoid']['diag']['accept']} "
              f"cs {out['candidates']['clip_softmax']['diag']['accept']} | rules raw {out['screening']['raw_0.5']['macro_f1']} "
              f"pmt {out['screening']['pmt_bbse']['macro_f1']} top1 {out['screening']['top_1']['macro_f1']} "
              f"oracle {out['screening']['oracle_target_tuned']['macro_f1']} | triage b0.3 {out['triage']['0.3']['triage_recall']} "
              f"vs rnd {out['triage']['0.3']['random_mean']} | d_pmt_raw {cb['pmt_bbse_minus_raw_0.5_macro']['ci']} "
              f"p={cb['pmt_bbse_minus_raw_0.5_macro']['p_one_sided']} | d_pmt_top1 {cb['pmt_bbse_minus_top_1_macro']['ci']} "
              f"p={cb['pmt_bbse_minus_top_1_macro']['p_one_sided']}", flush=True)
    res["holm_pmt_vs_raw_6"] = holm(pvals["pmt_raw"])
    res["holm_pmt_vs_top1_6"] = holm(pvals["pmt_top1"])

    # sensitivity: clips with >=1 true label
    lab = Yt.sum(1) > 0
    res["sensitivity_labelled_clips"] = {"n_clips": int(lab.sum()), "n_recordings": int(len(set(tgt_files[lab])))}
    with open(os.path.join(OUT, "e17_ceb_eval.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)

    # ---------------- markdown ----------------
    L = ["# E17 外部多标签声景（CEB，中欧）三骨干评估", "",
         f"目标：{res['n_target_clips']} 个 5 s 片段（{res['n_target_recordings']} 条录音，每条 180 s），55 种；有标签片段 {res['target_labelled_clips']}；"
         f"标签/片段 {res['labels_per_clip']}（全片段均值），多标签片段占比 {res['multilabel_frac']}；源 focal {res['n_source']} 条。", "",
         "## 先验估计器（Pearson r / TV / 总量）", "",
         "| 模型 | 估计器 | r | ρ | TV | MAE | 总量 |", "|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        for en, v in o["estimators"].items():
            L.append(f"| {name} | {en} | {v['pearson']} | {v['spearman']} | {v['tv']} | {v['mae']} | {v['sum_q']} |")
    L += ["", "## 门控与协议", "",
          "| 模型 | 候选 | 门控 | 源负例均值 | 饱和指数(无标签) | 先验 r | 与锚定 r | 总量 | 选中 | 最终 r | TV | 质量比 | r CI |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        for rn, v in o["candidates"].items():
            L.append(f"| {name} | {rn} | {'接受' if v['diag']['accept'] else '拒绝'} | {v['diag']['source_neg_mean_prob']} | "
                     f"{v['diag']['saturation_index_lf']} | {v['pearson']} | {v['r_vs_anchor']} | {v['sum_q']} | | | | | |")
        s = o["selection"]; cb = o["cluster_bootstrap"]
        L.append(f"| {name} | — | — | — | — | — | — | — | {s['selected']} | {s['q_pearson']} | {s['q_tv']} | {s['mass_ratio']} | {cb['prior']['r_ci']} |")
    L += ["", "## 筛选规则（macro-F1 / micro-F1）", "",
          "| 模型 | raw | PMT | top-1 | top-m | 条件规则 | 体制(=PMT) | oracle |", "|---|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        sc = o["screening"]
        L.append(f"| {name} | {sc['raw_0.5']['macro_f1']}/{sc['raw_0.5']['micro_f1']} | {sc['pmt_bbse']['macro_f1']}/{sc['pmt_bbse']['micro_f1']} | "
                 f"{sc['top_1']['macro_f1']}/{sc['top_1']['micro_f1']} | {sc['top_m']['macro_f1']}/{sc['top_m']['micro_f1']} | "
                 f"{sc['conditional']['macro_f1']}/{sc['conditional']['micro_f1']} | {sc['regime']['macro_f1']}/{sc['regime']['micro_f1']} | "
                 f"{sc['oracle_target_tuned']['macro_f1']}/{sc['oracle_target_tuned']['micro_f1']} |")
    L += ["", "## 录音级聚类 bootstrap（B=1000）与 Holm", "",
          "| 模型 | 录音数 | PMT−raw macro [CI] | p | PMT−raw micro p | PMT−top1 macro [CI] | p | PMT−top1 micro p | top1−raw macro [CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        cb = o["cluster_bootstrap"]
        L.append(f"| {name} | {cb['n_recordings']} | {cb['pmt_bbse_minus_raw_0.5_macro']['ci']} | {cb['pmt_bbse_minus_raw_0.5_macro']['p_one_sided']} | "
                 f"{cb['pmt_bbse_minus_raw_0.5_micro']['p_one_sided']} | {cb['pmt_bbse_minus_top_1_macro']['ci']} | "
                 f"{cb['pmt_bbse_minus_top_1_macro']['p_one_sided']} | {cb['pmt_bbse_minus_top_1_micro']['p_one_sided']} | "
                 f"{cb['top_1_minus_raw_0.5_macro']['ci']} |")
    L += ["", "| 比较（PMT−raw） | p | p_Holm | 拒绝 |", "|---|---|---|---|"]
    for k, v in res["holm_pmt_vs_raw_6"].items():
        L.append(f"| {k} | {v['p']} | {v['p_holm']} | {'是' if v['reject'] else '否'} |")
    L += ["", "| 比较（PMT−top1） | p | p_Holm | 拒绝 |", "|---|---|---|---|"]
    for k, v in res["holm_pmt_vs_top1_6"].items():
        L.append(f"| {k} | {v['p']} | {v['p_holm']} | {'是' if v['reject'] else '否'} |")
    L += ["", "## 分层筛选（单标签 / 多标签片段）", "", "| 模型 | 层 | 片段数 | raw | PMT | top-1 | top-m |", "|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        for sn, sv in o["stratified"].items():
            L.append(f"| {name} | {sn} | {sv['n_clips']} | {sv['raw_0.5']['macro_f1']} | {sv['pmt_bbse']['macro_f1']} | "
                     f"{sv['top_1']['macro_f1']} | {sv['top_m']['macro_f1']} |")
    L += ["", "## triage vs 随机复核", "", "| 模型 | 预算 | triage | 随机均值 ± SD | 增益 (pp) |", "|---|---|---|---|---|"]
    for name, o in res["models"].items():
        for b, v in o["triage"].items():
            L.append(f"| {name} | {b} | {v['triage_recall']} | {v['random_mean']} ± {v['random_sd']} | {v['gain_pp']} |")
    with open(os.path.join(OUT, "e17_ceb_eval.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e17_ceb_eval.json/.md", flush=True)


if __name__ == "__main__":
    main()
