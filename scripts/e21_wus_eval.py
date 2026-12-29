"""E21: pure label-shift control on the external Western US soundscape collection (Zenodo 7050014).

Author: Fengrui Dong

Source = clips of the 22 morning recordings (04:00-09:00), target = clips of the 11 evening
recordings (17:00-19:00) of the same 33 one-hour soundscapes (multi-label both; prior TV 0.38,
1.46 vs 0.66 labels per clip). Because source and target share the recording style, only
composition differs: this is the regime in which label-shift theory predicts that BBSE is accurate
and its mass identifiable, in contrast to focal-to-soundscape transfer. The 27 species with at
least one positive clip in both halves are evaluated (a date-based split had only 17 shared species
and 20 species with no source positives, a structural-zero regime outside the label-shift
assumption). Evaluated for BirdNET v2.4, Perch v2 and BirdNET+ V3.0:
  estimators  source prior, mean score, EM, anchor, BBSE (sigmoid / clip-softmax), ACC (sigmoid /
              clip-softmax), Beta-MLLS (sigmoid / clip-softmax), TA-BBSE (sigmoid / clip-softmax);
  gate and protocol as in Sections 2.5-2.6 (candidates sigmoid and clip-softmax, eps = 0.001);
  screening   raw 0.5, PMT-BBSE, PMT-anchor, PMT-TA-BBSE, top-1, top-m, conditional, regime (= PMT),
              oracle target-tuned; recording-level cluster bootstrap (B = 1,000, 17 recordings) with
              Holm correction over 6 comparisons per family; triage vs random review; stratified
              single- vs multi-label clips.
Writes outputs/e21_wus_eval.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import em_prior, prior_metrics, pmt_thresholds, tune_thresholds
from e17_ceb_eval import f1s, top_m_pred, gate_diag, bbse_final, cluster_boot, holm
from e18_baselines import acc, beta_mlls, tabbse

EPS = 0.001
B = 1000


def main():
    z = np.load(os.path.join(OUT, "e20_wus_scores.npz"), allow_pickle=True)
    all_species = [str(s) for s in z["species"]]
    src_files = [str(f) for f in z["src_files"]]; tgt_files = [str(f) for f in z["tgt_files"]]
    import av
    audio_dir = os.path.join(os.path.dirname(OUT), "data", "wus", "soundscape_data")

    def nclips(f):
        c = av.open(os.path.join(audio_dir, f))
        d = c.duration / 1e6
        c.close()
        return (int(d // 5) + 1) // 2

    blocks = {}
    pos = 0
    for f in src_files:
        k = nclips(f)
        blocks[f] = {kk: z[f"{kk}_s"][pos:pos + k] for kk in ["bn", "pc", "bp"]}
        blocks[f]["Y"] = z["Ys"][pos:pos + k]
        pos += k
    assert pos == len(z["Ys"]), (pos, len(z["Ys"]))
    pos = 0
    for f in tgt_files:
        k = nclips(f)
        blocks[f] = {kk: z[f"{kk}_t"][pos:pos + k] for kk in ["bn", "pc", "bp"]}
        blocks[f]["Y"] = z["Yt"][pos:pos + k]
        pos += k
    assert pos == len(z["Yt"]), (pos, len(z["Yt"]))
    hour = lambda f: int(f.split("_")[3][:2])
    morn = sorted([f for f in blocks if hour(f) < 12]); eve = sorted([f for f in blocks if hour(f) >= 12])
    cat = lambda fs, k: np.vstack([blocks[f][k] for f in fs])
    Ys_full = cat(morn, "Y").astype(np.float64); Yt_full = cat(eve, "Y").astype(np.float64)
    keep = (Ys_full.sum(0) > 0) & (Yt_full.sum(0) > 0)
    species = [s for s, k in zip(all_species, keep) if k]
    Ys_all = Ys_full[:, keep]; Yt_all = Yt_full[:, keep]
    n_t = len(Yt_all); n_r = len(eve)
    recs = np.repeat(np.arange(n_r), n_t // n_r)
    assert len(recs) == n_t
    tv_prior = 0.5 * np.abs(Ys_all.mean(0) / Ys_all.mean(0).sum() - Yt_all.mean(0) / Yt_all.mean(0).sum()).sum()
    res = {"eps": EPS, "B": B, "K": len(species), "species": species,
           "n_source_recordings": len(morn), "n_source_clips": int(len(Ys_all)), "n_target_clips": int(n_t),
           "n_target_recordings": int(n_r), "prior_tv": round(float(tv_prior), 4),
           "source_labels_per_clip": round(float(Ys_all.sum(1).mean()), 3),
           "target_labels_per_clip": round(float(Yt_all.sum(1).mean()), 3),
           "target_multilabel_frac": round(float((Yt_all.sum(1) >= 2).mean()), 3), "models": {}}
    pv = {"ta_raw": {}, "anchor_raw": {}}
    for key, name in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus")]:
        Ls = cat(morn, key)[:, keep].astype(np.float64); Lt = cat(eve, key)[:, keep].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        K = Ls.shape[1]
        ps = Ys_all.mean(0); qt = Yt_all.mean(0)
        reps = {"sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt)),
                "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt))}
        Pss, Pts = reps["sigmoid"]; Psc, Ptc = reps["clip_softmax"]
        anchor = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
        est = {"source_prior": ps, "mean_score": Pts.mean(0), "em": np.clip(em_prior(Ys_all, Pts), EPS, 1 - EPS),
               "anchor": anchor, "clip_softmax_mean": Ptc.mean(0),
               "top3_freq": np.bincount(np.argsort(-Pts, axis=1)[:, :3].ravel(), minlength=K).astype(float) / len(Pts) / 3.0,
               "bbse_sig": bbse_final(Pss, Ys_all, Pts)[0], "bbse_cs": bbse_final(Psc, Ys_all, Ptc)[0],
               "acc_sig": acc(Pss, Ys_all, Pts), "acc_cs": acc(Psc, Ys_all, Ptc),
               "beta_mlls_sig": beta_mlls(Pss, Ys_all, Pts), "beta_mlls_cs": beta_mlls(Psc, Ys_all, Ptc),
               "tabbse_sig": tabbse(Pss, Ys_all, Pts, 0.5), "tabbse_cs": tabbse(Psc, Ys_all, Ptc, 0.5)}
        out = {"K": K, "estimators": {}}
        for en, q in est.items():
            m = prior_metrics(q, qt)
            out["estimators"][en] = {"pearson": m["pearson"], "spearman": m["spearman"], "tv": m["tv_norm"],
                                     "mae": m["mae"], "sum_q": m["sum_q"]}
        # gate + protocol
        cands = {}
        for rn, (Ps_, Pt_) in reps.items():
            q, mu1, mu0, sep = bbse_final(Ps_, Ys_all, Pt_)
            dg = gate_diag(Ps_, Ys_all, Pt_)
            rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
            m = prior_metrics(q, qt)
            cands[rn] = {"q": q, "P": Pt_, "diag": dg, "r_anchor": rc, "r": m["pearson"], "tv": m["tv_norm"],
                         "mae": m["mae"], "sum_q": m["sum_q"], "mu1": mu1, "mu0": mu0, "sep": sep}
            out.setdefault("candidates", {})[rn] = {"diag": dg, "pearson": m["pearson"], "tv": m["tv_norm"],
                                                    "mae": m["mae"], "sum_q": m["sum_q"], "r_vs_anchor": round(rc, 4)}
        accepted = [rn for rn in cands if cands[rn]["diag"]["accept"]]
        if not accepted:
            sel = None; reason = "no_accepted_candidate_anchor_fallback"
        else:
            sel = max(accepted, key=lambda rn: cands[rn]["r_anchor"])
            if cands[sel]["r_anchor"] < 0.5:
                reason = "anchor_guard_corr_below_0.5"; sel = None
            else:
                reason = "selected_by_anchor_correlation"
        if sel is None:
            q_final = np.clip(anchor, EPS, 1 - EPS); P_final = Pts; rep = "anchor"
            mu1_f, mu0_f, sep_f = cands["sigmoid"]["mu1"], cands["sigmoid"]["mu0"], cands["sigmoid"]["sep"]
        else:
            q_final = cands[sel]["q"].copy(); P_final = cands[sel]["P"]; rep = sel
            mu1_f, mu0_f, sep_f = cands[sel]["mu1"], cands[sel]["mu0"], cands[sel]["sep"]
        m = prior_metrics(q_final, qt)
        out["selection"] = {"accepted": accepted, "selected": rep, "reason": reason, "q_pearson": m["pearson"],
                            "q_tv": m["tv_norm"], "q_mae": m["mae"], "q_sum": m["sum_q"],
                            "mass_ratio": round(float(m["sum_q"] / max(qt.sum(), 1e-9)), 3)}
        # screening rules on the selected representation (clip-softmax by protocol)
        q_ta = tabbse(Psc, Ys_all, Ptc, 0.5)
        rules = {"raw_0.5": (Ptc >= 0.5).astype(int),
                 "pmt_bbse": (Ptc >= pmt_thresholds(Ptc, q_final)[None, :]).astype(int),
                 "pmt_anchor": (Ptc >= pmt_thresholds(Ptc, np.clip(anchor, EPS, 1 - EPS))[None, :]).astype(int),
                 "pmt_ta": (Ptc >= pmt_thresholds(Ptc, q_ta)[None, :]).astype(int),
                 "top_1": np.zeros_like(Yt_all, dtype=int)}
        rules["top_1"][np.arange(len(Ptc)), Ptc.argmax(1)] = 1
        mtop = int(max(1, round(float(q_final.sum()))))
        rules["top_m"] = top_m_pred(Ptc, mtop)
        rules["conditional"] = rules["top_m"] if float(q_final.sum()) <= 1.5 else rules["pmt_bbse"]
        rules["regime"] = rules["pmt_bbse"]
        rules["oracle_target_tuned"] = (Ptc >= tune_thresholds(Ptc, Yt_all)[None, :]).astype(int)
        out["screening"] = {rn: dict(zip(["macro_f1", "micro_f1"], f1s(pr, Yt_all))) for rn, pr in rules.items()}
        out["top_m_m"] = mtop
        # triage
        from e9_common import sigmoid
        from e6_route1 import logit
        Pc = sigmoid(logit(Ptc) + (logit(q_final) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :])
        Yb = (Yt_all > 0.5).astype(int); conf = Pc.max(1); pred = (Pc >= 0.5).astype(int)
        tp_clip = (pred * Yb).sum(1); tot = Yb.sum(); tri = {}; rng = np.random.RandomState(1)
        for b in [0.1, 0.2, 0.3, 0.5]:
            c0 = np.quantile(conf, b); rev = conf <= c0; acc_ = ~rev
            tv_ = float((tp_clip[acc_].sum() + Yb[rev].sum()) / max(tot, 1))
            rnd = []
            for _ in range(20):
                rv = rng.rand(len(Pc)) < b
                rnd.append((tp_clip[~rv].sum() + Yb[rv].sum()) / max(tot, 1))
            tri[str(b)] = {"triage_recall": round(tv_, 4), "random_mean": round(float(np.mean(rnd)), 4),
                           "random_sd": round(float(np.std(rnd, ddof=1)), 4),
                           "gain_pp": round(100 * (tv_ - float(np.mean(rnd))), 2)}
        out["triage"] = tri
        # stratified
        nl = Yt_all.sum(1); strat = {}
        for sname, sm in [("single_label", nl == 1), ("multi_label", nl >= 2)]:
            if sm.sum() < 20:
                continue
            strat[sname] = {"n_clips": int(sm.sum())}
            for rn in ["raw_0.5", "pmt_bbse", "pmt_anchor", "pmt_ta", "top_1"]:
                strat[sname][rn] = dict(zip(["macro_f1", "micro_f1"], f1s(rules[rn][sm], Yt_all[sm])))
        out["stratified"] = strat
        pairs = [("pmt_ta", "pmt_bbse"), ("pmt_anchor", "pmt_bbse"), ("pmt_bbse", "raw_0.5"), ("pmt_bbse", "top_1")]
        cb, C, M, SP, SY, nrec = cluster_boot(P_final, Yt_all, recs, rules, pairs)
        rng = np.random.RandomState(11)
        Cb = rng.multinomial(len(nrec), np.ones(len(nrec)) / len(nrec), size=B).astype(float)
        nb = Cb @ nrec
        mb = (Cb @ SP) / nb[:, None]
        qtb = (Cb @ SY) / nb[:, None]
        qb = np.where(sep_f[None, :] < 0.05, ps[None, :], (mb - mu0_f[None, :]) / np.maximum(sep_f[None, :], 1e-9))
        qb = np.clip(qb, EPS, 1 - EPS)
        qn = qb / qb.sum(1, keepdims=True); qtn = qtb / np.maximum(qtb.sum(1, keepdims=True), 1e-12)
        rb = np.array([pearsonr(qb[i], qtb[i])[0] if qb[i].std() > 0 and qtb[i].std() > 0 else 0.0 for i in range(B)])
        tvb = 0.5 * np.abs(qn - qtn).sum(1); massb = qb.sum(1)
        cb["prior"] = {"r_ci": [round(float(np.percentile(rb, 2.5)), 4), round(float(np.percentile(rb, 97.5)), 4)],
                       "tv_ci": [round(float(np.percentile(tvb, 2.5)), 4), round(float(np.percentile(tvb, 97.5)), 4)],
                       "mass_ci": [round(float(np.percentile(massb, 2.5)), 3), round(float(np.percentile(massb, 97.5)), 3)]}
        out["selection"]["q_ci"] = cb["prior"]["r_ci"]
        out["cluster_bootstrap"] = cb
        for met in ["macro", "micro"]:
            pv["ta_raw"][f"{name}/{met}"] = cb["pmt_ta_minus_pmt_bbse_" + met]["p_one_sided"]
            pv["anchor_raw"][f"{name}/{met}"] = cb["pmt_anchor_minus_pmt_bbse_" + met]["p_one_sided"]
        res["models"][name] = out
        print(f"[{name}] sel {rep} r {out['selection']['q_pearson']} TV {out['selection']['q_tv']} mass {out['selection']['q_sum']} "
              f"| anchor r {out['estimators']['anchor']['pearson']} bbse_sig {out['estimators']['bbse_sig']['pearson']} "
              f"bbse_cs {out['estimators']['bbse_cs']['pearson']} ta_cs {out['estimators']['tabbse_cs']['pearson']} "
              f"| gate sig {out['candidates']['sigmoid']['diag']['accept']} cs {out['candidates']['clip_softmax']['diag']['accept']} "
              f"| raw {out['screening']['raw_0.5']['macro_f1']} pmt {out['screening']['pmt_bbse']['macro_f1']} "
              f"anchor {out['screening']['pmt_anchor']['macro_f1']} ta {out['screening']['pmt_ta']['macro_f1']} top1 {out['screening']['top_1']['macro_f1']} "
              f"oracle {out['screening']['oracle_target_tuned']['macro_f1']} | triage b0.3 {out['triage']['0.3']['triage_recall']} vs {out['triage']['0.3']['random_mean']}", flush=True)
    res["holm_ta_vs_bbse_6"] = holm(pv["ta_raw"])
    res["holm_anchor_vs_bbse_6"] = holm(pv["anchor_raw"])
    with open(os.path.join(OUT, "e21_wus_eval.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)

    L = ["# E21 外部纯标签偏移对照：美国西部强标注声景（源=22 条上午录音，目标=11 条傍晚录音）", "",
         f"K={res['K']}（两半均出现的种）；源 {res['n_source_recordings']} 条录音 {res['n_source_clips']} 片段（标签/片段 {res['source_labels_per_clip']}），目标 {res['n_target_clips']} 片段（{res['n_target_recordings']} 条录音，标签/片段 {res['target_labels_per_clip']}，多标签 {res['target_multilabel_frac']}）；源→目标先验 TV {res['prior_tv']}。", "",
         "## 估计器（Pearson r / TV / MAE / 总量）", "", "| 模型 | 估计器 | r | ρ | TV | MAE | 总量 |", "|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        for en, v in o["estimators"].items():
            L.append(f"| {name} | {en} | {v['pearson']} | {v['spearman']} | {v['tv']} | {v['mae']} | {v['sum_q']} |")
    L += ["", "## 门控与协议", "", "| 模型 | 候选 | 门控 | 源负例均值 | 饱和指数 | 先验 r | 与锚定 r | 总量 | 选中 | 最终 r | TV | 质量比 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        for rn, v in o["candidates"].items():
            L.append(f"| {name} | {rn} | {'接受' if v['diag']['accept'] else '拒绝'} | {v['diag']['source_neg_mean_prob']} | {v['diag']['saturation_index_lf']} | {v['pearson']} | {v['r_vs_anchor']} | {v['sum_q']} | | | | |")
        s = o["selection"]
        L.append(f"| {name} | — | — | — | — | — | — | — | {s['selected']} | {s['q_pearson']} | {s['q_tv']} | {s['mass_ratio']} |")
    L += ["", "## 筛选（macro / micro）", "", "| 模型 | raw | PMT-BBSE | PMT-anchor | PMT-TA | top-1 | top-m | 条件 | regime | oracle |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        sc = o["screening"]
        L.append(f"| {name} | " + " | ".join(f"{sc[r]['macro_f1']}/{sc[r]['micro_f1']}" for r in
                 ["raw_0.5", "pmt_bbse", "pmt_anchor", "pmt_ta", "top_1", "top_m", "conditional", "regime", "oracle_target_tuned"]) + " |")
    L += ["", "## 聚类 bootstrap（17 条录音）与 Holm（6 比较/族）", "",
          "| 模型 | PMT-TA−BBSE macro [CI] | p | PMT-anchor−BBSE macro [CI] | p | PMT−raw macro [CI] | p | PMT−top1 macro [CI] | p |", "|---|---|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        b = o["cluster_bootstrap"]
        L.append(f"| {name} | {b['pmt_ta_minus_pmt_bbse_macro']['ci']} | {b['pmt_ta_minus_pmt_bbse_macro']['p_one_sided']} | "
                 f"{b['pmt_anchor_minus_pmt_bbse_macro']['ci']} | {b['pmt_anchor_minus_pmt_bbse_macro']['p_one_sided']} | "
                 f"{b['pmt_bbse_minus_raw_0.5_macro']['ci']} | {b['pmt_bbse_minus_raw_0.5_macro']['p_one_sided']} | "
                 f"{b['pmt_bbse_minus_top_1_macro']['ci']} | {b['pmt_bbse_minus_top_1_macro']['p_one_sided']} |")
    L += ["", "Holm TA−BBSE：", ""]
    for k, v in res["holm_ta_vs_bbse_6"].items():
        L.append(f"- {k}: p {v['p']} / p_Holm {v['p_holm']} / 拒绝 {v['reject']}")
    L += ["", "Holm anchor−BBSE：", ""]
    for k, v in res["holm_anchor_vs_bbse_6"].items():
        L.append(f"- {k}: p {v['p']} / p_Holm {v['p_holm']} / 拒绝 {v['reject']}")
    L += ["", "## 分层（单/多标签片段）", "", "| 模型 | 层 | 片段数 | raw | PMT-BBSE | PMT-anchor | PMT-TA | top-1 |", "|---|---|---|---|---|---|---|---|"]
    for name, o in res["models"].items():
        for sn, sv in o["stratified"].items():
            L.append(f"| {name} | {sn} | {sv['n_clips']} | {sv['raw_0.5']['macro_f1']} | {sv['pmt_bbse']['macro_f1']} | {sv['pmt_anchor']['macro_f1']} | {sv['pmt_ta']['macro_f1']} | {sv['top_1']['macro_f1']} |")
    L += ["", "## triage vs 随机", "", "| 模型 | 预算 | triage | 随机 ± SD | 增益 (pp) |", "|---|---|---|---|---|"]
    for name, o in res["models"].items():
        for b, v in o["triage"].items():
            L.append(f"| {name} | {b} | {v['triage_recall']} | {v['random_mean']} ± {v['random_sd']} | {v['gain_pp']} |")
    with open(os.path.join(OUT, "e21_wus_eval.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e21_wus_eval.json/.md", flush=True)


if __name__ == "__main__":
    main()
