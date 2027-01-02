"""E65: focal->soundscape evaluation on WGH (India), WABAD ARD (Argentina) and A2O (eastern Australia).

Source = Xeno-canto focal clips scored in E64 (<=20 recordings per species, highest-energy 5 s window,
single-label); target = the strongly labelled soundscape collection of E53/E60/E62.  For each
backbone: estimators, gate, protocol, AGME and screening as in E54/E61/E63.

For each backbone (BirdNET v2.4, Perch v2, BirdNET+ V3.0; BirdMAE-XCL additionally where mapped):
  estimators  source prior, mean score, mean clip-softmax, anchor, top-3, EM, BBSE sigmoid,
              BBSE clip-softmax, ACC clip-softmax, TA-BBSE clip-softmax, AGME (quantile ACC, cap 0.5)
  gate        label-free gate on the sigmoid and clip-softmax candidates
  protocol    three-way-average selection (anchor guard r < 0.5), recording-level bootstrap CI
  screening   raw 0.5, PMT-BBSE, PMT-anchor, PMT-TA, top-1, oracle; paired cluster bootstrap and Holm
Writes outputs/e54_wgh_eval.json/.md and outputs/e54_ena_eval.json/.md.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics, tune_thresholds, pmt_thresholds, em_prior
from e17_ceb_eval import f1s, gate_diag, cluster_boot, holm
from e18_baselines import acc, tabbse
from e22_selection import bbse_q
from e23_protocol_robust import select_avg, select_anchor, bbse_params
from e25_estimator_probe import make_cell
from e46_agme_repair import acc_quantile, agme_variants

EPS = 0.001
B = 1000
RNG = np.random.default_rng(7)


TARGET = {"wgh": "e53_wgh_scores.npz", "wabad": "e60_wabad_ard_scores.npz", "a2o": "e62_a2o_scores.npz"}


def eval_dataset(ds, label):
    z = np.load(os.path.join(OUT, TARGET[ds]), allow_pickle=True)
    fz = np.load(os.path.join(OUT, f"e64_{ds}_focal.npz"), allow_pickle=True)
    names = [str(s) for s in z["species"]]
    src_files = [str(f) for f in z["src_files"]]; tgt_files = [str(f) for f in z["tgt_files"]]
    cs, ct = z["counts_src"].astype(int), z["counts_tgt"].astype(int)
    recs_t = np.repeat(np.arange(len(tgt_files)), ct)
    Ys_all = z["Ys"].astype(np.float64); Yt_all = z["Yt"].astype(np.float64)
    sp_idx = fz["sp_idx"].astype(int)
    have = np.bincount(sp_idx, minlength=len(names)) > 0
    kept = [i for i in range(len(names)) if have[i]]
    remap = {o: n for n, o in enumerate(kept)}
    sp_k = np.array([remap[i] for i in sp_idx], dtype=int)
    Ys_all = Ys_all[:, kept]; Yt_all = Yt_all[:, kept]
    names_k = [names[i] for i in kept]; codes_k = [str(c) for c in z["codes"][kept]]
    bm_k = z["bm_mapped"].astype(bool)[kept]
    K = len(kept)
    Ys_oh = np.zeros((len(sp_k), K)); Ys_oh[np.arange(len(sp_k)), sp_k] = 1.0
    src_prior = Ys_oh.mean(0)
    res = {"dataset": label, "K": K, "n_source_recordings": int(len(set(fz["ids"].tolist()))), "n_target_recordings": len(tgt_files),
           "n_source_clips": int(len(sp_k)), "n_target_clips": int(len(Yt_all)),
           "source_labels_per_clip": 1.0,
           "target_labels_per_clip": round(float(Yt_all.sum(1).mean()), 3),
           "target_multilabel_frac": round(float((Yt_all.sum(1) >= 2).mean()), 3),
           "prior_tv": round(float(0.5 * np.abs(src_prior / src_prior.sum() - Yt_all.mean(0) / Yt_all.mean(0).sum()).sum()), 4),
           "species": names_k, "codes": codes_k, "models": {}}
    pv = {"raw": {}, "top1": {}}
    for key, mname in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus"), ("bm", "birdmae")]:
        mask = bm_k if key == "bm" else np.ones(K, dtype=bool)
        Ls = fz[key].astype(np.float64)[:, kept][:, mask]; Lt = z[f"{key}_t"].astype(np.float64)[:, kept][:, mask]
        Ys = Ys_oh[:, mask]; Yt = Yt_all[:, mask]
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        c = make_cell(Ls, Lt, Ys, Yt, recs_t)
        Pss, Pts, Psc, Ptc = c["Pss"], c["Pts"], c["Psc"], c["Ptc"]
        ps, qt = c["ps"], c["qt"]; K = c["K"]; anchor = c["anchor"]
        ms, mc = c["mean_sig"], c["mean_cs"]
        acc_q = acc_quantile(Psc, Ys, Ptc, cap=0.5)
        agme_q = agme_variants(ms, mc, c["q"]["acc_cs"], acc_q, qt)[0]["agme_accq"]
        est = {"source_prior": ps, "mean_sig": ms, "mean_cs": mc, "anchor": anchor, "top3": c["top3"],
               "em": np.clip(em_prior(Ys, Pts), EPS, 1 - EPS), "bbse_sig": c["q"]["bbse_sig"],
               "bbse_cs": c["q"]["bbse_cs"], "acc_cs": c["q"]["acc_cs"], "ta_cs": c["q"]["ta_cs"], "agme": agme_q}
        out = {"K": K, "estimators": {}}
        for en, q in est.items():
            m = prior_metrics(q, qt)
            out["estimators"][en] = {"pearson": round(float(m["pearson"]), 4), "tv": round(float(m["tv_norm"]), 4),
                                     "mae": round(float(m["mae"]), 4), "sum_q": round(float(m["sum_q"]), 3)}
        # gate + protocol (three-way average)
        cands = {}
        for rn, (Ps_, Pt_) in [("sigmoid", (Pss, Pts)), ("clip_softmax", (Psc, Ptc))]:
            q, mu1, mu0, sep = bbse_params(Ps_, Ys, Pt_)
            dg = gate_diag(Ps_, Ys, Pt_)
            rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
            cands[rn] = {"q": q, "P": Pt_, "diag": dg, "r_anchor": rc, "mu1": mu1, "mu0": mu0, "sep": sep}
        q_avg, rep, acc_list = select_avg(cands, anchor)
        m = prior_metrics(q_avg, qt)
        out["candidates"] = {rn: {"gate": bool(cands[rn]["diag"]["accept"]),
                                  "source_neg_mean_prob": round(float(cands[rn]["diag"]["source_neg_mean_prob"]), 4),
                                  "saturation": round(float(cands[rn]["diag"]["saturation_index_lf"]), 3),
                                  "pearson": round(float(prior_metrics(cands[rn]["q"], qt)["pearson"]), 4),
                                  "r_vs_anchor": round(cands[rn]["r_anchor"], 4),
                                  "sum_q": round(float(cands[rn]["q"].sum()), 3)} for rn in cands}
        out["protocol"] = {"accepted": acc_list, "selected": rep, "pearson": round(float(m["pearson"]), 4),
                           "tv": round(float(m["tv_norm"]), 4), "mae": round(float(m["mae"]), 4),
                           "sum_q": round(float(m["sum_q"]), 3), "mass_ratio": round(float(m["sum_q"] / max(qt.sum(), 1e-9)), 3)}
        # recording-level bootstrap of the protocol r (source conditionals and gate fixed)
        uniq = np.unique(recs_t)
        rows_by_rec = [np.where(recs_t == u)[0] for u in uniq]
        rb = []
        for _ in range(B):
            pick = RNG.integers(0, len(uniq), len(uniq))
            rows = np.concatenate([rows_by_rec[i] for i in pick])
            Ptb = Pts[rows]; Pcb = Ptc[rows]; qb_qt = Yt[rows].mean(0)
            anb = np.bincount(Ptb.argmax(1), minlength=K) / len(Ptb)
            qs = np.clip(np.where(cands["sigmoid"]["sep"] < 0.05, ps, (Ptb.mean(0) - cands["sigmoid"]["mu0"]) / np.maximum(cands["sigmoid"]["sep"], 1e-9)), EPS, 1 - EPS)
            qc = np.clip(np.where(cands["clip_softmax"]["sep"] < 0.05, ps, (Pcb.mean(0) - cands["clip_softmax"]["mu0"]) / np.maximum(cands["clip_softmax"]["sep"], 1e-9)), EPS, 1 - EPS)
            cb = {"sigmoid": {"q": qs, "diag": cands["sigmoid"]["diag"], "r_anchor": float(pearsonr(qs, anb)[0]) if qs.std() > 0 and anb.std() > 0 else 0.0},
                  "clip_softmax": {"q": qc, "diag": cands["clip_softmax"]["diag"], "r_anchor": float(pearsonr(qc, anb)[0]) if qc.std() > 0 and anb.std() > 0 else 0.0}}
            qf, _, _ = select_avg(cb, anb)
            rb.append(float(pearsonr(qf, qb_qt)[0]) if qf.std() > 0 and qb_qt.std() > 0 else 0.0)
        out["protocol"]["r_ci"] = [round(float(np.percentile(rb, 2.5)), 4), round(float(np.percentile(rb, 97.5)), 4)]
        # screening on clip-softmax representation
        q_final = q_avg
        q_ta = tabbse(Psc, Ys, Ptc, 0.5)
        rules = {"raw_0.5": (Ptc >= 0.5).astype(int),
                 "pmt_bbse": (Ptc >= pmt_thresholds(Ptc, q_final)[None, :]).astype(int),
                 "pmt_anchor": (Ptc >= pmt_thresholds(Ptc, np.clip(anchor, EPS, 1 - EPS))[None, :]).astype(int),
                 "pmt_ta": (Ptc >= pmt_thresholds(Ptc, q_ta)[None, :]).astype(int),
                 "top_1": np.zeros_like(Yt, dtype=int)}
        rules["top_1"][np.arange(len(Ptc)), Ptc.argmax(1)] = 1
        rules["oracle_target_tuned"] = (Ptc >= tune_thresholds(Ptc, Yt)[None, :]).astype(int)
        out["screening"] = {rn: dict(zip(["macro_f1", "micro_f1"], [round(float(v), 4) for v in f1s(pr, Yt)])) for rn, pr in rules.items()}
        pairs = [("pmt_bbse", "raw_0.5"), ("pmt_bbse", "top_1"), ("pmt_anchor", "raw_0.5")]
        cb2, _, _, _, _, _ = cluster_boot(Ptc, Yt, recs_t, rules, pairs)
        out["cluster_bootstrap"] = cb2
        for met in ["macro", "micro"]:
            pv["raw"][f"{label}/{mname}/{met}"] = cb2["pmt_bbse_minus_raw_0.5_" + met]["p_one_sided"]
            pv["top1"][f"{label}/{mname}/{met}"] = cb2["pmt_bbse_minus_top_1_" + met]["p_one_sided"]
        res["models"][mname] = out
        print(f"[{label}/{mname}] K {K} | AGME {out['estimators']['agme']['pearson']} ms {out['estimators']['mean_sig']['pearson']} "
              f"mc {out['estimators']['mean_cs']['pearson']} anchor {out['estimators']['anchor']['pearson']} | "
              f"protocol {rep} r {out['protocol']['pearson']} CI {out['protocol']['r_ci']} TV {out['protocol']['tv']} | "
              f"raw {out['screening']['raw_0.5']['macro_f1']} PMT {out['screening']['pmt_bbse']['macro_f1']} top1 {out['screening']['top_1']['macro_f1']}", flush=True)
    res["holm_pmt_vs_raw"] = holm(pv["raw"])
    res["holm_pmt_vs_top1"] = holm(pv["top1"])
    with open(os.path.join(OUT, f"e65_{ds}_focal_eval.json"), "w") as f:
        json.dump(res, f, indent=1)
    L = [f"# E65 {label}: focal->soundscape evaluation", "",
         f"K={res['K']} shared species; source {res['n_source_recordings']} recordings / {res['n_source_clips']} clips "
         f"({res['source_labels_per_clip']} labels/clip); target {res['n_target_recordings']} recordings / {res['n_target_clips']} clips "
         f"({res['target_labels_per_clip']} labels/clip, {res['target_multilabel_frac']} multi-label); prior TV {res['prior_tv']}.", "",
         "## Estimators (Pearson r / TV / MAE / mass)", "", "| Model | Estimator | r | TV | MAE | mass |", "|---|---|---|---|---|---|"]
    for mn, o in res["models"].items():
        for en, v in o["estimators"].items():
            L.append(f"| {mn} | {en} | {v['pearson']} | {v['tv']} | {v['mae']} | {v['sum_q']} |")
    L += ["", "## Gate and protocol", "", "| Model | Candidate | Gate | neg prob | saturation | r | r vs anchor | mass | Selected | Protocol r [CI] | TV | mass ratio |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mn, o in res["models"].items():
        for rn, v in o["candidates"].items():
            L.append(f"| {mn} | {rn} | {'accept' if v['gate'] else 'reject'} | {v['source_neg_mean_prob']} | {v['saturation']} | {v['pearson']} | {v['r_vs_anchor']} | {v['sum_q']} | | | | |")
        p = o["protocol"]
        L.append(f"| {mn} | — | — | — | — | — | — | — | {p['selected']} | {p['pearson']} {p['r_ci']} | {p['tv']} | {p['mass_ratio']} |")
    L += ["", "## Screening (macro / micro)", "", "| Model | raw 0.5 | PMT-BBSE | PMT-anchor | PMT-TA | top-1 | oracle |", "|---|---|---|---|---|---|---|"]
    for mn, o in res["models"].items():
        sc = o["screening"]
        L.append(f"| {mn} | " + " | ".join(f"{sc[r]['macro_f1']}/{sc[r]['micro_f1']}" for r in ["raw_0.5", "pmt_bbse", "pmt_anchor", "pmt_ta", "top_1", "oracle_target_tuned"]) + " |")
    L += ["", "## Paired cluster bootstrap (macro F1 differences)", "", "| Model | PMT−raw [CI] | p | PMT−top1 [CI] | p | PMT-anchor−raw [CI] | p |", "|---|---|---|---|---|---|---|"]
    for mn, o in res["models"].items():
        b = o["cluster_bootstrap"]
        L.append(f"| {mn} | {b['pmt_bbse_minus_raw_0.5_macro']['ci']} | {b['pmt_bbse_minus_raw_0.5_macro']['p_one_sided']} | "
                 f"{b['pmt_bbse_minus_top_1_macro']['ci']} | {b['pmt_bbse_minus_top_1_macro']['p_one_sided']} | "
                 f"{b['pmt_anchor_minus_raw_0.5_macro']['ci']} | {b['pmt_anchor_minus_raw_0.5_macro']['p_one_sided']} |")
    with open(os.path.join(OUT, f"e65_{ds}_focal_eval.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("saved", ds, flush=True)


if __name__ == "__main__":
    ds = sys.argv[1]
    eval_dataset(ds, {"wgh": "WGH (India) focal->soundscape", "wabad": "WABAD ARD (Argentina) focal->soundscape", "a2o": "A2O (eastern Australia) focal->soundscape"}[ds])
