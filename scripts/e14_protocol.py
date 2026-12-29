"""E14: label-free protocol (gate -> anchored representation selection -> epsilon floor ->
conditional screening -> triage) with recording-level cluster bootstrap, random-triage baseline,
stratified screening, and the non-BirdSet XCM external check.

Author: Fengrui Dong

Protocol (uses source labels and target scores only; no target labels):
  anchor      a_k = frequency of k as within-clip argmax on target (invariant to monotone transforms)
  candidates  BBSE on two score representations: sigmoid and within-clip softmax (clip_softmax)
  gate        accept a candidate if source negative mean probability <= 0.1 and label-free
              saturation index <= 2, where saturation index = mean predicted labels per clip at 0.5
              on target / mean true labels per clip on source (label-free replacement of the
              target-label-normalised index used in E9; identical decisions on the 40-cell table)
  selection   among accepted candidates keep the one whose prior has the highest Pearson
              correlation with the anchor (tie -> sigmoid); if none is accepted, or the best
              correlation is < 0.5, return the anchor
  floor       clip the selected prior to [0.001, 0.999] (E9: eps=0.001)
  screening   if sum(q_hat) <= 1.5 use top-m (m = round(sum q_hat)) else PMT-BBSE
  triage      review the lowest-confidence b fraction of clips (prior-corrected scores)

Statistics: recording-level cluster bootstrap (B=1000, resampling target recordings, source
conditionals fixed) for prior metrics and paired screening differences (PMT/PC/top-m/conditional
vs raw), Holm correction over the 16 BirdSet comparisons (4 sets x 2 models x macro/micro);
triage compared with random review of the same budget (20 repeats).

Writes outputs/e14_protocol.json / .md.
"""
import gc
import glob
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score

from e9_common import OUT, SCORES, DS, load_logits, sigmoid, load_map, _e6_parts
from e9_transforms import apply_sigmoid, apply_clip_softmax, bbse, logit, pmt_thresholds
from e6_route1 import prior_metrics, screen_metrics, tune_thresholds

EPS = 0.001
B = 1000
RNG = np.random.RandomState(0)


def rec_id(f):
    t = os.path.basename(str(f)).split("_")
    return "_".join(t[:-2])


def target_files(ds, mode):
    if ds == "PER":
        z = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
        return [str(f) for f in z["files"]]
    ps = sorted(glob.glob(os.path.join(SCORES, f"{ds}_test_{mode}_s*_c*.npz")))
    F = []
    for p in ps:
        z = np.load(p, allow_pickle=True)
        F.extend(str(f) for f in z["files"])
    return F


def clip_softmax(P):
    L = np.log(np.clip(P, 1e-12, 1.0))
    Z = L - L.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def argmax_freq(P):
    return np.bincount(P.argmax(1), minlength=P.shape[1]) / len(P)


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


def top_m_pred(P, m):
    n, K = P.shape
    pred = np.zeros((n, K), dtype=int)
    m = int(max(1, min(m, K)))
    order = np.argsort(-P, axis=1)[:, :m]
    rows = np.repeat(np.arange(n), m)
    pred[rows, order.ravel()] = 1
    return pred


def f1_macro_micro(pred, Y):
    Yb = (Y > 0.5).astype(int)
    tp = (pred * Yb).sum(0); fp = (pred * (1 - Yb)).sum(0); fn = ((1 - pred) * Yb).sum(0)
    f1k = 2.0 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    macro = float(np.mean(f1k))
    micro = float(2.0 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1e-12))
    return round(macro, 4), round(micro, 4)


def rules_on(P, Y, q, ps):
    K = P.shape[1]
    Yb = (Y > 0.5).astype(int)
    out = {}
    raw = (P >= 0.5).astype(int)
    out["raw_0.5"] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(raw, Y)))
    Pc = sigmoid(logit(P) + (logit(np.clip(q, EPS, 1 - EPS)) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :])
    out["prior_corrected_0.5"] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro((Pc >= 0.5).astype(int), Y)))
    out["pmt_bbse"] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro((P >= pmt_thresholds(P, np.clip(q, EPS, 1 - EPS))[None, :]).astype(int), Y)))
    top1 = np.zeros_like(Yb); top1[np.arange(len(P)), P.argmax(1)] = 1
    out["top_1"] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(top1, Y)))
    m = int(max(1, round(float(np.clip(q, EPS, 1 - EPS).sum()))))
    out["top_m"] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(top_m_pred(P, m), Y)))
    out["top_m_m"] = m
    out["oracle_target_tuned"] = dict(zip(["macro_f1", "micro_f1"],
                                          f1_macro_micro((P >= tune_thresholds(P, Y)[None, :]).astype(int), Y)))
    out["conditional"] = out["top_m"] if float(np.clip(q, EPS, 1 - EPS).sum()) <= 1.5 else out["pmt_bbse"]
    return out, Pc


def triage_eval(Pc, Y, budgets=(0.1, 0.2, 0.3, 0.5), reps=20):
    Yb = (Y > 0.5).astype(int)
    conf = Pc.max(1)
    pred = (Pc >= 0.5).astype(int)
    tp_clip = (pred * Yb).sum(1)
    tot = Yb.sum()
    out = {}
    rng = np.random.RandomState(1)
    for b in budgets:
        c0 = np.quantile(conf, b)
        rev = conf <= c0
        acc = ~rev
        tri = float((tp_clip[acc].sum() + Yb[rev].sum()) / max(tot, 1))
        rnd = []
        for _ in range(reps):
            rv = rng.rand(len(Pc)) < b
            rnd.append((tp_clip[~rv].sum() + Yb[rv].sum()) / max(tot, 1))
        out[str(b)] = {"triage_recall": round(tri, 4), "random_mean": round(float(np.mean(rnd)), 4),
                       "random_sd": round(float(np.std(rnd, ddof=1)), 4),
                       "gain_pp": round(100 * (tri - float(np.mean(rnd))), 2)}
    return out


def cluster_bootstrap(P, Y, recs, q, ps, mu1, mu0, sep, Pc, Ppmt, Ptopm, thr_pmt, m_top, n_boot=B):
    """Resample target recordings; source conditionals fixed."""
    K = P.shape[1]
    urec, ridx = np.unique(recs, return_inverse=True)
    R = len(urec); n = len(P)
    M = np.zeros((R, n))
    M[ridx, np.arange(n)] = 1.0
    SP = M @ P
    SY = M @ Y
    nrec = M.sum(1)
    rng = np.random.RandomState(7)
    C = rng.multinomial(R, np.ones(R) / R, size=n_boot).astype(float)  # B x R
    nb = C @ nrec
    mb = (C @ SP) / nb[:, None]
    qtb = (C @ SY) / nb[:, None]
    prior = ps
    qb = np.where(sep[None, :] < 0.05, prior[None, :], (mb - mu0[None, :]) / np.maximum(sep[None, :], 1e-9))
    qb = np.clip(qb, EPS, 1 - EPS)
    qn = qb / qb.sum(1, keepdims=True); qtn = qtb / np.maximum(qtb.sum(1, keepdims=True), 1e-12)
    rb = np.array([pearsonr(qb[i], qtb[i])[0] if qb[i].std() > 0 and qtb[i].std() > 0 else 0.0 for i in range(n_boot)])
    tvb = 0.5 * np.abs(qn - qtn).sum(1)
    maeb = np.abs(qb - qtb).mean(1)
    massb = qb.sum(1)
    # F1 per bootstrap: aggregate sufficient statistics per recording
    Yb = (Y > 0.5).astype(int)
    rules = {"raw": (P >= 0.5).astype(int), "pmt": Ppmt, "pc": Pc, "topm": Ptopm}
    stats = {}
    for rn, pr in rules.items():
        TPr = M @ (pr * Yb); FPr = M @ (pr * (1 - Yb)); FNr = M @ ((1 - pr) * Yb)
        tp = C @ TPr; fp = C @ FPr; fn = C @ FNr
        f1k = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
        stats[rn] = (f1k.mean(1), 2 * tp.sum(1) / np.maximum(2 * tp.sum(1) + fp.sum(1) + fn.sum(1), 1e-12))

    def diff(a, b, j):
        return stats[a][j] - stats[b][j]

    out = {"B": n_boot, "n_recordings": int(R)}
    for nm, arr in [("r", rb), ("tv", tvb), ("mae", maeb), ("mass", massb)]:
        out[nm] = {"ci": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
                   "sd": round(float(arr.std(ddof=1)), 4)}
    for rn in ["pmt", "pc", "topm"]:
        for j, met in [(0, "macro"), (1, "micro")]:
            d = diff(rn, "raw", j)
            out[f"{rn}_minus_raw_{met}"] = {
                "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                "p_one_sided": round(float((d <= 0).mean()), 4),
                "sd": round(float(d.std(ddof=1)), 4)}
    return out


def holm(pvals, alpha=0.05):
    """pvals: dict name -> p. Returns dict with p_holm and reject flags."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}; running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[k] = {"p": p, "p_holm": round(adj, 4), "reject": bool(adj <= alpha)}
    return out


def protocol_cell(Ls, Lt, Ys, Yt, files=None):
    """Run the label-free protocol on one cell (masked logits). Returns dict with all stages."""
    K = Ys.shape[1]
    ps = Ys.mean(0); qt = Yt.mean(0)
    reps = {"sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt)),
            "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt))}
    anchor = argmax_freq(reps["sigmoid"][1])
    out = {"K": K, "n_target": int(len(Lt)), "true_mass": round(float(qt.sum()), 3),
           "anchor": {"pearson": round(float(pearsonr(anchor, qt)[0]), 4),
                      "tv": round(float(0.5 * np.abs(anchor / max(anchor.sum(), 1e-9) - qt / max(qt.sum(), 1e-9)).sum()), 4),
                      "mae": round(float(np.mean(np.abs(anchor - qt))), 4),
                      "sum_q": round(float(anchor.sum()), 3),
                      "spearman": round(float(spearmanr(anchor, qt)[0]), 4)},
           "candidates": {}}
    cands = {}
    for rname, (Ps, Pt) in reps.items():
        q01 = bbse(Ps, Ys, Pt)  # eps 0.01 (as in E9)
        # per-label BBSE with eps=0.001 and source-conditional fallback
        mu1 = np.zeros(K); mu0 = np.zeros(K)
        for k in range(K):
            m1 = Ys[:, k] > 0.5
            if m1.sum() == 0 or (~m1).sum() == 0:
                mu1[k] = mu0[k] = ps[k]
            else:
                mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean()
        sep = mu1 - mu0
        q = np.where(sep < 0.05, ps, (Pt.mean(0) - mu0) / np.maximum(sep, 1e-9))
        q = np.clip(q, EPS, 1 - EPS)
        dg = gate_diag(Ps, Ys, Pt)
        r_anchor = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
        mtr = prior_metrics(q, qt)
        cands[rname] = {"prior": q, "P": Pt, "Ps": Ps, "mu1": mu1, "mu0": mu0, "sep": sep, "diag": dg,
                        "r": mtr["pearson"], "tv": mtr["tv_norm"], "mae": mtr["mae"], "sum_q": mtr["sum_q"],
                        "r_vs_anchor": round(r_anchor, 4),
                        "bbse_eps001": mtr}
        out["candidates"][rname] = {"diag": dg, "pearson": mtr["pearson"], "tv": mtr["tv_norm"],
                                    "mae": mtr["mae"], "sum_q": mtr["sum_q"],
                                    "r_vs_anchor": round(r_anchor, 4),
                                    "bbse_eps01_pearson": round(float(pearsonr(q01, qt)[0]), 4)}
    # selection
    accepted = [rn for rn in cands if cands[rn]["diag"]["accept"]]
    if len(accepted) == 0:
        sel = None; reason = "no_accepted_candidate_anchor_fallback"
    else:
        sel = max(accepted, key=lambda rn: cands[rn]["r_vs_anchor"])
        if cands[sel]["r_vs_anchor"] < 0.5:
            reason = "anchor_guard_corr_below_0.5"; sel = None
        else:
            reason = "selected_by_anchor_correlation"
    if sel is None:
        q_final = anchor.copy(); P_final = reps["sigmoid"][1]; rep_final = "anchor"
    else:
        q_final = cands[sel]["prior"].copy(); P_final = cands[sel]["P"]; rep_final = sel
    mtr = prior_metrics(q_final, qt)
    out["selection"] = {"accepted": accepted, "selected": rep_final, "reason": reason,
                        "q_pearson": mtr["pearson"], "q_tv": mtr["tv_norm"], "q_mae": mtr["mae"],
                        "q_sum": mtr["sum_q"], "mass_ratio": round(float(mtr["sum_q"] / max(qt.sum(), 1e-9)), 3)}
    # screening
    rules, Pc = rules_on(P_final, Yt, q_final, ps)
    out["screening"] = rules
    # triage
    out["triage"] = triage_eval(Pc, Yt)
    # stratified by true label count
    nl = Yt.sum(1)
    strat = {}
    for sname, sm in [("single_label", nl == 1), ("multi_label", nl >= 2)]:
        if sm.sum() < 20:
            continue
        Ys_ = Yt[sm]
        pr = {"raw": (P_final[sm] >= 0.5).astype(int),
              "pmt": (P_final[sm] >= pmt_thresholds(P_final, q_final)[None, :]).astype(int),
              "top_1": np.zeros_like(Ys_, dtype=int),
              "top_m": top_m_pred(P_final[sm], rules["top_m_m"])}
        pr["top_1"][np.arange(sm.sum()), P_final[sm].argmax(1)] = 1
        strat[sname] = {"n_clips": int(sm.sum())}
        for rn, p_ in pr.items():
            strat[sname][rn] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(p_, Ys_)))
    out["stratified"] = strat
    # cluster bootstrap (only for BirdSet cells with recording ids)
    if files is not None:
        recs = np.array([rec_id(f) for f in files])
        if sel is not None:
            c = cands[sel]
            mu1, mu0, sep = c["mu1"], c["mu0"], c["sep"]
        else:
            # anchor fallback: BBSE parameters of sigmoid for the bootstrap mean mapping are not used;
            # bootstrap the anchor directly
            mu1, mu0, sep = None, None, None
        Ppmt = (P_final >= pmt_thresholds(P_final, q_final)[None, :]).astype(int)
        Ptopm = top_m_pred(P_final, rules["top_m_m"])
        if sel is not None:
            out["cluster_bootstrap"] = cluster_bootstrap(P_final, Yt, recs, q_final, ps, mu1, mu0, sep,
                                                         Pc, Ppmt, Ptopm, pmt_thresholds(P_final, q_final),
                                                         rules["top_m_m"])
        else:
            out["cluster_bootstrap"] = cluster_bootstrap_anchor(P_final, Yt, recs, anchor, ps, Pc, Ppmt, Ptopm)
    return out


def cluster_bootstrap_anchor(P, Y, recs, anchor, ps, Pc, Ppmt, Ptopm, n_boot=B):
    K = P.shape[1]
    urec, ridx = np.unique(recs, return_inverse=True)
    R = len(urec); n = len(P)
    M = np.zeros((R, n)); M[ridx, np.arange(n)] = 1.0
    SP = M @ P; SY = M @ Y; nrec = M.sum(1)
    rng = np.random.RandomState(7)
    C = rng.multinomial(R, np.ones(R) / R, size=n_boot).astype(float)
    nb = C @ nrec
    mb = (C @ SP) / nb[:, None]
    qtb = (C @ SY) / nb[:, None]
    qb = np.clip(anchor[None, :] * np.ones_like(mb), EPS, 1 - EPS)
    qn = qb / qb.sum(1, keepdims=True); qtn = qtb / np.maximum(qtb.sum(1, keepdims=True), 1e-12)
    rb = np.array([pearsonr(qb[i], qtb[i])[0] for i in range(n_boot)])
    tvb = 0.5 * np.abs(qn - qtn).sum(1)
    maeb = np.abs(qb - qtb).mean(1)
    Yb = (Y > 0.5).astype(int)
    stats = {}
    for rn, pr in {"raw": (P >= 0.5).astype(int), "pmt": Ppmt, "pc": Pc, "topm": Ptopm}.items():
        TPr = M @ (pr * Yb); FPr = M @ (pr * (1 - Yb)); FNr = M @ ((1 - pr) * Yb)
        tp = C @ TPr; fp = C @ FPr; fn = C @ FNr
        f1k = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
        stats[rn] = (f1k.mean(1), 2 * tp.sum(1) / np.maximum(2 * tp.sum(1) + fp.sum(1) + fn.sum(1), 1e-12))
    out = {"B": n_boot, "n_recordings": int(R)}
    for nm, arr in [("r", rb), ("tv", tvb), ("mae", maeb)]:
        out[nm] = {"ci": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
                   "sd": round(float(arr.std(ddof=1)), 4)}
    for rn in ["pmt", "pc", "topm"]:
        for j, met in [(0, "macro"), (1, "micro")]:
            d = stats[rn][j] - stats["raw"][j]
            out[f"{rn}_minus_raw_{met}"] = {
                "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                "p_one_sided": round(float((d <= 0).mean()), 4), "sd": round(float(d.std(ddof=1)), 4)}
    return out


def main():
    res = {"eps": EPS, "B": B, "cells": {}, "xcm": {}, "gate_40": {}}
    pvals = {}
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
            F = target_files(ds, mode)
            assert len(F) == len(Lt)
            cell = protocol_cell(Ls, Lt, Ys, Yt, files=F)
            key = f"{ds}/{mode}"
            res["cells"][key] = cell
            cb = cell["cluster_bootstrap"]
            for rn in ["pmt", "pc", "topm"]:
                for met in ["macro", "micro"]:
                    pvals[f"{key}/{rn}_minus_raw_{met}"] = cb[f"{rn}_minus_raw_{met}"]["p_one_sided"]
            print(f"[{key}] sel {cell['selection']['selected']} r {cell['selection']['q_pearson']} "
                  f"mass {cell['selection']['q_sum']} (true {cell['true_mass']}) | "
                  f"cond mF1 {cell['screening']['conditional']['macro_f1']} raw {cell['screening']['raw_0.5']['macro_f1']} "
                  f"pmt {cell['screening']['pmt_bbse']['macro_f1']} top1 {cell['screening']['top_1']['macro_f1']} | "
                  f"triage b0.3 {cell['triage']['0.3']['triage_recall']} vs rnd {cell['triage']['0.3']['random_mean']} | "
                  f"cluster r CI {cb['r']['ci']} d_pmt_macro {cb['pmt_minus_raw_macro']['ci']} "
                  f"p={cb['pmt_minus_raw_macro']['p_one_sided']}", flush=True)
            del Ls, Lt, Ys, Yt
            gc.collect()

    # Holm over 16 PMT-vs-raw comparisons (4 sets x 2 models x 2 metrics)
    sel = {k: v for k, v in pvals.items() if "/pmt_minus_raw_" in k}
    res["holm_pmt_vs_raw_16"] = holm(sel)

    # gate validation on the 40-cell transform table (label-free saturation index)
    tr = json.load(open(os.path.join(OUT, "e9_transforms.json"), encoding="utf-8"))
    # recompute s_true per dataset/model (labels per source clip) from stored diag is not available -> use 1.0 approx?
    # We recompute exactly: source true labels per clip are ~1 for all BirdSet sets (E13 probe); store exact values.
    s_true = {}
    for ds in DS:
        d = load_logits(ds, "birdnet")
        s_true[ds] = float(d["Ys"][:, d["mask"]].sum(1).mean())
        del d; gc.collect()
    cells40 = tr["cells"]
    y40 = np.array([c["bbse"]["pearson"] >= 0.7 for c in cells40])
    g_lf = np.array([(c["diag"]["source_neg_mean_prob"] <= 0.1) and
                     ((c["diag"]["saturation_index"] * c["true_mass"] / s_true[c["dataset"]]) <= 2.0) for c in cells40])
    g_tgt = np.array([(c["diag"]["source_neg_mean_prob"] <= 0.1) and (c["diag"]["saturation_index"] <= 2.0) for c in cells40])
    def conf(g):
        return {"tp": int((y40 & g).sum()), "tn": int((~y40 & ~g).sum()), "fp": int((~y40 & g).sum()),
                "fn": int((y40 & ~g).sum()), "accuracy": round(float((y40 & g).sum() + (~y40 & ~g).sum()) / len(y40), 4)}
    res["gate_40"] = {"label_free_saturation": conf(g_lf), "target_label_saturation_E9": conf(g_tgt),
                      "same_decisions": bool(np.array_equal(g_lf, g_tgt)),
                      "source_true_labels_per_clip": {k: round(v, 3) for k, v in s_true.items()}}
    print(f"[gate40] label-free {res['gate_40']['label_free_saturation']} same={res['gate_40']['same_decisions']}", flush=True)

    # ---------------- XCM external check ----------------
    z = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species, spdir = meta["species"], meta["spdir"]
    K = len(species)
    labs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    cols = []
    for c in species:
        sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
        cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
    cols = np.array(cols)
    Yall = np.eye(K, dtype=np.float64)[z["species_idx"]]
    src = z["realm"] == "Nearctic"; tgt = z["realm"] == "Neotropical"
    zp = np.load(os.path.join(OUT, "e10_xcm_perch.npz"), allow_pickle=True)
    assert list(zp["ids"]) == [str(v) for v in z["ids"]]
    xcm_logits = {"birdnet": z["bn_logits"][:, cols].astype(np.float64),
                  "perch": zp["logits"].astype(np.float64)}
    for mode in ["birdnet", "perch"]:
        L = xcm_logits[mode]
        cell = protocol_cell(L[src], L[tgt], Yall[src], Yall[tgt], files=None)
        cell["n_source"] = int(src.sum()); cell["n_target"] = int(tgt.sum())
        res["xcm"][mode] = cell
        print(f"[XCM/{mode}] sel {cell['selection']['selected']} r {cell['selection']['q_pearson']} "
              f"anchor r {cell['anchor']['pearson']} | cands "
              + ", ".join(f"{k}: r={v['pearson']} acc={v['diag']['accept']} sat_lf={v['diag']['saturation_index_lf']} neg={v['diag']['source_neg_mean_prob']}"
                          for k, v in cell["candidates"].items())
              + f" | cond mF1 {cell['screening']['conditional']['macro_f1']} raw {cell['screening']['raw_0.5']['macro_f1']} "
                f"pmt {cell['screening']['pmt_bbse']['macro_f1']} top1 {cell['screening']['top_1']['macro_f1']} | "
                f"triage b0.3 {cell['triage']['0.3']['triage_recall']} vs rnd {cell['triage']['0.3']['random_mean']}", flush=True)

    with open(os.path.join(OUT, "e14_protocol.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)

    # ---------------- markdown ----------------
    L = ["# E14 无标签协议、录音级聚类 bootstrap、随机 triage 基线与 XCM 外部检验", "",
         "协议：锚定 argmax 频率 → 候选表示（sigmoid / clip_softmax）BBSE → 严格无标签门控（源负例均值概率 ≤ 0.1 且 无标签饱和指数 ≤ 2）→ 按与锚定的 Pearson 相关选表示（< 0.5 则回退锚定）→ ε=0.001 → 质量 ≤ 1.5 用 top-m，否则 PMT-BBSE → triage。", "",
         "## 门控（40 格变换表）", "",
         f"无标签饱和指数门控：TP {res['gate_40']['label_free_saturation']['tp']} / TN {res['gate_40']['label_free_saturation']['tn']} / FP {res['gate_40']['label_free_saturation']['fp']} / FN {res['gate_40']['label_free_saturation']['fn']}，准确率 {res['gate_40']['label_free_saturation']['accuracy']}；与 E9 用目标标签数归一化的版本决策完全一致：{res['gate_40']['same_decisions']}。", "",
         "## BirdSet 协议结果（最终先验与筛选）", "",
         "| 格子 | 门控接受 | 选中 | 先验 r | TV | 总量（真值） | 条件规则 mF1 | raw mF1 | PMT mF1 | top-1 mF1 | top-m mF1 | triage b=0.3 | 随机 b=0.3 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        s = c["selection"]; sc = c["screening"]
        acc = ",".join(c["selection"]["accepted"]) or "—"
        L.append(f"| {k} | {acc} | {s['selected']} | {s['q_pearson']} | {s['q_tv']} | {s['q_sum']} ({c['true_mass']}) | "
                 f"{sc['conditional']['macro_f1']} | {sc['raw_0.5']['macro_f1']} | {sc['pmt_bbse']['macro_f1']} | "
                 f"{sc['top_1']['macro_f1']} | {sc['top_m']['macro_f1']} | {c['triage']['0.3']['triage_recall']} | {c['triage']['0.3']['random_mean']} |")
    L += ["", "## 候选表示细节（sigmoid vs clip_softmax）", "",
          "| 格子 | 表示 | 门控 | 源负例均值 | 饱和指数(无标签) | 先验 r | 与锚定 r | 总量 |", "|---|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        for rn, v in c["candidates"].items():
            L.append(f"| {k} | {rn} | {'接受' if v['diag']['accept'] else '拒绝'} | {v['diag']['source_neg_mean_prob']} | "
                     f"{v['diag']['saturation_index_lf']} | {v['pearson']} | {v['r_vs_anchor']} | {v['sum_q']} |")
    L += ["", "## 录音级聚类 bootstrap（B=1000，重采样目标录音；源条件固定）", "",
          "| 格子 | 录音数 | r CI | TV CI | PMT−raw macro CI | p | PMT−raw micro CI | p | PC−raw macro p | top-m−raw macro p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        cb = c["cluster_bootstrap"]
        L.append(f"| {k} | {cb['n_recordings']} | {cb['r']['ci']} | {cb['tv']['ci']} | {cb['pmt_minus_raw_macro']['ci']} | "
                 f"{cb['pmt_minus_raw_macro']['p_one_sided']} | {cb['pmt_minus_raw_micro']['ci']} | {cb['pmt_minus_raw_micro']['p_one_sided']} | "
                 f"{cb['pc_minus_raw_macro']['p_one_sided']} | {cb['topm_minus_raw_macro']['p_one_sided']} |")
    L += ["", "### Holm 校正（16 个 PMT−raw 比较）", "", "| 比较 | p | p_Holm | 拒绝 |", "|---|---|---|---|"]
    for k, v in res["holm_pmt_vs_raw_16"].items():
        L.append(f"| {k} | {v['p']} | {v['p_holm']} | {'是' if v['reject'] else '否'} |")
    L += ["", "## 分层筛选（按真实标签数：单标签 / 多标签片段）", "",
          "| 格子 | 层 | 片段数 | raw mF1 | PMT mF1 | top-1 mF1 | top-m mF1 |", "|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        for sname, sv in c["stratified"].items():
            L.append(f"| {k} | {sname} | {sv['n_clips']} | {sv['raw']['macro_f1']} | {sv['pmt']['macro_f1']} | "
                     f"{sv['top_1']['macro_f1']} | {sv['top_m']['macro_f1']} |")
    L += ["", "## triage 与随机复核基线（有效标签召回）", "",
          "| 格子 | 预算 | triage | 随机均值 ± SD | 增益 (pp) |", "|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        for b, v in c["triage"].items():
            L.append(f"| {k} | {b} | {v['triage_recall']} | {v['random_mean']} ± {v['random_sd']} | {v['gain_pp']} |")
    L += ["", "## 非 BirdSet：XCM（Nearctic→Neotropical，20 物种，单标签 focal）", "",
          "| 模型 | 选中 | 先验 r | TV | 总量（真值 1） | 锚定 r | 条件规则 mF1 | raw mF1 | PMT mF1 | top-1 mF1 | triage b=0.3 | 随机 b=0.3 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode, c in res["xcm"].items():
        s = c["selection"]; sc = c["screening"]
        L.append(f"| {mode} | {s['selected']} | {s['q_pearson']} | {s['q_tv']} | {s['q_sum']} | {c['anchor']['pearson']} | "
                 f"{sc['conditional']['macro_f1']} | {sc['raw_0.5']['macro_f1']} | {sc['pmt_bbse']['macro_f1']} | "
                 f"{sc['top_1']['macro_f1']} | {c['triage']['0.3']['triage_recall']} | {c['triage']['0.3']['random_mean']} |")
    L += ["", "XCM 候选细节：", "", "| 模型 | 表示 | 门控 | 源负例均值 | 饱和指数(无标签) | 先验 r | 与锚定 r | 总量 |", "|---|---|---|---|---|---|---|---|"]
    for mode, c in res["xcm"].items():
        for rn, v in c["candidates"].items():
            L.append(f"| {mode} | {rn} | {'接受' if v['diag']['accept'] else '拒绝'} | {v['diag']['source_neg_mean_prob']} | "
                     f"{v['diag']['saturation_index_lf']} | {v['pearson']} | {v['r_vs_anchor']} | {v['sum_q']} |")
    with open(os.path.join(OUT, "e14_protocol.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e14_protocol.json/.md", flush=True)


if __name__ == "__main__":
    main()
