"""E23: protocol with the robust selection rule (three-way average of both accepted candidate
priors and the anchor), recomputed on all 16 cells with recording-level cluster bootstrap and
Holm correction.

Selection rule (robust variant of Section 2.6):
  both candidates accepted  -> q = (q_sigmoid + q_clip_softmax + anchor) / 3, clipped to [eps, 1-eps]
  one candidate accepted    -> that candidate (anchor guard r_anchor < 0.5 -> anchor)
  none accepted             -> anchor
Screening representation: clip-softmax when the average or clip-softmax is used, sigmoid otherwise.
Also evaluates the previous anchor-selection rule on the same cells for paired bootstrap differences.

Writes outputs/e23_protocol_robust.json / .md.
"""
import gc
import glob
import json
import os

import numpy as np
from scipy.stats import pearsonr

from e9_common import OUT, SCORES, DS, load_logits
from e9_transforms import apply_sigmoid, apply_clip_softmax, logit, pmt_thresholds, sigmoid
from e6_route1 import prior_metrics, tune_thresholds
from e14_protocol import rec_id, target_files, gate_diag, top_m_pred, f1_macro_micro, triage_eval
from e17_ceb_eval import cluster_boot, holm

EPS = 0.001
B = 1000


def bbse_params(Ps, Ys, Pt):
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
    return np.clip(q, EPS, 1 - EPS), mu1, mu0, sep


def select_avg(cands, anchor):
    acc = [rn for rn in ("sigmoid", "clip_softmax") if cands[rn]["diag"]["accept"]]
    if len(acc) == 2:
        q = (cands["sigmoid"]["q"] + cands["clip_softmax"]["q"] + np.clip(anchor, EPS, 1 - EPS)) / 3.0
        return np.clip(q, EPS, 1 - EPS), "average_anchor", acc
    if len(acc) == 1:
        rn = acc[0]
        if cands[rn]["r_anchor"] < 0.5:
            return np.clip(anchor, EPS, 1 - EPS), "anchor_guard", acc
        return cands[rn]["q"], rn, acc
    return np.clip(anchor, EPS, 1 - EPS), "anchor_fallback", acc


def select_anchor(cands, anchor):
    acc = [rn for rn in ("sigmoid", "clip_softmax") if cands[rn]["diag"]["accept"]]
    if not acc:
        return np.clip(anchor, EPS, 1 - EPS), "anchor_fallback", acc
    best = max(acc, key=lambda rn: cands[rn]["r_anchor"])
    if cands[best]["r_anchor"] < 0.5:
        return np.clip(anchor, EPS, 1 - EPS), "anchor_guard", acc
    return cands[best]["q"], best, acc


def screening(P, Y, q, ps):
    Yb = (Y > 0.5).astype(int)
    out = {}
    raw = (P >= 0.5).astype(int)
    out["raw_0.5"] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(raw, Y)))
    thr = pmt_thresholds(P, np.clip(q, EPS, 1 - EPS))
    pmt = (P >= thr[None, :]).astype(int)
    out["pmt_bbse"] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(pmt, Y)))
    top1 = np.zeros_like(Yb); top1[np.arange(len(P)), P.argmax(1)] = 1
    out["top_1"] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(top1, Y)))
    m = int(max(1, round(float(np.clip(q, EPS, 1 - EPS).sum()))))
    out["top_m"] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(top_m_pred(P, m), Y)))
    out["top_m_m"] = m
    out["oracle_target_tuned"] = dict(zip(["macro_f1", "micro_f1"],
                                          f1_macro_micro((P >= tune_thresholds(P, Y)[None, :]).astype(int), Y)))
    return out, pmt, top1, thr, m


def prior_boot(P_sig_t, P_cs_t, anchor_vec, Y, recs, cand_sig, cand_cs, sel, anchor, ps, n_boot=B):
    """Recording-level bootstrap of the selected prior (source conditionals fixed)."""
    urec, ridx = np.unique(recs, return_inverse=True)
    R = len(urec); n = len(Y)
    M = np.zeros((R, n)); M[ridx, np.arange(n)] = 1.0
    SPs = M @ P_sig_t; SPc = M @ P_cs_t; SY = M @ Y; nrec = M.sum(1)
    A = np.zeros((n, len(ps)))
    A[np.arange(n), np.argmax(P_sig_t, axis=1)] = 1.0
    SA = M @ A
    rng = np.random.RandomState(11)
    C = rng.multinomial(R, np.ones(R) / R, size=n_boot).astype(float)
    nb = C @ nrec
    ms = (C @ SPs) / nb[:, None]; mc = (C @ SPc) / nb[:, None]
    qtb = (C @ SY) / nb[:, None]
    ab = (C @ SA) / nb[:, None]

    def qb(m, c):
        return np.where(c["sep"][None, :] < 0.05, ps[None, :],
                        (m - c["mu0"][None, :]) / np.maximum(c["sep"][None, :], 1e-9))

    qsb = np.clip(qb(ms, cand_sig), EPS, 1 - EPS)
    qcb = np.clip(qb(mc, cand_cs), EPS, 1 - EPS)
    if sel == "average_anchor":
        qb_ = np.clip((qsb + qcb + np.clip(ab, EPS, 1 - EPS)) / 3.0, EPS, 1 - EPS)
    elif sel == "clip_softmax":
        qb_ = qcb
    elif sel == "sigmoid":
        qb_ = qsb
    else:
        qb_ = np.clip(ab, EPS, 1 - EPS)
    qn = qb_ / qb_.sum(1, keepdims=True); qtn = qtb / np.maximum(qtb.sum(1, keepdims=True), 1e-12)
    rb = np.array([pearsonr(qb_[i], qtb[i])[0] if qb_[i].std() > 0 and qtb[i].std() > 0 else 0.0 for i in range(n_boot)])
    tvb = 0.5 * np.abs(qn - qtn).sum(1); maeb = np.abs(qb_ - qtb).mean(1); massb = qb_.sum(1)
    return {"r_ci": [round(float(np.percentile(rb, 2.5)), 4), round(float(np.percentile(rb, 97.5)), 4)],
            "tv_ci": [round(float(np.percentile(tvb, 2.5)), 4), round(float(np.percentile(tvb, 97.5)), 4)],
            "mae_ci": [round(float(np.percentile(maeb, 2.5)), 4), round(float(np.percentile(maeb, 97.5)), 4)],
            "mass_ci": [round(float(np.percentile(massb, 2.5)), 3), round(float(np.percentile(massb, 97.5)), 3)]}


def process_cell(Ls, Lt, Ys, Yt, recs, key, true_mass=None):
    K = Ys.shape[1]
    ps = Ys.mean(0); qt = Yt.mean(0)
    reps = {"sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt)),
            "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt))}
    Pts = reps["sigmoid"][1]; Ptc = reps["clip_softmax"][1]
    anchor = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
    cands = {}
    for rn, (Ps_, Pt_) in reps.items():
        q, mu1, mu0, sep = bbse_params(Ps_, Ys, Pt_)
        dg = gate_diag(Ps_, Ys, Pt_)
        rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
        cands[rn] = {"q": q, "diag": dg, "r_anchor": rc, "mu1": mu1, "mu0": mu0, "sep": sep}
    q_avg, rep_avg, acc = select_avg(cands, anchor)
    q_anc, rep_anc, _ = select_anchor(cands, anchor)
    P_avg = Ptc if rep_avg in ("average_anchor", "clip_softmax") else Pts
    P_anc = Ptc if rep_anc in ("clip_softmax",) else Pts
    out = {"K": K, "n_target": int(len(Lt)), "n_recordings": int(len(np.unique(recs))),
           "true_mass": round(float(qt.sum()), 3), "accepted": acc,
           "candidates": {rn: {"pearson": round(prior_metrics(c["q"], qt)["pearson"], 4),
                               "tv": round(prior_metrics(c["q"], qt)["tv_norm"], 4),
                               "sum_q": round(prior_metrics(c["q"], qt)["sum_q"], 3),
                               "r_vs_anchor": round(c["r_anchor"], 4), "diag": c["diag"]} for rn, c in cands.items()}}
    # average rule
    m = prior_metrics(q_avg, qt)
    out["selection"] = {"rule": "average_anchor", "selected": rep_avg, "accepted": acc,
                        "q_pearson": m["pearson"], "q_tv": m["tv_norm"], "q_mae": m["mae"],
                        "q_sum": m["sum_q"], "mass_ratio": round(float(m["sum_q"] / max(qt.sum(), 1e-9)), 3)}
    rules, pmt, top1, thr, mtop = screening(P_avg, Yt, q_avg, ps)
    out["screening"] = {k: v for k, v in rules.items() if k != "top_m_m"}; out["top_m_m"] = rules["top_m_m"]
    out["triage"] = triage_eval(sigmoid(logit(P_avg) + (logit(np.clip(q_avg, EPS, 1 - EPS)) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :]), Yt)
    nl = Yt.sum(1); strat = {}
    for sname, sm in [("single_label", nl == 1), ("multi_label", nl >= 2)]:
        if sm.sum() < 20:
            continue
        Ys_ = Yt[sm]; strat[sname] = {"n_clips": int(sm.sum())}
        for rn, pr in [("raw_0.5", (P_avg[sm] >= 0.5).astype(int)),
                       ("pmt_bbse", (P_avg[sm] >= thr[None, :]).astype(int)),
                       ("top_1", top1[sm])]:
            strat[sname][rn] = dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(pr, Ys_)))
    out["stratified"] = strat
    # previous anchor rule for comparison
    ma = prior_metrics(q_anc, qt)
    rules_a, pmt_a, top1_a, _, _ = screening(P_anc, Yt, q_anc, ps)
    out["anchor_rule"] = {"selected": rep_anc, "q_pearson": ma["pearson"], "q_tv": ma["tv_norm"],
                          "q_sum": ma["sum_q"], "screening": {k: v for k, v in rules_a.items() if k != "top_m_m"}}
    # cluster bootstrap (rules) + prior
    pairs = [("pmt_bbse", "raw_0.5"), ("pmt_bbse", "top_1"), ("pmt_bbse", "pmt_anchor")]
    rd = {"raw_0.5": (P_avg >= 0.5).astype(int), "pmt_bbse": pmt, "top_1": top1, "pmt_anchor": pmt_a}
    cb, C, M, SP, SY, nrec = cluster_boot(P_avg, Yt, recs, rd, pairs, n_boot=B)
    cb["prior"] = prior_boot(Pts, Ptc, anchor, Yt, recs, cands["sigmoid"], cands["clip_softmax"], rep_avg, anchor, ps, n_boot=B)
    cb["anchor_prior_r"] = round(ma["pearson"], 4)
    cb["anchor_pmt_macro"] = round(rules_a["pmt_bbse"]["macro_f1"], 4)
    out["cluster_bootstrap"] = cb
    print(f"[{key}] sel {rep_avg} r {m['pearson']:.4f} CI {cb['prior']['r_ci']} TV {m['tv_norm']:.3f} mass {m['sum_q']:.2f}/{qt.sum():.2f} | "
          f"raw {rules['raw_0.5']['macro_f1']:.3f} pmt {rules['pmt_bbse']['macro_f1']:.3f} top1 {rules['top_1']['macro_f1']:.3f} "
          f"| anchor-rule r {ma['pearson']:.4f} pmt {rules_a['pmt_bbse']['macro_f1']:.3f} "
          f"| d_r {cb['pmt_bbse_minus_pmt_anchor_macro']['p_one_sided']:.3f}", flush=True)
    return out


def load_all():
    cells = {}
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode); mask = d["mask"]
            Ls = d["Ls"][:, mask].astype(np.float64); Lt = d["Lt"][:, mask].astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
            F = target_files(ds, mode); assert len(F) == len(Lt)
            recs = np.array([rec_id(f) for f in F])
            cells[f"{ds}/{mode}"] = process_cell(Ls, Lt, Ys, Yt, recs, f"{ds}/{mode}")
            del d, Ls, Lt, Ys, Yt; gc.collect()
    z = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    Ys = z["Ys"].astype(np.float64); Yt = z["Yt"].astype(np.float64)
    tgt_files = np.array([str(f) for f in z["tgt_files"]])
    for key, name in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus")]:
        Ls = z[f"{key}_s"].astype(np.float64); Lt = z[f"{key}_t"].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        ok = np.isfinite(Ls).all(0) & np.isfinite(Lt).all(0)
        cells[f"CEB/{name}"] = process_cell(Ls[:, ok], Lt[:, ok], Ys[:, ok], Yt[:, ok], tgt_files, f"CEB/{name}")
    # XCM
    zx = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species, spdir = meta["species"], meta["spdir"]
    labs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    cols = []
    for c in species:
        sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
        cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
    cols = np.array(cols)
    Yall = np.eye(len(species), dtype=np.float64)[zx["species_idx"]]
    src = zx["realm"] == "Nearctic"; tgt = zx["realm"] == "Neotropical"
    zp = np.load(os.path.join(OUT, "e10_xcm_perch.npz"), allow_pickle=True)
    for mode, L in [("birdnet", zx["bn_logits"][:, cols].astype(np.float64)), ("perch", zp["logits"].astype(np.float64))]:
        recs = np.arange(int(tgt.sum()))
        cells[f"XCM/{mode}"] = process_cell(L[src], L[tgt], Yall[src], Yall[tgt], recs, f"XCM/{mode}")
    # WUS
    zw = np.load(os.path.join(OUT, "e20_wus_scores.npz"), allow_pickle=True)
    src_files = [str(f) for f in zw["src_files"]]; tgt_files_w = [str(f) for f in zw["tgt_files"]]
    import av
    audio_dir = os.path.join(os.path.dirname(OUT), "data", "wus", "soundscape_data")

    def nclips(f):
        c = av.open(os.path.join(audio_dir, f)); d = c.duration / 1e6; c.close()
        return (int(d // 5) + 1) // 2

    blocks = {}
    pos = 0
    for f in src_files:
        k = nclips(f); blocks[f] = {"Y": zw["Ys"][pos:pos + k], "bn": zw["bn_s"][pos:pos + k], "bp": zw["bp_s"][pos:pos + k]}; pos += k
    pos = 0
    for f in tgt_files_w:
        k = nclips(f); blocks[f] = {"Y": zw["Yt"][pos:pos + k], "bn": zw["bn_t"][pos:pos + k], "bp": zw["bp_t"][pos:pos + k]}; pos += k
    hour = lambda f: int(f.split("_")[3][:2])
    morn = sorted([f for f in blocks if hour(f) < 12]); eve = sorted([f for f in blocks if hour(f) >= 12])
    cat = lambda fs, k: np.vstack([blocks[f][k] for f in fs])
    Ys_full = cat(morn, "Y").astype(np.float64); Yt_full = cat(eve, "Y").astype(np.float64)
    keep = (Ys_full.sum(0) > 0) & (Yt_full.sum(0) > 0)
    recs = np.concatenate([[i] * 360 for i in range(len(eve))])[:len(Yt_full)]
    for key, name in [("bn", "birdnet"), ("bp", "birdnetplus")]:
        Ls = cat(morn, key)[:, keep].astype(np.float64); Lt = cat(eve, key)[:, keep].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        cells[f"WUS/{name}"] = process_cell(Ls, Lt, Ys_full[:, keep], Yt_full[:, keep], recs, f"WUS/{name}")
    return cells


def main():
    cells = load_all()
    res = {"eps": EPS, "B": B, "cells": cells, "holm": {}}
    fam = {"bs_pmt_raw_16": {}, "ceb_pmt_raw_6": {}, "wus_pmt_raw_6": {},
           "e22_avg_minus_anchor_r_9": {}, "e22_avg_minus_anchor_pmt_9": {}}
    for key, c in cells.items():
        cb = c["cluster_bootstrap"]
        if key.startswith("CEB"):
            for met in ["macro", "micro"]:
                fam["ceb_pmt_raw_6"][f"{key}/{met}"] = cb[f"pmt_bbse_minus_raw_0.5_{met}"]["p_one_sided"]
        elif key.startswith("WUS"):
            for met in ["macro", "micro"]:
                fam["wus_pmt_raw_6"][f"{key}/{met}"] = cb[f"pmt_bbse_minus_raw_0.5_{met}"]["p_one_sided"]
        elif not key.startswith("XCM"):
            for met in ["macro", "micro"]:
                fam["bs_pmt_raw_16"][f"{key}/{met}"] = cb[f"pmt_bbse_minus_raw_0.5_{met}"]["p_one_sided"]
    # E22 family: avg vs anchor on the nine double-candidate cells
    for key, c in cells.items():
        if len(c["accepted"]) == 2:
            cb = c["cluster_bootstrap"]
            # one-sided p for avg > anchor: use pmt_bbse minus pmt_anchor (same sign convention)
            fam["e22_avg_minus_anchor_pmt_9"][key] = cb["pmt_bbse_minus_pmt_anchor_macro"]["p_one_sided"]
    for k, v in fam.items():
        res["holm"][k] = holm(v)
    with open(os.path.join(OUT, "e23_protocol_robust.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    L = ["# E23 稳健选择（三向平均）协议：16 格重算", "",
         "| 格 | 选中 | r [CI] | TV | 质量（真值） | PMT macro/micro | raw | top-1 | anchor 规则 r / PMT |", "|---|---|---|---|---|---|---|---|---|"]
    for key, c in cells.items():
        s = c["selection"]; sc = c["screening"]; cb = c["cluster_bootstrap"]
        L.append(f"| {key} | {s['selected']} | {s['q_pearson']} {cb['prior']['r_ci']} | {s['q_tv']} | {s['q_sum']} ({c['true_mass']}) | "
                 f"{sc['pmt_bbse']['macro_f1']}/{sc['pmt_bbse']['micro_f1']} | {sc['raw_0.5']['macro_f1']} | {sc['top_1']['macro_f1']} | "
                 f"{c['anchor_rule']['q_pearson']} / {c['anchor_rule']['screening']['pmt_bbse']['macro_f1']} |")
    with open(os.path.join(OUT, "e23_protocol_robust.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved e23_protocol_robust.json/.md", flush=True)


if __name__ == "__main__":
    main()
