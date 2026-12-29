"""E37: recompute the upper panel of Table S8 (regime rule, estimated-mass switch and
PMT-vs-top-1 paired comparisons) under the FINAL protocol prior (three-way average,
e23_protocol_robust), so that Table S8 is consistent with Tables S17/S18.

Rules (per cell, selected representation and final prior):
  raw_0.5      threshold 0.5 on the selected representation
  pmt_bbse     prior-matched thresholds from the final prior (eps = 0.001)
  top_1        highest-scoring class per clip
  top_m        m = max(1, round(sum q)) highest-scoring classes
  conditional  top_m if sum q <= 1.5 else pmt_bbse   (estimated-mass switch, negative control)
  regime       pmt_bbse for multi-label targets (BirdSet, CEB, WUS), top_1 for single-label (XCM)

Recording-level cluster bootstrap (B = 1000, thresholds fixed), Holm over 16 comparisons
(8 BirdSet cells x macro/micro) for regime - raw and for pmt - top_1.

Writes outputs/e37_tableS8.json / .md.
"""
import gc
import json
import os

import numpy as np

from scipy.stats import pearsonr

from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid, apply_clip_softmax, pmt_thresholds
from e14_protocol import rec_id, target_files, gate_diag, top_m_pred, f1_macro_micro
from e17_ceb_eval import cluster_boot, holm
from e23_protocol_robust import bbse_params, select_avg, EPS, B


def light_cell(Ls, Lt, Ys, Yt, recs, regime_multi):
    """Return P_final, q_final, rule predictions (no bootstrap here)."""
    K = Ys.shape[1]
    ps = Ys.mean(0)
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
    P = Ptc if rep_avg in ("average_anchor", "clip_softmax") else Pts
    return P, q_avg, rep_avg, acc


def make_rules(P, Y, q):
    Yb = (Y > 0.5).astype(int)
    raw = (P >= 0.5).astype(int)
    thr = pmt_thresholds(P, np.clip(q, EPS, 1 - EPS))
    pmt = (P >= thr[None, :]).astype(int)
    top1 = np.zeros_like(Yb); top1[np.arange(len(P)), P.argmax(1)] = 1
    m = int(max(1, round(float(np.clip(q, EPS, 1 - EPS).sum()))))
    topm = top_m_pred(P, m)
    return {"raw_0.5": raw, "pmt_bbse": pmt, "top_1": top1, "top_m": topm, "top_m_m": m}


def finish(key, P, Y, recs, rules, q, regime_multi, out):
    cond = rules["top_m"] if float(q.sum()) <= 1.5 else rules["pmt_bbse"]
    reg = rules["pmt_bbse"] if regime_multi else rules["top_1"]
    rd = {"raw_0.5": rules["raw_0.5"], "pmt_bbse": rules["pmt_bbse"], "top_1": rules["top_1"],
          "top_m": rules["top_m"], "conditional": cond, "regime": reg}
    pairs = [("regime", "raw_0.5"), ("regime", "top_1"), ("pmt_bbse", "top_1"),
             ("conditional", "pmt_bbse"), ("conditional", "top_1")]
    cb, *_ = cluster_boot(P, Y, recs, rd, pairs, n_boot=B)
    f1 = {rn: dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(pr, Y))) for rn, pr in rd.items()}
    out[key] = {"regime_multi": regime_multi, "top_m_m": rules["top_m_m"], "f1": f1,
                "bootstrap": cb, "n_recordings": int(len(np.unique(recs))), "n_target": int(len(P))}
    print(f"[{key}] reg-raw macro {cb['regime_minus_raw_0.5_macro']['ci']} p={cb['regime_minus_raw_0.5_macro']['p_one_sided']} | "
          f"pmt-top1 macro {cb['pmt_bbse_minus_top_1_macro']['ci']} p={cb['pmt_bbse_minus_top_1_macro']['p_one_sided']} | "
          f"cond {f1['conditional']['macro_f1']:.3f} reg {f1['regime']['macro_f1']:.3f}", flush=True)


def main():
    out = {}
    # BirdSet
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode); mask = d["mask"]
            Ls = d["Ls"][:, mask].astype(np.float64); Lt = d["Lt"][:, mask].astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
            F = target_files(ds, mode); assert len(F) == len(Lt)
            recs = np.array([rec_id(f) for f in F])
            P, q, rep, acc = light_cell(Ls, Lt, Ys, Yt, recs, True)
            rules = make_rules(P, Yt, q)
            finish(f"{ds}/{mode}", P, Yt, recs, rules, q, True, out)
            del d, Ls, Lt, Ys, Yt, P; gc.collect()
    # CEB
    z = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    Ys = z["Ys"].astype(np.float64); Yt = z["Yt"].astype(np.float64)
    tgt_files = np.array([str(f) for f in z["tgt_files"]])
    for key, name in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus")]:
        Ls = z[f"{key}_s"].astype(np.float64); Lt = z[f"{key}_t"].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        ok = np.isfinite(Ls).all(0) & np.isfinite(Lt).all(0)
        P, q, rep, acc = light_cell(Ls[:, ok], Lt[:, ok], Ys[:, ok], Yt[:, ok], tgt_files, True)
        rules = make_rules(P, Yt[:, ok], q)
        finish(f"CEB/{name}", P, Yt[:, ok], tgt_files, rules, q, True, out)
    # XCM (single-label: regime = top-1)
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
        P, q, rep, acc = light_cell(L[src], L[tgt], Yall[src], Yall[tgt], recs, False)
        rules = make_rules(P, Yall[tgt], q)
        finish(f"XCM/{mode}", P, Yall[tgt], recs, rules, q, False, out)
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
        P, q, rep, acc = light_cell(Ls, Lt, Ys_full[:, keep], Yt_full[:, keep], recs, True)
        rules = make_rules(P, Yt_full[:, keep], q)
        finish(f"WUS/{name}", P, Yt_full[:, keep], recs, rules, q, True, out)

    # Holm over the 16 BirdSet comparisons (8 cells x macro/micro)
    bs = [k for k in out if k.split("/")[0] in DS]
    fam_rr, fam_pt = {}, {}
    for k in bs:
        cb = out[k]["bootstrap"]
        for met in ["macro", "micro"]:
            fam_rr[f"{k}/{met}"] = cb[f"regime_minus_raw_0.5_{met}"]["p_one_sided"]
            fam_pt[f"{k}/{met}"] = cb[f"pmt_bbse_minus_top_1_{met}"]["p_one_sided"]
    res = {"eps": EPS, "B": B, "cells": out,
           "holm_regime_vs_raw_16": holm(fam_rr), "holm_pmt_vs_top1_16": holm(fam_pt)}
    with open(os.path.join(OUT, "e37_tableS8.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    L = ["# E37 Table S8 upper panel under the final protocol prior (three-way average)", "",
         "| Cell | Regime−raw macro [95% CI] | p_Holm | PMT−top1 macro [95% CI] | p_Holm | Mass switch macro | Regime macro |", "|---|---|---|---|---|---|---|"]
    for k in ["PER/birdnet", "PER/perch", "NES/birdnet", "NES/perch", "UHH/birdnet", "UHH/perch",
              "HSN/birdnet", "HSN/perch", "XCM/birdnet", "XCM/perch"]:
        c = out[k]; cb = c["bootstrap"]; hr = res["holm_regime_vs_raw_16"].get(f"{k}/macro", {})
        hp = res["holm_pmt_vs_top1_16"].get(f"{k}/macro", {})
        L.append(f"| {k} | {cb['regime_minus_raw_0.5_macro']['ci']} | {hr.get('p_holm','—')} | "
                 f"{cb['pmt_bbse_minus_top_1_macro']['ci']} | {hp.get('p_holm','—')} | "
                 f"{c['f1']['conditional']['macro_f1']:.3f} | {c['f1']['regime']['macro_f1']:.3f} |")
    L += ["", "## Holm (regime−raw, 16)", ""]
    for k, v in res["holm_regime_vs_raw_16"].items():
        L.append(f"| {k} | {v['p']} | {v['p_holm']} | {v['reject']} |")
    L += ["", "## Holm (PMT−top1, 16)", ""]
    for k, v in res["holm_pmt_vs_top1_16"].items():
        L.append(f"| {k} | {v['p']} | {v['p_holm']} | {v['reject']} |")
    with open(os.path.join(OUT, "e37_tableS8.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved e37_tableS8.json/.md", flush=True)


if __name__ == "__main__":
    main()
