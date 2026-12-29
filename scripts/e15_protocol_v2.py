"""E15: protocol revision without the mass-based switch.

Author: Fengrui Dong

E14 showed that the mass-conditional screening switch of the protocol depends on an estimated
mass that T1/T2 say is not identified and that the representation and floor make unreliable.
Here we replace stage 5 by a regime-based rule selection that uses only a known property of the
target collection (multi-label soundscape vs single-label focal recordings) and no estimated
quantity:
    regime rule: PMT-BBSE for multi-label targets (BirdSet soundscapes),
                 top-1 per clip for single-label targets (Xeno-canto pilot).
We compare it with raw 0.5, PMT-BBSE, top-1, top-m and the E14 mass-conditional switch on the
ten protocol cells (8 BirdSet dataset x model + 2 XCM models), with recording-level cluster
bootstrap paired differences (B = 1,000) and Holm correction over 16 comparisons per family
(4 datasets x 2 models x macro/micro).  We also verify the T3 corollary that top-1 predictions
(and hence top-1 screening) are invariant to within-clip monotone score transforms, and
summarise the per-stage contribution of the protocol (anchor, gate, selection).

Writes outputs/e15_protocol_v2.json / .md.
"""
import gc
import json
import os

import numpy as np
from scipy.stats import pearsonr

from e9_common import OUT, DS, load_logits, sigmoid, load_map
from e9_transforms import apply_sigmoid, apply_clip_softmax, apply_clip_rank, fit_global_T, fit_class_T
from e6_route1 import logit, pmt_thresholds
from e14_protocol import (rec_id, target_files, argmax_freq, gate_diag, top_m_pred, f1_macro_micro,
                          holm, EPS, B)

RNG = np.random.RandomState(0)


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
    return np.clip(q, eps, 1 - eps)


def predict_rules(P, Y, q, regime_multi):
    K = P.shape[1]
    out = {}
    out["raw_0.5"] = (P >= 0.5).astype(int)
    out["pmt_bbse"] = (P >= pmt_thresholds(P, q)[None, :]).astype(int)
    top1 = np.zeros_like(out["raw_0.5"]); top1[np.arange(len(P)), P.argmax(1)] = 1
    out["top_1"] = top1
    m = int(max(1, round(float(q.sum()))))
    out["top_m"] = top_m_pred(P, m)
    out["conditional"] = out["top_m"] if float(q.sum()) <= 1.5 else out["pmt_bbse"]
    out["regime"] = out["pmt_bbse"] if regime_multi else out["top_1"]
    return out


def cluster_boot_pairs(P, Y, recs, preds, pairs, n_boot=B):
    """Recording-level cluster bootstrap for paired macro/micro-F1 differences."""
    urec, ridx = np.unique(recs, return_inverse=True)
    R = len(urec); n = len(P)
    M = np.zeros((R, n)); M[ridx, np.arange(n)] = 1.0
    Yb = (Y > 0.5).astype(int)
    rng = np.random.RandomState(7)
    C = rng.multinomial(R, np.ones(R) / R, size=n_boot).astype(float)
    stats = {}
    for rn, pr in preds.items():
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
                "p_one_sided": round(float((d <= 0).mean()), 4),
                "point": round(float(stats[a][j].mean() - stats[b][j].mean()), 4)}
    return out


def main():
    res = {"eps": EPS, "B": B, "cells": {}, "invariance": {}, "summary": {}}
    pairs = [("regime", "raw_0.5"), ("regime", "top_1"), ("pmt_bbse", "top_1"), ("conditional", "top_1"),
             ("top_m", "top_1")]
    p_reg_raw = {}; p_pmt_top1 = {}
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode)
            mask = d["mask"]
            Ls = d["Ls"][:, mask].astype(np.float64); Lt = d["Lt"][:, mask].astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
            del d; gc.collect()
            K = int(mask.sum())
            reps = {"sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt)),
                    "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt))}
            anchor = argmax_freq(reps["sigmoid"][1])
            cands = {}
            for rn, (Ps, Pt) in reps.items():
                q = bbse_final(Ps, Ys, Pt)
                dg = gate_diag(Ps, Ys, Pt)
                rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
                cands[rn] = {"q": q, "P": Pt, "diag": dg, "r_anchor": rc}
            accepted = [rn for rn in cands if cands[rn]["diag"]["accept"]]
            sel = max(accepted, key=lambda rn: cands[rn]["r_anchor"]) if accepted else None
            if sel is not None and cands[sel]["r_anchor"] < 0.5:
                sel = None
            if sel is None:
                q_final = anchor.copy(); P_final = reps["sigmoid"][1]; rep = "anchor"
            else:
                q_final = cands[sel]["q"].copy(); P_final = cands[sel]["P"]; rep = sel
            preds = predict_rules(P_final, Yt, q_final, regime_multi=True)
            f1 = {rn: dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(pr, Yt))) for rn, pr in preds.items()}
            F = target_files(ds, mode)
            recs = np.array([rec_id(f) for f in F])
            cb = cluster_boot_pairs(P_final, Yt, recs, preds, pairs)
            key = f"{ds}/{mode}"
            res["cells"][key] = {"selected": rep, "mass": round(float(q_final.sum()), 3),
                                 "true_mass": round(float(Yt.sum(1).mean()), 3),
                                 "prior_r": round(float(pearsonr(q_final, Yt.mean(0))[0]), 4),
                                 "f1": f1, "cluster": cb}
            for met in ["macro", "micro"]:
                p_reg_raw[f"{key}/{met}"] = cb[f"regime_minus_raw_0.5_{met}"]["p_one_sided"]
                p_pmt_top1[f"{key}/{met}"] = cb[f"pmt_bbse_minus_top_1_{met}"]["p_one_sided"]
            print(f"[{key}] sel {rep} r {res['cells'][key]['prior_r']} mass {res['cells'][key]['mass']} | "
                  + " ".join(f"{rn}={f1[rn]['macro_f1']:.3f}/{f1[rn]['micro_f1']:.3f}" for rn in
                             ["raw_0.5", "pmt_bbse", "top_1", "top_m", "conditional", "regime"])
                  + f" | d_regime_raw macro {cb['regime_minus_raw_0.5_macro']['ci']} p={cb['regime_minus_raw_0.5_macro']['p_one_sided']}"
                  + f" | d_regime_top1 macro {cb['regime_minus_top_1_macro']['ci']} p={cb['regime_minus_top_1_macro']['p_one_sided']}"
                  + f" | d_pmt_top1 macro {cb['pmt_bbse_minus_top_1_macro']['ci']} p={cb['pmt_bbse_minus_top_1_macro']['p_one_sided']}", flush=True)

            # ---- T3 corollary: invariance of top-1 predictions across per-clip monotone transforms ----
            if mode == "birdnet":
                Tg = fit_global_T(Ls, Ys); Tk = fit_class_T(Ls, Ys)
                tr = {"sigmoid": reps["sigmoid"][1], "temp_global": apply_sigmoid(Lt, Tg),
                      "temp_class": apply_sigmoid(Lt, Tk), "clip_softmax": reps["clip_softmax"][1],
                      "clip_rank": apply_clip_rank(Lt)}
                base = tr["sigmoid"].argmax(1)
                inv = {}
                for tname, Pt in tr.items():
                    pr = np.zeros_like(Yt, dtype=int); pr[np.arange(len(Pt)), Pt.argmax(1)] = 1
                    inv[tname] = {"top1_macro_f1": f1_macro_micro(pr, Yt)[0],
                                  "frac_same_argmax_as_sigmoid": round(float((Pt.argmax(1) == base).mean()), 6)}
                res["invariance"][ds] = inv
            del Ls, Lt, Ys, Yt, reps
            gc.collect()

    # XCM (single-label): regime = top-1
    z = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species, spdir = meta["species"], meta["spdir"]
    Kx = len(species)
    labs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    cols = []
    for c in species:
        sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
        cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
    cols = np.array(cols)
    Yall = np.eye(Kx, dtype=np.float64)[z["species_idx"]]
    src = z["realm"] == "Nearctic"; tgt = z["realm"] == "Neotropical"
    zp = np.load(os.path.join(OUT, "e10_xcm_perch.npz"), allow_pickle=True)
    xlog = {"birdnet": z["bn_logits"][:, cols].astype(np.float64), "perch": zp["logits"].astype(np.float64)}
    for mode in ["birdnet", "perch"]:
        L = xlog[mode]
        Ls, Lt, Ys, Yt = L[src], L[tgt], Yall[src], Yall[tgt]
        reps = {"sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt)),
                "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt))}
        anchor = argmax_freq(reps["sigmoid"][1])
        cands = {}
        for rn, (Ps, Pt) in reps.items():
            q = bbse_final(Ps, Ys, Pt); dg = gate_diag(Ps, Ys, Pt)
            rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
            cands[rn] = {"q": q, "P": Pt, "diag": dg, "r_anchor": rc}
        accepted = [rn for rn in cands if cands[rn]["diag"]["accept"]]
        sel = max(accepted, key=lambda rn: cands[rn]["r_anchor"]) if accepted else None
        if sel is not None and cands[sel]["r_anchor"] < 0.5:
            sel = None
        if sel is None:
            q_final = anchor.copy(); P_final = reps["sigmoid"][1]; rep = "anchor"
        else:
            q_final = cands[sel]["q"].copy(); P_final = cands[sel]["P"]; rep = sel
        preds = predict_rules(P_final, Yt, q_final, regime_multi=False)
        f1 = {rn: dict(zip(["macro_f1", "micro_f1"], f1_macro_micro(pr, Yt))) for rn, pr in preds.items()}
        key = f"XCM/{mode}"
        res["cells"][key] = {"selected": rep, "mass": round(float(q_final.sum()), 3),
                             "true_mass": round(float(Yt.sum(1).mean()), 3),
                             "prior_r": round(float(pearsonr(q_final, Yt.mean(0))[0]), 4), "f1": f1,
                             "cluster": None}
        print(f"[{key}] sel {rep} r {res['cells'][key]['prior_r']} | "
              + " ".join(f"{rn}={f1[rn]['macro_f1']:.3f}/{f1[rn]['micro_f1']:.3f}" for rn in
                         ["raw_0.5", "pmt_bbse", "top_1", "top_m", "conditional", "regime"]), flush=True)

    res["holm_regime_vs_raw_16"] = holm(p_reg_raw)
    res["holm_pmt_vs_top1_16"] = holm(p_pmt_top1)

    # summary means over BirdSet cells and XCM
    bs = [k for k in res["cells"] if not k.startswith("XCM")]
    xc = [k for k in res["cells"] if k.startswith("XCM")]
    for grp, keys in [("BirdSet", bs), ("XCM", xc)]:
        res["summary"][grp] = {}
        for rn in ["raw_0.5", "pmt_bbse", "top_1", "top_m", "conditional", "regime"]:
            res["summary"][grp][rn] = {
                "mean_macro_f1": round(float(np.mean([res["cells"][k]["f1"][rn]["macro_f1"] for k in keys])), 4),
                "mean_micro_f1": round(float(np.mean([res["cells"][k]["f1"][rn]["micro_f1"] for k in keys])), 4),
                "n_best_macro": int(sum(1 for k in keys if res["cells"][k]["f1"][rn]["macro_f1"] ==
                                        max(res["cells"][k]["f1"][r]["macro_f1"] for r in
                                            ["raw_0.5", "pmt_bbse", "top_1", "top_m", "conditional", "regime"])))}
    res["summary"]["regime_vs_conditional_wins"] = {
        "BirdSet": int(sum(1 for k in bs if res["cells"][k]["f1"]["regime"]["macro_f1"] > res["cells"][k]["f1"]["conditional"]["macro_f1"])),
        "ties": int(sum(1 for k in bs if res["cells"][k]["f1"]["regime"]["macro_f1"] == res["cells"][k]["f1"]["conditional"]["macro_f1"])),
        "losses": int(sum(1 for k in bs if res["cells"][k]["f1"]["regime"]["macro_f1"] < res["cells"][k]["f1"]["conditional"]["macro_f1"]))}

    with open(os.path.join(OUT, "e15_protocol_v2.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)

    # ---------------- markdown ----------------
    L = ["# E15 协议修订：去掉质量开关，改用标签体制选规则", "",
         "规则：多标签目标（BirdSet 声景）用 PMT-BBSE；单标签目标（XCM focal）用 top-1。仅用采集类型（已知），不用估计质量。", "",
         "## 各格子 macro-F1 / micro-F1", "",
         "| 格子 | 选中表示 | 先验 r | 质量 | raw | PMT | top-1 | top-m | 质量条件规则(E14) | 体制规则(E15) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        f = c["f1"]
        L.append(f"| {k} | {c['selected']} | {c['prior_r']} | {c['mass']} ({c['true_mass']}) | "
                 f"{f['raw_0.5']['macro_f1']}/{f['raw_0.5']['micro_f1']} | {f['pmt_bbse']['macro_f1']}/{f['pmt_bbse']['micro_f1']} | "
                 f"{f['top_1']['macro_f1']}/{f['top_1']['micro_f1']} | {f['top_m']['macro_f1']}/{f['top_m']['micro_f1']} | "
                 f"{f['conditional']['macro_f1']}/{f['conditional']['micro_f1']} | {f['regime']['macro_f1']}/{f['regime']['micro_f1']} |")
    L += ["", "## 汇总（组内平均 macro-F1 / micro-F1）", "", "| 组 | 规则 | 平均 macro | 平均 micro | macro 最优格数 |", "|---|---|---|---|---|"]
    for grp in ["BirdSet", "XCM"]:
        for rn in ["raw_0.5", "pmt_bbse", "top_1", "top_m", "conditional", "regime"]:
            s = res["summary"][grp][rn]
            L.append(f"| {grp} | {rn} | {s['mean_macro_f1']} | {s['mean_micro_f1']} | {s['n_best_macro']} |")
    L += ["", f"体制规则 vs E14 质量条件规则（BirdSet 8 格）：胜 {res['summary']['regime_vs_conditional_wins']['BirdSet']} / 平 {res['summary']['regime_vs_conditional_wins']['ties']} / 负 {res['summary']['regime_vs_conditional_wins']['losses']}。", ""]
    L += ["## 录音级聚类 bootstrap（体制规则与 PMT 的配对比较）", "",
          "| 格子 | 录音数 | regime−raw macro [CI] | p | regime−top1 macro [CI] | p | PMT−top1 macro [CI] | p | regime−raw micro p | PMT−top1 micro p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        cb = c["cluster"]
        if cb is None:
            continue
        L.append(f"| {k} | {cb['n_recordings']} | {cb['regime_minus_raw_0.5_macro']['ci']} | {cb['regime_minus_raw_0.5_macro']['p_one_sided']} | "
                 f"{cb['regime_minus_top_1_macro']['ci']} | {cb['regime_minus_top_1_macro']['p_one_sided']} | "
                 f"{cb['pmt_bbse_minus_top_1_macro']['ci']} | {cb['pmt_bbse_minus_top_1_macro']['p_one_sided']} | "
                 f"{cb['regime_minus_raw_0.5_micro']['p_one_sided']} | {cb['pmt_bbse_minus_top_1_micro']['p_one_sided']} |")
    L += ["", "### Holm（16 个 regime−raw 比较）", "", "| 比较 | p | p_Holm | 拒绝 |", "|---|---|---|---|"]
    for k, v in res["holm_regime_vs_raw_16"].items():
        L.append(f"| {k} | {v['p']} | {v['p_holm']} | {'是' if v['reject'] else '否'} |")
    L += ["", "### Holm（16 个 PMT−top-1 比较）", "", "| 比较 | p | p_Holm | 拒绝 |", "|---|---|---|---|"]
    for k, v in res["holm_pmt_vs_top1_16"].items():
        L.append(f"| {k} | {v['p']} | {v['p_holm']} | {'是' if v['reject'] else '否'} |")
    L += ["", "## T3 推论：top-1 预测对逐片段单调变换不变（BirdNET）", "",
          "| 数据集 | 变换 | top-1 macro-F1 | 与 sigmoid 相同 argmax 的片段占比 |", "|---|---|---|---|"]
    for ds, inv in res["invariance"].items():
        for tname, v in inv.items():
            L.append(f"| {ds} | {tname} | {v['top1_macro_f1']} | {v['frac_same_argmax_as_sigmoid']} |")
    with open(os.path.join(OUT, "e15_protocol_v2.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e15_protocol_v2.json/.md", flush=True)


if __name__ == "__main__":
    main()
