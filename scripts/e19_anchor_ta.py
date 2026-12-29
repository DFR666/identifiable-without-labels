"""E19: formal comparison of PMT screening with three priors (BBSE clip-softmax, anchor, TA-BBSE)
across the 13 protocol cells, with recording-level cluster bootstrap and Holm correction.

Author: Fengrui Dong

For each cell (8 BirdSet dataset x model, 3 CEB backbones, 2 XCM models) on the protocol
representation (clip-softmax, eps = 0.001):
  priors   BBSE, anchor (argmax frequency), TA-BBSE (lambda = 0.5 target-side pseudo-label
           conditionals), mean score
  rules    raw 0.5, top-1, PMT(BBSE), PMT(anchor), PMT(TA-BBSE), PMT(mean score)
  stats    recording-level cluster bootstrap (B = 1,000) of paired macro/micro-F1 differences
           (PMT_TA - PMT_BBSE, PMT_anchor - PMT_BBSE, PMT_TA - top1, PMT_TA - raw) and of
           prior metrics (TV, MAE) for TA-BBSE and anchor versus BBSE; Holm correction over
           26 comparisons (13 cells x macro/micro) per family.
Writes outputs/e19_anchor_ta.json / .md.
"""
import gc
import json
import os

import numpy as np
from scipy.stats import pearsonr

from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics, pmt_thresholds
from e14_protocol import rec_id, target_files, top_m_pred

EPS = 0.001
B = 1000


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


def tabbse(Ps, Ys, Pt, lam=0.5, eps=EPS):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    mu1s = np.zeros(K); mu0s = np.zeros(K)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            mu1s[k] = mu0s[k] = ps[k]
        else:
            mu1s[k] = Ps[m1, k].mean(); mu0s[k] = Ps[~m1, k].mean()
    a = Pt.argmax(1)
    mu1t = mu1s.copy(); mu0t = mu0s.copy()
    for k in range(K):
        pos = a == k
        if pos.sum() >= 3:
            mu1t[k] = Pt[pos, k].mean()
        neg = ~pos
        if neg.sum() >= 3:
            thr = np.quantile(Pt[neg, k], 0.5)
            sel = neg & (Pt[:, k] <= thr)
            if sel.sum() >= 3:
                mu0t[k] = Pt[sel, k].mean()
    mu1 = (1 - lam) * mu1s + lam * mu1t
    mu0 = (1 - lam) * mu0s + lam * mu0t
    sep = mu1 - mu0
    q = np.where(sep < 0.05, ps, (Pt.mean(0) - mu0) / np.maximum(sep, 1e-9))
    return np.clip(q, eps, 1 - eps)


def f1s(pred, Y):
    Yb = (Y > 0.5).astype(int)
    tp = (pred * Yb).sum(0); fp = (pred * (1 - Yb)).sum(0); fn = ((1 - pred) * Yb).sum(0)
    f1k = 2.0 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    return round(float(np.mean(f1k)), 4), round(float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1e-12)), 4)


def boot(Pt, Yt, recs, rules, pairs, n_boot=B):
    urec, ridx = np.unique(recs, return_inverse=True)
    R = len(urec); n = len(Pt)
    M = np.zeros((R, n)); M[ridx, np.arange(n)] = 1.0
    Yb = (Yt > 0.5).astype(int)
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
            out[f"{a}_minus_{b}_{met}"] = {"ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                                           "p_one_sided": round(float((d <= 0).mean()), 4)}
    return out


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(run, (m - i) * p)); run = adj
        out[k] = {"p": p, "p_holm": round(adj, 4), "reject": bool(adj <= 0.05)}
    return out


def process(Pt, Ys, Yt, recs, label, res, pvals):
    K = Yt.shape[1]
    ps = Ys.mean(0); qt = Yt.mean(0)
    anchor = np.bincount(Pt.argmax(1), minlength=K) / len(Pt)
    q_b = bbse_final(Pt, Ys, Pt)  # placeholder replaced below
    # BBSE needs source representation of the same scale; passed via closure below
    return


def main():
    res = {"cells": {}, "eps": EPS, "B": B}
    pv = {"ta_vs_bbse": {}, "anchor_vs_bbse": {}}
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode)
            mask = d["mask"]
            Ls = d["Ls"][:, mask].astype(np.float64); Lt = d["Lt"][:, mask].astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
            del d; gc.collect()
            F = target_files(ds, mode)
            recs = np.array([rec_id(f) for f in F])
            Ps_c = apply_clip_softmax(Ls); Pt_c = apply_clip_softmax(Lt)
            evaluate(Ps_c, Pt_c, Ys, Yt, recs, f"{ds}/{mode[:2]}", res, pv)
            print(f"[{ds}/{mode}] done", flush=True)
            del Ls, Lt, Ys, Yt, Ps_c, Pt_c; gc.collect()
    z = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    Ys = z["Ys"].astype(np.float64); Yt = z["Yt"].astype(np.float64)
    recs_ceb = np.array([str(f) for f in z["tgt_files"]])
    for key, name in [("bn", "CEB/BI"), ("pc", "CEB/PE"), ("bp", "CEB/BP")]:
        Ls = z[f"{key}_s"].astype(np.float64); Lt = z[f"{key}_t"].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        evaluate(apply_clip_softmax(Ls), apply_clip_softmax(Lt), Ys, Yt, recs_ceb, name, res, pv)
        print(f"[{name}] done", flush=True)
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
    z5 = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    Yall = np.eye(K)[z5["species_idx"]]
    src = z5["realm"] == "Nearctic"; tgt = z5["realm"] == "Neotropical"
    zp = np.load(os.path.join(OUT, "e10_xcm_perch.npz"), allow_pickle=True)
    for key, name in [("bn", "XCM/BI"), ("pc", "XCM/PE")]:
        L = z5["bn_logits"][:, cols].astype(np.float64) if key == "bn" else zp["logits"].astype(np.float64)
        evaluate(apply_clip_softmax(L[src]), apply_clip_softmax(L[tgt]), Yall[src], Yall[tgt],
                 np.array([str(i) for i in range(int(tgt.sum()))]), name, res, pv)
        print(f"[{name}] done", flush=True)
    res["holm_ta_vs_bbse_26"] = holm(pv["ta_vs_bbse"])
    res["holm_anchor_vs_bbse_26"] = holm(pv["anchor_vs_bbse"])
    # summary
    cells = list(res["cells"].keys())
    for rn in ["raw_0.5", "top_1", "pmt_bbse", "pmt_anchor", "pmt_ta", "pmt_mean"]:
        res.setdefault("means", {})[rn] = {
            "macro": round(float(np.mean([res["cells"][c]["screening"][rn]["macro_f1"] for c in cells])), 4),
            "micro": round(float(np.mean([res["cells"][c]["screening"][rn]["micro_f1"] for c in cells])), 4),
            "best_macro": int(sum(1 for c in cells if res["cells"][c]["screening"][rn]["macro_f1"] ==
                                  max(res["cells"][c]["screening"][r]["macro_f1"] for r in
                                      ["raw_0.5", "top_1", "pmt_bbse", "pmt_anchor", "pmt_ta", "pmt_mean"])))}
    with open(os.path.join(OUT, "e19_anchor_ta.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)

    L = ["# E19 锚定先验 / TA-BBSE 先验的 PMT 筛选（13 格，聚类 bootstrap + Holm）", "",
         "表示：clip-softmax（协议表示），ε=0.001；规则：raw 0.5、top-1、PMT(BBSE)、PMT(anchor)、PMT(TA-BBSE λ=0.5)、PMT(mean score)。", "",
         "## 逐格 macro-F1 / micro-F1", "", "| 格子 | raw | top-1 | PMT-BBSE | PMT-anchor | PMT-TA | PMT-mean |", "|---|---|---|---|---|---|---|"]
    for c in cells:
        s = res["cells"][c]["screening"]
        L.append(f"| {c} | {s['raw_0.5']['macro_f1']}/{s['raw_0.5']['micro_f1']} | {s['top_1']['macro_f1']}/{s['top_1']['micro_f1']} | "
                 f"{s['pmt_bbse']['macro_f1']}/{s['pmt_bbse']['micro_f1']} | {s['pmt_anchor']['macro_f1']}/{s['pmt_anchor']['micro_f1']} | "
                 f"{s['pmt_ta']['macro_f1']}/{s['pmt_ta']['micro_f1']} | {s['pmt_mean']['macro_f1']}/{s['pmt_mean']['micro_f1']} |")
    L += ["", "## 平均", "", "| 规则 | 平均 macro | 平均 micro | macro 最优格数 |", "|---|---|---|---|"]
    for rn, v in res["means"].items():
        L.append(f"| {rn} | {v['macro']} | {v['micro']} | {v['best_macro']} |")
    L += ["", "## 先验指标（逐格 r / TV / MAE / 质量）", "", "| 格子 | BBSE | anchor | TA-BBSE |", "|---|---|---|---|"]
    for c in cells:
        p = res["cells"][c]["prior"]
        L.append(f"| {c} | {p['bbse']['pearson']:.3f}/{p['bbse']['tv']:.3f}/{p['bbse']['mae']:.4f}/{p['bbse']['sum_q']:.2f} | "
                 f"{p['anchor']['pearson']:.3f}/{p['anchor']['tv']:.3f}/{p['anchor']['mae']:.4f}/{p['anchor']['sum_q']:.2f} | "
                 f"{p['tabbse']['pearson']:.3f}/{p['tabbse']['tv']:.3f}/{p['tabbse']['mae']:.4f}/{p['tabbse']['sum_q']:.2f} |")
    L += ["", "## 聚类 bootstrap 配对差（macro）", "",
          "| 格子 | TA−BBSE [CI] | p | anchor−BBSE [CI] | p | TA−top1 [CI] | p | TA−raw [CI] | p |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        b = res["cells"][c]["boot"]
        L.append(f"| {c} | {b['pmt_ta_minus_pmt_bbse_macro']['ci']} | {b['pmt_ta_minus_pmt_bbse_macro']['p_one_sided']} | "
                 f"{b['pmt_anchor_minus_pmt_bbse_macro']['ci']} | {b['pmt_anchor_minus_pmt_bbse_macro']['p_one_sided']} | "
                 f"{b['pmt_ta_minus_top_1_macro']['ci']} | {b['pmt_ta_minus_top_1_macro']['p_one_sided']} | "
                 f"{b['pmt_ta_minus_raw_0.5_macro']['ci']} | {b['pmt_ta_minus_raw_0.5_macro']['p_one_sided']} |")
    L += ["", "### Holm（26 个 TA−BBSE 比较）", "", "| 比较 | p | p_Holm | 拒绝 |", "|---|---|---|---|"]
    for k, v in res["holm_ta_vs_bbse_26"].items():
        L.append(f"| {k} | {v['p']} | {v['p_holm']} | {'是' if v['reject'] else '否'} |")
    L += ["", "### Holm（26 个 anchor−BBSE 比较）", "", "| 比较 | p | p_Holm | 拒绝 |", "|---|---|---|---|"]
    for k, v in res["holm_anchor_vs_bbse_26"].items():
        L.append(f"| {k} | {v['p']} | {v['p_holm']} | {'是' if v['reject'] else '否'} |")
    with open(os.path.join(OUT, "e19_anchor_ta.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e19_anchor_ta.json/.md", flush=True)


def evaluate(Ps_c, Pt_c, Ys, Yt, recs, label, res, pv):
    K = Yt.shape[1]
    ps = Ys.mean(0); qt = Yt.mean(0)
    anchor = np.bincount(Pt_c.argmax(1), minlength=K) / len(Pt_c)
    q_b = bbse_final(Ps_c, Ys, Pt_c)
    q_ta = tabbse(Ps_c, Ys, Pt_c, 0.5)
    q_m = Pt_c.mean(0)
    pri = {}
    for nm, q in [("bbse", q_b), ("anchor", anchor), ("tabbse", q_ta), ("mean", q_m)]:
        m = prior_metrics(q, qt)
        pri[nm] = {"pearson": m["pearson"], "tv": m["tv_norm"], "mae": m["mae"], "sum_q": m["sum_q"]}
    rules = {
        "raw_0.5": (Pt_c >= 0.5).astype(int),
        "top_1": np.zeros_like(Yt, dtype=int),
        "pmt_bbse": (Pt_c >= pmt_thresholds(Pt_c, q_b)[None, :]).astype(int),
        "pmt_anchor": (Pt_c >= pmt_thresholds(Pt_c, np.clip(anchor, EPS, 1 - EPS))[None, :]).astype(int),
        "pmt_ta": (Pt_c >= pmt_thresholds(Pt_c, q_ta)[None, :]).astype(int),
        "pmt_mean": (Pt_c >= pmt_thresholds(Pt_c, np.clip(q_m, EPS, 1 - EPS))[None, :]).astype(int),
    }
    rules["top_1"][np.arange(len(Pt_c)), Pt_c.argmax(1)] = 1
    scr = {rn: dict(zip(["macro_f1", "micro_f1"], f1s(pr, Yt))) for rn, pr in rules.items()}
    pairs = [("pmt_ta", "pmt_bbse"), ("pmt_anchor", "pmt_bbse"), ("pmt_ta", "top_1"), ("pmt_ta", "raw_0.5")]
    cb = boot(Pt_c, Yt, recs, rules, pairs)
    res["cells"][label] = {"prior": pri, "screening": scr, "boot": cb, "n_recordings": cb["n_recordings"]}
    for met in ["macro", "micro"]:
        pv["ta_vs_bbse"][f"{label}/{met}"] = cb[f"pmt_ta_minus_pmt_bbse_{met}"]["p_one_sided"]
        pv["anchor_vs_bbse"][f"{label}/{met}"] = cb[f"pmt_anchor_minus_pmt_bbse_{met}"]["p_one_sided"]


if __name__ == "__main__":
    main()
