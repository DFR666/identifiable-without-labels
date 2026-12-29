"""E11 (item 12): external validity checks -- temporal splits of the BirdSet targets and a non-BirdSet
cross-region dataset (XCM pilot, 20 species, BirdNET and Perch zero-shot).

Author: Fengrui Dong

Part A  BirdSet temporal / recording splits: dates are parsed from the 5 s clip file names
        (YYYYMMDD). UHH is split into warm (Mar-Sep) and cool (Nov-Dec) seasons, NES into early (Sep)
        and late (Oct-Nov) seasons, and every dataset into first/second halves of recordings ordered by
        date. For each subset we recompute BBSE prior estimation and screening (raw, prior-corrected,
        PMT-BBSE, oracle), and for UHH/NES we also apply the prior estimated on the other season to
        quantify cross-season transfer.
Part B  Non-BirdSet external check: Xeno-canto pilot (Nearctic -> Neotropical, 20 shared species,
        1,494 source / 1,085 target recordings, single-label focal recordings) with BirdNET and Perch
        zero-shot scores; BBSE vs baselines, screening rules, and score-quality diagnostics.
Writes outputs/e11_external.json / .md.
"""
import glob
import json
import os
import re

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score, roc_auc_score

from e9_common import OUT, DS, load_map, load_logits, sigmoid, _e6_parts
from e6_route1 import bbse, em_prior, logit, prior_metrics, pmt_thresholds, screen_metrics, tune_thresholds

EPS = 0.01


def clip_softmax_mean(P):
    L = np.log(np.clip(P, 1e-12, 1.0))
    Z = L - L.max(1, keepdims=True)
    E = np.exp(Z)
    S = E / E.sum(1, keepdims=True)
    return S.mean(0)


def argmax_freq(P):
    return np.bincount(P.argmax(1), minlength=P.shape[1]) / len(P)


def topk_freq(P, k):
    order = np.argsort(-P, axis=1)[:, :k]
    out = np.zeros(P.shape[1])
    for j in range(k):
        np.add.at(out, order[:, j], 1)
    return out / len(P)



def tune_thresholds_q(P, Y):
    """Per-class F1-maximizing threshold over a quantile grid of the class scores (works for saturated scores)."""
    K = Y.shape[1]
    thr = np.full(K, 0.5)
    for k in range(K):
        y = (Y[:, k] > 0.5).astype(np.int64)
        npos = int(y.sum())
        if npos == 0:
            continue
        p = P[:, k]
        cand = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 101)))
        best_f1, best_t = -1.0, 0.5
        for t in cand:
            pred = (p >= t).astype(np.int64)
            tp = int((pred * y).sum()); fp = int((pred * (1 - y)).sum())
            f1 = 2.0 * tp / max(2 * tp + fp + (npos - tp), 1e-12)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thr[k] = best_t
    return thr

def eval_prior(q, qt):
    return prior_metrics(np.clip(q, EPS, 1 - EPS), qt)


def rules_eval(P, Y, q, ps, q_other=None):
    K = P.shape[1]
    one = np.ones(K, bool)
    out = {
        "raw_0.5": screen_metrics(P, Y, np.full(K, 0.5), one),
        "prior_corrected_0.5": screen_metrics(
            sigmoid(logit(P) + (logit(np.clip(q, EPS, 1 - EPS)) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :]),
            Y, np.full(K, 0.5), one),
        "pmt_bbse": screen_metrics(P, Y, pmt_thresholds(P, np.clip(q, EPS, 1 - EPS)), one),
        "oracle_target_tuned": screen_metrics(P, Y, tune_thresholds_q(P, Y), one),
    }
    if q_other is not None:
        out["prior_corrected_other"] = screen_metrics(
            sigmoid(logit(P) + (logit(np.clip(q_other, EPS, 1 - EPS)) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :]),
            Y, np.full(K, 0.5), one)
        out["pmt_other"] = screen_metrics(P, Y, pmt_thresholds(P, np.clip(q_other, EPS, 1 - EPS)), one)
    return out


def load_test_files(ds):
    classes, lm = load_map(ds)
    idx = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
    mask = np.array([c >= 0 for c in idx], bool)
    if ds == "PER":
        z = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
        F = [str(f) for f in z["files"]]
        tl = z["logits"]
        if tl.shape[1] == len(idx):
            L = tl.astype(np.float32)
        else:
            L = np.full((len(F), len(idx)), np.nan, np.float32)
            for k, c in enumerate(idx):
                if c >= 0:
                    L[:, k] = tl[:, c]
        Y = z["y"].astype(np.float32)
    else:
        F, L, Y = _e6_parts(ds, "test", "birdnet")
    Lm = L[:, mask].astype(np.float64)
    P = np.where(np.isnan(Lm), 0.0, sigmoid(Lm))
    return F, P, Y[:, mask].astype(np.float64)


def parse_date(f):
    m = re.search(r"_(\d{8})_", f)
    base = os.path.basename(f)
    toks = base.split("_")
    rec = "_".join(toks[:next(i for i, t in enumerate(toks) if len(t) == 8 and t.isdigit())])
    return m.group(1) if m else None, rec


def subset_eval(P, Y, Ps, Ys, q_other=None):
    qt = Y.mean(0); ps = Ys.mean(0)
    q = bbse(Ps, Ys, P)
    q_em = em_prior(Ys, P)
    with np.errstate(invalid="ignore"):
        r_naive = float(pearsonr(P.mean(0), qt)[0]) if qt.std() > 0 else 0.0
    return {
        "n_clips": int(len(P)), "true_mass": round(float(qt.sum()), 3),
        "bbse": eval_prior(q, qt), "em": eval_prior(q_em, qt), "source_prior": eval_prior(ps, qt),
        "naive_mean_score": eval_prior(P.mean(0), qt), "r_naive_mean": round(r_naive, 4),
        "rules": rules_eval(P, Y, q, ps, q_other),
        "_q": q, "_qt": qt, "_ps": ps,
    }


def main():
    res = {"partA_temporal": {}, "partB_xcm": {}}
    for ds in DS:
        F, P, Y = load_test_files(ds)
        # source scores via e9_common loader (same masked columns)
        d = load_logits(ds, "birdnet")
        mask = d["mask"]
        Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, sigmoid(d["Ls"][:, mask])).astype(np.float64)
        Ys = d["Ys"][:, mask].astype(np.float64)
        dates = [parse_date(f) for f in F]
        dstr = np.array([x[0] for x in dates]); recs = np.array([x[1] for x in dates])
        months = np.array([int(x[4:6]) for x in dstr])
        out = {"n_clips": int(len(P)), "n_recordings": int(len(set(recs))),
               "date_min": str(min(dstr)), "date_max": str(max(dstr)),
               "month_counts": {str(int(m)): int((months == m).sum()) for m in sorted(set(months))},
               "splits": {}}
        # recording halves ordered by first date
        urec = sorted(set(recs), key=lambda r: (min(dstr[recs == r]), r))
        half = len(urec) // 2
        rec_a, rec_b = set(urec[:half]), set(urec[half:])
        ma = np.array([r in rec_a for r in recs]); mb = ~ma
        splits = {"rec_first_half": ma, "rec_second_half": mb}
        if ds == "UHH":
            splits["season_warm_MarSep"] = np.isin(months, [3, 4, 5, 6, 7, 8, 9])
            splits["season_cool_NovDec"] = np.isin(months, [11, 12])
        if ds == "NES":
            splits["season_early_Sep"] = months == 9
            splits["season_late_OctNov"] = np.isin(months, [10, 11])
        season_keys = [k for k in splits if k.startswith("season_")]
        q_store = {}
        for name, m in splits.items():
            if m.sum() < 50:
                continue
            sub = subset_eval(P[m], Y[m], Ps, Ys)
            q_store[name] = sub.pop("_q"); sub.pop("_qt"); sub.pop("_ps")
            out["splits"][name] = sub
        # cross-season transfer: apply other-season prior
        if len(season_keys) == 2:
            a, b = season_keys
            for name, other in [(a, b), (b, a)]:
                m = splits[name]; mo = splits[other]
                sub = subset_eval(P[m], Y[m], Ps, Ys, q_other=q_store[other])
                sub.pop("_q"); sub.pop("_qt"); sub.pop("_ps")
                out["splits"][name + "_with_other_prior"] = sub
            out["season_prior_tv"] = round(float(0.5 * np.abs(q_store[a] - q_store[b]).sum()), 4)
            out["season_prior_pearson"] = round(float(pearsonr(q_store[a], q_store[b])[0]), 4)
        res["partA_temporal"][ds] = out
        print(f"[{ds}] temporal splits: " + ", ".join(f"{k} n={v['n_clips']} r={v['bbse']['pearson']:.3f}" for k, v in out["splits"].items() if not k.endswith("other_prior")), flush=True)

    # ---------- Part B: XCM (non-BirdSet) ----------
    z = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species, spdir = meta["species"], meta["spdir"]
    K = len(species)
    labs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    cols = []
    for c in species:
        sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
        cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
    cols = np.array(cols)
    Yall = np.eye(K, dtype=np.float64)[z["species_idx"]]
    src = z["realm"] == "Nearctic"; tgt = z["realm"] == "Neotropical"
    Pbn = sigmoid(z["bn_logits"][:, cols].astype(np.float64))
    pc_path = os.path.join(OUT, "e10_xcm_perch.npz")
    Ppc = None
    if os.path.exists(pc_path):
        zp = np.load(pc_path, allow_pickle=True)
        assert list(zp["ids"]) == [str(v) for v in z["ids"]]
        Ppc = sigmoid(zp["logits"].astype(np.float64))
    xout = {"n_source": int(src.sum()), "n_target": int(tgt.sum()), "K": K, "models": {}}
    for mode, P in [("birdnet", Pbn), ("perch", Ppc)]:
        if P is None:
            continue
        Ps, Pt, Ys, Yt = P[src], P[tgt], Yall[src], Yall[tgt]
        ps, qt = Ys.mean(0), Yt.mean(0)
        q = bbse(Ps, Ys, Pt)
        priors = {"source_prior": ps, "bbse": q, "em": em_prior(Ys, Pt),
                  "naive_mean_score": Pt.mean(0), "argmax_freq": argmax_freq(Pt),
                  "clip_softmax_mean": clip_softmax_mean(Pt), "top3_freq": topk_freq(Pt, 3)}
        # gate diagnostics
        neg = float(np.mean([Ps[Ys[:, k] < 0.5, k].mean() for k in range(K) if (Ys[:, k] < 0.5).sum() > 0]))
        sep = float(np.mean([Ps[Ys[:, k] > 0.5, k].mean() - Ps[Ys[:, k] < 0.5, k].mean() for k in range(K)]))
        sat = float(((Pt >= 0.5).sum(1).mean()) / max(qt.sum(), 1e-9))
        try:
            auc = float(roc_auc_score(Ys, Ps, average="macro"))
        except Exception:
            auc = None
        xout["models"][mode] = {
            "true_mass_target": round(float(qt.sum()), 3),
            "priors": {n: eval_prior(qq, qt) for n, qq in priors.items()},
            "rules": rules_eval(Pt, Yt, q, ps),
            "diag": {"source_neg_mean_prob": round(neg, 4), "source_sep_mean": round(sep, 4),
                     "saturation_index": round(sat, 3), "source_macro_auc": round(auc, 4) if auc else None},
        }
        print(f"[XCM/{mode}] bbse r {xout['models'][mode]['priors']['bbse']['pearson']:.3f} tv {xout['models'][mode]['priors']['bbse']['tv_norm']:.3f} "
              f"naive r {xout['models'][mode]['priors']['naive_mean_score']['pearson']:.3f} sat {sat:.2f} neg {neg:.3f}", flush=True)
    res["partB_xcm"] = xout

    with open(os.path.join(OUT, "e11_external.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    L = ["# E11 外部效度：时间/录音切分与非 BirdSet（XCM）外部检验", "",
         "## A. BirdSet 目标域时间切分（BirdNET 零样本；BBSE 在每个子集内重估）", "",
         "| 数据集 | 切分 | 片段数 | 真值总量 | BBSE r | BBSE TV | BBSE MAE | BBSE 总量 | raw mF1 | pc mF1 | PMT mF1 | oracle mF1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds, o in res["partA_temporal"].items():
        for name, s in o["splits"].items():
            if name.endswith("other_prior"):
                continue
            r = s["rules"]
            L.append(f"| {ds} | {name} | {s['n_clips']} | {s['true_mass']:.2f} | {s['bbse']['pearson']:.3f} | {s['bbse']['tv_norm']:.3f} | {s['bbse']['mae']:.4f} | {s['bbse']['sum_q']:.2f} | {r['raw_0.5']['macro_f1']:.3f} | {r['prior_corrected_0.5']['macro_f1']:.3f} | {r['pmt_bbse']['macro_f1']:.3f} | {r['oracle_target_tuned']['macro_f1']:.3f} |")
    L += ["", "### 跨季节先验迁移（UHH / NES）", "",
          "| 数据集 | 切分 | 用本季先验 PMT mF1 | 用另一季先验 PMT mF1 | 本季真值 vs 另一季真值 TV | 两季先验 Pearson |",
          "|---|---|---|---|---|---|"]
    for ds, o in res["partA_temporal"].items():
        for name in o["splits"]:
            if name.endswith("_with_other_prior"):
                base = name.replace("_with_other_prior", "")
                L.append(f"| {ds} | {base} | {o['splits'][base]['rules']['pmt_bbse']['macro_f1']:.3f} | {o['splits'][name]['rules']['pmt_other']['macro_f1']:.3f} | {o.get('season_prior_tv', float('nan')):.3f} | {o.get('season_prior_pearson', float('nan')):.3f} |")
    L += ["", "## B. 非 BirdSet：XCM Nearctic→Neotropical（20 物种，单标签 focal）", "",
          "| 模型 | 先验方法 | r | ρ | TV | MAE | 总量（真值） |", "|---|---|---|---|---|---|---|"]
    for mode, m in res["partB_xcm"]["models"].items():
        for n, p in m["priors"].items():
            L.append(f"| {mode} | {n} | {p['pearson']:.3f} | {p['spearman']:.3f} | {p['tv_norm']:.3f} | {p['mae']:.4f} | {p['sum_q']:.2f} ({m['true_mass_target']:.2f}) |")
    L += ["", "| 模型 | 规则 | macro-F1 | micro-F1 | 预测标签/片段 |", "|---|---|---|---|---|"]
    for mode, m in res["partB_xcm"]["models"].items():
        for n, r in m["rules"].items():
            L.append(f"| {mode} | {n} | {r['macro_f1']:.3f} | {r['micro_f1']:.3f} | {r['pred_labels_per_clip']:.2f} |")
    L += ["", "| 模型 | 源负例均值概率 | 源分离度 | 饱和指数 | 源 macro AUC |", "|---|---|---|---|---|"]
    for mode, m in res["partB_xcm"]["models"].items():
        d = m["diag"]
        L.append(f"| {mode} | {d['source_neg_mean_prob']:.4f} | {d['source_sep_mean']:.3f} | {d['saturation_index']:.2f} | {d['source_macro_auc']} |")
    with open(os.path.join(OUT, "e11_external.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("saved e11_external.json/.md")


if __name__ == "__main__":
    main()
