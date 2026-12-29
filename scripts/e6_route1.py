"""E6 (route 1): label-free species-prior estimation and prior-aware screening on four BirdSet
soundscape datasets (PER / NES / UHH / HSN) with frozen zero-shot BirdNET / Perch scores.

Author: Fengrui Dong

For every dataset and score signal:
  source = focal train recordings (single species label), target = labelled 5 s soundscape clips.
  Prior estimation : source prior, uniform checklist, per-label BBSE, per-label EM (source-calibrated).
  Diagnostics      : style AUC / ESS-n from embeddings (domain classifier), fallback flag.
  Screening rules  : raw 0.5, source-tuned thresholds, prior-corrected 0.5, prior-corrected + source-tuned,
                     PMT-BBSE (top-q_hat per class), PMT-oracle, oracle prior 0.5, oracle target-tuned.
  Triage curve     : review the least confident b fraction of clips, metrics on the rest.
  Community        : richness (true vs estimated), rank correlation, total mass.
Writes outputs/e6_route1.json, outputs/e6_route1.md and outputs/figs/fig_e6_*.png.
"""
import argparse
import glob
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIGS = os.path.join(OUT, "figs")
SCORES = os.path.join(OUT, "e6_scores")
STYLE_CACHE = os.path.join(OUT, "e6_style_cache")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(STYLE_CACHE, exist_ok=True)
EPS = 0.01
DATASETS = ["PER", "NES", "UHH", "HSN"]
DS_TITLE = {
    "PER": "PER (Amazon Basin, 132 cls)",
    "NES": "NES (Columbia-Costa Rica, 89 cls)",
    "UHH": "UHH (Hawaii, 27 cls)",
    "HSN": "HSN (High Sierras, 21 cls)",
}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid0(L):
    return np.where(np.isnan(L), 0.0, sigmoid(L)).astype(np.float32)


def load_lm(ds):
    return json.load(open(os.path.join(OUT, "e6_label_map.json"), encoding="utf-8"))["datasets"][ds]


def load_e6_split(ds, split):
    """Returns dict mode -> (files, emb, logits, y) aligned on the same file order."""
    res = {}
    for mode in ["birdnet", "perch"]:
        parts = sorted(glob.glob(os.path.join(SCORES, f"{ds}_{split}_{mode}_s*_c*.npz")))
        if not parts:
            return None
        E, L, F, Y = [], [], [], []
        for p in parts:
            z = np.load(p, allow_pickle=True)
            E.append(z["emb"]); L.append(z["logits"]); Y.append(z["y"])
            F.extend(str(f) for f in z["files"])
        res[mode] = (F, np.concatenate(E), np.concatenate(L), np.concatenate(Y))
    fb = res["birdnet"][0]
    fp = res["perch"][0]
    assert set(fb) == set(fp), f"{ds} {split}: file sets differ between modes"
    idx = {f: i for i, f in enumerate(fp)}
    o = np.array([idx[f] for f in fb])
    res["perch"] = (fb, res["perch"][1][o], res["perch"][2][o], res["perch"][3][o])
    assert np.array_equal(res["birdnet"][3], res["perch"][3])
    return res


def load_per():
    lm = load_lm("PER")
    K = len(lm["classes"])
    bn_idx = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
    pc_idx = [(-1 if v is None else int(v)) for v in lm["pc_idx"]]
    trp = np.load(os.path.join(OUT, "e1b_train_perch.npz"), allow_pickle=True)
    rec_p = np.array([str(f).split("#")[0] for f in trp["files"]])
    Xs_p, Ys = trp["emb"].astype(np.float32), trp["y"].astype(np.float32)
    trb = np.load(os.path.join(OUT, "e1b_train_birdnet.npz"), allow_pickle=True)
    m0 = np.array([str(f).endswith("#0") for f in trb["files"]])
    rec_b = np.array([str(f)[:-2] for f in trb["files"][m0]])
    ob = np.array([{f: i for i, f in enumerate(rec_b)}[f] for f in rec_p])
    Xs_b = trb["emb"][m0][ob].astype(np.float32)
    assert np.array_equal(trb["y"][m0][ob], Ys)

    def zs(mode):
        parts = sorted(glob.glob(os.path.join(OUT, "e2b_zs_parts", f"zs_{mode}_s*.npz")))
        L, F = [], []
        for p in parts:
            z = np.load(p, allow_pickle=True)
            L.append(z["logits"])
            F.extend(str(f) for f in z["files"])
        L = np.concatenate(L)
        o = np.array([{f: i for i, f in enumerate(F)}[f] for f in rec_p])
        return L[o].astype(np.float32)

    Ls_b, Ls_p = zs("birdnet"), zs("perch")
    te = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
    tp = np.load(os.path.join(OUT, "e1b_test_perch.npz"), allow_pickle=True)
    ft = np.array([str(f) for f in te["files"]])
    o = np.array([{str(f): i for i, f in enumerate(tp["files"])}[f] for f in ft])
    Yt = te["y"].astype(np.float32)
    tp_y, tp_logits, tp_emb = tp["y"], tp["logits"], tp["emb"]
    te_logits, te_emb = te["logits"], te["emb"]
    assert np.array_equal(tp_y[o], Yt)
    if te_logits.shape[1] == K:
        Lt_b = te_logits.astype(np.float32)
    else:
        Lt_b = np.full((len(Yt), K), np.nan, np.float32)
        for k, c in enumerate(bn_idx):
            if c >= 0:
                Lt_b[:, k] = te_logits[:, c]
    Lt_p = tp_logits[o].astype(np.float32)
    return {
        "K": K, "Ys": Ys, "Yt": Yt, "n_target_total": 15120,
        "signals": {
            "zeroshot_birdnet": {"Ps": sigmoid0(Ls_b), "Pt": sigmoid0(Lt_b), "Es": Xs_b, "Et": te_emb.astype(np.float32)},
            "zeroshot_perch": {"Ps": sigmoid0(Ls_p), "Pt": sigmoid0(Lt_p), "Es": Xs_p, "Et": tp_emb[o].astype(np.float32)},
        },
        "mapped": {"zeroshot_birdnet": [c >= 0 for c in bn_idx], "zeroshot_perch": [c >= 0 for c in pc_idx]},
    }


def load_e6(ds):
    import pandas as pd
    lm = load_lm(ds)
    K = len(lm["classes"])
    bn_idx = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
    pc_idx = [(-1 if v is None else int(v)) for v in lm["pc_idx"]]
    tr = load_e6_split(ds, "train")
    te = load_e6_split(ds, "test")
    if tr is None or te is None:
        return None
    Ys = tr["birdnet"][3].astype(np.float32)
    Yt = te["birdnet"][3].astype(np.float32)
    meta = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", f"{ds}_metadata_test_5s.parquet"))
    n_total = len(meta)
    return {
        "K": K, "Ys": Ys, "Yt": Yt, "n_target_total": int(n_total),
        "signals": {
            "zeroshot_birdnet": {"Ps": sigmoid0(tr["birdnet"][2]), "Pt": sigmoid0(te["birdnet"][2]),
                                 "Es": tr["birdnet"][1].astype(np.float32), "Et": te["birdnet"][1].astype(np.float32)},
            "zeroshot_perch": {"Ps": sigmoid0(tr["perch"][2]), "Pt": sigmoid0(te["perch"][2]),
                               "Es": tr["perch"][1].astype(np.float32), "Et": te["perch"][1].astype(np.float32)},
        },
        "mapped": {"zeroshot_birdnet": [c >= 0 for c in bn_idx], "zeroshot_perch": [c >= 0 for c in pc_idx]},
    }


def style_weights(Xs, Xt, seed=0, n_folds=5):
    X = np.vstack([Xs, Xt]).astype(np.float32)
    d = np.r_[np.zeros(len(Xs), int), np.ones(len(Xt), int)]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    for tr, va in skf.split(X, d):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, tol=1e-3))
        pipe.fit(X[tr], d[tr])
        oof[va] = pipe.predict_proba(X[va])[:, 1]
    auc = float(roc_auc_score(d, oof))
    p = np.clip(oof[:len(Xs)], 1e-4, 1 - 1e-4)
    w = (p / (1 - p)) * (len(Xs) / len(Xt))
    w = np.clip(w, 0.05, 20.0)
    w = w / w.mean()
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    return w, auc, ess, ess / len(w)


def style_diag(ds, sname, Es, Et):
    cp = os.path.join(STYLE_CACHE, f"{ds}_{sname}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return float(z["auc"]), float(z["ess"]), float(z["ess_ratio"])
    _, auc, ess, ess_ratio = style_weights(Es, Et)
    np.savez(cp, auc=auc, ess=ess, ess_ratio=ess_ratio)
    return auc, ess, ess_ratio


def bbse(Ps, Ys, Pt, eps=EPS):
    K = Ys.shape[1]
    q = np.zeros(K)
    prior = Ys.mean(0)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            q[k] = prior[k]
            continue
        mu1 = float(Ps[m1, k].mean())
        mu0 = float(Ps[~m1, k].mean())
        m = float(Pt[:, k].mean())
        d = mu1 - mu0
        q[k] = prior[k] if d < 0.05 else (m - mu0) / d
    return np.clip(q, eps, 1 - eps)


def em_prior(Ys, Pt, eps=EPS, iters=120, tol=1e-5):
    p_s = np.clip(Ys.mean(0), 1e-6, 1 - 1e-6)
    q = p_s.copy()
    for _ in range(iters):
        a = (q / p_s)[None, :] * Pt
        b = ((1 - q) / (1 - p_s))[None, :] * (1 - Pt)
        post = a / (a + b + 1e-12)
        q_new = np.clip(post.mean(0), eps, 1 - eps)
        if np.max(np.abs(q_new - q)) < tol:
            q = q_new
            break
        q = q_new
    return q


def prior_metrics(q, qt):
    qn = q / max(q.sum(), 1e-12)
    qtn = qt / max(qt.sum(), 1e-12)
    order = np.argsort(qt)
    tert = np.array_split(order, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = float(pearsonr(q, qt)[0]) if q.std() > 0 and qt.std() > 0 else 0.0
        sr = float(spearmanr(q, qt)[0]) if q.std() > 0 and qt.std() > 0 else 0.0
    pr = pr if np.isfinite(pr) else 0.0
    sr = sr if np.isfinite(sr) else 0.0
    return {
        "mae": round(float(np.mean(np.abs(q - qt))), 4),
        "rmse": round(float(np.sqrt(np.mean((q - qt) ** 2))), 4),
        "pearson": round(pr, 4),
        "spearman": round(sr, 4),
        "tv_norm": round(float(0.5 * np.abs(qn - qtn).sum()), 4),
        "sum_q": round(float(q.sum()), 3),
        "mae_rare": round(float(np.mean(np.abs(q[tert[0]] - qt[tert[0]]))), 4),
        "mae_mid": round(float(np.mean(np.abs(q[tert[1]] - qt[tert[1]]))), 4),
        "mae_common": round(float(np.mean(np.abs(q[tert[2]] - qt[tert[2]]))), 4),
    }


def tune_thresholds(P, Y, grid=None):
    """Per-class threshold maximizing F1 on (P, Y); vectorized over the threshold grid."""
    if grid is None:
        grid = np.linspace(0.01, 0.95, 95)
    K = Y.shape[1]
    thr = np.full(K, 0.5)
    ng = -grid
    for k in range(K):
        y = (Y[:, k] > 0.5).astype(np.int64)
        npos = int(y.sum())
        if npos == 0:
            continue
        p = P[:, k]
        order = np.argsort(-p, kind="mergesort")
        ps = p[order]
        ys = y[order]
        tp = np.cumsum(ys)
        fp = np.cumsum(1 - ys)
        npred = np.searchsorted(-ps, ng, side="right")
        tp_t = np.where(npred > 0, tp[np.maximum(npred - 1, 0)], 0)
        fp_t = np.where(npred > 0, fp[np.maximum(npred - 1, 0)], 0)
        f1 = 2.0 * tp_t / np.maximum(2 * tp_t + fp_t + (npos - tp_t), 1e-12)
        thr[k] = float(grid[int(np.argmax(f1))])
    return thr


def pmt_thresholds(P, q):
    K = P.shape[1]
    thr = np.zeros(K)
    for k in range(K):
        thr[k] = np.quantile(P[:, k], 1.0 - q[k])
    return thr


def screen_metrics(P, Y, thr, mask):
    P = P[:, mask]
    Y = Y[:, mask]
    pred = (P >= thr[None, :]).astype(int)
    Yb = (Y > 0.5).astype(int)
    tp = (pred * Yb).sum(0)
    fp = (pred * (1 - Yb)).sum(0)
    fn = ((1 - pred) * Yb).sum(0)
    tn = ((1 - pred) * (1 - Yb)).sum(0)
    fnr = np.where(tp + fn > 0, fn / np.maximum(tp + fn, 1), np.nan)
    fpr = np.where(fp + tn > 0, fp / np.maximum(fp + tn, 1), np.nan)
    ap = [average_precision_score(Yb[:, k], P[:, k]) for k in range(Y.shape[1]) if Yb[:, k].sum() > 0]
    return {
        "macro_f1": round(float(f1_score(Yb, pred, average="macro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(Yb, pred, average="micro", zero_division=0)), 4),
        "micro_precision": round(float(tp.sum() / max(pred.sum(), 1)), 4),
        "macro_recall": round(float(np.nanmean(1 - fnr)), 4),
        "macro_fnr": round(float(np.nanmean(fnr)), 4),
        "macro_fpr": round(float(np.nanmean(fpr)), 4),
        "macro_pr_auc": round(float(np.mean(ap)) if ap else 0.0, 4),
        "pred_labels_per_clip": round(float(pred.sum(1).mean()), 3),
    }


def triage_curve(P, Y, mask, budgets):
    """Review the least confident b fraction of clips (lowest max prob); auto-report the rest.
    effective_label_recall = (TP of auto-reported predictions + all true labels in reviewed clips) / total positives.
    """
    P = P[:, mask]
    Y = Y[:, mask]
    conf = P.max(1)
    pred = (P >= 0.5).astype(int)
    Yb = (Y > 0.5).astype(int)
    tp_clip = (pred * Yb).sum(1)
    tot_pos = Yb.sum()
    out = {"budget": [], "accept_frac": [], "auto_precision": [], "auto_label_recall": [],
           "effective_label_recall": [], "review_labels_per_clip": []}
    for b in budgets:
        if b <= 0:
            rev = np.zeros(len(P), bool)
        else:
            c0 = np.quantile(conf, b)
            rev = conf <= c0
        acc = ~rev
        tp_acc = tp_clip[acc].sum()
        pred_acc = pred[acc].sum()
        true_in_rev = Yb[rev].sum()
        out["budget"].append(round(float(b), 2))
        out["accept_frac"].append(round(float(acc.mean()), 3))
        out["auto_precision"].append(round(float(tp_acc / max(pred_acc, 1)), 4))
        out["auto_label_recall"].append(round(float(tp_acc / max(tot_pos, 1)), 4))
        out["effective_label_recall"].append(round(float((tp_acc + true_in_rev) / max(tot_pos, 1)), 4))
        out["review_labels_per_clip"].append(round(float(true_in_rev / max(rev.sum(), 1)), 3))
    return out


def evaluate_dataset(ds, g, budgets):
    K = g["K"]
    Ys, Yt = g["Ys"], g["Yt"]
    res = {"K": K, "n_source": int(len(Ys)), "n_target": int(len(Yt)),
           "n_target_total": int(g["n_target_total"]),
           "mean_labels_per_target": round(float(Yt.sum(1).mean()), 3),
           "frac_multilabel": round(float((Yt.sum(1) >= 2).mean()), 3),
           "n_classes_target_present": int((Yt.sum(0) > 0).sum()),
           "true_prior_sum": round(float(Yt.mean(0).sum()), 3),
           "signals": {}}
    for sname, s in g["signals"].items():
        mask = np.array(g["mapped"][sname], bool)
        Ps = s["Ps"][:, mask].astype(np.float64)
        Pt = s["Pt"][:, mask].astype(np.float64)
        Ysm = Ys[:, mask]
        Ytm = Yt[:, mask]
        ps = Ysm.mean(0)
        qt = Ytm.mean(0)
        out = {"n_classes_eval": int(mask.sum())}
        # style diagnostics
        auc, ess, ess_ratio = style_diag(ds, sname, s["Es"], s["Et"])
        out["style"] = {"auc": round(auc, 4), "ess": round(ess, 1), "ess_ratio": round(ess_ratio, 3),
                        "fallback_triggered": bool(ess_ratio < 0.10)}
        out["prior_tv_source_target"] = round(float(0.5 * np.abs(qt / qt.sum() - ps / ps.sum()).sum()), 4)
        q_bbse = bbse(Ps, Ysm, Pt)
        q_em = em_prior(Ysm, Pt)
        priors = {
            "source_prior": ps,
            "uniform_checklist": np.full(len(ps), 1.0 / len(ps)),
            "bbse": q_bbse,
            "em": q_em,
        }
        for m, q in priors.items():
            out[m] = prior_metrics(q, qt)
        out["richness_true"] = int((qt > 0).sum())
        out["richness_bbse_0.005"] = int((q_bbse > 0.005).sum())
        out["richness_source_0.005"] = int((ps > 0.005).sum())
        out["q_true"] = [round(float(v), 5) for v in qt]
        out["q_hat"] = {m: [round(float(v), 5) for v in priors[m]] for m in ["source_prior", "bbse", "em"]}
        # score diagnostics: separability in source, saturation in target, BBSE denominator
        aucs_k, seps, errs_k = [], [], []
        for k in range(mask.sum()):
            yk = Ysm[:, k] > 0.5
            if yk.sum() > 0 and (~yk).sum() > 0:
                errs_k.append(abs(float(q_bbse[k] - qt[k])))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    aucs_k.append(float(roc_auc_score(yk, Ps[:, k])))
                seps.append(float(Ps[yk, k].mean() - Ps[~yk, k].mean()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sep_err_rho = float(spearmanr(seps, errs_k)[0]) if len(seps) > 2 else 0.0
        sep_err_rho = sep_err_rho if np.isfinite(sep_err_rho) else 0.0
        out["score_diag"] = {
            "source_macro_auc": round(float(np.mean(aucs_k)) if aucs_k else 0.0, 4),
            "source_sep_mean": round(float(np.mean(seps)) if seps else 0.0, 4),
            "sep_err_spearman": round(sep_err_rho, 4),
            "n_low_sep_lt_0.05": int(np.sum(np.array(seps) < 0.05)) if seps else 0,
            "source_pos_mean_prob": round(float(Ps[Ysm > 0.5].mean()), 4),
            "source_neg_mean_prob": round(float(Ps[Ysm <= 0.5].mean()), 4),
            "target_mean_prob": round(float(Pt.mean()), 4),
            "source_pred_labels_at_0.5": round(float((Ps >= 0.5).sum(1).mean()), 3),
            "target_pred_labels_at_0.5": round(float((Pt >= 0.5).sum(1).mean()), 3),
            "target_true_labels_per_clip": round(float(Ytm.sum(1).mean()), 3),
            "saturation_index": round(float((Pt >= 0.5).sum(1).mean() / max(Ytm.sum(1).mean(), 1e-6)), 2),
            "bbse_n_upper_clip": int((q_bbse >= 1 - EPS - 1e-9).sum()),
            "bbse_n_lower_clip": int((q_bbse <= EPS + 1e-9).sum()),
        }

        def correct(P, q):
            return sigmoid(logit(P) + (logit(q) - logit(ps))[None, :])

        Pc_hat = correct(Pt, q_bbse)
        Pc_or = correct(Pt, qt)
        thr_src = tune_thresholds(Ps, Ysm)
        rules = {
            "raw_0.5": (Pt, np.full(mask.sum(), 0.5)),
            "source_tuned": (Pt, thr_src),
            "prior_corrected_0.5": (Pc_hat, np.full(mask.sum(), 0.5)),
            "prior_corrected_source_tuned": (Pc_hat, thr_src),
            "pmt_bbse": (Pt, pmt_thresholds(Pt, q_bbse)),
            "pmt_oracle": (Pt, pmt_thresholds(Pt, qt)),
            "oracle_prior_0.5": (Pc_or, np.full(mask.sum(), 0.5)),
            "oracle_target_tuned": (Pt, tune_thresholds(Pt, Ytm)),
        }
        out["rules"] = {r: screen_metrics(P, Ytm, t, mask=np.ones(mask.sum(), bool)) for r, (P, t) in rules.items()}
        out["triage_raw"] = triage_curve(Pt, Ytm, np.ones(mask.sum(), bool), budgets)
        out["triage_prior_corrected"] = triage_curve(Pc_hat, Ytm, np.ones(mask.sum(), bool), budgets)
        # target-size ablation for prior estimation (mean MAE over 5 subsamples)
        rng = np.random.RandomState(0)
        abl = {}
        for n in [250, 500, 1000, 2000, len(Pt)]:
            if n > len(Pt):
                continue
            mb, me = [], []
            for _ in range(5):
                idx = rng.choice(len(Pt), size=n, replace=False)
                mb.append(np.mean(np.abs(bbse(Ps, Ysm, Pt[idx]) - qt)))
                me.append(np.mean(np.abs(em_prior(Ysm, Pt[idx]) - qt)))
            abl[str(n)] = {"bbse_mae": round(float(np.mean(mb)), 4), "em_mae": round(float(np.mean(me)), 4)}
        out["ablation_target_n"] = abl
        res["signals"][sname] = out
        print(f"[{ds}/{sname}] K {int(mask.sum())} style auc {out['style']['auc']} ess/n {out['style']['ess_ratio']} | "
              f"MAE src {out['source_prior']['mae']} bbse {out['bbse']['mae']} em {out['em']['mae']} "
              f"| raw mF1 {out['rules']['raw_0.5']['macro_f1']} pc mF1 {out['rules']['prior_corrected_0.5']['macro_f1']} "
              f"pmt mF1 {out['rules']['pmt_bbse']['macro_f1']} oracle mF1 {out['rules']['oracle_target_tuned']['macro_f1']}",
              flush=True)
    return res


def make_figures(res, budgets):
    ds_ok = [d for d in DATASETS if d in res["datasets"]]
    # fig 1: prior MAE
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    methods = [("source_prior", "#999999"), ("uniform_checklist", "#BBBBBB"), ("bbse", "#4C72B0"), ("em", "#DD8452")]
    for ax, sname, ttl in [(axes[0], "zeroshot_birdnet", "BirdNET zero-shot"), (axes[1], "zeroshot_perch", "Perch zero-shot")]:
        x = np.arange(len(ds_ok))
        wd = 0.2
        for j, (m, c) in enumerate(methods):
            vals = [res["datasets"][d]["signals"][sname][m]["mae"] for d in ds_ok]
            ax.bar(x + (j - 1.5) * wd, vals, wd, label=m, color=c)
        ax.set_xticks(x); ax.set_xticklabels(ds_ok)
        ax.set_title(ttl, fontsize=10); ax.set_ylabel("MAE vs true target prior")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e6_prior_mae.png"), dpi=150)
    plt.close(fig)

    # fig 2: screening rules
    rules = ["raw_0.5", "source_tuned", "prior_corrected_0.5", "pmt_bbse", "pmt_oracle", "oracle_target_tuned"]
    rlab = ["raw 0.5", "src-tuned", "prior-corr", "PMT-BBSE", "PMT-oracle", "oracle-tuned"]
    cols = ["#999999", "#8C8C8C", "#4C72B0", "#55A868", "#8172B2", "#C44E52"]
    metrics = [("macro_f1", "macro-F1"), ("micro_f1", "micro-F1"), ("macro_recall", "macro recall")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for i, sname in enumerate(["zeroshot_birdnet", "zeroshot_perch"]):
        for j, (mk, ml) in enumerate(metrics):
            ax = axes[i, j]
            x = np.arange(len(ds_ok))
            wd = 0.13
            for r, (rn, c, rl) in enumerate(zip(rules, cols, rlab)):
                vals = [res["datasets"][d]["signals"][sname]["rules"][rn][mk] for d in ds_ok]
                ax.bar(x + (r - 2.5) * wd, vals, wd, label=rl, color=c)
            ax.set_xticks(x); ax.set_xticklabels(ds_ok, fontsize=8)
            ax.set_title(f"{sname.split('_')[1]} - {ml}", fontsize=9)
            if j == 0:
                ax.set_ylabel("score")
    axes[0, 0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e6_screening.png"), dpi=150)
    plt.close(fig)

    # fig 3: triage curves (prior-corrected, BirdNET solid / Perch dashed)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    dcols = {"PER": "#4C72B0", "NES": "#DD8452", "UHH": "#55A868", "HSN": "#C44E52"}
    for ax, sname, ttl in [(axes[0], "zeroshot_birdnet", "BirdNET zero-shot"), (axes[1], "zeroshot_perch", "Perch zero-shot")]:
        for d in ds_ok:
            tr = res["datasets"][d]["signals"][sname]["triage_prior_corrected"]
            ax.plot(tr["budget"], tr["effective_label_recall"], marker="o", ms=3, color=dcols[d], label=d)
        ax.set_xlabel("review budget (fraction of clips)"); ax.set_ylabel("effective label recall (auto TP + reviewed labels)")
        ax.set_title(f"Triage curve (prior-corrected) - {ttl}", fontsize=10)
        ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e6_triage.png"), dpi=150)
    plt.close(fig)

    # fig 4: true vs BBSE prior scatter
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for i, sname in enumerate(["zeroshot_birdnet", "zeroshot_perch"]):
        for j, d in enumerate(ds_ok):
            ax = axes[i, j]
            s = res["datasets"][d]["signals"][sname]
            qt = np.array(s["q_true"])
            for m, c, mk in [("source_prior", "#999999", "o"), ("bbse", "#4C72B0", "^"), ("em", "#DD8452", "s")]:
                ax.scatter(qt, np.array(s["q_hat"][m]), s=10, c=c, marker=mk, alpha=0.7, label=m)
            lim = max(qt.max(), 0.1) * 1.1
            ax.plot([0, lim], [0, lim], "k:", lw=1)
            ax.set_xlim(0, lim); ax.set_ylim(0, lim)
            ax.set_title(f"{d} {sname.split('_')[1]} (MAE bbse {s['bbse']['mae']})", fontsize=8)
            if j == 0:
                ax.set_ylabel("estimated q_k")
            ax.set_xlabel("true target prevalence q_k", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e6_prior_scatter.png"), dpi=150)
    plt.close(fig)


def write_md(res):
    L = ["# E6（路线 1）四声景集：无标签物种先验估计与先验感知筛选（零样本 BirdNET / Perch）", ""]
    ds_ok = [d for d in DATASETS if d in res["datasets"]]
    # cross-dataset summary (BirdNET)
    L.append("## 汇总（零样本 BirdNET）")
    L.append("")
    L.append("| 数据集 | K | 源→目标先验 TV | 源先验 r | BBSE r | 源先验 TV | BBSE TV | 源先验 MAE | BBSE MAE | raw mF1 | PMT-BBSE mF1 | 先验校正 mF1 | oracle mF1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in ds_ok:
        g = res["datasets"][d]
        s = g["signals"]["zeroshot_birdnet"]
        L.append(f"| {d} | {g['K']} | {s['prior_tv_source_target']} | {s['source_prior']['pearson']} | {s['bbse']['pearson']} | "
                 f"{s['source_prior']['tv_norm']} | {s['bbse']['tv_norm']} | {s['source_prior']['mae']} | {s['bbse']['mae']} | "
                 f"{s['rules']['raw_0.5']['macro_f1']} | {s['rules']['pmt_bbse']['macro_f1']} | "
                 f"{s['rules']['prior_corrected_0.5']['macro_f1']} | {s['rules']['oracle_target_tuned']['macro_f1']} |")
    L.append("")
    L.append("| 数据集 | raw micro-F1 | 先验校正 micro-F1 | PMT-BBSE micro-F1 | source-tuned micro-F1 | oracle micro-F1 | 复核 0%/30%/50% 有效标签召回（先验校正） |")
    L.append("|---|---|---|---|---|---|---|")
    for d in ds_ok:
        g = res["datasets"][d]
        s = g["signals"]["zeroshot_birdnet"]
        tr = s["triage_prior_corrected"]
        trs = f"{tr['effective_label_recall'][0]}/{tr['effective_label_recall'][3]}/{tr['effective_label_recall'][5]}"
        L.append(f"| {d} | {s['rules']['raw_0.5']['micro_f1']} | {s['rules']['prior_corrected_0.5']['micro_f1']} | "
                 f"{s['rules']['pmt_bbse']['micro_f1']} | {s['rules']['source_tuned']['micro_f1']} | "
                 f"{s['rules']['oracle_target_tuned']['micro_f1']} | {trs} |")
    L.append("")
    L.append("## 分数质量诊断（决定 BBSE 是否可信）")
    L.append("")
    L.append("| 数据集 | 信号 | 源 macro-AUC | 源类间分离度 | 源负例均值概率 | 目标均值概率 | 源/目标 0.5 阈值标签/片段 | 目标真实标签/片段 | 饱和指数 | BBSE 上/下截断类数 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for d in ds_ok:
        for sname in ["zeroshot_birdnet", "zeroshot_perch"]:
            sd = res["datasets"][d]["signals"][sname]["score_diag"]
            L.append(f"| {d} | {sname.split('_')[1]} | {sd['source_macro_auc']} | {sd['source_sep_mean']} | {sd['source_neg_mean_prob']} | "
                     f"{sd['target_mean_prob']} | {sd['source_pred_labels_at_0.5']}/{sd['target_pred_labels_at_0.5']} | "
                     f"{sd['target_true_labels_per_clip']} | {sd['saturation_index']} | {sd['bbse_n_upper_clip']}/{sd['bbse_n_lower_clip']} |")
    L.append("")
    for d in ds_ok:
        g = res["datasets"][d]
        L.append(f"## {d}（{DS_TITLE[d]}）")
        L.append("")
        L.append(f"- 源（focal train）{g['n_source']} 条；目标（有标签声景片段）{g['n_target']} / {g['n_target_total']}；"
                 f"每片段标签 {g['mean_labels_per_target']}，≥2 标签占比 {g['frac_multilabel']}；目标出现类 {g['n_classes_target_present']}/{g['K']}；"
                 f"目标先验总量 {g['true_prior_sum']}。")
        L.append("")
        for sname in ["zeroshot_birdnet", "zeroshot_perch"]:
            s = g["signals"][sname]
            L.append(f"### {sname}（评估类 {s['n_classes_eval']}；style AUC {s['style']['auc']} / ESS-n {s['style']['ess_ratio']} / "
                     f"fallback {s['style']['fallback_triggered']}；源-目标先验 TV {s['prior_tv_source_target']}）")
            L.append("")
            L.append("| 先验方法 | MAE | Pearson | Spearman | TV(归一) | 估计总量 | 稀有/中/常见 MAE |")
            L.append("|---|---|---|---|---|---|---|")
            for m in ["source_prior", "uniform_checklist", "bbse", "em"]:
                r = s[m]
                L.append(f"| {m} | {r['mae']} | {r['pearson']} | {r['spearman']} | {r['tv_norm']} | {r['sum_q']} | "
                         f"{r['mae_rare']}/{r['mae_mid']}/{r['mae_common']} |")
            L.append("")
            L.append(f"丰富度：真实 {s['richness_true']}；BBSE>0.005 {s['richness_bbse_0.005']}；源先验>0.005 {s['richness_source_0.005']}。")
            L.append("")
            L.append("| 筛选规则 | macro-F1 | micro-F1 | macro-recall | macro-FNR | macro-FPR | PR-AUC | 标签/片段 |")
            L.append("|---|---|---|---|---|---|---|---|")
            for rn in ["raw_0.5", "source_tuned", "prior_corrected_0.5", "prior_corrected_source_tuned",
                       "pmt_bbse", "pmt_oracle", "oracle_prior_0.5", "oracle_target_tuned"]:
                r = s["rules"][rn]
                L.append(f"| {rn} | {r['macro_f1']} | {r['micro_f1']} | {r['macro_recall']} | {r['macro_fnr']} | "
                         f"{r['macro_fpr']} | {r['macro_pr_auc']} | {r['pred_labels_per_clip']} |")
            L.append("")
            tr = s["triage_prior_corrected"]
            L.append("复核预算（先验校正规则）：budget=" + ", ".join(str(b) for b in tr["budget"]))
            L.append("有效标签召回（自动TP+复核片段真实标签）/总正例=" + ", ".join(str(v) for v in tr["effective_label_recall"]))
            L.append("自动上报精度=" + ", ".join(str(v) for v in tr["auto_precision"]))
            L.append("复核片段每片段真实标签数=" + ", ".join(str(v) for v in tr["review_labels_per_clip"]))
            L.append("")
    with open(os.path.join(OUT, "e6_route1.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    args = ap.parse_args()
    budgets = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    res = {"eps": EPS, "budgets": budgets, "datasets": {}}
    for d in args.datasets:
        if d == "PER":
            g = load_per()
        else:
            g = load_e6(d)
            if g is None:
                print("skip", d, "(scores not ready)", flush=True)
                continue
        res["datasets"][d] = evaluate_dataset(d, g, budgets)
    with open(os.path.join(OUT, "e6_route1.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    make_figures(res, budgets)
    write_md(res)
    print("saved outputs/e6_route1.json / .md and figures", flush=True)


if __name__ == "__main__":
    main()
