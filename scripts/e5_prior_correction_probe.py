"""Probe: does BBSE-estimated prevalence improve zero-shot multi-label screening on PER soundscape?

Author: Fengrui Dong

Compares decision rules on target (PER test 5 s clips, labels used only for evaluation):
  raw 0.5, source-tuned per-label thresholds, prior-corrected (estimated q_hat), prior-corrected + source-tuned,
  oracle prior correction (true q).
Prior correction: logit'(k) = logit(k) + log(q/(1-q)) - log(p_s/(1-p_s)).
Writes outputs/e5_prior_correction_probe.json.
"""
import glob
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def bbse(Ps, Ys, Pt, eps=0.01):
    K = Ys.shape[1]
    q = np.zeros(K)
    prior = Ys.mean(0)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            q[k] = prior[k]
            continue
        mu1 = Ps[m1, k].mean()
        mu0 = Ps[~m1, k].mean()
        m = Pt[:, k].mean()
        d = mu1 - mu0
        q[k] = prior[k] if d < 0.05 else (m - mu0) / d
    return np.clip(q, eps, 1 - eps)


def tune_thresholds(P, Y):
    K = Y.shape[1]
    grid = np.linspace(0.01, 0.95, 95)
    thr = np.full(K, 0.5)
    for k in range(K):
        if Y[:, k].sum() == 0:
            continue
        best, bt = -1.0, 0.5
        for t in grid:
            f = f1_score(Y[:, k], (P[:, k] >= t).astype(int), zero_division=0)
            if f > best:
                best, bt = f, t
        thr[k] = bt
    return thr


def metrics(P, Y, thr):
    pred = (P >= thr[None, :]).astype(int)
    Yb = (Y > 0.5).astype(int)
    tp = (pred * Yb).sum(0)
    fp = (pred * (1 - Yb)).sum(0)
    fn = ((1 - pred) * Yb).sum(0)
    tn = ((1 - pred) * (1 - Yb)).sum(0)
    fnr = np.where(tp + fn > 0, fn / np.maximum(tp + fn, 1), np.nan)
    fpr = np.where(fp + tn > 0, fp / np.maximum(fp + tn, 1), np.nan)
    ap = [average_precision_score(Yb[:, k], P[:, k]) for k in range(Y.shape[1]) if Yb[:, k].sum() > 0]
    return {"macro_f1": round(float(f1_score(Yb, pred, average="macro", zero_division=0)), 4),
            "micro_f1": round(float(f1_score(Yb, pred, average="micro", zero_division=0)), 4),
            "macro_recall": round(float(np.nanmean(1 - fnr)), 4),
            "macro_fnr": round(float(np.nanmean(fnr)), 4),
            "macro_fpr": round(float(np.nanmean(fpr)), 4),
            "macro_pr_auc": round(float(np.mean(ap)), 4),
            "pred_labels_per_clip": round(float(pred.sum(1).mean()), 3)}


def main():
    parts = sorted(glob.glob(os.path.join(OUT, "e2b_zs_parts", "zs_birdnet_s*.npz")))
    Ls, Fs = [], []
    for p in parts:
        z = np.load(p, allow_pickle=True)
        Ls.append(z["logits"]); Fs.append(z["files"])
    Ls = np.concatenate(Ls); Fs = np.array([str(f) for f in np.concatenate(Fs)])
    trp = np.load(os.path.join(OUT, "e1b_train_perch.npz"), allow_pickle=True)
    rec_p = np.array([str(f).split("#")[0] for f in trp["files"]])
    o = np.array([{f: i for i, f in enumerate(Fs)}[f] for f in rec_p])
    Ls = Ls[o]
    Ps = np.where(np.isnan(Ls), 0.0, sigmoid(Ls)).astype(np.float32)
    Ys = trp["y"].astype(np.float32)

    te = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
    lm = json.load(open(os.path.join(OUT, "e1b_label_map.json"), encoding="utf-8"))
    Yt = te["y"].astype(np.float32)
    K = Yt.shape[1]
    bn = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
    Lt = np.full((len(Yt), K), np.nan, np.float32)
    for k, c in enumerate(bn):
        if c >= 0:
            Lt[:, k] = te["logits"][:, c]
    Pt = np.where(np.isnan(Lt), 0.0, sigmoid(Lt)).astype(np.float32)

    p_s = np.clip(Ys.mean(0), 1e-4, 1 - 1e-4)
    q_true = np.clip(Yt.mean(0), 1e-4, 1 - 1e-4)
    q_hat = bbse(Ps, Ys, Pt)

    def correct(P, q):
        return sigmoid(logit(P) + (np.log(q / (1 - q)) - np.log(p_s / (1 - p_s)))[None, :])

    Pc_hat = correct(Pt, q_hat)
    Pc_or = correct(Pt, q_true)
    # source-tuned thresholds (on source scores and source prior-corrected scores)
    thr_src = tune_thresholds(Ps, Ys)
    # prior-corrected source (using q_hat applied to source? not meaningful); tune on target-corrected? no -> use source
    res = {"prior_tv": round(float(0.5 * np.abs(q_true / q_true.sum() - p_s / p_s.sum()).sum()), 4),
           "bbse_mae": round(float(np.mean(np.abs(q_hat - q_true))), 4),
           "bbse_pearson": round(float(np.corrcoef(q_hat, q_true)[0, 1]), 4),
           "bbse_sum": round(float(q_hat.sum()), 3), "true_sum": round(float(q_true.sum()), 3),
           "methods": {}}
    res["methods"]["raw_0.5"] = metrics(Pt, Yt, np.full(K, 0.5))
    res["methods"]["source_tuned"] = metrics(Pt, Yt, thr_src)
    res["methods"]["prior_corrected_0.5"] = metrics(Pc_hat, Yt, np.full(K, 0.5))
    res["methods"]["prior_corrected_source_tuned"] = metrics(Pc_hat, Yt, tune_thresholds(Ps, Ys))
    res["methods"]["oracle_prior_0.5"] = metrics(Pc_or, Yt, np.full(K, 0.5))
    # oracle thresholds tuned on target (upper bound for macro-F1)
    res["methods"]["oracle_target_tuned"] = metrics(Pt, Yt, tune_thresholds(Pt, Yt))
    res["methods"]["prior_corrected_oracle_target_tuned"] = metrics(Pc_or, Yt, tune_thresholds(Pc_or, Yt))
    with open(os.path.join(OUT, "e5_prior_correction_probe.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
