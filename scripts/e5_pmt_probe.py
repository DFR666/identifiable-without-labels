"""Probe 2: prevalence-matched thresholding (PMT) using BBSE-estimated prevalence on PER soundscape.

Author: Fengrui Dong

For each species k: threshold t_k = quantile of target scores p_k at level 1 - q_k (so predicted prevalence = q_k).
Compare raw 0.5, source-tuned, prior-corrected 0.5, PMT with BBSE q_hat, PMT with oracle q, and oracle target-tuned.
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


def bbse(Ps, Ys, Pt, eps=0.01):
    K = Ys.shape[1]
    q = np.zeros(K)
    prior = Ys.mean(0)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            q[k] = prior[k]
            continue
        mu1, mu0, m = Ps[m1, k].mean(), Ps[~m1, k].mean(), Pt[:, k].mean()
        d = mu1 - mu0
        q[k] = prior[k] if d < 0.05 else (m - mu0) / d
    return np.clip(q, eps, 1 - eps)


def metrics(P, Y, thr):
    pred = (P >= thr[None, :]).astype(int)
    Yb = (Y > 0.5).astype(int)
    tp = (pred * Yb).sum(0); fp = (pred * (1 - Yb)).sum(0)
    fn = ((1 - pred) * Yb).sum(0); tn = ((1 - pred) * (1 - Yb)).sum(0)
    fnr = np.where(tp + fn > 0, fn / np.maximum(tp + fn, 1), np.nan)
    fpr = np.where(fp + tn > 0, fp / np.maximum(fp + tn, 1), np.nan)
    ap = [average_precision_score(Yb[:, k], P[:, k]) for k in range(Y.shape[1]) if Yb[:, k].sum() > 0]
    return {"macro_f1": round(float(f1_score(Yb, pred, average="macro", zero_division=0)), 4),
            "micro_f1": round(float(f1_score(Yb, pred, average="micro", zero_division=0)), 4),
            "macro_recall": round(float(np.nanmean(1 - fnr)), 4),
            "macro_fpr": round(float(np.nanmean(fpr)), 4),
            "macro_pr_auc": round(float(np.mean(ap)), 4),
            "pred_labels_per_clip": round(float(pred.sum(1).mean()), 3)}


def pmt(P, q):
    K = P.shape[1]
    t = np.zeros(K)
    for k in range(K):
        t[k] = float(np.quantile(P[:, k], 1.0 - np.clip(q[k], 1e-4, 1.0)))
    return t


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
    Ps = np.where(np.isnan(Ls[o]), 0.0, sigmoid(Ls[o])).astype(np.float32)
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
    q_true = np.clip(Yt.mean(0), 1e-4, 1 - 1e-4)
    q_hat = bbse(Ps, Ys, Pt)
    res = {"bbse_pearson": round(float(np.corrcoef(q_hat, q_true)[0, 1]), 4),
           "bbse_sum": round(float(q_hat.sum()), 3), "true_sum": round(float(q_true.sum()), 3),
           "methods": {}}
    res["methods"]["raw_0.5"] = metrics(Pt, Yt, np.full(K, 0.5))
    res["methods"]["pmt_bbse"] = metrics(Pt, Yt, pmt(Pt, q_hat))
    res["methods"]["pmt_oracle_q"] = metrics(Pt, Yt, pmt(Pt, q_true))
    # scaled q_hat (match total mass)
    q_scaled = q_hat * (q_true.sum() / q_hat.sum())
    res["methods"]["pmt_bbse_scaled_total"] = metrics(Pt, Yt, pmt(Pt, q_scaled))
    with open(os.path.join(OUT, "e5_pmt_probe.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
