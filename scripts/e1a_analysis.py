"""E1a: PER multi-label minimal loop — MLP head on BirdNET embeddings.

Reports macro-F1 (0.5 threshold and val-tuned per-class threshold), micro-F1, PR-AUC, per-class FNR/FPR, ECE.
"""
import json
import os
import re

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(0)
np.random.seed(0)


def classes():
    txt = open(os.path.join(ROOT, "data", "birdset_classes.py"), encoding="utf-8").read()
    m = re.search(r"^BIRD_NAMES_AMAZON_BASIN\s*=\s*\[", txt, re.M)
    s = m.end()
    e = txt.find("]", s)
    return [x.strip().strip("'\"") for x in txt[s:e].split(",") if x.strip()]


def main():
    cls = classes()
    tr = np.load(os.path.join(ROOT, "outputs", "e1a_train_emb.npz"))
    te = np.load(os.path.join(ROOT, "outputs", "e1a_test_emb.npz"))
    X, Y = tr["emb"].astype(np.float32), tr["y"].astype(np.float32)
    Xte, Yte = te["emb"].astype(np.float32), te["y"].astype(np.float32)
    files = tr["files"]
    rec = np.array([f.split("#")[0] for f in files])
    rng = np.random.RandomState(0)
    urec = np.unique(rec)
    val_rec = set(rng.choice(urec, size=max(1, int(0.1 * len(urec))), replace=False))
    is_val = np.array([r in val_rec for r in rec])
    Xtr, Ytr = X[~is_val], Y[~is_val]
    Xva, Yva = X[is_val], Y[is_val]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    print("train", Xtr.shape, "val", Xva.shape, "test", Xte.shape)

    K = Ytr.shape[1]
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, K))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    bs, n = 256, len(Xt)
    for ep in range(20):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = model(Xt[idx])
            loss = lossf(out, Yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if (ep + 1) % 5 == 0:
            print(f"epoch {ep + 1} loss {tot / n:.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        Pva = torch.sigmoid(model(torch.from_numpy(Xva))).numpy()
        Pte = torch.sigmoid(model(torch.from_numpy(Xte))).numpy()
    np.savez_compressed(os.path.join(ROOT, "outputs", "e1a_test_probs.npz"), prob=Pte, y=Yte)

    # threshold 0.5
    pred = (Pte >= 0.5).astype(int)
    f1_05 = f1_score(Yte, pred, average="macro", zero_division=0)
    f1_micro = f1_score(Yte, pred, average="micro", zero_division=0)
    # val-tuned per-class thresholds (grid)
    grid = np.linspace(0.01, 0.9, 90)
    thr = np.full(K, 0.5)
    for k in range(K):
        best, bt = -1, 0.5
        if Yva[:, k].sum() == 0:
            continue
        for t in grid:
            f = f1_score(Yva[:, k], (Pva[:, k] >= t).astype(int), zero_division=0)
            if f > best:
                best, bt = f, t
        thr[k] = bt
    pred_t = (Pte >= thr[None, :]).astype(int)
    f1_tuned = f1_score(Yte, pred_t, average="macro", zero_division=0)
    f1_tuned_micro = f1_score(Yte, pred_t, average="micro", zero_division=0)

    def metrics(pred_, tag):
        tp = (pred_ * Yte).sum(0)
        fp = (pred_ * (1 - Yte)).sum(0)
        fn = ((1 - pred_) * Yte).sum(0)
        tn = ((1 - pred_) * (1 - Yte)).sum(0)
        fnr = np.where(tp + fn > 0, fn / np.maximum(tp + fn, 1), np.nan)
        fpr = np.where(fp + tn > 0, fp / np.maximum(fp + tn, 1), np.nan)
        return {"macro_fnr": round(float(np.nanmean(fnr)), 4), "macro_fpr": round(float(np.nanmean(fpr)), 4),
                "fnr_by_class": fnr, "fpr_by_class": fpr}

    m05 = metrics(pred, "0.5")
    mt = metrics(pred_t, "tuned")
    ap = [average_precision_score(Yte[:, k], Pte[:, k]) for k in range(K) if Yte[:, k].sum() > 0]
    auc = [roc_auc_score(Yte[:, k], Pte[:, k]) for k in range(K) if 0 < Yte[:, k].sum() < len(Yte)]
    # ECE top-label
    conf, arg = Pte.max(1), Pte.argmax(1)
    correct = Yte[np.arange(len(Yte)), arg]
    bins = np.linspace(0, 1, 11)
    ece = sum(((conf > bins[b]) & (conf <= bins[b + 1])).mean() *
              abs(correct[(conf > bins[b]) & (conf <= bins[b + 1])].mean() - conf[(conf > bins[b]) & (conf <= bins[b + 1])].mean())
              for b in range(10) if ((conf > bins[b]) & (conf <= bins[b + 1])).sum() > 0)
    support = Yte.sum(0)
    p_tr = Ytr.mean(0)
    p_te = Yte.mean(0)
    res = {
        "n_train_clips": int(len(Xtr)), "n_val_clips": int(len(Xva)), "n_test_clips": int(len(Xte)),
        "n_classes": int(K), "test_mean_labels_per_clip": round(float(Yte.sum(1).mean()), 3),
        "test_ge2_label_frac": round(float((Yte.sum(1) >= 2).mean()), 4),
        "train_mean_labels_per_clip": round(float(Ytr.sum(1).mean()), 3),
        "prior_tv_train_test": round(float(0.5 * np.abs(p_te - p_tr).sum()), 4),
        "macro_f1_at_0.5": round(float(f1_05), 4), "micro_f1_at_0.5": round(float(f1_micro), 4),
        "macro_f1_val_tuned": round(float(f1_tuned), 4), "micro_f1_val_tuned": round(float(f1_tuned_micro), 4),
        "macro_pr_auc": round(float(np.mean(ap)), 4), "macro_roc_auc": round(float(np.mean(auc)), 4),
        "macro_fnr_at_0.5": m05["macro_fnr"], "macro_fpr_at_0.5": m05["macro_fpr"],
        "macro_fnr_val_tuned": mt["macro_fnr"], "macro_fpr_val_tuned": mt["macro_fpr"],
        "ece_toplabel": round(float(ece), 4),
        "thresholds_val_tuned": {c: round(float(thr[i]), 3) for i, c in enumerate(cls)},
        "per_class": {c: {"support": int(support[i]),
                          "ap": round(float(average_precision_score(Yte[:, i], Pte[:, i])), 3) if support[i] > 0 else None,
                          "fnr_0.5": None if np.isnan(m05["fnr_by_class"][i]) else round(float(m05["fnr_by_class"][i]), 3),
                          "fnr_tuned": None if np.isnan(mt["fnr_by_class"][i]) else round(float(mt["fnr_by_class"][i]), 3),
                          "fpr_tuned": None if np.isnan(mt["fpr_by_class"][i]) else round(float(mt["fpr_by_class"][i]), 3)}
                      for i, c in enumerate(cls)},
    }
    with open(os.path.join(ROOT, "outputs", "e1a_per.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_class", "thresholds_val_tuned")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
