"""E1b: full PER baselines — focal train (11 shards, 132 classes) -> soundscape test, 2 backbones, 5 seeds.

Author: Fengrui Dong

- BirdNET: up to 6 clips/recording (1024-d); also BirdNET on the 1-clip subset (#0) for a matched backbone comparison
- Perch: 1 clip/recording (1536-d)
- metrics: macro/micro F1 (0.5 and val-tuned per-class thresholds), macro PR-AUC, macro ROC-AUC, macro FNR/FPR, ECE
- domain-internal sanity on PER test (70/15/15 by clip)
- zero-shot baselines: BirdNET / Perch label logits restricted to mapped PER classes
Writes outputs/e1b_baselines.json and outputs/e1b_report.md
"""
import json
import os
import re

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
SEEDS = [0, 1, 2, 3, 4]


def classes():
    txt = open(os.path.join(ROOT, "data", "birdset_classes.py"), encoding="utf-8").read()
    m = re.search(r"^BIRD_NAMES_AMAZON_BASIN\s*=\s*\[", txt, re.M)
    s = m.end()
    e = txt.find("]", s)
    return [x.strip().strip("'\"") for x in txt[s:e].split(",") if x.strip()]


def train_mlp(Xtr, Ytr, seed=0, epochs=20, hidden=256, lr=1e-3, dropout=0.2):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xn = (Xtr - mu) / sd
    K = Ytr.shape[1]
    model = nn.Sequential(nn.Linear(Xn.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, K))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xt, Yt = torch.from_numpy(Xn.astype(np.float32)), torch.from_numpy(Ytr.astype(np.float32))
    bs, n = 256, len(Xt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            lossf(model(Xt[idx]), Yt[idx]).backward()
            opt.step()
    model.eval()
    return model, mu, sd


def predict(model, mu, sd, X):
    Xn = (X - mu) / sd
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(Xn.astype(np.float32)))).numpy()


def eval_metrics(P, Y, thr=None):
    K = Y.shape[1]
    t = 0.5 if thr is None else thr[None, :]
    pred = (P >= t).astype(int)
    f1m = f1_score(Y, pred, average="macro", zero_division=0)
    f1mi = f1_score(Y, pred, average="micro", zero_division=0)
    tp = (pred * Y).sum(0)
    fp = (pred * (1 - Y)).sum(0)
    fn = ((1 - pred) * Y).sum(0)
    tn = ((1 - pred) * (1 - Y)).sum(0)
    fnr = np.where(tp + fn > 0, fn / np.maximum(tp + fn, 1), np.nan)
    fpr = np.where(fp + tn > 0, fp / np.maximum(fp + tn, 1), np.nan)
    ap = [average_precision_score(Y[:, k], P[:, k]) for k in range(K) if Y[:, k].sum() > 0]
    auc = [roc_auc_score(Y[:, k], P[:, k]) for k in range(K) if 0 < Y[:, k].sum() < len(Y)]
    conf, arg = P.max(1), P.argmax(1)
    correct = Y[np.arange(len(Y)), arg]
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for b in range(10):
        m = (conf > bins[b]) & (conf <= bins[b + 1])
        if m.sum() > 0:
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {"macro_f1": round(float(f1m), 4), "micro_f1": round(float(f1mi), 4),
            "macro_pr_auc": round(float(np.mean(ap)), 4), "macro_roc_auc": round(float(np.mean(auc)), 4),
            "macro_fnr": round(float(np.nanmean(fnr)), 4), "macro_fpr": round(float(np.nanmean(fpr)), 4),
            "ece_toplabel": round(float(ece), 4), "macro_recall": round(float(1 - np.nanmean(fnr)), 4)}


def tune_thresholds(Pva, Yva):
    K = Yva.shape[1]
    grid = np.linspace(0.01, 0.9, 90)
    thr = np.full(K, 0.5)
    for k in range(K):
        if Yva[:, k].sum() == 0:
            continue
        best, bt = -1.0, 0.5
        for t in grid:
            f = f1_score(Yva[:, k], (Pva[:, k] >= t).astype(int), zero_division=0)
            if f > best:
                best, bt = f, t
        thr[k] = bt
    return thr


def run_backbone(tag, X, Y, files, Xte, Yte, res):
    rec = np.array([str(f).split("#")[0] for f in files])
    rng = np.random.RandomState(0)
    urec = np.unique(rec)
    val_rec = set(rng.choice(urec, size=max(1, int(0.1 * len(urec))), replace=False))
    is_val = np.array([r in val_rec for r in rec])
    Xtr, Ytr = X[~is_val], Y[~is_val]
    Xva, Yva = X[is_val], Y[is_val]
    out = {"n_train_clips": int(len(Xtr)), "n_val_clips": int(len(Xva)), "n_test_clips": int(len(Xte)),
           "n_classes_train": int((Ytr.sum(0) > 0).sum()), "seeds": {}}
    for seed in SEEDS:
        model, mu, sd = train_mlp(Xtr, Ytr, seed=seed)
        Pva = predict(model, mu, sd, Xva)
        Pte = predict(model, mu, sd, Xte)
        thr = tune_thresholds(Pva, Yva)
        m05 = eval_metrics(Pte, Yte)
        mt = eval_metrics(Pte, Yte, thr)
        out["seeds"][seed] = {"at_0.5": m05, "val_tuned": mt}
        print(f"[{tag}] seed {seed}: macro-F1 0.5={m05['macro_f1']} tuned={mt['macro_f1']} PR-AUC={m05['macro_pr_auc']} FNR={m05['macro_fnr']}", flush=True)
    for key in ["macro_f1", "micro_f1", "macro_pr_auc", "macro_roc_auc", "macro_fnr", "macro_fpr", "ece_toplabel"]:
        for mode in ["at_0.5", "val_tuned"]:
            v = [out["seeds"][s][mode][key] for s in SEEDS]
            out.setdefault(f"{mode}_{key}_mean", round(float(np.mean(v)), 4))
            out.setdefault(f"{mode}_{key}_std", round(float(np.std(v)), 4))
    res[tag] = out


def zero_shot(tag, logits, Yte, mapped_idx, res):
    ok = np.array([m is not None for m in mapped_idx])
    if logits.shape[1] == len(mapped_idx):
        # logits already restricted to PER classes (NaN on unmapped ones)
        sub = logits[:, ok].astype(np.float32)
    else:
        cols = [m for m in mapped_idx if m is not None]
        sub = logits[:, cols].astype(np.float32)
    sub = np.where(np.isnan(sub), -1e9, sub)
    pred = sub.argmax(1)
    # ground truth restricted to mapped classes
    Ysub = Yte[:, ok]
    ytrue = Ysub.argmax(1)
    has = Ysub.sum(1) > 0
    acc = float((pred[has] == ytrue[has]).mean())
    # multi-label metrics on mapped classes using softmax as score
    z = sub - sub.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    f1m = f1_score(Ysub, (p >= 0.5).astype(int), average="macro", zero_division=0)
    ap = [average_precision_score(Ysub[:, k], p[:, k]) for k in range(Ysub.shape[1]) if Ysub[:, k].sum() > 0]
    res[tag] = {"n_mapped_classes": int(ok.sum()), "n_test_clips_with_mapped_pos": int(has.sum()),
                "argmax_acc_on_mapped": round(acc, 4), "macro_f1_at_0.5": round(float(f1m), 4),
                "macro_pr_auc": round(float(np.mean(ap)), 4)}


def main():
    cls = classes()
    K = len(cls)
    lm = json.load(open(os.path.join(OUT, "e1b_label_map.json"), encoding="utf-8"))
    te_bn = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
    te_pc = np.load(os.path.join(OUT, "e1b_test_perch.npz"), allow_pickle=True)
    Yte = te_bn["y"].astype(np.float32)
    Xte_bn = te_bn["emb"].astype(np.float32)
    # Perch parts are stored in shard order: reorder to the BirdNET/BirdSet test order
    files_bn = [str(f) for f in te_bn["files"]]
    idx_pc = {str(f): i for i, f in enumerate(te_pc["files"])}
    order = np.array([idx_pc[f] for f in files_bn])
    assert np.array_equal(te_pc["y"][order], Yte), "Perch test labels do not match BirdNET test order"
    Xte_pc = te_pc["emb"][order].astype(np.float32)
    Lte_pc = te_pc["logits"][order].astype(np.float32)

    res = {"n_classes": K, "n_test_clips": int(len(Yte)),
           "test_mean_labels_per_clip": round(float(Yte.sum(1).mean()), 3),
           "test_ge2_label_frac": round(float((Yte.sum(1) >= 2).mean()), 4),
           "prior_tv_focal_test": None}

    # ---- zero-shot baselines ----
    zero_shot("zeroshot_birdnet", te_bn["logits"], Yte, lm["bn_idx"], res)
    zero_shot("zeroshot_perch", Lte_pc, Yte, lm["pc_idx"], res)

    # ---- BirdNET full ----
    tr = np.load(os.path.join(OUT, "e1b_train_birdnet.npz"), allow_pickle=True)
    X, Y, files = tr["emb"].astype(np.float32), tr["y"].astype(np.float32), tr["files"]
    res["prior_tv_focal_test"] = round(float(0.5 * np.abs(Y.mean(0) / Y.mean(0).sum() - Yte.mean(0) / Yte.mean(0).sum()).sum()), 4)
    run_backbone("birdnet_6clip", X, Y, files, Xte_bn, Yte, res)

    # ---- BirdNET 1-clip subset (matched with Perch) ----
    m0 = np.array([str(f).endswith("#0") for f in files])
    run_backbone("birdnet_1clip", X[m0], Y[m0], files[m0], Xte_bn, Yte, res)

    # ---- Perch 1-clip ----
    trp = np.load(os.path.join(OUT, "e1b_train_perch.npz"), allow_pickle=True)
    Xp, Yp, filesp = trp["emb"].astype(np.float32), trp["y"].astype(np.float32), trp["files"]
    run_backbone("perch_1clip", Xp, Yp, filesp, Xte_pc, Yte, res)

    # ---- domain-internal sanity: PER test 70/15/15 (soundscape -> soundscape) ----
    rng = np.random.RandomState(0)
    n = len(Yte)
    idx = rng.permutation(n)
    ntr, nva = int(0.7 * n), int(0.15 * n)
    itr, iva, ite = idx[:ntr], idx[ntr:ntr + nva], idx[ntr + nva:]
    sanity = {}
    for tag, Xt in [("birdnet", Xte_bn), ("perch", Xte_pc)]:
        model, mu, sd = train_mlp(Xt[itr], Yte[itr], seed=0)
        Pva = predict(model, mu, sd, Xt[iva])
        Pte = predict(model, mu, sd, Xt[ite])
        thr = tune_thresholds(Pva, Yte[iva])
        m05 = eval_metrics(Pte, Yte[ite])
        mt = eval_metrics(Pte, Yte[ite], thr)
        sanity[tag] = {"at_0.5": m05, "val_tuned": mt}
        print(f"[sanity {tag}] macro-F1 0.5={m05['macro_f1']} tuned={mt['macro_f1']} PR-AUC={m05['macro_pr_auc']}", flush=True)
    res["sanity_soundscape"] = sanity

    with open(os.path.join(OUT, "e1b_baselines.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    lines = ["# E1b PER 全量基线（focal 11 分片 / 132 类 → soundscape test）", "",
             f"- 训练片段（BirdNET 6 片段/录音）{res['birdnet_6clip']['n_train_clips']}，测试 {res['n_test_clips']}（均值 {res['test_mean_labels_per_clip']} 标签/片段，≥2 标签 {res['test_ge2_label_frac']}）；先验 TV(focal vs test) {res['prior_tv_focal_test']}。", ""]
    lines.append("| 设置 | macro-F1 (0.5) | macro-F1 (调优) | micro-F1 (调优) | macro PR-AUC | ROC-AUC | macro FNR (0.5) | ECE |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tag in ["birdnet_6clip", "birdnet_1clip", "perch_1clip"]:
        r = res[tag]
        lines.append(f"| {tag} | {r['at_0.5_macro_f1_mean']}±{r['at_0.5_macro_f1_std']} | {r['val_tuned_macro_f1_mean']}±{r['val_tuned_macro_f1_std']} | "
                     f"{r['val_tuned_micro_f1_mean']} | {r['at_0.5_macro_pr_auc_mean']} | {r['at_0.5_macro_roc_auc_mean']} | "
                     f"{r['at_0.5_macro_fnr_mean']} | {r['at_0.5_ece_toplabel_mean']} |")
    lines.append("")
    lines.append("## 域内 sanity（PER test 70/15/15）")
    lines.append("")
    for tag, r in res["sanity_soundscape"].items():
        lines.append(f"- {tag}: macro-F1 0.5 {r['at_0.5']['macro_f1']} / 调优 {r['val_tuned']['macro_f1']}；PR-AUC {r['at_0.5']['macro_pr_auc']}")
    lines.append("")
    lines.append("## 零样本基线")
    lines.append("")
    for tag in ["zeroshot_birdnet", "zeroshot_perch"]:
        r = res[tag]
        lines.append(f"- {tag}: 映射类 {r['n_mapped_classes']}/132；argmax 准确率（映射类）{r['argmax_acc_on_mapped']}；macro-F1@0.5 {r['macro_f1_at_0.5']}；PR-AUC {r['macro_pr_auc']}")
    lines.append("")
    with open(os.path.join(OUT, "e1b_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
