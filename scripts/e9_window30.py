"""E9 (item 12 partial): granularity check at 30 s windows (6 consecutive 5 s clips aggregated).

Author: Fengrui Dong

Each 30 s window aggregates six consecutive 5 s clips of the same recording: scores are the mean of
clip-level BirdNET zero-shot probabilities (raw sigmoid and within-clip softmax) and labels are the
union of clip labels. Windows with at least one positive label are used as the labelled target.
Prior estimation (BBSE with eps = 0.001), screening (raw 0.5, prior-corrected 0.5, PMT-BBSE) and
triage are compared with the 5 s clip-level results. Writes outputs/e9_window30.json / .md.
"""
import glob
import json
import os
import re

import numpy as np

from e9_common import OUT, DS, SCORES, sigmoid, load_logits, load_map
from e6_route1 import prior_metrics, screen_metrics, pmt_thresholds, logit, triage_curve, tune_thresholds

EPS = 0.001


def load_test_chunks(ds, mode):
    """Labelled + unlabelled test clips (all 5 s test clips)."""
    if ds == "PER":
        classes, lm = load_map("PER")
        K = len(classes)
        idx = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
        z = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
        F = [str(f) for f in z["files"]]
        tl = z["logits"]
        if tl.shape[1] == K:
            L = tl.astype(np.float32)
        else:
            L = np.full((len(F), K), np.nan, np.float32)
            for k, c in enumerate(idx):
                if c >= 0:
                    L[:, k] = tl[:, c]
        Y = z["y"].astype(np.float32)
    else:
        F, L, Y = [], [], []
        for tag in ["test", "unlab"]:
            for p in sorted(glob.glob(os.path.join(SCORES, f"{ds}_{tag}_{mode}_s*_c*.npz"))):
                z = np.load(p, allow_pickle=True)
                F.extend(str(f) for f in z["files"])
                L.append(z["logits"]); Y.append(z["y"])
        L = np.concatenate(L); Y = np.concatenate(Y)
        return F, L, Y
    # PER: append unlabelled chunks (already mapped to K classes)
    Fu, Lu, Yu = [], [], []
    for p in sorted(glob.glob(os.path.join(SCORES, f"PER_unlab_{mode}_s*_c*.npz"))):
        z = np.load(p, allow_pickle=True)
        Fu.extend(str(f) for f in z["files"])
        Lu.append(z["logits"]); Yu.append(z["y"])
    if Fu:
        F = F + Fu
        L = np.vstack([L, np.concatenate(Lu)])
        Y = np.vstack([Y, np.concatenate(Yu)])
    return F, L, Y


def main():
    res = {"eps": EPS, "cells": {}}
    for ds in DS:
        classes, lm = load_map(ds)
        K = len(classes)
        mask = np.array([(-1 if v is None else int(v)) >= 0 for v in lm["bn_idx"]], bool)
        # source (focal) scores via common loader
        d = load_logits(ds, "birdnet")
        Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, sigmoid(d["Ls"][:, mask])).astype(np.float64)
        Ys = d["Ys"][:, mask].astype(np.float64)
        F, L, Y = load_test_chunks(ds, "birdnet")
        Pt = np.where(np.isnan(L[:, mask]), 0.0, sigmoid(L[:, mask])).astype(np.float64)
        Yt = Y[:, mask].astype(np.float64)
        # group into 30 s windows
        groups = {}
        for i, f in enumerate(F):
            m = re.search(r"_(\d+)_(\d+)\.ogg$", f)
            if not m:
                continue
            start = int(m.group(1))
            prefix = f[:m.start()]
            key = (prefix, start // 30)
            groups.setdefault(key, []).append(i)
        Pw, Yw, n_clips = [], [], []
        for key, idxs in groups.items():
            if len(idxs) < 6:
                continue
            y = Yt[idxs].max(0)
            if y.sum() == 0:
                continue
            Pw.append(Pt[idxs].mean(0))
            Yw.append(y)
            n_clips.append(len(idxs))
        Pw = np.array(Pw); Yw = np.array(Yw)
        qt = Yw.mean(0)
        ps = Ys.mean(0)
        q = np.zeros(Pw.shape[1])
        for k in range(Pw.shape[1]):
            m1 = Ys[:, k] > 0.5
            if m1.sum() == 0 or (~m1).sum() == 0:
                q[k] = ps[k]; continue
            mu1 = Ps[m1, k].mean(); mu0 = Ps[~m1, k].mean(); m = Pw[:, k].mean()
            sep = mu1 - mu0
            q[k] = ps[k] if sep < 0.05 else (m - mu0) / sep
        q = np.clip(q, EPS, 1 - EPS)
        one = np.ones(Pw.shape[1], bool)
        Pc = sigmoid(logit(Pw) + (logit(q) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :])
        rules = {
            "raw_0.5": screen_metrics(Pw, Yw, np.full(Pw.shape[1], 0.5), one),
            "prior_corrected_0.5": screen_metrics(Pc, Yw, np.full(Pw.shape[1], 0.5), one),
            "pmt_bbse": screen_metrics(Pw, Yw, pmt_thresholds(Pw, q), one),
            "oracle_target_tuned": screen_metrics(Pw, Yw, tune_thresholds(Pw, Yw), one),
        }
        rec = {
            "n_windows": int(len(Pw)), "K": int(mask.sum()),
            "labels_per_window": round(float(Yw.sum(1).mean()), 3),
            "true_mass": round(float(qt.sum()), 3),
            "bbse": prior_metrics(q, qt),
            "source_prior": prior_metrics(np.clip(ps, EPS, 1 - EPS), qt),
            "rules": rules,
            "triage": triage_curve(Pc, Yw, one, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
        }
        res["cells"][ds] = rec
        print(f"[{ds}] 30s windows {len(Pw)} labels/win {rec['labels_per_window']} | BBSE r {rec['bbse']['pearson']} TV {rec['bbse']['tv_norm']} mass {rec['bbse']['sum_q']} "
              f"| raw {rules['raw_0.5']['macro_f1']} pc {rules['prior_corrected_0.5']['macro_f1']} pmt {rules['pmt_bbse']['macro_f1']} oracle {rules['oracle_target_tuned']['macro_f1']}", flush=True)
    with open(os.path.join(OUT, "e9_window30.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    L = ["# E9 粒度检查：30 s 窗口（6×5 s 聚合，BirdNET，ε=0.001）", "",
         "| 数据集 | 窗口数 | 标签/窗口 | BBSE r | BBSE TV | BBSE 总量（真值） | raw macro-F1 | 先验校正 macro-F1 | PMT-BBSE macro-F1 | oracle macro-F1 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DS:
        c = res["cells"][ds]
        r = c["rules"]
        L.append(f"| {ds} | {c['n_windows']} | {c['labels_per_window']} | {c['bbse']['pearson']} | {c['bbse']['tv_norm']} | "
                 f"{c['bbse']['sum_q']} ({c['true_mass']}) | {r['raw_0.5']['macro_f1']} | {r['prior_corrected_0.5']['macro_f1']} | "
                 f"{r['pmt_bbse']['macro_f1']} | {r['oracle_target_tuned']['macro_f1']} |")
    with open(os.path.join(OUT, "e9_window30.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e9_window30.json/.md", flush=True)


if __name__ == "__main__":
    main()
