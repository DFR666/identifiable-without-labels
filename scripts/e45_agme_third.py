"""E45: boundary check of AGME on the third family (BirdMAE-XCL): ACC threshold assumption.

BirdMAE-XCL is a 9,736-way softmax classifier, so clip-softmax probabilities are O(1/K) and
never exceed 0.5; ACC at a fixed threshold 0.5 then collapses.  This script compares three
ACC variants inside AGME on the three BirdMAE cells (CEB, WUS, Kenya):
  acc_cs   : ACC on clip-softmax at threshold 0.5 (the AGME definition)
  acc_sig  : ACC on the sigmoid view at threshold 0.5
  acc_q999 : ACC on clip-softmax at the 99.9th percentile threshold of the target scores
"""
import json
import os

import numpy as np
import pandas as pd

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics
from e20_wus_scores import labels_for_file
from e29_agme import agme


def acc_at(Psc, Ys, Pt, thr):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    tpr = np.array([Psc[Ys[:, k] > 0.5, k].mean() if (Ys[:, k] > 0.5).any() else 0.0 for k in range(K)])
    fpr = np.array([Psc[Ys[:, k] < 0.5, k].mean() if (Ys[:, k] < 0.5).any() else 0.0 for k in range(K)])
    r = (Pt >= thr).mean(0)
    return np.clip(np.where((tpr - fpr) > 0.05, (r - fpr) / np.maximum(tpr - fpr, 1e-9), ps), 1e-3, 1 - 1e-3)


def run(Ls, Lt, Ys, Yt, label):
    Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
    Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
    ms, mc = Pts.mean(0), Ptc.mean(0)
    qt = Yt.mean(0)
    r = lambda v: round(float(prior_metrics(v, qt)["pearson"]), 3)
    out = {"mean_sig": r(ms), "mean_cs": r(mc)}
    for nm, acc in [("acc_sig", acc_at(Pss, Ys, Pts, 0.5)),
                    ("acc_cs", acc_at(Psc, Ys, Ptc, 0.5)),
                    ("acc_q999", acc_at(Psc, Ys, Ptc, float(np.quantile(Ptc, 0.999))))]:
        qa, g, _ = agme({"acc_cs": acc}, ms, mc, acc)
        out[nm] = {"acc_r": r(acc), "agme_r": r(qa), "gated": bool(g)}
    print(label, json.dumps(out), flush=True)
    return out


def main():
    res = {}
    z = np.load(os.path.join(OUT, "e42_ceb_birdmae.npz"), allow_pickle=True)
    res["CEB"] = run(z["bm_s"].astype(float), z["bm_t"].astype(float), z["Ys"].astype(float), z["Yt"].astype(float), "CEB")

    z = np.load(os.path.join(OUT, "e42_wus_birdmae.npz"), allow_pickle=True)
    files = [str(f) for f in z["files"]]; counts = z["counts"]; X = z["logits"].astype(float)
    codes = [str(c) for c in z["species"]]
    ann = pd.read_csv(os.path.join(os.path.dirname(OUT), "data", "wus", "annotations.csv"))
    Y = np.vstack([labels_for_file(ann, f, codes)[:int(c)] for f, c in zip(files, counts)])
    hour = np.array([int(f.split("_")[3][:2]) for f in files]); morn = hour < 12
    rm = np.concatenate([np.arange(sum(counts[:i]), sum(counts[:i + 1])) for i, m in enumerate(morn) if m])
    re = np.concatenate([np.arange(sum(counts[:i]), sum(counts[:i + 1])) for i, m in enumerate(morn) if not m])
    Ys, Yt = Y[rm], Y[re]; keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
    res["WUS"] = run(X[rm][:, keep], X[re][:, keep], Ys[:, keep], Yt[:, keep], "WUS")

    z = np.load(os.path.join(OUT, "e42_kenya_birdmae.npz"), allow_pickle=True)
    z34 = np.load(os.path.join(OUT, "e34_kenya_scores.npz"), allow_pickle=True)
    c34 = [str(c) for c in z34["codes"]]; kept = [str(c) for c in z["species"]]
    Y = z34["Ys"].astype(float)[:, [c34.index(c) for c in kept]]
    X = z["logits"].astype(float); cut = int(sum(z["counts"][:15]))
    Ys, Yt = Y[:cut], Y[cut:]; keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
    res["Kenya"] = run(X[:cut][:, keep], X[cut:][:, keep], Ys[:, keep], Yt[:, keep], "Kenya")
    with open(os.path.join(OUT, "e45_agme_third.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
