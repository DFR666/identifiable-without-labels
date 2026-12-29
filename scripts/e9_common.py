"""Shared loaders for the E9 revision analyses (logits of mapped classes per dataset and model).

Author: Fengrui Dong
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
SCORES = os.path.join(OUT, "e6_scores")
DS = ["PER", "NES", "UHH", "HSN"]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def load_map(ds):
    lm = json.load(open(os.path.join(OUT, "e6_label_map.json"), encoding="utf-8"))["datasets"][ds]
    return lm["classes"], lm


def _e6_parts(ds, tag, mode):
    ps = sorted(glob.glob(os.path.join(SCORES, f"{ds}_{tag}_{mode}_s*_c*.npz")))
    L, F, Y = [], [], []
    for p in ps:
        z = np.load(p, allow_pickle=True)
        L.append(z["logits"])
        Y.append(z["y"])
        F.extend(str(f) for f in z["files"])
    return F, np.concatenate(L), np.concatenate(Y)


def load_logits(ds, mode, split="test"):
    """Return dict with source/target logits (mapped classes, NaN on unmapped), labels, mask, K."""
    classes, lm = load_map(ds)
    K = len(classes)
    key = "bn_idx" if mode == "birdnet" else "pc_idx"
    idx = [(-1 if v is None else int(v)) for v in lm[key]]
    mask = np.array([c >= 0 for c in idx], bool)
    if ds == "PER":
        parts = sorted(glob.glob(os.path.join(OUT, "e2b_zs_parts", f"zs_{mode}_s*.npz")))
        L, F = [], []
        for p in parts:
            z = np.load(p, allow_pickle=True)
            L.append(z["logits"])
            F.extend(str(f) for f in z["files"])
        Ls_all = np.concatenate(L)
        trp = np.load(os.path.join(OUT, "e1b_train_perch.npz"), allow_pickle=True)
        rec_p = np.array([str(f).split("#")[0] for f in trp["files"]])
        o = np.array([{f: i for i, f in enumerate(F)}[f] for f in rec_p])
        Ls, Ys = Ls_all[o], trp["y"].astype(np.float32)
        te = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
        Yt = te["y"].astype(np.float32)
        if mode == "birdnet":
            tl = te["logits"]
            if tl.shape[1] == K:
                # compact score table: logits already mapped to the K classes (NaN on unmapped)
                Lt = tl.astype(np.float32)
            else:
                Lt = np.full((len(Yt), K), np.nan, np.float32)
                for k, c in enumerate(idx):
                    if c >= 0:
                        Lt[:, k] = tl[:, c]
        else:
            tp = np.load(os.path.join(OUT, "e1b_test_perch.npz"), allow_pickle=True)
            ft = np.array([str(f) for f in te["files"]])
            o = np.array([{str(f): i for i, f in enumerate(tp["files"])}[f] for f in ft])
            Lt = tp["logits"][o].astype(np.float32)
            assert np.array_equal(tp["y"][o], Yt)
    else:
        _, Ls, Ys = _e6_parts(ds, "train", mode)
        _, Lt, Yt = _e6_parts(ds, "test", mode)
        if split == "all":
            _, Lu, Yu = _e6_parts(ds, "unlab", mode)
            Lt = np.vstack([Lt, Lu])
            Yt = np.vstack([Yt, Yu])
    return {"Ls": Ls.astype(np.float32), "Ys": Ys.astype(np.float32),
            "Lt": Lt.astype(np.float32), "Yt": Yt.astype(np.float32),
            "mask": mask, "K": K, "classes": classes}


def load_unlab(ds, mode):
    if ds == "PER":
        return None
    return _e6_parts(ds, "unlab", mode)
