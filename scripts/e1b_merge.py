"""E1b: merge embedding parts into outputs/e1b_train_birdnet.npz and outputs/e1b_train_perch.npz.

Author: Fengrui Dong
"""
import glob
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
PARTS = os.path.join(OUT, "e1b_parts")


def merge(mode):
    files = sorted(glob.glob(os.path.join(PARTS, f"{mode}_s*_c*.npz")))
    if not files:
        print(mode, "no parts")
        return
    E, Y, F = [], [], []
    for p in files:
        z = np.load(p, allow_pickle=True)
        E.append(z["emb"])
        Y.append(z["y"])
        F.append(z["files"])
    E = np.concatenate(E)
    Y = np.concatenate(Y)
    F = np.concatenate(F)
    _, keep = np.unique(F, return_index=True)
    keep = np.sort(keep)
    E, Y, F = E[keep], Y[keep], F[keep]
    out = os.path.join(OUT, f"e1b_train_{mode}.npz")
    np.savez_compressed(out, emb=E.astype(np.float32), y=Y.astype(np.float32), files=F)
    print(mode, "merged", E.shape, "from", len(files), "parts; classes with pos", int((Y.sum(0) > 0).sum()))


def merge_test_perch():
    parts = sorted(glob.glob(os.path.join(PARTS, "test_perch_s*.npz")))
    if not parts:
        print("test_perch no parts")
        return
    E, L, F = [], [], []
    for p in parts:
        z = np.load(p, allow_pickle=True)
        E.append(z["emb"])
        L.append(z["logits"])
        F.append(z["files"])
    E, L, F = np.concatenate(E), np.concatenate(L), np.concatenate(F)
    te = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
    ref = [str(f) for f in te["files"]]
    idx = {f: i for i, f in enumerate(ref)}
    order = np.array([idx[str(f)] for f in F])
    Y = te["y"][order]
    np.savez_compressed(os.path.join(OUT, "e1b_test_perch.npz"),
                        emb=E.astype(np.float32), logits=L.astype(np.float32), files=F, y=Y)
    print("test_perch merged", E.shape, "from", len(parts), "parts")


if __name__ == "__main__":
    merge("birdnet")
    merge("perch")
    merge_test_perch()
