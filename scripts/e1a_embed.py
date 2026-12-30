"""E1a: BirdNET embeddings for PER test5s clips and PER train clips (5 s slices).

Outputs outputs/e1a_per.npz. Resumable (saves partial arrays per chunk).
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

from embed_lib import Embedder, load_audio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER = os.path.join(ROOT, "data", "per")
OUT = os.path.join(ROOT, "outputs", "e1a_per.npz")


def to_list(v):
    if isinstance(v, np.ndarray):
        return [str(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    if v is None:
        return []
    s = str(v).strip()
    if s in ("", "[]", "None", "nan"):
        return []
    if s.startswith("[") and s.endswith("]"):
        return [x.strip().strip("'\"") for x in s[1:-1].split(",") if x.strip()]
    return [s]


def classes():
    txt = open(os.path.join(ROOT, "data", "birdset_classes.py"), encoding="utf-8").read()
    m = re.search(r"^BIRD_NAMES_AMAZON_BASIN\s*=\s*\[", txt, re.M)
    s = m.end()
    e = txt.find("]", s)
    return [x.strip().strip("'\"") for x in txt[s:e].split(",") if x.strip()]


def embed_clip(emb, path, n_windows=None):
    y48 = load_audio(path, 48000)
    e, l, n = emb.birdnet(y48)
    return e.mean(axis=0), l.mean(axis=0), n


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    cls = classes()
    c2i = {c: i for i, c in enumerate(cls)}
    print("classes:", len(cls), flush=True)
    emb = Embedder(birdnet=True, perch=False)
    t0 = time.time()

    # ---- test 5s ----
    tmeta = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", "PER_metadata_test_5s.parquet")).reset_index()
    tmeta["labs"] = tmeta["ebird_code_multilabel"].map(to_list)
    tmeta = tmeta[tmeta["labs"].map(len) > 0].reset_index(drop=True)
    test_files = sorted(glob.glob(os.path.join(PER, "test5s", "*.ogg")))
    have = {os.path.basename(f) for f in test_files}
    tmeta = tmeta[tmeta["filepath"].isin(have)].reset_index(drop=True)
    print("test clips with labels & file:", len(tmeta), flush=True)

    if what in ("all", "test") and not os.path.exists(os.path.join(ROOT, "outputs", "e1a_test_emb.npz")):
        E, L, F, Y = [], [], [], []
        for i, r in tmeta.iterrows():
            e, l, n = embed_clip(emb, os.path.join(PER, "test5s", r["filepath"]))
            E.append(e)
            L.append(l)
            F.append(r["filepath"])
            y = np.zeros(len(cls), dtype=np.float32)
            for c in r["labs"]:
                if c in c2i:
                    y[c2i[c]] = 1
            Y.append(y)
            if (i + 1) % 2000 == 0:
                print("test", i + 1, f"t={time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(os.path.join(ROOT, "outputs", "e1a_test_emb.npz"),
                            emb=np.stack(E).astype(np.float32), logits=np.stack(L).astype(np.float32),
                            files=np.array(F), y=np.stack(Y))
        print("test saved", len(E), flush=True)

    # ---- train clips ----
    trmeta = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", "PER_metadata_train.parquet")).reset_index()
    trmeta["labs"] = trmeta["ebird_code_multilabel"].map(to_list)
    trmeta = trmeta[trmeta["labs"].map(len) > 0].reset_index(drop=True)
    tr_files = sorted(glob.glob(os.path.join(PER, "train", "*.ogg")))
    base2row = {os.path.basename(r["filepath"]): r for _, r in trmeta.iterrows()}
    tr_files = [f for f in tr_files if os.path.basename(f) in base2row]
    print("train files:", len(tr_files), flush=True)
    MAX_CLIPS = 6
    if what in ("all", "train") and not os.path.exists(os.path.join(ROOT, "outputs", "e1a_train_emb.npz")):
        E, Y, F = [], [], []
        for i, f in enumerate(tr_files):
            r = base2row[os.path.basename(f)]
            y = np.zeros(len(cls), dtype=np.float32)
            for c in r["labs"]:
                if c in c2i:
                    y[c2i[c]] = 1
            y48 = load_audio(f, 48000)
            n_clip = min(MAX_CLIPS, max(1, len(y48) // 240000))
            for k in range(n_clip):
                seg = y48[k * 240000:(k + 1) * 240000]
                if len(seg) < 240000:
                    seg = np.pad(seg, (0, 240000 - len(seg)))
                e, _, _ = emb.birdnet(seg)
                E.append(e.mean(axis=0))
                Y.append(y)
                F.append(f"{os.path.basename(f)}#{k}")
            if (i + 1) % 500 == 0:
                print("train", i + 1, f"clips={len(E)} t={time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(os.path.join(ROOT, "outputs", "e1a_train_emb.npz"),
                            emb=np.stack(E).astype(np.float32), y=np.stack(Y), files=np.array(F))
        print("train saved", len(E), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
