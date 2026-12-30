"""E1b: embeddings for all PER train recordings (11 shards, 132 classes) + Perch embeddings for PER test clips.

Author: Fengrui Dong

Modes:
  birdnet    : PER train, up to 6 clips of 5 s per recording, BirdNET penultimate 1024-d (mean of 3 s windows)
  perch      : PER train, first N clips of 5 s per recording (default 1), Perch embedding 1536-d (mean of 5 s windows)
  test_perch : PER test 5 s clips, Perch embedding 1536-d + label logits subset for the 132 PER classes
Options: --shard i/n  --clips N
Writes outputs/e1b_parts/<mode>_s<shard>_c<chunk>.npz (resumable).
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from embed_lib import Embedder, load_audio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER = os.path.join(ROOT, "data", "per")
PARTS = os.path.join(ROOT, "outputs", "e1b_parts")
os.makedirs(PARTS, exist_ok=True)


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
    import re
    txt = open(os.path.join(ROOT, "data", "birdset_classes.py"), encoding="utf-8").read()
    m = re.search(r"^BIRD_NAMES_AMAZON_BASIN\s*=\s*\[", txt, re.M)
    s = m.end()
    e = txt.find("]", s)
    return [x.strip().strip("'\"") for x in txt[s:e].split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["birdnet", "perch", "test_perch"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--clips", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=250)
    args = ap.parse_args()
    si, sn = [int(x) for x in args.shard.split("/")]
    cls = classes()
    c2i = {c: i for i, c in enumerate(cls)}
    K = len(cls)

    if args.mode == "test_perch":
        lm = json.load(open(os.path.join(ROOT, "outputs", "e1b_label_map.json"), encoding="utf-8"))
        pc_idx = [(-1 if v is None else int(v)) for v in lm["pc_idx"]]
        te = np.load(os.path.join(ROOT, "outputs", "e1a_test_emb.npz"), allow_pickle=True)
        files = [str(f) for f in te["files"]]
        files = [f for i, f in enumerate(files) if i % sn == si]
        emb = Embedder(birdnet=False, perch=True)
        t0 = time.time()
        E, L, F = [], [], []
        for i, f in enumerate(files):
            y32 = load_audio(os.path.join(PER, "test5s", f), 32000)
            if len(y32) < 160000:
                y32 = np.pad(y32, (0, 160000 - len(y32)))
            e, l, _ = emb.perch(y32[:160000])
            E.append(e.mean(0))
            lv = np.full(K, np.nan, dtype=np.float32)
            for k, idx in enumerate(pc_idx):
                if idx >= 0:
                    lv[k] = l.mean(0)[idx]
            L.append(lv)
            F.append(f)
            if (i + 1) % 2000 == 0:
                print("test_perch", i + 1, f"t={time.time() - t0:.0f}s", flush=True)
        outn = "test_perch.npz" if sn == 1 else f"test_perch_s{si}.npz"
        np.savez_compressed(os.path.join(PARTS, outn),
                            emb=np.stack(E).astype(np.float32), logits=np.stack(L).astype(np.float32),
                            files=np.array(F))
        print("test_perch saved", len(E), outn, flush=True)
        return

    meta = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", "PER_metadata_train.parquet")).reset_index()
    meta["labs"] = meta["ebird_code_multilabel"].map(to_list)
    base2row = {os.path.basename(r["filepath"]): r for _, r in meta.iterrows()}
    files = sorted(f for f in glob.glob(os.path.join(PER, "train", "*.ogg")) if os.path.basename(f) in base2row)
    # resume: skip recordings already present in existing parts of this mode
    done = set()
    for p in glob.glob(os.path.join(PARTS, f"{args.mode}_s*_c*.npz")):
        z = np.load(p, allow_pickle=True)
        for f in z["files"]:
            done.add(str(f).split("#")[0])
    if done:
        print(f"resume: {len(done)} recordings already embedded", flush=True)
    files = [f for f in files if os.path.basename(f) not in done]
    files = [f for i, f in enumerate(files) if i % sn == si]
    n_clips = args.clips if args.clips is not None else (6 if args.mode == "birdnet" else 1)
    print(f"mode={args.mode} shard={si}/{sn} files={len(files)} clips={n_clips}", flush=True)
    emb = Embedder(birdnet=(args.mode == "birdnet"), perch=(args.mode == "perch"))
    sr = 48000 if args.mode == "birdnet" else 32000
    seg_len = 240000 if args.mode == "birdnet" else 160000
    t0 = time.time()
    chunk_E, chunk_Y, chunk_F = [], [], []
    import re
    ci = 0
    for p in glob.glob(os.path.join(PARTS, f"{args.mode}_s{si}_c*.npz")):
        m = re.search(r"_c(\d+)\.npz$", p)
        if m:
            ci = max(ci, int(m.group(1)) + 1)
    for i, f in enumerate(files):
        r = base2row[os.path.basename(f)]
        y = np.zeros(K, dtype=np.float32)
        for c in r["labs"]:
            if c in c2i:
                y[c2i[c]] = 1
        y_audio = load_audio(f, sr)
        n = min(n_clips, max(1, len(y_audio) // seg_len))
        for k in range(n):
            seg = y_audio[k * seg_len:(k + 1) * seg_len]
            if len(seg) < seg_len:
                seg = np.pad(seg, (0, seg_len - len(seg)))
            if args.mode == "birdnet":
                e, _, _ = emb.birdnet(seg)
            else:
                e, _, _ = emb.perch(seg)
            chunk_E.append(e.mean(0))
            chunk_Y.append(y)
            chunk_F.append(f"{os.path.basename(f)}#{k}")
        if len(chunk_F) >= 1500 or i == len(files) - 1:
            out = os.path.join(PARTS, f"{args.mode}_s{si}_c{ci:04d}.npz")
            np.savez_compressed(out, emb=np.stack(chunk_E).astype(np.float32), y=np.stack(chunk_Y),
                                files=np.array(chunk_F))
            print(f"[{args.mode} s{si}] files {i + 1}/{len(files)} clips_saved={len(chunk_F)} t={time.time() - t0:.0f}s",
                  flush=True)
            chunk_E, chunk_Y, chunk_F = [], [], []
            ci += 1
    print("done", flush=True)


if __name__ == "__main__":
    main()
