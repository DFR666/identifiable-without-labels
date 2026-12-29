"""E6: zero-shot scores and embeddings of BirdNET / Perch for the soundscape datasets
(NES / UHH / HSN) and their focal train recordings.

Author: Fengrui Dong

Usage:
  python e6_scores.py <DS> <split: test|train> <mode: birdnet|perch> [--shard i/n] [--chunk 1500]

Reads the first 5 s of every audio file, runs the frozen model, keeps the mean over 3 s windows
(BirdNET) / the single 5 s window (Perch). Logits are restricted to the dataset classes
(NaN on unmapped classes). Writes outputs/e6_scores/<DS>_<split>_<mode>_s<i>_c<j>.npz with
emb [N,D], logits [N,K], files [N], y [N,K]. Resumable via saved chunk files.
"""
import argparse
import glob
import json
import os
import time

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from embed_lib import Embedder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
SCORES = os.path.join(OUT, "e6_scores")
os.makedirs(SCORES, exist_ok=True)
META = os.path.join(ROOT, "data", "birdset_meta")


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


def read_first_seconds(path, sr_target, seconds=5.0):
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        n = int(round(seconds * sr))
        y = f.read(n, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
    return y.astype(np.float32)


def load_meta(ds, split, c2i, K, unlabeled_only=False):
    if split == "test":
        df = pd.read_parquet(os.path.join(META, f"{ds}_metadata_test_5s.parquet")).reset_index()
        df["labs"] = df["ebird_code_multilabel"].map(to_list)
        if unlabeled_only:
            df = df[df["labs"].map(len) == 0].reset_index(drop=True)
        else:
            df = df[df["labs"].map(len) > 0].reset_index(drop=True)
        audio_dir = os.path.join(ROOT, "data", "per", "test5s") if ds == "PER" else \
            os.path.join(ROOT, "data", "scapes", ds, "test5s")
        files = [os.path.join(audio_dir, str(f)) for f in df["filepath"]]
    else:
        df = pd.read_parquet(os.path.join(META, f"{ds}_metadata_train.parquet")).reset_index()
        df["labs"] = df["ebird_code_multilabel"].map(to_list)
        df = df[df["labs"].map(len) > 0].reset_index(drop=True)
        audio_dir = os.path.join(ROOT, "data", "scapes", ds, "train")
        files = [os.path.join(audio_dir, os.path.basename(str(f))) for f in df["filepath"]]
    keep = [i for i, f in enumerate(files) if os.path.exists(f)]
    files = [files[i] for i in keep]
    labs = [df["labs"].iloc[i] for i in keep]
    Y = np.zeros((len(files), K), dtype=np.float32)
    for i, ls in enumerate(labs):
        for c in ls:
            if c in c2i:
                Y[i, c2i[c]] = 1
    return files, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["PER", "NES", "UHH", "HSN"])
    ap.add_argument("split", choices=["test", "train"])
    ap.add_argument("mode", choices=["birdnet", "perch"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=1500)
    ap.add_argument("--unlabeled-only", action="store_true",
                    help="test split: score only clips without any species label (sensitivity analysis)")
    args = ap.parse_args()
    if args.unlabeled_only and args.split != "test":
        raise SystemExit("--unlabeled-only only valid for test split")
    tag = "unlab" if args.unlabeled_only else args.split
    si, sn = [int(x) for x in args.shard.split("/")]
    lm = json.load(open(os.path.join(OUT, "e6_label_map.json"), encoding="utf-8"))["datasets"][args.ds]
    cls = lm["classes"]
    c2i = {c: i for i, c in enumerate(cls)}
    K = len(cls)
    key = "bn_idx" if args.mode == "birdnet" else "pc_idx"
    idx = [(-1 if v is None else int(v)) for v in lm[key]]

    files, Y = load_meta(args.ds, args.split, c2i, K, unlabeled_only=args.unlabeled_only)
    print(f"{args.ds} {tag} {args.mode}: files {len(files)} K {K}", flush=True)
    done = set()
    for p in glob.glob(os.path.join(SCORES, f"{args.ds}_{tag}_{args.mode}_s*_c*.npz")):
        z = np.load(p, allow_pickle=True)
        done.update(str(f) for f in z["files"])
    sel = [i for i in range(len(files)) if i % sn == si and os.path.basename(files[i]) not in done]
    print(f"shard {si}/{sn}: todo {len(sel)} (already done {len(done)})", flush=True)
    if not sel:
        return

    emb = Embedder(birdnet=(args.mode == "birdnet"), perch=(args.mode == "perch"))
    sr = 48000 if args.mode == "birdnet" else 32000
    seg = 240000 if args.mode == "birdnet" else 160000
    import re
    ci = 0
    for p in glob.glob(os.path.join(SCORES, f"{args.ds}_{tag}_{args.mode}_s{si}_c*.npz")):
        m = re.search(r"_c(\d+)\.npz$", p)
        if m:
            ci = max(ci, int(m.group(1)) + 1)
    t0 = time.time()
    E, L, F, YY = [], [], [], []
    for j, i in enumerate(sel):
        y32 = read_first_seconds(files[i], sr, seconds=5.0)[:seg]
        if len(y32) < seg:
            y32 = np.pad(y32, (0, seg - len(y32)))
        if args.mode == "birdnet":
            e, l, _ = emb.birdnet(y32)
        else:
            e, l, _ = emb.perch(y32)
        lv = np.full(K, np.nan, dtype=np.float32)
        lm_ = l.mean(0)
        for k, c in enumerate(idx):
            if c >= 0:
                lv[k] = lm_[c]
        E.append(e.mean(0))
        L.append(lv)
        F.append(os.path.basename(files[i]))
        YY.append(Y[i])
        if len(F) >= args.chunk or j == len(sel) - 1:
            out = os.path.join(SCORES, f"{args.ds}_{tag}_{args.mode}_s{si}_c{ci:04d}.npz")
            np.savez_compressed(out, emb=np.stack(E).astype(np.float32),
                                logits=np.stack(L).astype(np.float32),
                                files=np.array(F), y=np.stack(YY).astype(np.float32))
            print(f"[{args.ds} {tag} {args.mode} s{si}] {j + 1}/{len(sel)} saved {len(F)} t={time.time() - t0:.0f}s",
                  flush=True)
            E, L, F, YY = [], [], [], []
            ci += 1
    print("done", flush=True)


if __name__ == "__main__":
    main()
