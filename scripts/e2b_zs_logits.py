"""E2b (zero-shot score variant): zero-shot logits of BirdNET / Perch on the first 5 s clip of every PER train recording.

Author: Fengrui Dong

Used to compare the focal-trained head (e2b_per_shift.py) with the frozen model's zero-shot scores
under the same focal -> soundscape shift. Saves outputs/e2b_zs_parts/zs_<mode>_s<shard>.npz
(logits restricted to the 132 PER classes, NaN on unmapped classes).
"""
import argparse
import json
import os
import time

import numpy as np
import librosa
import soundfile as sf

from embed_lib import Embedder, load_audio


def read_first_seconds(path, sr_target, seconds=5.0):
    """Read only the first `seconds` of a recording (avoids decoding long files)."""
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        n = int(round(seconds * sr))
        y = f.read(n, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
    return y.astype(np.float32)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
PARTS = os.path.join(OUT, "e2b_zs_parts")
os.makedirs(PARTS, exist_ok=True)
PER = os.path.join(ROOT, "data", "per")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["birdnet", "perch"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=1500)
    args = ap.parse_args()
    si, sn = [int(x) for x in args.shard.split("/")]
    lm = json.load(open(os.path.join(OUT, "e1b_label_map.json"), encoding="utf-8"))
    key = "bn_idx" if args.mode == "birdnet" else "pc_idx"
    idx = [(-1 if v is None else int(v)) for v in lm[key]]
    K = len(idx)
    tr = np.load(os.path.join(OUT, "e1b_train_perch.npz"), allow_pickle=True)
    files = [str(f).split("#")[0] for f in tr["files"]]
    Y = tr["y"].astype(np.float32)
    sel = [i for i in range(len(files)) if i % sn == si]
    emb = Embedder(birdnet=(args.mode == "birdnet"), perch=(args.mode == "perch"))
    sr = 48000 if args.mode == "birdnet" else 32000
    seg = 240000 if args.mode == "birdnet" else 160000
    L, F, YY = [], [], []
    t0 = time.time()
    for j, i in enumerate(sel):
        f = files[i]
        y = read_first_seconds(os.path.join(PER, "train", f), sr, seconds=5.0)[:seg]
        if len(y) < seg:
            y = np.pad(y, (0, seg - len(y)))
        if args.mode == "birdnet":
            _, l, _ = emb.birdnet(y)
        else:
            _, l, _ = emb.perch(y)
        lv = np.full(K, np.nan, dtype=np.float32)
        lm_ = l.mean(0)
        for k, c in enumerate(idx):
            if c >= 0:
                lv[k] = lm_[c]
        L.append(lv)
        F.append(f)
        YY.append(Y[i])
        if (j + 1) % 1000 == 0:
            print(args.mode, j + 1, f"t={time.time() - t0:.0f}s", flush=True)
    out = os.path.join(PARTS, f"zs_{args.mode}_s{si}.npz")
    np.savez_compressed(out, logits=np.stack(L).astype(np.float32), files=np.array(F), y=np.stack(YY))
    print("saved", out, len(L), flush=True)


if __name__ == "__main__":
    main()
