"""E34: zero-shot scores on the Kenya soundscape collection (Zenodo 10943500) for three backbones.

35 one-hour recordings (2021: 15, 2022: 20), 176 annotated species; map species present in all three
models, score every second 5 s clip (360 per recording) with BirdNET v2.4, Perch v2, BirdNET+ V3.0.
Writes outputs/e34_kenya_scores.npz.
"""
import json
import os
import time

import av
import librosa
import numpy as np
import pandas as pd

from e16_ceb_scores import sess, BN_MODEL, PC_MODEL, BP_MODEL
from e20_wus_scores import iter_5s, windows_of, score_clips

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
KEN = os.path.join(ROOT, "data", "kenya")
AUDIO = os.path.join(KEN, "soundscape_data")


def species_maps():
    sp = pd.read_csv(os.path.join(KEN, "species.csv"))
    bl = [l.split("_", 1)[0] for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8").read().splitlines()]
    bn = {}
    for i, s in enumerate(bl):
        bn.setdefault(s, i)
    pl = open(os.path.join(ROOT, "models", "perch_v2_labels.txt"), encoding="utf-8").read().splitlines()[1:]
    pc = {}
    for i, s in enumerate(pl):
        pc.setdefault(s, i)
    bp = pd.read_csv(os.path.join(ROOT, "models", "birdnetplus", "BirdNET+_V3.0_Global_12K_Labels.csv"))
    bpm = {}
    for s, ix in zip(bp.scientific_name.astype(str), bp.ix.astype(int)):
        bpm.setdefault(s, ix)
    keep = []
    for r in sp.itertuples():
        sci = getattr(r, "_2")
        if sci in bn and sci in pc and sci in bpm:
            keep.append((getattr(r, "_1"), sci))
    codes = [k[0] for k in keep]; names = [k[1] for k in keep]
    maps = {"bn": [bn[s] for s in names], "pc": [pc[s] for s in names], "bp": [bpm[s] for s in names]}
    return codes, names, maps


def labels_for_file(ann, f, codes):
    s2i = {c: i for i, c in enumerate(codes)}
    g = ann[(ann.Filename == f) & (ann["Species eBird Code"].isin(s2i))]
    n = 360
    Y = np.zeros((n, len(codes)), dtype=np.float32)
    st = g["Start Time (s)"].values; sc = g["Species eBird Code"].values
    for c in range(n):
        t0, t1 = c * 10.0, c * 10.0 + 5.0
        ov = (st >= t0) & (st < t1)
        for s in sc[ov]:
            Y[c, s2i[s]] = 1.0
    return Y


def main():
    codes, names, maps = species_maps()
    ann = pd.read_csv(os.path.join(KEN, "annotations.csv"))
    files = sorted(ann.Filename.unique())
    print("species", len(codes), "files", len(files), flush=True)
    models = {}
    for key, path, sr, win, hop in [("bn", BN_MODEL, 48000, 144000, 72000),
                                    ("pc", PC_MODEL, 32000, 160000, 80000),
                                    ("bp", BP_MODEL, 32000, 96000, 64000)]:
        s = sess(path); outs = s.get_outputs()
        dims = [o.shape[-1] if (isinstance(o.shape, (list, tuple)) and isinstance(o.shape[-1], int)) else -1 for o in outs]
        models[key] = (s, s.get_inputs()[0].name, int(np.argmax(dims)), sr, win, hop)
    out = {k: [] for k in models}; Ys = []
    for f in files:
        t0 = time.time(); labs = labels_for_file(ann, f, codes)
        nclips = 0; batch = []
        for k, y in enumerate(iter_5s(os.path.join(AUDIO, f))):
            if k % 2:
                continue
            batch.append(y)
            if len(batch) == 60:
                nclips += len(batch)
                b48 = [librosa.resample(c, orig_sr=32000, target_sr=48000) for c in batch]
                for key, (s, in_name, oi, msr, win, hop) in models.items():
                    arr = b48 if msr == 48000 else batch
                    out[key].append(score_clips(arr, maps[key], s, in_name, oi, win, hop))
                batch = []
        if batch:
            nclips += len(batch)
            b48 = [librosa.resample(c, orig_sr=32000, target_sr=48000) for c in batch]
            for key, (s, in_name, oi, msr, win, hop) in models.items():
                arr = b48 if msr == 48000 else batch
                out[key].append(score_clips(arr, maps[key], s, in_name, oi, win, hop))
        Ys.append(labs[:nclips])
        print(f"{f} done in {time.time()-t0:.1f}s clips {nclips}", flush=True)
    res = {"species": np.array(names), "codes": np.array(codes), "files": np.array(files), "Ys": np.vstack(Ys)}
    for key in models:
        res[f"{key}_s"] = np.vstack(out[key]).astype(np.float32)
    print("shapes", res["Ys"].shape, res["bn_s"].shape, flush=True)
    np.savez(os.path.join(OUT, "e34_kenya_scores.npz"), **res)
    print("saved outputs/e34_kenya_scores.npz", flush=True)


if __name__ == "__main__":
    main()
