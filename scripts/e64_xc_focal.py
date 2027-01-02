"""E64: score Xeno-canto focal clips as the source of a focal->soundscape test on three new continents.

For each target collection (WGH India, WABAD ARD Argentina, A2O eastern Australia), the source is
a set of Xeno-canto focal recordings of the target species (downloaded by e64_xc_download.py from
xeno-canto.org, recording IDs taken from the BirdSet XCL metadata, <=20 recordings per species,
5-45 s).  From each recording the highest-energy 5 s window is extracted and scored with the four
backbones restricted to the target species columns.  Each clip is labelled with its species
(single-label source).

Writes outputs/e64_<ds>_focal.npz (keys: species, codes, ids, sp_idx, bn, pc, bp, bm, bm_mapped).
"""
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
from fractions import Fraction
from scipy.signal import resample_poly

from e16_ceb_scores import sess, BN_MODEL, PC_MODEL, BP_MODEL
from e20_wus_scores import score_clips
from e42_birdmae_scores import load_model, score as bm_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
D = os.path.join(ROOT, "data", "xc_focal")
TARGET = {"wgh": "e53_wgh_scores.npz", "wabad": "e60_wabad_ard_scores.npz", "a2o": "e62_a2o_scores.npz"}
BATCH = 32


def label_maps():
    bl = [l.split("_", 1)[0] for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8").read().splitlines()]
    bn = {}
    for i, x in enumerate(bl): bn.setdefault(x.strip(), i)
    pl = open(os.path.join(ROOT, "models", "perch_v2_labels.txt"), encoding="utf-8").read().splitlines()[1:]
    pc = {}
    for i, x in enumerate(pl): pc.setdefault(x.strip(), i)
    import pandas as pd
    bp = pd.read_csv(os.path.join(ROOT, "models", "birdnetplus", "BirdNET+_V3.0_Global_12K_Labels.csv"))
    bpm = {}
    for x, ix in zip(bp.scientific_name.astype(str), bp.ix.astype(int)): bpm.setdefault(x.strip(), ix)
    cfg = json.load(open(os.path.join(ROOT, "models", "birdmae_xcl", "config.json")))
    bm = {}
    for k, v in cfg["id2label"].items(): bm.setdefault(str(v), int(k))
    return bn, pc, bpm, bm


def rs(y, sr, target):
    if sr == target:
        return y
    fr = Fraction(target, sr).limit_denominator(2000)
    return resample_poly(y, fr.numerator, fr.denominator).astype(np.float32)


def best_window(y32, win=160000, hop=32000):
    n = len(y32)
    if n < win:
        return None
    starts = range(0, n - win + 1, hop)
    best, bs = -1.0, 0
    for s in starts:
        seg = y32[s:s + win]
        e = float(np.mean(seg * seg))
        if e > best:
            best, bs = e, s
    return y32[bs:bs + win]


def main():
    ds = sys.argv[1]
    z = np.load(os.path.join(OUT, TARGET[ds]), allow_pickle=True)
    species = [str(s) for s in z["species"]]; codes = [str(c) for c in z["codes"]]
    bm_mapped = z["bm_mapped"].astype(bool)
    man = json.load(open(os.path.join(D, "manifest.json")))[ds]
    # model sessions
    models = {}
    for key, path, msr, win, hop in [("bn", BN_MODEL, 48000, 144000, 72000),
                                     ("pc", PC_MODEL, 32000, 160000, 80000),
                                     ("bp", BP_MODEL, 32000, 96000, 64000)]:
        s = sess(path); outs = s.get_outputs()
        dims = [o.shape[-1] if (isinstance(o.shape, (list, tuple)) and isinstance(o.shape[-1], int)) else -1 for o in outs]
        models[key] = (s, s.get_inputs()[0].name, int(np.argmax(dims)), msr, win, hop)
    load_model()
    bn_map, pc_map, bp_map, bm_map = label_maps()
    cols = {"bn": [bn_map[s] for s in species], "pc": [pc_map[s] for s in species], "bp": [bp_map[s] for s in species],
            "bm": [bm_map.get(c, 0) for c in codes]}
    buf = []  # (species_idx, rid, clip32)

    res = {"ids": [], "sp_idx": [], "bn": [], "pc": [], "bp": [], "bm": []}

    def flush():
        if not buf:
            return
        c32 = [b[2] for b in buf]
        c48 = [rs(c, 32000, 48000) for c in c32]
        for key, (s, in_name, oi, msr, win, hop) in models.items():
            arr = c48 if msr == 48000 else c32
            V = score_clips(arr, cols[key], s, in_name, oi, win, hop)
            res[key].append(V.astype(np.float32))
        res["bm"].append(bm_score(c32, cols["bm"]).astype(np.float32))
        for b in buf:
            res["ids"].append(b[1]); res["sp_idx"].append(b[0])
        buf.clear()

    t0 = time.time(); nfiles = 0; nskip = 0
    for si, code in enumerate(codes):
        for rid in man.get(code, []):
            p = os.path.join(D, f"XC{rid}.mp3")
            if not (os.path.exists(p) and os.path.getsize(p) > 2000):
                nskip += 1
                continue
            try:
                y, sr = sf.read(p, dtype="float32", always_2d=False)
                if y.ndim > 1:
                    y = y.mean(1)
                y32 = rs(y, sr, 32000)
                clip = best_window(y32)
                if clip is None:
                    nskip += 1
                    continue
                buf.append((si, rid, clip))
                nfiles += 1
            except Exception as e:
                nskip += 1
                continue
            if len(buf) >= BATCH:
                flush()
                if nfiles % 320 == 0:
                    print(ds, "clips", nfiles, "skip", nskip, round(time.time() - t0, 1), flush=True)
    flush()
    out = {"species": np.array(species), "codes": np.array(codes), "bm_mapped": bm_mapped,
           "ids": np.array(res["ids"]), "sp_idx": np.array(res["sp_idx"], dtype=int),
           "bn": np.vstack(res["bn"]), "pc": np.vstack(res["pc"]), "bp": np.vstack(res["bp"]), "bm": np.vstack(res["bm"])}
    np.savez_compressed(os.path.join(OUT, f"e64_{ds}_focal.npz"), **out)
    print("saved", ds, out["bn"].shape, "files", nfiles, "skip", nskip, "species with clips", len(set(out["sp_idx"])), round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
