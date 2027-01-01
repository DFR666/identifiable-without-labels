"""E60: zero-shot scores on WABAD site ARD (Argentina; Zenodo 14191524).

WABAD: 5,044 min of strongly annotated soundscapes, 1,147 bird species, 70 sites, 27 countries.
Site ARD (Argentina, South America): 84 one-minute 48 kHz recordings, 88 species.  Source = first
42 recordings in date-time order (27 Oct - 6 Nov 2021); target = last 42 recordings (6 - 8 Nov
2021); 52 species have positives in both halves.  Clips: 12 consecutive 5 s clips per recording
(1,008 clips); a clip is positive for a species if an annotated event overlaps it by > 0.05 s.

Four backbones: BirdNET v2.4, Perch v2, BirdNET+ V3.0, BirdMAE-XCL.  Writes
outputs/e60_wabad_ard_scores.npz.
"""
import csv
import json
import os
import re
import time

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from e16_ceb_scores import sess, BN_MODEL, PC_MODEL, BP_MODEL
from e20_wus_scores import windows_of, score_clips
from e42_birdmae_scores import load_model, score as bm_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
D = os.path.join(ROOT, "data", "wabad")
AUDIO = os.path.join(D, "ARD_extract", "ARD", "Recordings")
SITE = "ARD"


def label_maps():
    bl = [l.split("_", 1)[0] for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8").read().splitlines()]
    bn = {}
    for i, s in enumerate(bl): bn.setdefault(s.strip(), i)
    pl = open(os.path.join(ROOT, "models", "perch_v2_labels.txt"), encoding="utf-8").read().splitlines()[1:]
    pc = {}
    for i, s in enumerate(pl): pc.setdefault(s.strip(), i)
    bp = pd.read_csv(os.path.join(ROOT, "models", "birdnetplus", "BirdNET+_V3.0_Global_12K_Labels.csv"))
    bpm = {}
    for s, ix in zip(bp.scientific_name.astype(str), bp.ix.astype(int)): bpm.setdefault(s.strip(), ix)
    cfg = json.load(open(os.path.join(ROOT, "models", "birdmae_xcl", "config.json")))
    bm = {}
    for k, v in cfg["id2label"].items(): bm.setdefault(str(v), int(k))
    tax = pd.read_csv(os.path.join(ROOT, "data", "ebird_taxonomy_v2024.csv"), encoding="utf-8-sig")
    sci2code = {}
    for sci, code in zip(tax["SCI_NAME"].astype(str), tax["SPECIES_CODE"].astype(str)): sci2code.setdefault(sci.strip(), code.strip())
    return bn, pc, bpm, bm, sci2code


def main():
    bn_map, pc_map, bp_map, bm_map, sci2code = label_maps()
    rows = list(csv.DictReader(open(os.path.join(D, "annotations.csv"), encoding="latin-1"), delimiter=";"))
    rows = [r for r in rows if r["Recording site"] == SITE]
    ev = {}
    for r in rows:
        f = r["Recording"]
        try:
            st = float(r["Begin Time (s)"].replace(",", ".")); en = float(r["End Time (s)"].replace(",", "."))
        except Exception:
            continue
        ev.setdefault(f, []).append((st, en, r["Species"].strip()))
    files = sorted(ev, key=lambda x: re.search(r"_(\d{8}_\d{6})", x).group(1))
    src_files, tgt_files = files[:42], files[42:]
    # species shared by presence in both halves
    sp_s = set(c for f in src_files for _, _, c in ev[f]); sp_t = set(c for f in tgt_files for _, _, c in ev[f])
    shared = sorted(sp_s & sp_t)
    ok = [s for s in shared if s in bn_map and s in pc_map and s in bp_map]
    print("shared", len(shared), "mapped3", len(ok), "dropped", [s for s in shared if s not in ok], flush=True)
    codes = [sci2code.get(s) for s in ok]
    bm_ok = [c is not None and c in bm_map for c in codes]
    maps = {"bn": [bn_map[s] for s in ok], "pc": [pc_map[s] for s in ok], "bp": [bp_map[s] for s in ok]}
    bm_cols = [bm_map[c] if (c and c in bm_map) else None for c in codes]
    bm_idx = [i for i, v in enumerate(bm_cols) if v is not None]; bm_sel = [bm_cols[i] for i in bm_idx]

    models = {}
    for key, path, msr, win, hop in [("bn", BN_MODEL, 48000, 144000, 72000), ("pc", PC_MODEL, 32000, 160000, 80000), ("bp", BP_MODEL, 32000, 96000, 64000)]:
        s = sess(path); outs = s.get_outputs()
        dims = [o.shape[-1] if (isinstance(o.shape, (list, tuple)) and isinstance(o.shape[-1], int)) else -1 for o in outs]
        models[key] = (s, s.get_inputs()[0].name, int(np.argmax(dims)), msr, win, hop)
    load_model()

    def labels(f):
        Y = np.zeros((12, len(ok)), dtype=np.float32)
        for c in range(12):
            t0, t1 = c * 5.0, c * 5.0 + 5.0
            for st, en, sp in ev[f]:
                if sp in ok and min(en, t1) - max(st, t0) > 0.05:
                    Y[c, ok.index(sp)] = 1.0
        return Y

    out = {k: {"s": [], "t": []} for k in models}; out["bm"] = {"s": [], "t": []}
    Ys, Yt = [], []
    t0 = time.time()
    for tag, fl in [("s", src_files), ("t", tgt_files)]:
        for f in fl:
            y, sr = sf.read(os.path.join(AUDIO, f), dtype="float32", always_2d=False)
            if y.ndim > 1: y = y.mean(1)
            if sr != 48000: y = librosa.resample(y, orig_sr=sr, target_sr=48000)
            clips48 = [y[c * 5 * 48000:(c + 1) * 5 * 48000] for c in range(12)]
            clips48 = [np.pad(c, (0, 240000 - len(c))) if len(c) < 240000 else c for c in clips48]
            clips32 = [librosa.resample(c, orig_sr=48000, target_sr=32000) for c in clips48]
            for key, (s, in_name, oi, msr, win, hop) in models.items():
                arr = clips48 if msr == 48000 else clips32
                out[key][tag].append(score_clips(arr, maps[key], s, in_name, oi, win, hop))
            V = np.zeros((12, len(ok)), dtype=np.float32)
            V[:, bm_idx] = bm_score(clips32, bm_sel)
            out["bm"][tag].append(V)
            (Ys if tag == "s" else Yt).append(labels(f))
        print(tag, "done", len(fl), round(time.time() - t0, 1), flush=True)
    res = {"species": np.array(ok), "codes": np.array(codes), "bm_mapped": np.array(bm_ok),
           "src_files": np.array(src_files), "tgt_files": np.array(tgt_files),
           "Ys": np.vstack(Ys), "Yt": np.vstack(Yt), "counts_src": np.full(len(src_files), 12), "counts_tgt": np.full(len(tgt_files), 12)}
    for key in models:
        res[f"{key}_s"] = np.vstack(out[key]["s"]); res[f"{key}_t"] = np.vstack(out[key]["t"])
    res["bm_s"] = np.vstack(out["bm"]["s"]); res["bm_t"] = np.vstack(out["bm"]["t"])
    np.savez_compressed(os.path.join(OUT, "e60_wabad_ard_scores.npz"), **res)
    print("saved", res["Ys"].shape, res["Yt"].shape, "bm mapped", sum(bm_ok), flush=True)


if __name__ == "__main__":
    main()
