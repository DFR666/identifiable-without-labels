"""E62: zero-shot scores on the A2O annotated soundscape collection (Australia; Zenodo 23108061/23108062).

Annotated Avian Acoustics from the Australian Acoustic Observatory (Doohan, Roe & Denton; CC-BY 4.0):
156 five-minute 22.05 kHz FLAC soundscapes from 39 sites in eastern Australia (2019-2023), with
22,668 positive bounding-box annotations of 157 bird species (plus 23,303 negative labels).

Split: the 39 sites in sorted order are split alternately into a labelled source (20 sites) and an
unlabelled target (19 sites); 101 species have positives in both halves.  Clips: every consecutive
5 s clip of each recording (4,639 source / 3,882 target clips); a clip is positive for a species if
an annotated event overlaps its window by > 0.05 s.

Four backbones: BirdNET v2.4, Perch v2, BirdNET+ V3.0, BirdMAE-XCL.  Writes
outputs/e62_a2o_scores.npz.
"""
import collections
import json
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf

from e16_ceb_scores import sess, BN_MODEL, PC_MODEL, BP_MODEL
from e20_wus_scores import score_clips
from e42_birdmae_scores import load_model, score as bm_score
from e53_new_scores import resample_to

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
D = os.path.join(ROOT, "data", "a2o", "extract", "doohan_a2o_zenodo")
SR = 22050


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
    return bn, pc, bpm, bm


def main():
    bn_map, pc_map, bp_map, bm_map = label_maps()
    ann = pd.read_csv(os.path.join(D, "hoplite_annotations.csv"))
    pos = ann[ann["label_type"] == "positive"]
    ev = collections.defaultdict(list)
    for r in pos.itertuples():
        ev[r.recording].append((float(r.start_offset_s), float(r.end_offset_s), r.label.strip()))
    sp = pd.read_csv(os.path.join(D, "species.csv"))
    sci2code = {str(a).strip(): str(b).strip() for a, b in zip(sp.ScientificName, sp.code)}
    recs = sorted(ev)
    sites = sorted(set(f.split("/")[0] for f in recs))
    src_sites = set(sites[::2]); tgt_sites = set(sites[1::2])
    src_files = [f for f in recs if f.split("/")[0] in src_sites]
    tgt_files = [f for f in recs if f.split("/")[0] in tgt_sites]

    dur = {}
    for f in recs:
        dur[f] = sf.info(os.path.join(D, f)).frames / SR
    nclip = {f: int(np.ceil(dur[f] / 5.0)) for f in recs}

    def labels(f, codes):
        c2i = {c: i for i, c in enumerate(codes)}
        Y = np.zeros((nclip[f], len(codes)), dtype=np.float32)
        for c in range(nclip[f]):
            t0, t1 = c * 5.0, c * 5.0 + 5.0
            for st, en, name in ev[f]:
                if name in c2i and min(en, t1) - max(st, t0) > 0.05:
                    Y[c, c2i[name]] = 1.0
        return Y

    sp_s = set(c for f in src_files for _, _, c in ev[f]); sp_t = set(c for f in tgt_files for _, _, c in ev[f])
    shared = sorted(sp_s & sp_t)
    ok = [s for s in shared if s in bn_map and s in pc_map and s in bp_map]
    dropped = [s for s in shared if s not in ok]
    codes_eb = [sci2code.get(s) for s in ok]
    bm_cols = [bm_map.get(c) if c else None for c in codes_eb]
    bm_idx = [i for i, v in enumerate(bm_cols) if v is not None]; bm_sel = [bm_cols[i] for i in bm_idx]
    maps = {"bn": [bn_map[s] for s in ok], "pc": [pc_map[s] for s in ok], "bp": [bp_map[s] for s in ok]}
    print("sites", len(src_sites), len(tgt_sites), "src", len(src_files), "tgt", len(tgt_files),
          "shared", len(shared), "mapped3", len(ok), "dropped", dropped, "bm mapped", len(bm_idx), flush=True)

    models = {}
    for key, path, msr, win, hop in [("bn", BN_MODEL, 48000, 144000, 72000),
                                     ("pc", PC_MODEL, 32000, 160000, 80000),
                                     ("bp", BP_MODEL, 32000, 96000, 64000)]:
        s = sess(path); outs = s.get_outputs()
        dims = [o.shape[-1] if (isinstance(o.shape, (list, tuple)) and isinstance(o.shape[-1], int)) else -1 for o in outs]
        models[key] = (s, s.get_inputs()[0].name, int(np.argmax(dims)), msr, win, hop)
    load_model()

    out = {k: {"s": [], "t": []} for k in models}; out["bm"] = {"s": [], "t": []}
    Ys, Yt, cs, ct = [], [], [], []
    t0 = time.time()
    for tag, fl in [("s", src_files), ("t", tgt_files)]:
        for f in fl:
            p = os.path.join(D, f)
            with sf.SoundFile(p) as fh:
                sr = fh.samplerate
                assert sr == SR, (f, sr)
                n = nclip[f]
                y = fh.read(n * 5 * SR, dtype="float32", always_2d=False)
            if y.ndim > 1: y = y.mean(1)
            c32, c48 = [], []
            for c in range(n):
                seg = y[c * 5 * SR:(c + 1) * 5 * SR]
                if len(seg) < 5 * SR: seg = np.pad(seg, (0, 5 * SR - len(seg)))
                a = resample_to(seg, SR, 32000)
                b = resample_to(seg, SR, 48000)
                c32.append(a); c48.append(b)
            for key, (s, in_name, oi, msr, win, hop) in models.items():
                arr = c48 if msr == 48000 else c32
                out[key][tag].append(score_clips(arr, maps[key], s, in_name, oi, win, hop))
            V = np.zeros((n, len(ok)), dtype=np.float32)
            if bm_idx:
                V[:, bm_idx] = bm_score(c32, bm_sel)
            out["bm"][tag].append(V)
            (Ys if tag == "s" else Yt).append(labels(f, ok))
            (cs if tag == "s" else ct).append(n)
            if len(Ys) % 20 == 0:
                print(tag, len(Ys), f, round(time.time() - t0, 1), flush=True)
    res = {"species": np.array(ok), "codes": np.array([c if c else "" for c in codes_eb]), "bm_mapped": np.array([c is not None for c in bm_cols]),
           "src_files": np.array(src_files), "tgt_files": np.array(tgt_files),
           "Ys": np.vstack(Ys), "Yt": np.vstack(Yt), "counts_src": np.array(cs), "counts_tgt": np.array(ct)}
    for key in models:
        res[f"{key}_s"] = np.vstack(out[key]["s"]); res[f"{key}_t"] = np.vstack(out[key]["t"])
    res["bm_s"] = np.vstack(out["bm"]["s"]); res["bm_t"] = np.vstack(out["bm"]["t"])
    np.savez_compressed(os.path.join(OUT, "e62_a2o_scores.npz"), **res)
    print("saved", res["Ys"].shape, res["Yt"].shape, "bm mapped", int(res["bm_mapped"].sum()), round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
