"""E53: zero-shot scores on two additional strongly labelled soundscape collections.

  wgh  Western Ghats, India (Zenodo 16881041; 1,115 five-minute FLAC recordings, 116 bird species,
       2018-2021).  Source = cold/dry-season deployments (Nov-Dec 2018, Mar-May 2020); target =
       Nov 2020 - Jan 2021.  Clips: every 8th 5 s clip (t = 0, 40, ..., 280 s; 8 per recording).
  ena  Eastern North America, Acadia National Park (Zenodo 20038954, DatasetACAD; 396 ten-minute
       FLAC recordings, 96 bird species, 2022-2023).  Source = first half of the 23 sites (sorted),
       target = second half.  Clips: every 8th 5 s clip (t = 0, 40, ..., 560 s; 15 per recording).

Backbones: BirdNET v2.4, Perch v2, BirdNET+ V3.0; BirdMAE-XCL additionally for WGH (eBird codes).
A clip is positive for a species if an annotated event overlaps the clip window by > 0.05 s.
Only species with positives in both source and target are kept (as in WUS / Kenya).
Writes outputs/e53_wgh_scores.npz and outputs/e53_ena_scores.npz.
"""
import csv
import glob
import json
import os
import sys
import time

import av
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from e16_ceb_scores import sess, BN_MODEL, PC_MODEL, BP_MODEL
from e20_wus_scores import windows_of, score_clips

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
BATCH = 60


def resample_to(y, sr, target):
    if sr == target:
        return y
    if sr == 48000 and target == 32000:
        return resample_poly(y, 2, 3).astype(np.float32)
    if sr == 44100 and target == 32000:
        return resample_poly(y, 320, 441).astype(np.float32)
    if sr == 22050 and target == 32000:
        return resample_poly(y, 640, 441).astype(np.float32)
    if sr == 32000 and target == 48000:
        return resample_poly(y, 3, 2).astype(np.float32)
    return librosa.resample(y, orig_sr=sr, target_sr=target)


def label_maps():
    bl = [l.split("_", 1)[0] for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8").read().splitlines()]
    bn = {}
    for i, s in enumerate(bl):
        bn.setdefault(s.strip(), i)
    pl = open(os.path.join(ROOT, "models", "perch_v2_labels.txt"), encoding="utf-8").read().splitlines()[1:]
    pc = {}
    for i, s in enumerate(pl):
        pc.setdefault(s.strip(), i)
    bp = pd.read_csv(os.path.join(ROOT, "models", "birdnetplus", "BirdNET+_V3.0_Global_12K_Labels.csv"))
    bpm = {}
    for s, ix in zip(bp.scientific_name.astype(str), bp.ix.astype(int)):
        bpm.setdefault(s.strip(), ix)
    cfg = json.load(open(os.path.join(ROOT, "models", "birdmae_xcl", "config.json")))
    bm = {}
    for k, v in cfg["id2label"].items():
        bm.setdefault(str(v), int(k))
    tax = pd.read_csv(os.path.join(ROOT, "data", "ebird_taxonomy_v2024.csv"), encoding="utf-8-sig")
    sci2code = {}
    for sci, code in zip(tax["SCI_NAME"].astype(str), tax["SPECIES_CODE"].astype(str)):
        sci2code.setdefault(sci.strip(), code.strip())
    return bn, pc, bpm, bm, sci2code


def iter_5s_sr(path, sr_target=32000):
    """Yield consecutive 5 s mono float32 clips resampled to sr_target."""
    c = av.open(path)
    st = c.streams.audio[0]
    sr = st.codec_context.sample_rate
    n = int(round(5.0 * sr))
    buf = np.zeros(0, dtype=np.float32)
    for fr in c.decode(st):
        a = fr.to_ndarray()
        a = a.reshape(a.shape[0], -1).mean(0).astype(np.float32)
        buf = np.concatenate([buf, a]) if len(buf) else a
        while len(buf) >= n:
            y = buf[:n]
            buf = buf[n:]
            if sr != sr_target:
                y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
            yield y
    c.close()


def overlap_labels(events, nclips, codes, step=20.0, dur=5.0, tol=0.05):
    s2i = {c: i for i, c in enumerate(codes)}
    Y = np.zeros((nclips, len(codes)), dtype=np.float32)
    for c in range(nclips):
        t0 = c * step; t1 = t0 + dur
        for st, en, code in events:
            if code in s2i and st < t1 - tol and en > t0 + tol:
                Y[c, s2i[code]] = 1.0
    return Y


def run(dataset, limit=None, birdmae=False):
    bn_map, pc_map, bp_map, bm_map, sci2code = label_maps()
    if dataset == "wgh":
        D = os.path.join(ROOT, "data", "wghats")
        sp = pd.read_csv(os.path.join(D, "species.csv"))
        rows = [(str(r._1).strip(), str(r._2).strip()) for r in sp.itertuples()]  # eBird code, scientific
        ann = pd.read_csv(os.path.join(D, "annotation.csv"))
        ev = {f: list(zip(g["Start Time (s)"].values, g["End Time (s)"].values, g["Species eBird Code"].astype(str).str.strip()))
              for f, g in ann.groupby("Filename")}
        files = sorted(ev)
        src_months = {"201811", "201812", "202003", "202005"}
        src_files = [f for f in files if f.split("_")[3][:6] in src_months]
        tgt_files = [f for f in files if f.split("_")[3][:6] in {"202011", "202012", "202101"}]
        nclip = 8; step = 40.0
        audio_dir = os.path.join(D, "soundscape_data")
    else:
        D = os.path.join(ROOT, "data", "ena")
        meta = pd.read_csv(os.path.join(D, "species_metadata.csv"))
        meta = meta[meta["IsBird"].astype(str).str.strip() == "Yes"]
        rows = [(str(r.AOU_Code).strip(), str(r.Scientific_Name).strip()) for r in meta.itertuples()]
        recs = pd.read_csv(os.path.join(D, "recording_metadata.csv"))
        recs = recs[recs["Dataset_ID"] == "DatasetACAD"]
        files = list(recs["Annotation_FileName"])
        sites = sorted(set(recs["SiteID"]))
        s1 = set(sites[:len(sites) // 2])
        src_files = [r.Annotation_FileName for r in recs.itertuples() if r.SiteID in s1]
        tgt_files = [r.Annotation_FileName for r in recs.itertuples() if r.SiteID not in s1]
        nclip = 15; step = 40.0
        audio_dir = os.path.join(D, "soundscape_data")
        ev = {}
        for f in files:
            p = os.path.join(D, "ann_acad", "DatasetACAD", f.replace(".flac", ".txt"))
            rows_f = []
            if os.path.exists(p):
                with open(p, encoding="utf-8-sig") as fh:
                    for r in csv.DictReader(fh, delimiter="\t"):
                        rows_f.append((float(r["Begin Time (s)"]), float(r["End Time (s)"]), r["Species"].strip()))
            ev[f] = rows_f
    if limit:
        src_files = src_files[:limit]; tgt_files = tgt_files[:limit]

    # label arrays on all species to determine shared species
    codes_all = [r[0] for r in rows]
    Yall = {}
    for f in src_files + tgt_files:
        Yall[f] = overlap_labels(ev.get(f, []), nclip, codes_all, step=step)
    Ys_full = np.vstack([Yall[f] for f in src_files]); Yt_full = np.vstack([Yall[f] for f in tgt_files])
    keep = (Ys_full.sum(0) > 0) & (Yt_full.sum(0) > 0)
    rows = [r for r, k in zip(rows, keep) if k]
    ok3 = np.array([(r[1] in bn_map) and (r[1] in pc_map) and (r[1] in bp_map) for r in rows])
    if not ok3.all():
        print("unmapped in the three original backbones (dropped):", [r[1] for r, o in zip(rows, ok3) if not o], flush=True)
    rows = [r for r, o in zip(rows, ok3) if o]
    codes = [r[0] for r in rows]; names = [r[1] for r in rows]
    maps = {}
    ok3 = np.ones(len(rows), dtype=bool)
    maps["bn"] = [bn_map[n] for n in names]; maps["pc"] = [pc_map[n] for n in names]; maps["bp"] = [bp_map[n] for n in names]
    bm_codes = [c if dataset == "wgh" else sci2code.get(n) for c, n in zip(codes, names)]
    bm_cols = [bm_map.get(c) if c else None for c in bm_codes]
    print(dataset, "shared species", len(names), "mapped3", int(ok3.sum()), "bm mapped", sum(c is not None for c in bm_cols),
          "src files", len(src_files), "tgt files", len(tgt_files), flush=True)

    models = {}
    for key, path, msr, win, hop in [("bn", BN_MODEL, 48000, 144000, 72000),
                                     ("pc", PC_MODEL, 32000, 160000, 80000),
                                     ("bp", BP_MODEL, 32000, 96000, 64000)]:
        s = sess(path); outs = s.get_outputs()
        dims = [o.shape[-1] if (isinstance(o.shape, (list, tuple)) and isinstance(o.shape[-1], int)) else -1 for o in outs]
        models[key] = (s, s.get_inputs()[0].name, int(np.argmax(dims)), msr, win, hop)
    bm_score = None
    if birdmae and any(c is not None for c in bm_cols):
        from e42_birdmae_scores import load_model, score as bm_score_fn
        load_model()
        bm_idx = [i for i, c in enumerate(bm_cols) if c is not None]
        bm_sel = [bm_cols[i] for i in bm_idx]
        bm_score = (bm_score_fn, bm_idx, bm_sel)

    path_of = {}
    for root, _, fs in os.walk(audio_dir):
        for fn in fs:
            if fn.lower().endswith((".flac", ".wav")):
                path_of[fn] = os.path.join(root, fn)

    from collections import defaultdict
    keys = list(models) + (["bm"] if bm_score is not None else [])
    store = {k: defaultdict(list) for k in keys}
    buf = []

    def flush():
        if not buf:
            return
        batch = [x[2] for x in buf]
        b48 = [resample_to(c, 32000, 48000) for c in batch]
        for key, (s, in_name, oi, msr, win, hop) in models.items():
            arr = b48 if msr == 48000 else batch
            V = score_clips(arr, maps[key], s, in_name, oi, win, hop)
            i = 0
            while i < len(buf):
                tag, f, _ = buf[i]; j = i
                while j < len(buf) and buf[j][0] == tag and buf[j][1] == f:
                    j += 1
                store[key][(tag, f)].append(V[i:j].astype(np.float32)); i = j
        if bm_score is not None:
            fn_, idx_, sel_ = bm_score
            V = np.zeros((len(batch), len(names)), dtype=np.float32)
            V[:, idx_] = fn_(batch, sel_)
            i = 0
            while i < len(buf):
                tag, f, _ = buf[i]; j = i
                while j < len(buf) and buf[j][0] == tag and buf[j][1] == f:
                    j += 1
                store["bm"][(tag, f)].append(V[i:j]); i = j
        buf.clear()

    Ys, Yt = [], []
    cnt = {"s": [], "t": []}
    t0 = time.time(); done = 0; total = len(src_files) + len(tgt_files)
    for tag, fl in [("s", src_files), ("t", tgt_files)]:
        for f in fl:
            fn = f if f in path_of else None
            if fn is None:
                cand = [p for k, p in path_of.items() if os.path.splitext(k)[0] == os.path.splitext(f)[0]]
                fn = os.path.basename(cand[0]) if cand else None
            if fn is None:
                print("MISSING", f, flush=True); raise SystemExit
            clips = []
            try:
                with sf.SoundFile(path_of[fn]) as fh:
                    sr = fh.samplerate
                    for ci in range(nclip):
                        fh.seek(int(ci * step * sr))
                        y = fh.read(int(5 * sr), dtype="float32", always_2d=False)
                        if y.ndim > 1:
                            y = y.mean(1)
                        if sr != 32000:
                            y = resample_to(y, sr, 32000)
                        if len(y) < 160000:
                            y = np.pad(y, (0, 160000 - len(y)))
                        clips.append(y[:160000].astype(np.float32))
            except Exception as ex:
                print("soundfile fallback (PyAV) for", f, type(ex).__name__, flush=True)
                clips = []
                stride = int(round(step / 5.0))
                for k, y in enumerate(iter_5s_sr(path_of[fn], 32000)):
                    if k % stride == 0:
                        clips.append(y.astype(np.float32))
                    if len(clips) >= nclip:
                        break
                while len(clips) < nclip:
                    clips.append(np.zeros(160000, dtype=np.float32))
                clips = clips[:nclip]
            for y in clips:
                buf.append((tag, f, y))
            if len(buf) >= BATCH:
                flush()
            (Ys if tag == "s" else Yt).append(overlap_labels(ev.get(f, []), nclip, codes, step=step))
            cnt[tag].append(len(clips))
            done += 1
            if done % 20 == 0 or done == total:
                print(f"{tag} {done}/{total} {f} elapsed {time.time()-t0:.0f}s ({done/(time.time()-t0):.2f} files/s)", flush=True)
    flush()
    out = {}
    for key in keys:
        out[key] = {"s": [np.vstack(store[key][("s", f)]) for f in src_files],
                    "t": [np.vstack(store[key][("t", f)]) for f in tgt_files]}
    res = {"species": np.array(names), "codes": np.array(codes), "mapped3": ok3,
           "src_files": np.array(src_files), "tgt_files": np.array(tgt_files),
           "Ys": np.vstack(Ys), "Yt": np.vstack(Yt), "counts_src": np.array(cnt["s"]), "counts_tgt": np.array(cnt["t"])}
    for key in models:
        res[f"{key}_s"] = np.vstack(out[key]["s"]); res[f"{key}_t"] = np.vstack(out[key]["t"])
    if bm_score is not None:
        res["bm_s"] = np.vstack(out["bm"]["s"]); res["bm_t"] = np.vstack(out["bm"]["t"])
        res["bm_mapped"] = np.array([c is not None for c in bm_cols])
    np.savez_compressed(os.path.join(OUT, f"e53_{dataset}_scores.npz"), **res)
    print("saved", dataset, res["Ys"].shape, res["Yt"].shape, flush=True)


if __name__ == "__main__":
    ds = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "0" else None
    run(ds, limit=limit, birdmae=True)
