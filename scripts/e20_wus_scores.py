"""E20: zero-shot scores on the external Western US strongly labelled soundscape collection
(Zenodo 7050014; 33 one-hour recordings, 56 species, 20,147 events) for BirdNET v2.4, Perch v2
and BirdNET+ V3.0, used as a pure label-shift control (source = first 16 recordings with labels,
target = last 17 recordings without labels; both are soundscape recordings, so only composition
differs).

Clips: every second 5 s clip (t = 0, 10, ..., 3590 s; 359-360 per recording; 11,880 in total).
Audio is decoded sequentially with PyAV (ffmpeg): libsndfile 1.2.2 loses FLAC sync on four of the
33 one-hour files (the 17:00 recordings), whereas ffmpeg decodes all 33 completely.
Labels: clip positive for a species if an annotated event overlaps the clip window by > 0.05 s.
Species: 54 species mapped in all three models (2 species absent from BirdNET+ are dropped).
Writes outputs/e20_wus_scores.npz.
"""
import os
import time

import av
import librosa
import numpy as np
import pandas as pd

from e16_ceb_scores import sess, BN_MODEL, PC_MODEL, BP_MODEL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
WUS = os.path.join(ROOT, "data", "wus")
AUDIO = os.path.join(WUS, "soundscape_data")


def species_maps():
    sp = pd.read_csv(os.path.join(WUS, "species.csv"))
    bl = [l.split("_", 1)[0] for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8").read().splitlines()]
    bn_map = {}
    for i, s in enumerate(bl):
        bn_map.setdefault(s, i)
    pl = open(os.path.join(ROOT, "models", "perch_v2_labels.txt"), encoding="utf-8").read().splitlines()[1:]
    pc_map = {}
    for i, s in enumerate(pl):
        pc_map.setdefault(s, i)
    bp = pd.read_csv(os.path.join(ROOT, "models", "birdnetplus", "BirdNET+_V3.0_Global_12K_Labels.csv"))
    bp_map = {}
    for s, ix in zip(bp.scientific_name.astype(str), bp.ix.astype(int)):
        bp_map.setdefault(s, ix)
    keep = []
    for r in sp.itertuples():
        sci = getattr(r, "_2")
        if sci in bn_map and sci in pc_map and sci in bp_map:
            keep.append((r._1, sci))
    codes = [k[0] for k in keep]; names = [k[1] for k in keep]
    maps = {"bn": [bn_map[s] for s in names], "pc": [pc_map[s] for s in names], "bp": [bp_map[s] for s in names]}
    return codes, names, maps


def labels_for_file(ann, f, codes):
    s2i = {c: i for i, c in enumerate(codes)}
    g = ann[(ann.Filename == f) & (ann["Species eBird Code"].isin(s2i))]
    n = 360
    Y = np.zeros((n, len(codes)), dtype=np.float32)
    st = g["Start Time (s)"].values; en = g["End Time (s)"].values; sc = g["Species eBird Code"].values
    for c in range(n):
        t0 = c * 10.0; t1 = t0 + 5.0
        ov = (st < t1 - 0.05) & (en > t0 + 0.05)
        for s in sc[ov]:
            Y[c, s2i[s]] = 1.0
    return Y


def iter_5s(path):
    """Yield consecutive 5 s mono float32 clips (32 kHz) decoded by PyAV."""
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
            yield buf[:n]
            buf = buf[n:]
    c.close()


def windows_of(y, win, hop):
    out = []
    pos = 0
    while pos + win <= len(y) + 1e-6:
        out.append(y[pos:pos + win])
        pos += hop
    if not out:
        out = [np.pad(y, (0, max(0, win - len(y))))[:win]]
    return np.stack(out)


def score_clips(clips, cols, s, in_name, out_idx, win, hop, bs=16):
    K = len(cols); res = np.zeros((len(clips), K), dtype=np.float32)
    for b0 in range(0, len(clips), bs):
        xs = [windows_of(y, win, hop) for y in clips[b0:b0 + bs]]
        m = max(x.shape[0] for x in xs)
        X = np.stack([np.pad(x, ((0, m - x.shape[0]), (0, 0))) for x in xs])
        n, w, L = X.shape
        o = s.run(None, {in_name: X.reshape(n * w, L).astype(np.float32)})
        pred = o[out_idx]
        if pred.ndim == 2 and pred.shape[0] == n * w:
            pred = pred.reshape(n, w, -1).mean(1)
        res[b0:b0 + n] = pred[:, cols]
    return res


def main():
    codes, names, maps = species_maps()
    ann = pd.read_csv(os.path.join(WUS, "annotations.csv"))
    files = sorted(ann.Filename.unique())
    recs = ["_".join(f.split("_")[:2]) for f in files]
    src_set = set(sorted(set(recs))[:16])
    src_files = [f for f, r in zip(files, recs) if r in src_set]
    tgt_files = [f for f in files if f not in set(src_files)]
    print("species", len(codes), "files", len(files), "src", len(src_files), "tgt", len(tgt_files), flush=True)

    models = {}
    for key, path, sr, win, hop in [("bn", BN_MODEL, 48000, 144000, 72000),
                                    ("pc", PC_MODEL, 32000, 160000, 80000),
                                    ("bp", BP_MODEL, 32000, 96000, 64000)]:
        s = sess(path)
        outs = s.get_outputs()
        dims = [o.shape[-1] if (isinstance(o.shape, (list, tuple)) and isinstance(o.shape[-1], int)) else -1 for o in outs]
        models[key] = (s, s.get_inputs()[0].name, int(np.argmax(dims)), sr, win, hop)

    out = {k: {"s": [], "t": []} for k in models}
    Ys = []; Yt = []
    for f in files:
        t0 = time.time()
        is_src = f in set(src_files)
        labs = labels_for_file(ann, f, codes)
        nclips = 0
        batch = []
        for k, y in enumerate(iter_5s(os.path.join(AUDIO, f))):
            if k % 2:
                continue
            batch.append(y)
            if len(batch) == 60:
                nclips += len(batch)
                b48 = [librosa.resample(c, orig_sr=32000, target_sr=48000) for c in batch]
                for key, (s, in_name, oi, msr, win, hop) in models.items():
                    arr = b48 if msr == 48000 else batch
                    V = score_clips(arr, maps[key], s, in_name, oi, win, hop)
                    out[key]["s" if is_src else "t"].append(V)
                batch = []
        if batch:
            nclips += len(batch)
            b48 = [librosa.resample(c, orig_sr=32000, target_sr=48000) for c in batch]
            for key, (s, in_name, oi, msr, win, hop) in models.items():
                arr = b48 if msr == 48000 else batch
                V = score_clips(arr, maps[key], s, in_name, oi, win, hop)
                out[key]["s" if is_src else "t"].append(V)
        (Ys if is_src else Yt).append(labs[:nclips])
        print(f"{f} done in {time.time()-t0:.1f}s clips {nclips}", flush=True)
    res = {"species": np.array(names), "codes": np.array(codes),
           "src_files": np.array(src_files), "tgt_files": np.array(tgt_files),
           "Ys": np.vstack(Ys), "Yt": np.vstack(Yt)}
    for key in models:
        res[f"{key}_s"] = np.vstack(out[key]["s"]).astype(np.float32)
        res[f"{key}_t"] = np.vstack(out[key]["t"]).astype(np.float32)
    print("shapes", res["Ys"].shape, res["Yt"].shape, res["bn_s"].shape, res["bn_t"].shape, flush=True)
    np.savez(os.path.join(OUT, "e20_wus_scores.npz"), **res)
    print("saved outputs/e20_wus_scores.npz", flush=True)


if __name__ == "__main__":
    main()
