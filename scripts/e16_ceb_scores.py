"""E16: zero-shot scores on the external CEB soundscape dataset (Central Europe; Zenodo 21821133)
for three frozen backbones: BirdNET v2.4, Perch v2 and BirdNET+ V3.0 (Global 12K).

Author: Fengrui Dong

Data
  source  data/ceb/train_xenocanto/  (focal Xeno-canto recordings; single label = XC target species)
  target  data/ceb/test_soundscape/  (147 recordings of 180 s; strongly labelled sound events)
  labels  data/ceb/train_xenocanto.csv, test_soundscape.csv
  species 55 species shared between source and target, mapped to each model's label space
          (BirdNET v2.4 by scientific name + synonym Coloeus monedula -> Corvus monedula;
           Perch v2 by scientific name; BirdNET+ by scientific name / eBird code / synonyms).

Clips: target = consecutive 5 s clips (0,5,...,175 s; 5,439 clips in total); a clip is positive
for species k if an annotated event of k overlaps the clip window by more than 0.05 s.
Source: first 5 s of every focal recording whose XC target species is one of the 55.

Scores: BirdNET v2.4 and BirdNET+ V3.0: two 3 s windows (0-3 s, 2-5 s), logits averaged;
Perch v2: single 5 s window.  Only the 55 mapped logits are stored.
Writes outputs/e16_ceb_scores.npz (and resumable chunk files in outputs/e16_ceb_parts/).
"""
import glob
import json
import os
import time

import librosa
import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
CEB = os.path.join(ROOT, "data", "ceb")
PARTS = os.path.join(OUT, "e16_ceb_parts")
os.makedirs(PARTS, exist_ok=True)

BN_MODEL = os.path.join(ROOT, "models", "birdnet_v24_fp32.onnx")
PC_MODEL = os.path.join(ROOT, "models", "perch_v2_no_dft.onnx")
BP_MODEL = os.path.join(ROOT, "models", "birdnetplus", "BirdNETplus_V3.0_Global_12K_FP32.onnx")


def sess(path):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def read_clip(path, start, dur, sr_target):
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        s0 = int(round(start * sr))
        n = int(round(dur * sr))
        f.seek(min(s0, max(0, f.frames - 1)))
        y = f.read(n, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
    if len(y) < int(round(dur * sr_target)):
        y = np.pad(y, (0, int(round(dur * sr_target)) - len(y)))
    return y.astype(np.float32)


def species_maps():
    te = pd.read_csv(os.path.join(CEB, "test_soundscape.csv"))
    tr = pd.read_csv(os.path.join(CEB, "train_xenocanto.csv"))
    tgt = tr.drop_duplicates("filepath")[["filepath", "xc_original_scientific_name"]]
    cnt = tgt.xc_original_scientific_name.value_counts()
    shared = sorted(set(te.scientific_name.dropna()) & set(cnt.index))
    # BirdNET v2.4
    bl = [l.split("_", 1)[0] for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8").read().splitlines()]
    bn_map = {}
    for i, s in enumerate(bl):
        bn_map.setdefault(s, i)
    bn_syn = {"Coloeus monedula": "Corvus monedula"}
    # Perch v2 (first label is background)
    pl = open(os.path.join(ROOT, "models", "perch_v2_labels.txt"), encoding="utf-8").read().splitlines()[1:]
    pc_map = {}
    for i, s in enumerate(pl):
        pc_map.setdefault(s, i)
    # BirdNET+
    bp = pd.read_csv(os.path.join(ROOT, "models", "birdnetplus", "BirdNET+_V3.0_Global_12K_Labels.csv"))
    bp_map = {}
    for s, ix in zip(bp.scientific_name.astype(str), bp.ix.astype(int)):
        bp_map.setdefault(s, ix)
    bp_eb = {}
    for c, ix in zip(bp.ebird_code, bp.ix):
        if pd.notna(c):
            bp_eb.setdefault(str(c), int(ix))
    code = {}
    for s, g in te[te.scientific_name.isin(shared)].groupby("scientific_name"):
        code[s] = str(g.ebird_code_multilabel.iloc[0]).split("|")[0]
    syn = {"Troglodytes troglodytes": "Nannus troglodytes"}
    maps = {"bn": [], "pc": [], "bp": []}
    for s in shared:
        maps["bn"].append(bn_map.get(s, bn_map.get(bn_syn.get(s, ""), -1)))
        maps["pc"].append(pc_map.get(s, -1))
        bp_ix = bp_map.get(s, bp_map.get(syn.get(s, ""), -1))
        if bp_ix < 0:
            bp_ix = bp_eb.get(code.get(s, ""), -1)
        maps["bp"].append(bp_ix)
    for k in maps:
        assert min(maps[k]) >= 0, (k, [shared[i] for i, v in enumerate(maps[k]) if v < 0])
    return shared, maps


def build_lists(shared):
    te = pd.read_csv(os.path.join(CEB, "test_soundscape.csv"))
    tr = pd.read_csv(os.path.join(CEB, "train_xenocanto.csv"))
    s2i = {s: i for i, s in enumerate(shared)}
    # target clips (all recordings in the test CSV, including those with no event of the 55 species)
    tgt_items = []
    Yt = []
    for f in te.filepath.drop_duplicates():
        g = te[(te.filepath == f) & (te.scientific_name.isin(shared))]
        dur = sf.info(os.path.join(CEB, "test_soundscape", f)).duration
        n = int(np.floor(dur / 5.0 + 1e-6))
        Y = np.zeros((n, len(shared)), dtype=np.float32)
        st = g.start_time.values; en = g.end_time.values; sp = g.scientific_name.values
        for c in range(n):
            t0, t1 = c * 5.0, (c + 1) * 5.0
            ov = (st < t1 - 0.05) & (en > t0 + 0.05)
            for s in sp[ov]:
                Y[c, s2i[s]] = 1.0
            tgt_items.append((os.path.join(CEB, "test_soundscape", f), c * 5.0))
        Yt.append(Y)
    Yt = np.vstack(Yt)
    # source focal recordings
    first = tr.drop_duplicates("filepath")[["filepath", "xc_original_scientific_name"]]
    src_items = []; Ys = []
    for r in first.itertuples():
        if r.xc_original_scientific_name in s2i:
            src_items.append(os.path.join(CEB, "train_xenocanto", r.filepath))
            v = np.zeros(len(shared), dtype=np.float32); v[s2i[r.xc_original_scientific_name]] = 1.0
            Ys.append(v)
    Ys = np.stack(Ys)
    return tgt_items, Yt, src_items, Ys


def run_chunk(items, starts, mode, cols, sess_obj, names, sr, win, hop):
    """Score items in batches; returns logits [n, K] for the mapped columns."""
    K = len(cols)
    out = np.zeros((len(items), K), dtype=np.float32)
    if mode == "perch":
        bs = 8
    else:
        bs = 16
    for b0 in range(0, len(items), bs):
        xs = []
        for i in range(b0, min(b0 + bs, len(items))):
            if isinstance(items[i], tuple):
                y = read_clip(items[i][0], items[i][1], 5.0, sr)
            else:
                y = read_clip(items[i], 0.0, 5.0, sr)
            # windows: win samples, hop samples, 5 s total
            w = []
            pos = 0
            while pos + win <= len(y) + 1e-6:
                w.append(y[pos:pos + win])
                pos += hop
            if not w:
                w = [np.pad(y, (0, max(0, win - len(y))))[:win]]
            xs.append(np.stack(w))
        # pad to same number of windows
        m = max(x.shape[0] for x in xs)
        X = np.stack([np.pad(x, ((0, m - x.shape[0]), (0, 0))) for x in xs])
        n, w, L = X.shape
        flat = X.reshape(n * w, L)
        o = sess_obj.run(None, {names["input"]: flat.astype(np.float32)})
        pred = o[names["out_idx"]]
        if pred.ndim == 2 and pred.shape[0] == n * w:
            pred = pred.reshape(n, w, -1).mean(1)
        out[b0:b0 + n] = pred[:, cols]
    return out


def main():
    shared, maps = species_maps()
    print("species", len(shared), "mapped BN/PC/BP", sum(v >= 0 for v in maps["bn"]), sum(v >= 0 for v in maps["pc"]), sum(v >= 0 for v in maps["bp"]), flush=True)
    tgt_items, Yt, src_items, Ys = build_lists(shared)
    print("target clips", len(tgt_items), "labelled", int((Yt.sum(1) > 0).sum()), "labels/clip", round(float(Yt.sum(1).mean()), 3),
          "| source recordings", len(src_items), flush=True)
    np.savez(os.path.join(PARTS, "meta.npz"), species=np.array(shared), Yt=Yt, Ys=Ys,
             bn_cols=np.array(maps["bn"]), pc_cols=np.array(maps["pc"]), bp_cols=np.array(maps["bp"]),
             src_files=np.array(src_items), tgt_files=np.array([a for a, _ in tgt_items]),
             tgt_start=np.array([b for _, b in tgt_items]))

    # inspect models
    models = {}
    for key, path, mode, sr, win, hop in [
            ("bn", BN_MODEL, "birdnet", 48000, 144000, 72000),
            ("pc", PC_MODEL, "perch", 32000, 160000, 80000),
            ("bp", BP_MODEL, "birdnetplus", 32000, 96000, 64000)]:
        if not os.path.exists(path):
            print("missing model", path, flush=True); continue
        s = sess(path)
        ins = s.get_inputs(); outs = s.get_outputs()
        print(key, "inputs", [(i.name, i.shape) for i in ins], "outputs", [(o.name, o.shape) for o in outs], flush=True)
        # logits output = output with the largest last dimension (None shapes ignored)
        dims = []
        for o in outs:
            d = o.shape[-1] if (isinstance(o.shape, (list, tuple)) and len(o.shape) > 0 and isinstance(o.shape[-1], int)) else -1
            dims.append(d)
        out_idx = int(np.argmax(dims))
        print(key, "logits output:", outs[out_idx].name, dims, flush=True)
        models[key] = {"sess": s, "input": ins[0].name, "out_idx": out_idx, "sr": sr, "win": win, "hop": hop, "mode": mode}
    with open(os.path.join(PARTS, "models.json"), "w") as f:
        json.dump({k: {"input": v["input"], "sr": v["sr"], "win": v["win"], "hop": v["hop"], "out_idx": v["out_idx"]} for k, v in models.items()}, f)

    # target chunks
    CH = 400
    n_t = len(tgt_items)
    for key in models:
        for c0 in range(0, n_t, CH):
            fn = os.path.join(PARTS, f"tgt_{key}_{c0:05d}.npy")
            if os.path.exists(fn):
                continue
            t0 = time.time()
            v = run_chunk(tgt_items[c0:c0 + CH], None, models[key]["mode"], maps[key], models[key]["sess"],
                          {"input": models[key]["input"], "out_idx": models[key]["out_idx"]}, models[key]["sr"], models[key]["win"], models[key]["hop"])
            np.save(fn, v)
            print(f"tgt {key} {c0}+{len(v)} in {time.time()-t0:.1f}s", flush=True)
    # source chunks
    for key in models:
        for c0 in range(0, len(src_items), CH):
            fn = os.path.join(PARTS, f"src_{key}_{c0:05d}.npy")
            if os.path.exists(fn):
                continue
            t0 = time.time()
            v = run_chunk(src_items[c0:c0 + CH], None, models[key]["mode"], maps[key], models[key]["sess"],
                          {"input": models[key]["input"], "out_idx": models[key]["out_idx"]}, models[key]["sr"], models[key]["win"], models[key]["hop"])
            np.save(fn, v)
            print(f"src {key} {c0}+{len(v)} in {time.time()-t0:.1f}s", flush=True)

    # assemble
    def cat(prefix, n):
        parts = []
        for c0 in range(0, n, CH):
            parts.append(np.load(os.path.join(PARTS, f"{prefix}_{c0:05d}.npy")))
        return np.concatenate(parts).astype(np.float32)

    res = {"species": np.array(shared), "Yt": Yt, "Ys": Ys,
           "src_files": np.array(src_items), "tgt_files": np.array([a for a, _ in tgt_items]),
           "tgt_start": np.array([b for _, b in tgt_items])}
    for key in models:
        res[f"{key}_t"] = cat(f"tgt_{key}", n_t)
        res[f"{key}_s"] = cat(f"src_{key}", len(src_items))
    np.savez(os.path.join(OUT, "e16_ceb_scores.npz"), **res)
    print("saved outputs/e16_ceb_scores.npz", {k: v.shape for k, v in res.items() if hasattr(v, "shape")}, flush=True)


if __name__ == "__main__":
    main()
