"""E10 (item 12): Perch v2 zero-shot logits for the non-BirdSet XCM pilot (20 species, 2,579 recordings).

Author: Fengrui Dong

Reproduces the species/file order of outputs/e05_emb.npz (per species in e05_species_final.json order,
files sorted by XC id) and runs Perch on each recording (32 kHz, up to 6 evenly spaced 5 s windows; logits averaged
over windows). Only the 20 target species columns are stored.
Writes outputs/e10_xcm_perch.npz (ids, logits, species, realm).
"""
import glob
import json
import os
import time

import numpy as np

import librosa
import soundfile as sf

from embed_lib import Embedder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PILOT_DIR = os.path.join(ROOT, "data", "xcm_pilot")
PARTS = os.path.join(ROOT, "outputs", "e10_xcm_perch_parts")
os.makedirs(PARTS, exist_ok=True)



def read_windows(path, sr_target=32000, win_s=5.0, maxw=6):
    """Read up to maxw evenly spaced 5 s windows directly from the file (no full-file resampling)."""
    info = sf.info(path)
    sr, n = info.samplerate, info.frames
    win = int(round(win_s * sr))
    n_out = int(round(win_s * sr_target))
    if n <= win:
        starts = [0]
    else:
        starts = sorted(set(int(round(v)) for v in np.linspace(0, n - win, maxw)))
    xs = []
    for st in starts:
        y, _ = sf.read(path, start=st, frames=win, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != sr_target:
            y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
        if len(y) < n_out:
            y = np.pad(y, (0, n_out - len(y)))
        xs.append(y[:n_out])
    return np.stack(xs)

def main():
    meta = json.load(open(os.path.join(ROOT, "outputs", "e05_species_final.json"), encoding="utf-8"))
    species, spdir = meta["species"], meta["spdir"]
    pc = [l.strip() for l in open(os.path.join(ROOT, "models", "perch_v2_labels.txt"), encoding="utf-8")][1:]
    pc_idx = {}
    for i, l in enumerate(pc):
        pc_idx.setdefault(l.split("_")[0], i)
    cols = []
    for c in species:
        sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
        assert sci in pc_idx, sci
        cols.append(pc_idx[sci])
    cols = np.array(cols)
    emb = Embedder(birdnet=False, perch=True)
    t0 = time.time()
    for si, c in enumerate(species):
        part = os.path.join(PARTS, f"{c}.npz")
        if os.path.exists(part):
            continue
        files = sorted(glob.glob(os.path.join(PILOT_DIR, spdir[c], "XC*.ogg")))
        ids, lg = [], []
        for f in files:
            xs = read_windows(f, 32000, 5.0, 6)
            outs = []
            for i in range(0, len(xs), 4):
                o = emb.pc.run(["embedding", "label"], {"inputs": xs[i:i + 4]})
                outs.append(o[1])
            l_p = np.concatenate(outs)
            ids.append(os.path.basename(f)[2:-4])
            lg.append(l_p.mean(axis=0)[cols])
        np.savez_compressed(part, ids=np.array(ids), species=np.array([c] * len(ids)),
                            logits=np.stack(lg).astype(np.float32))
        print(f"[{si + 1}/{len(species)}] {c} n={len(ids)} t={time.time() - t0:.0f}s", flush=True)

    z0 = np.load(os.path.join(ROOT, "outputs", "e05_emb.npz"), allow_pickle=True)
    id2row, id2sp = {}, {}
    for c in species:
        z = np.load(os.path.join(PARTS, f"{c}.npz"), allow_pickle=True)
        for i, v in enumerate(z["ids"]):
            id2row[str(v)] = z["logits"][i]; id2sp[str(v)] = str(z["species"][i])
    order = [str(v) for v in z0["ids"]]
    assert all(v in id2row for v in order), "missing ids in parts"
    lg = np.stack([id2row[v] for v in order]).astype(np.float32)
    ids = order
    sp = [id2sp[v] for v in order]
    assert sp == [str(v) for v in z0["species"]], "species order mismatch vs e05_emb.npz"
    np.savez_compressed(os.path.join(ROOT, "outputs", "e10_xcm_perch.npz"),
                        ids=np.array(ids), species=np.array(sp), logits=lg,
                        realm=z0["realm"], species_idx=z0["species_idx"], n_win=z0["n_win"])
    print("saved e10_xcm_perch.npz", lg.shape, flush=True)


if __name__ == "__main__":
    main()
