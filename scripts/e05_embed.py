"""E0.5: extract BirdNET + Perch embeddings for pilot recordings (data/xcm_pilot/<spdir>/*.ogg).

Saves outputs/e05_emb.npz. Resumable per species via outputs/e05_emb_parts/.
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from embed_lib import Embedder, load_audio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PILOT_DIR = os.path.join(ROOT, "data", "xcm_pilot")
PARTS = os.path.join(ROOT, "outputs", "e05_emb_parts")
os.makedirs(PARTS, exist_ok=True)


def main():
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    merge = "--no-merge" not in sys.argv[1:]
    meta = json.load(open(os.path.join(ROOT, "outputs", "e05_species_final.json"), encoding="utf-8"))
    species = meta["species"]
    if args:
        species = [c for c in args[0].split(",") if c.strip()]
    spdir = meta["spdir"]
    sp2idx = {c: i for i, c in enumerate(meta["species"])}

    df = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", "XCM_metadata.parquet")).reset_index()
    df["id"] = df["id"].astype(str)
    xc = df.set_index("id")[["quality", "length", "lat", "long"]].to_dict("index")

    def realm(la, lo):
        if lo >= 110 and la < 10:
            return "Australasian"
        if -20 <= lo < 55 and -35 <= la < 25:
            return "Afrotropical"
        if 55 <= lo < 110 and -10 <= la < 30:
            return "IndoMalayan"
        if la < 25 and -120 <= lo < -30:
            return "Neotropical"
        if la >= 25 and -170 <= lo < -50:
            return "Nearctic"
        if la >= 25 and -25 <= lo <= 180:
            return "Palearctic"
        return "Other"

    emb = Embedder(birdnet=True, perch=True)
    t0 = time.time()
    for si, c in enumerate(species):
        part = os.path.join(PARTS, f"{c}.npz")
        if os.path.exists(part):
            continue
        files = sorted(glob.glob(os.path.join(PILOT_DIR, spdir[c], "XC*.ogg")))
        ids, re, qu, dur, nw, bne, pce, bnl = [], [], [], [], [], [], [], []
        for f in files:
            xcid = os.path.basename(f)[2:-4]
            y48 = load_audio(f, 48000)
            e_b, l_b, nb = emb.birdnet(y48)
            y32 = load_audio(f, 32000)
            e_p, l_p, np_ = emb.perch(y32)
            ids.append(xcid)
            m = xc.get(xcid, {})
            la, lo = m.get("lat"), m.get("long")
            re.append(realm(float(la), float(lo)) if pd.notna(la) and pd.notna(lo) else "Other")
            qu.append(str(m.get("quality", "?")))
            dur.append(float(m.get("length", len(y48) / 48000)))
            nw.append(nb)
            bne.append(e_b.mean(axis=0))
            pce.append(e_p.mean(axis=0))
            bnl.append(l_b.mean(axis=0))
        if not ids:
            print("EMPTY", c, flush=True)
            continue
        np.savez_compressed(part, ids=np.array(ids), species=np.array([c] * len(ids)),
                            realm=np.array(re), quality=np.array(qu), duration=np.array(dur),
                            n_win=np.array(nw), bn_emb=np.stack(bne).astype(np.float32),
                            pc_emb=np.stack(pce).astype(np.float32),
                            bn_logits=np.stack(bnl).astype(np.float32))
        print(f"[{si + 1}/{len(species)}] {c} n={len(ids)} t={time.time() - t0:.0f}s", flush=True)

    if not merge:
        return
    # merge
    parts = sorted(glob.glob(os.path.join(PARTS, "*.npz")))
    keys = ["ids", "species", "realm", "quality", "duration", "n_win", "bn_emb", "pc_emb", "bn_logits"]
    out = {k: [] for k in keys}
    for p in parts:
        z = np.load(p, allow_pickle=True)
        for k in keys:
            out[k].append(z[k])
    merged = {k: np.concatenate(v) for k, v in out.items()}
    merged["species_idx"] = np.array([sp2idx[s] for s in merged["species"]])
    np.savez_compressed(os.path.join(ROOT, "outputs", "e05_emb.npz"), **merged)
    print("merged:", len(merged["ids"]), "files from", len(parts), "parts")


if __name__ == "__main__":
    main()
