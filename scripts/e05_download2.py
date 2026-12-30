"""E0.5: download XCM shards for the 20 pilot species (shards known from first-member probe), extract target recordings.

Outputs: data/xcm_pilot/<spdir>/XC*.ogg ; outputs/e05_species_final.json ; outputs/e05_dl_log.json
"""
import json
import os
import sys
import tarfile
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = {"User-Agent": "Mozilla/5.0 (research)"}
BASE = "https://hf-mirror.com/datasets/DBD-research-group/BirdSet/resolve/data/XCM/"
SHARD_DIR = os.path.join(ROOT, "data", "xcm_shards")
PILOT_DIR = os.path.join(ROOT, "data", "xcm_pilot")
LOG = os.path.join(ROOT, "outputs", "e05_dl_log.json")
os.makedirs(SHARD_DIR, exist_ok=True)
os.makedirs(PILOT_DIR, exist_ok=True)
CAP = 80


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


def main():
    df = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", "XCM_metadata.parquet")).reset_index()
    df["ebird_code"] = df["ebird_code"].astype(str)
    df["spdir"] = df["filepath"].astype(str).str.split("/").str[-2]
    dir_of = df.groupby("ebird_code")["spdir"].agg(lambda s: s.value_counts().index[0]).to_dict()
    df["realm"] = [realm(float(a), float(b)) if pd.notna(a) and pd.notna(b) else "Other"
                   for a, b in zip(df["lat"], df["long"])]
    first = json.load(open(os.path.join(ROOT, "outputs", "e05_shard_first.json"), encoding="utf-8"))
    seq = {int(k): v.get("spdir") for k, v in first.items()}
    obs = {}
    for k in sorted(seq):
        if seq[k] and seq[k] not in obs:
            obs[seq[k]] = k
    elig = json.load(open(os.path.join(ROOT, "outputs", "e05_species.json"), encoding="utf-8"))["eligible_species"]
    sel = [c for c in elig if dir_of.get(c) in obs]
    # shard list per species: first shard k .. last consecutive shard whose first species is the same
    sp_shards = {}
    for c in sel:
        d = dir_of[c]
        k = obs[d]
        ks = [k]
        while seq.get(k + 1) == d:
            k += 1
            ks.append(k)
        sp_shards[c] = ks
    shards = sorted({k for ks in sp_shards.values() for k in ks})
    if len(sys.argv) > 1:
        shards = [int(x) for x in sys.argv[1].split(",") if x.strip()]
    meta = {"species": sel, "sp_shards": sp_shards, "shards": shards,
            "spdir": {c: dir_of[c] for c in sel}}
    with open(os.path.join(ROOT, "outputs", "e05_species_final.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print("species:", len(sel), "shards:", len(shards), shards, flush=True)

    info = {}
    sub = df[df["ebird_code"].isin(sel) & df["quality"].astype(str).isin(["A", "B"])
             & df["realm"].isin(["Nearctic", "Neotropical"])]
    for _, r in sub.iterrows():
        info[str(r["id"])] = {"species": str(r["ebird_code"]), "realm": r["realm"]}

    done = json.load(open(LOG, encoding="utf-8")) if os.path.exists(LOG) else {}
    t_all = time.time()
    for si, sh in enumerate(shards, 1):
        key = f"XCM_shard_{sh:04d}"
        if done.get(key, {}).get("processed"):
            continue
        dst = os.path.join(SHARD_DIR, f"{key}.tar.gz")
        t0 = time.time()
        with requests.get(f"{BASE}{key}.tar.gz", stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dst + ".part", "wb") as f:
                for chunk in r.iter_content(8 << 20):
                    f.write(chunk)
        os.replace(dst + ".part", dst)
        got = 0
        allsp = {}
        cnt = {(c, rm): 0 for c in sel for rm in ["Nearctic", "Neotropical"]}
        for c in sel:
            d = os.path.join(PILOT_DIR, dir_of[c])
            if os.path.isdir(d):
                for fn in os.listdir(d):
                    xcid = fn[2:-4]
                    if xcid in info and info[xcid]["species"] == c:
                        cnt[(c, info[xcid]["realm"])] += 1
        with tarfile.open(dst, "r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                base = os.path.basename(m.name)
                if not (base.startswith("XC") and base.endswith(".ogg")):
                    continue
                parts = m.name.split("/")
                if len(parts) < 2:
                    continue
                allsp[parts[-2]] = allsp.get(parts[-2], 0) + 1
                xcid = base[2:-4]
                it = info.get(xcid)
                if it is None:
                    continue
                sp, rm = it["species"], it["realm"]
                if cnt[(sp, rm)] >= CAP:
                    continue
                outd = os.path.join(PILOT_DIR, dir_of[sp])
                os.makedirs(outd, exist_ok=True)
                outp = os.path.join(outd, base)
                if os.path.exists(outp):
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                with open(outp, "wb") as w:
                    w.write(fobj.read())
                cnt[(sp, rm)] += 1
                got += 1
        os.remove(dst)
        done[key] = {"processed": True, "extracted": got, "species_dirs": allsp}
        with open(LOG, "w", encoding="utf-8") as f:
            json.dump(done, f, indent=1)
        print(f"[{si}/{len(shards)}] {key} extracted={got} dirs={allsp} t={time.time() - t_all:.0f}s", flush=True)

    print("=== counts ===")
    for c in sel:
        d = os.path.join(PILOT_DIR, dir_of[c])
        n_n = n_ne = 0
        if os.path.isdir(d):
            for fn in os.listdir(d):
                xcid = fn[2:-4]
                if xcid in info:
                    if info[xcid]["realm"] == "Nearctic":
                        n_n += 1
                    else:
                        n_ne += 1
        print(c, "Nearctic", n_n, "Neotropical", n_ne, flush=True)


if __name__ == "__main__":
    main()
