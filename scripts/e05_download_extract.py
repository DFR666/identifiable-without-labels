"""E0.5: rolling download of XCM shards for selected species; extract only target recordings (A/B, Nearctic/Neotropical).

Resumable: tracks processed shards in outputs/e05_shards_done.json; skips already-extracted files.
Usage: python scripts/e05_download_extract.py [--cap 80] [--shards 31,32,...]
"""
import argparse
import io
import json
import os
import tarfile
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = {"User-Agent": "Mozilla/5.0 (research)"}
BASE = "https://hf-mirror.com/datasets/DBD-research-group/BirdSet/resolve/data/XCM/"
SHARD_DIR = os.path.join(ROOT, "data", "xcm_shards")
PILOT_DIR = os.path.join(ROOT, "data", "xcm_pilot")
LOG = os.path.join(ROOT, "outputs", "e05_shards_done.json")
os.makedirs(SHARD_DIR, exist_ok=True)
os.makedirs(PILOT_DIR, exist_ok=True)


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=80, help="max recordings per (species, realm)")
    ap.add_argument("--shards", type=str, default="", help="comma list; default from e05_shard_map.json")
    args = ap.parse_args()

    sel = json.load(open(os.path.join(ROOT, "outputs", "e05_species.json"), encoding="utf-8"))
    sel_sp = [r["ebird_code"] for r in sel["selected"]]
    smap = json.load(open(os.path.join(ROOT, "outputs", "e05_shard_map.json"), encoding="utf-8"))
    if args.shards:
        shards = [int(x) for x in args.shards.split(",") if x.strip()]
    else:
        shards = sorted({k for r in smap["rows"] for k in range(r["shard_est_start"], r["shard_est_end"] + 1)})

    df = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", "XCM_metadata.parquet")).reset_index()
    df["realm"] = [realm(float(a), float(b)) if pd.notna(a) and pd.notna(b) else "Other"
                   for a, b in zip(df["lat"], df["long"])]
    df = df[df["ebird_code"].astype(str).isin(sel_sp) & df["quality"].astype(str).isin(["A", "B"])
            & df["realm"].isin(["Nearctic", "Neotropical"])]
    info = {}
    for _, r in df.iterrows():
        xcid = str(r["id"])
        info[xcid] = {"species": str(r["ebird_code"]), "realm": r["realm"], "quality": str(r["quality"])}

    done = json.load(open(LOG, encoding="utf-8")) if os.path.exists(LOG) else {}

    # current extracted counts
    def counts():
        c = {(sp, rm): 0 for sp in sel_sp for rm in ["Nearctic", "Neotropical"]}
        for sp in sel_sp:
            d = os.path.join(PILOT_DIR, sp)
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                xcid = fn.replace("XC", "").replace(".ogg", "")
                if xcid in info:
                    c[(info[xcid]["species"], info[xcid]["realm"])] += 1
        return c

    t_all = time.time()
    for si, sh in enumerate(shards, 1):
        key = f"XCM_shard_{sh:04d}"
        if done.get(key, {}).get("processed"):
            continue
        c = counts()
        need = any(c[(sp, rm)] < args.cap for sp in sel_sp for rm in ["Nearctic", "Neotropical"])
        if not need:
            break
        url = f"{BASE}{key}.tar.gz"
        dst = os.path.join(SHARD_DIR, f"{key}.tar.gz")
        t0 = time.time()
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dst + ".part", "wb") as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
            os.replace(dst + ".part", dst)
        except Exception as e:  # noqa
            print("DOWNLOAD FAIL", key, str(e)[:120], flush=True)
            continue
        t_dl = time.time() - t0

        got = 0
        per_sp = {}
        all_sp = {}
        c = counts()
        try:
            with tarfile.open(dst, "r|gz") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    base = os.path.basename(m.name)
                    if not (base.startswith("XC") and base.endswith(".ogg")):
                        continue
                    parts = m.name.split("/")
                    d = parts[-2] if len(parts) >= 2 else "?"
                    all_sp[d] = all_sp.get(d, 0) + 1
                    xcid = base[2:-4]
                    it = info.get(xcid)
                    if it is None:
                        continue
                    sp, rm = it["species"], it["realm"]
                    if c[(sp, rm)] >= args.cap:
                        continue
                    outd = os.path.join(PILOT_DIR, sp)
                    os.makedirs(outd, exist_ok=True)
                    outp = os.path.join(outd, base)
                    if not os.path.exists(outp):
                        fobj = tf.extractfile(m)
                        if fobj is None:
                            continue
                        with open(outp, "wb") as w:
                            w.write(fobj.read())
                        got += 1
                        c[(sp, rm)] += 1
                    per_sp[sp] = per_sp.get(sp, 0) + 1
        except Exception as e:  # noqa
            print("TAR FAIL", key, str(e)[:120], flush=True)
        os.remove(dst)
        done[key] = {"processed": True, "extracted": got, "sec": round(time.time() - t0, 1),
                     "species_dirs": all_sp}
        with open(LOG, "w", encoding="utf-8") as f:
            json.dump(done, f, indent=1)
        print(f"[{si}/{len(shards)}] {key} dl={t_dl:.0f}s extracted={got} species_dirs={all_sp} total={time.time() - t_all:.0f}s", flush=True)

    c = counts()
    print("=== counts per species/realm ===")
    for sp in sel_sp:
        print(sp, "Nearctic", c[(sp, "Nearctic")], "Neotropical", c[(sp, "Neotropical")])


if __name__ == "__main__":
    main()
