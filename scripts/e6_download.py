"""E6: download BirdSet soundscape datasets (test5s + focal train) and metadata for NES / UHH / HSN.

Author: Fengrui Dong

Usage: python e6_download.py NES|UHH|HSN
Extracts to data/scapes/<DS>/{test5s,train}/ and copies metadata to data/birdset_meta/.
Resumable via .<file>.done markers.
"""
import json
import os
import shutil
import sys
import tarfile
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = {"User-Agent": "Mozilla/5.0 (research)"}
BASE = "https://hf-mirror.com/datasets/DBD-research-group/BirdSet/resolve/data/"
META = os.path.join(ROOT, "data", "birdset_meta")
DST_ROOT = os.path.join(ROOT, "data", "scapes")

SHARDS = {
    "NES": {"test5s": [1], "train": list(range(1, 14))},
    "UHH": {"test5s": [1], "train": [1, 2, 3, 4, 5, 8]},
    "HSN": {"test5s": [1], "train": list(range(1, 8))},
}


def download(url, tmp):
    t0 = time.time()
    with requests.get(url, stream=True, timeout=180, headers=H) as r:
        r.raise_for_status()
        n = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(8 << 20):
                f.write(chunk)
                n += len(chunk)
    return n, time.time() - t0


def main():
    ds = sys.argv[1]
    if ds not in SHARDS:
        raise SystemExit("unknown dataset")
    os.makedirs(META, exist_ok=True)
    os.makedirs(DST_ROOT, exist_ok=True)
    # metadata
    for fn in [f"{ds}_metadata_test_5s.parquet", f"{ds}_metadata_train.parquet"]:
        outp = os.path.join(META, fn)
        if os.path.exists(outp) and os.path.getsize(outp) > 1000:
            print("meta exists", fn, flush=True)
            continue
        tmp = os.path.join(META, fn + ".tmp")
        n, dt = download(BASE + f"{ds}/{fn}", tmp)
        os.replace(tmp, outp)
        print("meta", fn, n, "bytes", round(dt, 1), "s", flush=True)

    dst = os.path.join(DST_ROOT, ds)
    jobs = [(f"{ds}_test5s_shard_{i:04d}.tar.gz", "test5s") for i in SHARDS[ds]["test5s"]]
    jobs += [(f"{ds}_train_shard_{i:04d}.tar.gz", "train") for i in SHARDS[ds]["train"]]
    for fn, sub in jobs:
        outd = os.path.join(dst, sub)
        os.makedirs(outd, exist_ok=True)
        marker = os.path.join(outd, f".{fn}.done")
        if os.path.exists(marker):
            print("skip", fn, flush=True)
            continue
        tmp = os.path.join(dst, fn)
        t0 = time.time()
        nbytes, dt = download(BASE + f"{ds}/{fn}", tmp)
        n = 0
        with tarfile.open(tmp, "r:gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                base = os.path.basename(m.name)
                outp = os.path.join(outd, base)
                if os.path.exists(outp):
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                with open(outp, "wb") as w:
                    shutil.copyfileobj(fobj, w)
                n += 1
        os.remove(tmp)
        open(marker, "w").write(str(n))
        print(fn, "->", sub, "files", n, "dl+extract", round(time.time() - t0), "s",
              "MB/s", round(nbytes / 1e6 / max(dt, 1e-6), 1), flush=True)
    print("done", ds, flush=True)


if __name__ == "__main__":
    main()
