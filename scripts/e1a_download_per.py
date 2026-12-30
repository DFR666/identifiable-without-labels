"""E1a: download PER test5s shard + first N train shards, extract to data/per/{test5s,train}/."""
import os
import sys
import tarfile
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = {"User-Agent": "Mozilla/5.0 (research)"}
BASE = "https://hf-mirror.com/datasets/DBD-research-group/BirdSet/resolve/data/PER/"
DST = os.path.join(ROOT, "data", "per")
os.makedirs(DST, exist_ok=True)
N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 3

jobs = [("PER_test5s_shard_0001.tar.gz", "test5s")] + [(f"PER_train_shard_{i:04d}.tar.gz", "train") for i in range(1, N_TRAIN + 1)]
for fn, sub in jobs:
    outd = os.path.join(DST, sub)
    marker = os.path.join(outd, f".{fn}.done")
    if os.path.exists(marker):
        print("skip", fn, "done", flush=True)
        continue
    os.makedirs(outd, exist_ok=True)
    tmp = os.path.join(DST, fn)
    t0 = time.time()
    with requests.get(BASE + fn, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(8 << 20):
                f.write(chunk)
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
                w.write(fobj.read())
            n += 1
    os.remove(tmp)
    open(marker, "w").write(str(n))
    print(fn, "->", sub, "files", n, "sec", round(time.time() - t0), flush=True)
print("done", flush=True)
