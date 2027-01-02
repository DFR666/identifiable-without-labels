"""E64a: download Xeno-canto focal recordings for the WGH/WABAD/A2O species (manifest from XCL metadata).

Downloads https://xeno-canto.org/<id>/download to data/xc_focal/XC<id>.mp3 (cached, resumable).
Parallel threads; skips existing non-empty files; logs failures to data/xc_focal/dl.log.
"""
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "xc_focal")
man = json.load(open(os.path.join(D, "manifest.json")))
ids = sorted(set(i for ds in man.values() for v in ds.values() for i in v))
print("total recordings", len(ids), flush=True)
lock = threading.Lock()
done = [0]
fail = []


def fetch(rid):
    out = os.path.join(D, f"XC{rid}.mp3")
    if os.path.exists(out) and os.path.getsize(out) > 2000:
        with lock:
            done[0] += 1
        return
    url = f"https://xeno-canto.org/{rid}/download"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if len(data) < 2000:
                raise IOError(f"short {len(data)}")
            with open(out + ".part", "wb") as f:
                f.write(data)
            os.replace(out + ".part", out)
            with lock:
                done[0] += 1
                if done[0] % 100 == 0:
                    print(f"{done[0]}/{len(ids)} done", flush=True)
            return
        except Exception as e:
            time.sleep(2 + 3 * attempt)
    with lock:
        fail.append(rid)
        done[0] += 1


t0 = time.time()
with ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(fetch, ids))
print("finished", done[0], "failed", len(fail), "elapsed", round(time.time() - t0), flush=True)
json.dump(fail, open(os.path.join(D, "failed.json"), "w"))
