"""Parallel chunked downloader for large Zenodo files (HTTP Range requests, multiple threads).

Usage: python dl_zenodo.py <url> <out_path> <size_bytes> [n_threads]
"""
import os
import sys
import threading
import time
import urllib.request

CHUNK = 8 * 1024 * 1024


def fetch(url, start, end, path, lock, prog):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} vs {end - start + 1}")
            with open(path, "r+b") as f:
                f.seek(start)
                f.write(data)
            with lock:
                prog[0] += len(data)
            return
        except Exception as e:
            time.sleep(2 + attempt * 3)
    raise RuntimeError(f"failed range {start}-{end}")


def main():
    url, out, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
    nthreads = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    if os.path.exists(out) and os.path.getsize(out) == size:
        print("already complete", out, flush=True)
        return
    with open(out, "wb") as f:
        f.truncate(size)
    lock = threading.Lock()
    prog = [0]
    ranges = [(s, min(s + CHUNK - 1, size - 1)) for s in range(0, size, CHUNK)]
    idx = [0]
    done = [0]
    failed = []

    def worker():
        while True:
            with lock:
                if idx[0] >= len(ranges):
                    return
                s, e = ranges[idx[0]]
                idx[0] += 1
            try:
                fetch(url, s, e, out, lock, prog)
                with lock:
                    done[0] += 1
            except Exception as ex:
                with lock:
                    failed.append((s, e, str(ex)))
                return

    ths = [threading.Thread(target=worker, daemon=True) for _ in range(nthreads)]
    t0 = time.time()
    for t in ths:
        t.start()
    while any(t.is_alive() for t in ths):
        time.sleep(15)
        el = max(time.time() - t0, 1e-9)
        print(f"{os.path.basename(out)}: {prog[0]/1e6:.1f}/{size/1e6:.1f} MB  {prog[0]/1e6/el:.2f} MB/s", flush=True)
    for t in ths:
        t.join()
    assert os.path.getsize(out) == size
    if failed:
        raise RuntimeError(f"{len(failed)} chunks failed, first: {failed[0]}")
    print("DONE", out, f"{size/1e6:.1f} MB in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
