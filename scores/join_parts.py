"""Reassemble split score tables (scores/*.npz.part-XX) and verify MD5 checksums.

Usage (from the repository root):
    python scores/join_parts.py        # writes scores/e1b_train_birdnet.npz, then checks all MD5s
    python scores/join_parts.py --check   # only verify md5sums.txt (split file hashed from its parts)
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def join_all():
    parts = {}
    for f in sorted(os.listdir(HERE)):
        m = re.match(r"^(.+\.npz)\.part-(\d+)$", f)
        if m:
            parts.setdefault(m.group(1), []).append(f)
    for name, fs in parts.items():
        fs.sort()
        out = os.path.join(HERE, name)
        with open(out, "wb") as fo:
            for f in fs:
                with open(os.path.join(HERE, f), "rb") as fi:
                    fo.write(fi.read())
        print("reassembled", name, "from", len(fs), "parts")


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check():
    ok = True
    n = 0
    for line in open(os.path.join(HERE, "md5sums.txt"), encoding="utf-8"):
        if not line.strip():
            continue
        h, rel = line.split()[0], line.split()[1]
        p = os.path.join(os.path.dirname(HERE), rel)
        if os.path.exists(p):
            got = md5_of(p)
        else:
            parts = sorted(f for f in os.listdir(os.path.dirname(p)) if f.startswith(os.path.basename(p) + ".part-"))
            if not parts:
                print("MISSING", rel)
                ok = False
                continue
            hh = hashlib.md5()
            for f in parts:
                with open(os.path.join(os.path.dirname(p), f), "rb") as fi:
                    for chunk in iter(lambda: fi.read(1 << 20), b""):
                        hh.update(chunk)
            got = hh.hexdigest()
        if got != h:
            print("MISMATCH", rel)
            ok = False
        n += 1
    print("md5 check:", n, "files", "OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    if "--check" not in sys.argv:
        join_all()
    check()
