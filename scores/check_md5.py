"""Verify the score tables against scores/md5sums.txt.

For a file stored in parts (e1b_train_birdnet.npz.part-00..02) the MD5 is computed over the
concatenated parts, so the check works before or after running scores/join_parts.py.

Usage (from the repository root):
    python scores/check_md5.py
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ok = True
    n = 0
    for line in open(os.path.join(HERE, "md5sums.txt"), encoding="utf-8"):
        if not line.strip():
            continue
        h, rel = line.split()[0], line.split()[1]
        p = os.path.join(os.path.dirname(HERE), rel)
        if os.path.exists(p):
            got = hashlib.md5(open(p, "rb").read()).hexdigest()
        else:
            d, base = os.path.dirname(p), os.path.basename(p)
            parts = sorted(f for f in os.listdir(d) if f.startswith(base + ".part-")) if os.path.isdir(d) else []
            if not parts:
                print("MISSING", rel)
                ok = False
                continue
            hh = hashlib.md5()
            for f in parts:
                hh.update(open(os.path.join(d, f), "rb").read())
            got = hh.hexdigest()
        if got != h:
            print("MISMATCH", rel)
            ok = False
        n += 1
    print("md5 check:", n, "files", "OK" if ok else "FAILED")


if __name__ == "__main__":
    main()
