"""Verify the score tables against scores/md5sums.txt.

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
        if not os.path.exists(p):
            print("MISSING", rel)
            ok = False
            continue
        if hashlib.md5(open(p, "rb").read()).hexdigest() != h:
            print("MISMATCH", rel)
            ok = False
        n += 1
    print("md5 check:", n, "files", "OK" if ok else "FAILED")


if __name__ == "__main__":
    main()
