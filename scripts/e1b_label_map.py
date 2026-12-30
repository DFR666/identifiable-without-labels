"""E1b: map PER 132 ebird codes to scientific names and BirdNET / Perch label indices.

Author: Fengrui Dong
Writes outputs/e1b_label_map.json
"""
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")


def classes():
    txt = open(os.path.join(ROOT, "data", "birdset_classes.py"), encoding="utf-8").read()
    m = re.search(r"^BIRD_NAMES_AMAZON_BASIN\s*=\s*\[", txt, re.M)
    s = m.end()
    e = txt.find("]", s)
    return [x.strip().strip("'\"") for x in txt[s:e].split(",") if x.strip()]


def main():
    cls = classes()
    df = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", "XCM_metadata.parquet")).reset_index()
    df["spdir"] = df["filepath"].astype(str).str.split("/").str[-2]
    code2dir = df.groupby("ebird_code")["spdir"].agg(lambda s: s.value_counts().index[0]).to_dict()
    bn = [l.strip() for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    pc = [l.strip() for l in open(os.path.join(ROOT, "models", "perch_v2_labels.txt"), encoding="utf-8")][1:]
    bn_idx = {}
    for i, l in enumerate(bn):
        bn_idx.setdefault(l.split("_")[0], i)
    pc_idx = {}
    for i, l in enumerate(pc):
        pc_idx.setdefault(l.split("_")[0], i)

    out = {"classes": cls, "sci": [], "bn_idx": [], "pc_idx": []}
    for c in cls:
        parts = code2dir[c].split("_")
        sci = parts[0].capitalize() + " " + " ".join(parts[1:])
        out["sci"].append(sci)
        out["bn_idx"].append(bn_idx.get(sci))
        out["pc_idx"].append(pc_idx.get(sci))
    n_bn = sum(v is not None for v in out["bn_idx"])
    n_pc = sum(v is not None for v in out["pc_idx"])
    out["n_bn_mapped"] = n_bn
    out["n_pc_mapped"] = n_pc
    with open(os.path.join(OUT, "e1b_label_map.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("classes", len(cls), "bn mapped", n_bn, "perch mapped", n_pc)
    print("bn missing:", [c for c, v in zip(cls, out["bn_idx"]) if v is None])
    print("pc missing:", [c for c, v in zip(cls, out["pc_idx"]) if v is None])


if __name__ == "__main__":
    main()
