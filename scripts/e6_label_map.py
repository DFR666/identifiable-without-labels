"""E6: map ebird codes of the four BirdSet soundscape datasets to scientific names and
BirdNET / Perch label indices.

Author: Fengrui Dong

Datasets: PER (Amazon Basin), NES (Columbia Costa Rica), UHH (Hawaii), HSN (High Sierras).
Scientific names are taken from the XCM metadata directory names (Genus_species); two Hawaii
codes absent from XCM are filled from the BirdNET label list (Garrulax canorus, Leiothrix lutea).
Writes outputs/e6_label_map.json
"""
import ast
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

DS_LIST = ["PER", "NES", "UHH", "HSN"]
CLASS_KEY = {
    "PER": "BIRD_NAMES_AMAZON_BASIN",
    "NES": "BIRD_NAMES_COLUMBIA_COSTA_RICA",
    "UHH": "BIRD_NAMES_HAWAII",
    "HSN": "BIRD_NAMES_HIGH_SIERRAS",
}
OVERRIDE = {"melthr": "Garrulax canorus", "reblei": "Leiothrix lutea"}


def class_lists():
    txt = open(os.path.join(ROOT, "data", "birdset_classes.py"), encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"^([A-Z_]+)\s*=\s*(\[.*?\])\s*$", txt, re.M | re.S):
        try:
            out[m.group(1)] = ast.literal_eval(m.group(2))
        except Exception:
            pass
    return out


def main():
    lists = class_lists()
    df = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", "XCM_metadata.parquet")).reset_index()
    df["spdir"] = df["filepath"].astype(str).str.split("/").str[-2]
    code2dir = df.groupby("ebird_code")["spdir"].agg(lambda s: s.value_counts().index[0]).to_dict()
    bn = [l.strip() for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    pc = [l.strip() for l in open(os.path.join(ROOT, "models", "perch_v2_labels.txt"), encoding="utf-8")][1:]
    bn_idx, pc_idx = {}, {}
    for i, l in enumerate(bn):
        bn_idx.setdefault(l.split("_")[0], i)
    for i, l in enumerate(pc):
        pc_idx.setdefault(l.split("_")[0], i)

    out = {"datasets": {}}
    for ds in DS_LIST:
        cls = lists[CLASS_KEY[ds]]
        sci, bi, pi = [], [], []
        miss = []
        for c in cls:
            if c in code2dir:
                parts = code2dir[c].split("_")
                s = parts[0].capitalize() + " " + " ".join(parts[1:])
            elif c in OVERRIDE:
                s = OVERRIDE[c]
            else:
                s = None
                miss.append(c)
            sci.append(s)
            bi.append(bn_idx.get(s) if s else None)
            pi.append(pc_idx.get(s) if s else None)
        rec = {
            "classes": cls, "sci": sci, "bn_idx": bi, "pc_idx": pi,
            "n_bn_mapped": sum(v is not None for v in bi),
            "n_pc_mapped": sum(v is not None for v in pi),
        }
        out["datasets"][ds] = rec
        print(ds, "classes", len(cls), "bn", rec["n_bn_mapped"], "pc", rec["n_pc_mapped"],
              "no_sci", miss,
              "bn_miss", [c for c, v in zip(cls, bi) if v is None],
              "pc_miss", [c for c, v in zip(cls, pi) if v is None], flush=True)
    with open(os.path.join(OUT, "e6_label_map.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
