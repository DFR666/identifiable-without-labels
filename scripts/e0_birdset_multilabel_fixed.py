"""Recompute BirdSet multi-label degree correctly (values are numpy arrays of ebird codes)."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "data", "birdset_meta")


def to_list(v):
    if isinstance(v, np.ndarray):
        return [str(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    if v is None:
        return []
    s = str(v).strip()
    if s in ("", "[]", "None", "nan"):
        return []
    if s.startswith("[") and s.endswith("]"):
        return [x.strip().strip("'\"") for x in s[1:-1].split(",") if x.strip()]
    return [s]


out = {}
for fn in ["PER_metadata_test_5s.parquet", "NES_metadata_test_5s.parquet", "HSN_metadata_test_5s.parquet",
           "UHH_metadata_test_5s.parquet"]:
    df = pd.read_parquet(os.path.join(DIR, fn)).reset_index()
    df["labs"] = df["ebird_code_multilabel"].map(to_list)
    deg = df["labs"].map(len)
    sp = sorted({x for lst in df["labs"] for x in lst})
    df["rec"] = df["filepath"].str.rsplit("_", n=2).str[0]
    # 30 s windows: group 6 consecutive segments by (rec, floor(start_index/6)) using filename tail
    tail = df["filepath"].str.rsplit("_", n=2).str[-2].astype(int)
    df["win"] = df["rec"] + "_" + (tail // 6).astype(str)
    gw = df.groupby("win")["labs"].apply(lambda s: sorted({x for lst in s for x in lst}))
    dw = gw.map(len)
    out[fn] = {
        "segments": int(len(df)), "species": len(sp),
        "seg_with_label_frac": round(float((deg >= 1).mean()), 4),
        "seg_ge2_frac": round(float((deg >= 2).mean()), 4),
        "seg_mean_labels": round(float(deg.mean()), 3), "seg_max_labels": int(deg.max()),
        "seg_deg_hist": {int(k): int(v) for k, v in deg.value_counts().sort_index().items()},
        "windows_30s": int(len(gw)),
        "win_ge2_frac": round(float((dw >= 2).mean()), 4),
        "win_mean_labels": round(float(dw.mean()), 3),
        "examples": [lst for lst in df["labs"] if len(lst) >= 2][:3],
    }

with open(os.path.join(ROOT, "outputs", "e0_birdset_multilabel_fixed.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False)[:3500])
