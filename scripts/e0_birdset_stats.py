"""BirdSet metadata statistics: multi-label degree, species counts, geo coverage, shard sizes."""
import ast
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "data", "birdset_meta")


def parse_list(v):
    if isinstance(v, list):
        return v
    if v is None:
        return []
    s = str(v)
    try:
        x = ast.literal_eval(s)
        return x if isinstance(x, list) else [x]
    except Exception:
        return []


out = {}
for fn in ["PER_metadata_test_5s.parquet", "NES_metadata_test_5s.parquet", "HSN_metadata_test_5s.parquet",
           "UHH_metadata_test_5s.parquet"]:
    df = pd.read_parquet(os.path.join(DIR, fn))
    ml = df["ebird_code_multilabel"].map(parse_list)
    deg = ml.map(len)
    sp = sorted({x for lst in ml for x in lst})
    out[fn] = {"rows": int(len(df)), "n_species": len(sp),
               "frac_ge2_labels": round(float((deg >= 2).mean()), 4),
               "mean_labels": round(float(deg.mean()), 3), "max_labels": int(deg.max()),
               "lat_nonnull": int(df["lat"].notna().sum()), "long_nonnull": int(df["long"].notna().sum()),
               "sources": df["source"].astype(str).value_counts().head(5).to_dict() if "source" in df else None}

df = pd.read_parquet(os.path.join(DIR, "XCM_metadata.parquet"))
out["XCM_metadata.parquet"] = {
    "rows": int(len(df)), "n_species": int(df["ebird_code"].nunique()),
    "lat_nonnull": int(df["lat"].notna().sum()),
    "quality": df["quality"].astype(str).value_counts().head(6).to_dict(),
    "microphone_top": df["microphone"].astype(str).value_counts().head(5).to_dict(),
    "licence_top": df["license"].astype(str).value_counts().head(4).to_dict() if "license" in df else None,
    "region_guess": df["source"].astype(str).value_counts().head(8).to_dict() if "source" in df else None,
}
df = pd.read_parquet(os.path.join(DIR, "PER_metadata_train.parquet"))
out["PER_metadata_train.parquet"] = {
    "rows": int(len(df)), "n_species": int(df["ebird_code"].nunique()),
    "quality": df["quality"].astype(str).value_counts().head(6).to_dict(),
    "lat_nonnull": int(df["lat"].notna().sum()),
}
df = pd.read_parquet(os.path.join(DIR, "NES_metadata_train.parquet"))
out["NES_metadata_train.parquet"] = {
    "rows": int(len(df)), "n_species": int(df["ebird_code"].nunique()),
    "quality": df["quality"].astype(str).value_counts().head(6).to_dict(),
    "lat_nonnull": int(df["lat"].notna().sum()),
}

# shard sizes from tree
tree = json.load(open(os.path.join(ROOT, "outputs", "e0_birdset_tree.json")))
sizes = {}
for it in tree:
    p = it["path"]
    if p.endswith(".tar.gz"):
        key = p.split("/")[0] + "_" + ("test" if "_test" in p else ("test5s" if "test5s" in p else "train"))
        sizes.setdefault(key, {"n": 0, "gb": 0.0})
        sizes[key]["n"] += 1
        sizes[key]["gb"] += it["size"] / 1e9
out["shard_sizes_gb"] = {k: {"n": v["n"], "gb": round(v["gb"], 2)} for k, v in sizes.items()}

with open(os.path.join(ROOT, "outputs", "e0_birdset_stats.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
