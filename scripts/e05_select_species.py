"""E0.5 species selection + XCM shard mapping check.

- realm assignment from lat/lon (rough boxes, same as e0_xcm_geo.py)
- species with >=30 A/B recordings in BOTH Nearctic and Neotropical
- pick top-25 by min(count_N, count_Neo)
- estimate metadata row ranges per species -> shard indices (XCM has 182 shards, ~493 rows each)
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "e05_species.json")


def realm(la, lo):
    if lo >= 110 and la < 10:
        return "Australasian"
    if -20 <= lo < 55 and -35 <= la < 25:
        return "Afrotropical"
    if 55 <= lo < 110 and -10 <= la < 30:
        return "IndoMalayan"
    if la < 25 and -120 <= lo < -30:
        return "Neotropical"
    if la >= 25 and -170 <= lo < -50:
        return "Nearctic"
    if la >= 25 and -25 <= lo <= 180:
        return "Palearctic"
    return "Other"


df = pd.read_parquet(os.path.join(ROOT, "data", "birdset_meta", "XCM_metadata.parquet")).reset_index()
df = df[df["lat"].notna() & df["long"].notna()].copy()
df["realm"] = [realm(a, b) for a, b in zip(df["lat"].astype(float), df["long"].astype(float))]
df["quality"] = df["quality"].astype(str)
df = df[df["quality"].isin(["A", "B"])].reset_index(drop=True)
df["row"] = np.arange(len(df))

ct = df[df["realm"].isin(["Nearctic", "Neotropical"])].groupby(["ebird_code", "realm"]).size().unstack(fill_value=0)
ct["minc"] = ct[["Nearctic", "Neotropical"]].min(axis=1)
elig = ct[ct["minc"] >= 30].sort_values("minc", ascending=False)
print("eligible species:", len(elig))

# check metadata order vs filepath
fp = df["filepath"].astype(str)
sorted_ok = bool((fp.values == np.sort(fp.values)).all())
print("metadata sorted by filepath:", sorted_ok)

N_SHARDS = 182
rows_per_shard = len(df) / N_SHARDS
print("rows", len(df), "rows/shard", round(rows_per_shard, 1))

sel = elig.head(25).copy()
recs = []
for sp, r in sel.iterrows():
    sub = df[df["ebird_code"] == sp]
    for rm in ["Nearctic", "Neotropical"]:
        s = sub[sub["realm"] == rm]
        recs.append({"species": sp, "realm": rm, "n": int(len(s)),
                     "row_min": int(s["row"].min()), "row_max": int(s["row"].max()),
                     "shard_min": int(s["row"].min() // rows_per_shard),
                     "shard_max": int(s["row"].max() // rows_per_shard)})
recs = pd.DataFrame(recs)
shards = sorted({k for _, r in recs.iterrows() for k in range(r["shard_min"], r["shard_max"] + 1)})
out = {
    "n_eligible": int(len(elig)),
    "eligible_species": elig.index.tolist(),
    "selected": sel.reset_index().to_dict(orient="records"),
    "n_selected": int(len(sel)),
    "records_per_species": recs.to_dict(orient="records"),
    "n_shards": len(shards),
    "shards": shards,
    "est_download_gb": round(len(shards) * 95.89 / N_SHARDS, 2),
    "rows_total_ab": int(len(df)),
    "metadata_sorted_by_filepath": sorted_ok,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k not in ("records_per_species", "eligible_species", "selected")},
                 indent=1, ensure_ascii=False))
print(sel.head(25).to_string())
print("shards:", shards)
