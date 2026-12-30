"""Match selected species to shards using the first-species probe table."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
first = json.load(open(os.path.join(ROOT, "outputs", "e05_shard_first.json"), encoding="utf-8"))
seq = {int(k): v.get("spdir") for k, v in first.items()}
smap = json.load(open(os.path.join(ROOT, "outputs", "e05_shard_map.json"), encoding="utf-8"))
for r in smap["rows"]:
    sh = [k for k, v in seq.items() if v == r["spdir"]]
    print(r["species"], r["spdir"], "n=", r["n"], "first_in_shards=", sh)
missing = sorted(k for k, v in seq.items() if v is None)
print("missing shards:", missing)
