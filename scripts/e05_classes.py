"""Fetch BirdSet classes.py and check XCM class order (first classes vs shard 1 species parus_major)."""
import os
import re

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = {"User-Agent": "Mozilla/5.0 (research)"}
txt = requests.get("https://hf-mirror.com/datasets/DBD-research-group/BirdSet/resolve/main/classes.py",
                   headers=H, timeout=40).text
open(os.path.join(ROOT, "data", "birdset_classes.py"), "w", encoding="utf-8").write(txt)
print("len", len(txt))
for m in re.finditer(r"^(BIRD_NAMES_[A-Z0-9_]+)\s*=\s*\[", txt, re.M):
    name = m.group(1)
    start = m.end()
    end = txt.find("]", start)
    items = [x.strip().strip("'\"") for x in txt[start:end].split(",") if x.strip()]
    print(name, len(items), items[:6])
