# E55 cross-taxa pilot: AnuraSet (two sites, INCT17 and INCT20955)

BirdMAE-XCL 768-d embeddings + source-trained multi-label logistic regression (5-fold OOF by recording); date split within each site; every 10 s a 5 s clip.

| Site | K | Source/Target recordings | Source/Target clips | Labels/clip (src→tgt) | Target multi-label | TV | AGME | Mean sig | Mean cs | Anchor | Protocol r (rule) | TV | Mass ratio | PMT / raw macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| INCT17 | 15 | 160/194 | 960/1164 | 3.20→2.50 | 0.674 | 0.169 | 0.988 | 0.985 | 0.948 | 0.867 | 0.971 (three-way average) | 0.093 | 0.86 | 0.501 / 0.261 |
| INCT20955 | 10 | 227/245 | 1362/1470 | 2.76→2.07 | 0.627 | 0.250 | 0.922 | 0.965 | 0.975 | 0.925 | 0.981 (three-way average) | 0.118 | 0.87 | 0.347 / 0.228 |

Per-site estimator tables: `e55_anura_INCT17.md`, `e55_anura_INCT20955.md`.
