# Zero-shot score tables

Frozen-model score tables used by the analyses in the manuscript. All tables were produced by
the scripts in `scripts/` (zero-shot inference on CPU with ONNX Runtime). The pipeline scripts
read them from `outputs/` with the relative paths shown below.

The directory contains the complete BirdSet and Xeno-canto score tables, including clip
embeddings and mapped logits (about 1.5 GB). One file (`e1b_train_birdnet.npz`, 233 MB) exceeds
GitHub's 100 MB file limit and is stored in three parts; reassemble it with
`python scores/join_parts.py` (see below).

## BirdSet soundscapes and focal source recordings (`scores/` -> `outputs/`)

| File(s) | Contents (keys) | Notes |
|---|---|---|
| `e6_scores/<DS>_{train,test,unlab}_{birdnet,perch}_s0_c*.npz` | `emb` (n, 1024 or 1536), `logits` (n, K), `y` (n, K), `files` (n,) | DS = PER (unlab only), NES, UHH, HSN; K = mapped classes (PER 130/129, NES 87/87, UHH 27/27, HSN 21/21 for BirdNET/Perch); chunks in file-name order |
| `e2b_zs_parts/zs_{birdnet,perch}_s*.npz` | `logits` (n, 132), `y` (n, 132), `files` (n,) | PER focal source logits (mapped columns of the 132 PER classes) |
| `e1a_test_emb.npz` | `emb` (13557, 1024), `logits` (13557, 132), `y` (13557, 132), `files` (13557,) | PER soundscape test set, BirdNET v2.4 embeddings and mapped logits (NaN on the 2 unmapped classes) |
| `e1b_test_perch.npz` | `emb` (13557, 1536), `logits` (13557, 132), `y` (13557, 132), `files` (13557,) | PER soundscape test set, Perch v2 |
| `e1b_train_perch.npz` | `emb` (16802, 1536), `y` (16802, 132), `files` (16802,) | PER focal recordings, Perch v2 |
| `e1b_train_birdnet.npz.part-00..02` -> `e1b_train_birdnet.npz` | `emb` (72273, 1024), `y` (72273, 132), `files` (72273,) | PER focal recordings, BirdNET v2.4 windows; split into three parts, join before use |
| `e1a_train_emb.npz` | `emb` (23059, 1024), `y` (23059, 132), `files` (23059,) | PER focal recordings, BirdNET v2.4 (first window) |
| `e1a_test_probs.npz` | `prob` (13557, 132), `y` (13557, 132) | PER soundscape test set probabilities (diagnostic analyses) |
| `e6_style_cache/<DS>_zeroshot_{birdnet,perch}.npz` | style diagnostics cache | small; used by the style diagnostics in Appendix S1 |

Xeno-canto pilot:

| File | Contents (keys) | Notes |
|---|---|---|
| `e05_emb.npz` | `ids`, `species`, `realm`, `quality`, `duration`, `n_win`, `bn_emb` (2579, 1024), `pc_emb` (2579, 1536), `bn_logits` (2579, 6522), `species_idx` (2579,) | 2,579 recordings of 20 species (Nearctic and Neotropical realms) |
| `e05_species_final.json` | species list and directory mapping | used to map eBird codes to model columns |

External collections are already in `results/`: `e16_ceb_scores.npz` (CEB, three backbones),
`e20_wus_scores.npz` (Western US, three backbones), `e34_kenya_scores.npz` (Kenya, three
backbones) and `e10_xcm_perch.npz` (Xeno-canto pilot, Perch v2).

Model label lists are in `models/` (`birdnet_v24_labels.txt`, `perch_v2_labels.txt`); label
index maps for the four BirdSet sets are in `label_maps/`.

## How to use

From the repository root:

```bash
python scores/join_parts.py        # reassembles scores/e1b_train_birdnet.npz and verifies all MD5 checksums
cp -r scores/* outputs/            # the pipeline scripts read outputs/e6_scores/, outputs/e2b_zs_parts/, ...
```

`python scores/check_md5.py` verifies every score file against `scores/md5sums.txt` (for the
split file it hashes the concatenated parts). The loaders accept both the tables here and the
original full tables: for the PER BirdNET test set, `logits` is used directly when it already has
K = 132 columns, and scripts that need the full 6522-class logits (the E2b/E3/E4/E5 diagnostics)
can regenerate them from the audio with `scripts/e2b_zs_logits.py` and `scripts/e1a_embed.py`.
The BirdSet audio is not redistributed; it is available from BirdSet (CC-BY-NC-4.0).
