# Zero-shot score tables

Frozen-model score tables used by the analyses in the manuscript. All tables were produced by
the scripts in `scripts/` (zero-shot inference on CPU with ONNX Runtime). The pipeline scripts
read them from `outputs/` with the relative paths shown below.

The directory contains the complete BirdSet and Xeno-canto score tables, including clip
embeddings and logits (about 1.9 GB). Two files exceed GitHub's 100 MB file limit and are stored
in parts: `e1a_test_emb.npz` (346 MB, four parts) and `e1b_train_birdnet.npz` (233 MB, three
parts). Reassemble them with `python scores/join_parts.py` (see below).

## BirdSet soundscapes and focal source recordings (`scores/` -> `outputs/`)

| File(s) | Contents (keys) | Notes |
|---|---|---|
| `e6_scores/<DS>_{train,test,unlab}_{birdnet,perch}_s0_c*.npz` | `emb` (n, 1024 or 1536), `logits` (n, K), `y` (n, K), `files` (n,) | DS = PER (unlab only), NES, UHH, HSN; K = mapped classes (PER 130/129, NES 87/87, UHH 27/27, HSN 21/21 for BirdNET/Perch); chunks in file-name order |
| `e2b_zs_parts/zs_{birdnet,perch}_s*.npz` | `logits` (n, 132), `y` (n, 132), `files` (n,) | PER focal source logits (mapped columns of the 132 PER classes) |
| `e1a_test_emb.npz.part-00..03` -> `e1a_test_emb.npz` | `emb` (13557, 1024), `logits` (13557, 6522), `y` (13557, 132), `files` (13557,) | PER soundscape test set, BirdNET v2.4 full logits and embeddings; split into four parts, join before use |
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
backbones) and `e10_xcm_perch.npz` (Xeno-canto pilot, Perch v2). BirdMAE-XCL scores on CEB, the Western US and Kenya are in `scores/` (`e42_ceb_birdmae.npz`, `e42_wus_birdmae.npz`, `e42_kenya_birdmae.npz`). Four-backbone scores on the two additional strongly labelled collections of E53 are also in `scores/` (`e53_ena_scores.npz`: Acadia NP, 34 species; `e53_wgh_scores.npz`: Western Ghats, 44 species; keys `species`, `codes`, `src_files`, `tgt_files`, `Ys`, `Yt`, `bn_*`, `pc_*`, `bp_*`, `bm_*`, `bm_mapped`). The WABAD ARD scores (Argentina; 52 species) are in `e60_wabad_ard_scores.npz` and the A2O scores (eastern Australia; 95 species, 93 mapped to BirdMAE-XCL) in `e62_a2o_scores.npz`, with the same keys. The Xeno-canto focal-source scores of the focal->soundscape test are in `e64_wgh_focal.npz`, `e64_wabad_focal.npz` and `e64_a2o_focal.npz` (keys `species`, `codes`, `ids`, `sp_idx`, `bn`, `pc`, `bp`, `bm`, `bm_mapped`; each row is one focal clip labelled with its species index `sp_idx`).

Model label lists are in `models/` (`birdnet_v24_labels.txt`, `perch_v2_labels.txt`, `birdmae_xcl_labels.txt`); label
index maps for the four BirdSet sets are in `label_maps/`.

## How to use

From the repository root:

```bash
python scores/join_parts.py        # reassembles scores/e1a_test_emb.npz and scores/e1b_train_birdnet.npz, then verifies all MD5 checksums
cp -r scores/* outputs/            # the pipeline scripts read outputs/e6_scores/, outputs/e2b_zs_parts/, ...
```

`python scores/check_md5.py` verifies every score file against `scores/md5sums.txt` (for the two
split files it hashes the concatenated parts). The BirdSet audio is not redistributed; it is
available from BirdSet (CC-BY-NC-4.0).
