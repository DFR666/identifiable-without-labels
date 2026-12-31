# What is identifiable without labels? Code and results

Code and result tables for the manuscript *"What is identifiable without labels? Identifiability bounds, a label-free protocol and a benchmark for prevalence estimation and screening with frozen bioacoustic foundation models"* (Fengrui Dong).

## What is in this repository

- `scripts/` — Python scripts for data download, label mapping, zero-shot score extraction, prior estimation, screening, triage, calibration/score-transformation comparisons, mechanism analysis, bootstrap inference, gate reliability prediction, multi-label-aware CM-BBSE, external-validity checks, error-bound verification, identifiability theory (T1–T4), the label-free protocol, and manuscript figures.
- `results/` — JSON and Markdown result tables produced by the scripts (`e0_5_pilot`, `e0_birdset_stats`, `e0_birdset_tree`, `e0_birdset_multilabel_fixed`, `e05_species`, `e05_shard_first`, `e05_shard_map`, `e1a_per`, `e1a_sanity`, `e1b_baselines`, `e2_shift_diagnosis`, `e3_prior_estimation`, `e4_gc_crc`, `e4b_in_domain`, `e4c_decided`, `e4d_per_detection`, `e5_pmt_probe`, `e5_prior_correction_probe`, `e6_route1`, `e6_sensitivity`, `e7_kshot`, `e9_transforms`, `e9_mechanism`, `e9_mass`, `e9_floor`, `e9_window30`, `e9_stats`, `e10_gate`, `e10_multilabel`, `e11_external`, `e12_theory`, `e13_theory`, `e14_protocol`, `e15_protocol_v2`, `e16_ceb_scores`, `e17_ceb_eval`, `e18_baselines`, `e19_anchor_ta`, `e20_wus_scores`, `e21_wus_eval`, `e22_selection`, `e23_protocol_robust`, `e24_ta_sensitivity`, `e25_estimator_probe`, `e27_dist_probe`, `e28_agreement_probe`, `e29_agme`, `e30_variants`, `e31_t2_cdf`, `e32_avg_weights`, `e33_tilt`, `e34_kenya_scores`, `e35_kenya_eval`, `e36_table2`, `e37_tableS8`; `e10_xcm_perch.npz` holds the Perch v2 zero-shot logits for the 20 XCM species, `e16_ceb_scores.npz` the 55-species scores of the three backbones on CEB, and `e20_wus_scores.npz` the 54-species scores of the three backbones on the Western US soundscapes, and `e34_kenya_scores.npz` the 150-species scores of the three backbones on the Kenya soundscapes).
- `label_maps/` — eBird code → scientific name → BirdNET / Perch label index maps for PER, NES, UHH and HSN.
- `figures/` — composite manuscript figures (`ms_fig1_prior.png` … `ms_fig7_agme.png`).
- `scores/` — complete BirdSet and Xeno-canto zero-shot score tables (embeddings, mapped logits, labels, file names); see `scores/README.md`.
- `models/` — BirdNET v2.4 and Perch v2 label lists used to map eBird codes to model columns.

The manuscript text itself is not included in this repository.

Audio recordings are not redistributed. BirdSet is available at https://huggingface.co/datasets/DBD-research-group/BirdSet (CC-BY-NC-4.0); the external CEB collection at https://zenodo.org/records/21821133 (CC-BY 4.0 / CC-BY-SA 4.0 per recording); BirdNET+ V3.0 Global 12K at https://zenodo.org/records/24362980 (Apache-2.0); the Western US strongly labelled soundscape collection at https://zenodo.org/records/7050014 (CC-BY 4.0) and the Kenya soundscape collection at https://zenodo.org/records/10943500 (CC-BY 4.0). BirdNET v2.4 weights are CC-BY-NC-SA 4.0; Perch v2 weights are Apache-2.0. The complete zero-shot score tables (clip embeddings, mapped logits, labels and clip file names for every clip, dataset and model, including the Xeno-canto pilot; about 1.9 GB) are included under `scores/`, with their own README and MD5 manifest. Two files exceed GitHub's 100 MB file limit and are stored in parts (`e1a_test_emb.npz`, 346 MB, in four parts; `e1b_train_birdnet.npz`, 233 MB, in three parts); reassemble them with `python scores/join_parts.py`; see `scores/README.md`.

## Pipeline

1. `e6_download.py <DS>` — download BirdSet soundscape test5s and focal train shards for NES, UHH, HSN (PER data are in `data/per/`).
2. `e6_label_map.py` — build `e6_label_map.json` (eBird codes → scientific names → BirdNET / Perch indices).
3. `e6_scores.py <DS> <test|train> <birdnet|perch> [--unlabeled-only]` — zero-shot logits and embeddings for the first 5 s of every clip/recording (resumable, chunked).
4. `e6_route1.py` — main experiment: per-label BBSE / EM prior estimation, eight screening rules, review-budget triage, target-size ablation, score-quality diagnostics.
5. `e6_sensitivity.py` — full-clip target sensitivity (labelled + unlabelled clips).
6. `e7_kshot.py` — label-free rules versus k-shot threshold tuning and linear heads (10 repeats).
7. `e9_transforms.py` — raw sigmoid vs temperature scaling vs within-clip softmax vs within-clip rank; gate validation across 40 cells.
8. `e9_mechanism.py` — label-free baselines, score-dilution mechanism, oracle-confusion BBSE, iterative reweighted and background-subtracted BBSE.
9. `e9_mass.py` — decomposition of the BBSE mass overestimation into clipping floor and class-conditional score shift.
10. `e9_floor.py` — effect of the clipping floor ε on mass and PMT-BBSE screening (labelled and full-clip targets).
11. `e9_window30.py` — 30 s window (6 × 5 s) granularity check.
12. `e9_stats.py` — bootstrap 95% confidence intervals and paired tests for F1 gains; k-shot summary.
13. `e10_gate_predictor.py` — cross-validated reliability predictor (LODO / LOMO / LORO) for the score-quality gate on the 40 dataset × model × representation cells.
14. `e10_multilabel_bbse.py` — confusion-matrix BBSE (CM-BBSE), a multi-label-aware variant using the full source cross-species response matrix, with L-weighted oracle and perturbation identity.
15. `e10_xcm_perch.py` — Perch v2 zero-shot scores for the non-BirdSet XCM pilot (20 species, 2,579 focal recordings; up to 6 evenly spaced 5 s windows per recording).
16. `e11_external.py` — temporal / recording splits of the BirdSet targets (dates parsed from clip names; UHH and NES seasonal splits) and the non-BirdSet XCM external check.
17. `e12_theory.py` — numerical verification of Propositions 1–3 (exact BBSE decomposition, clipping floor, PMT recall bound) and the CM-BBSE perturbation identity.
18. `e13_theory.py` — identifiability analyses: T1 two-world and joint counterexamples, T2 sharp partial-identification intervals, coverage, breakdown tolerance δ* and observed shifts, T3 invariance matrix over 5 score representations × 6 estimators, affine invariance check, T4 interval-widened recall bounds.
19. `e14_protocol.py` — label-free protocol (anchor, gate on sigmoid / clip-softmax, anchored representation selection, ε floor, mass-conditional screening, triage), recording-level cluster bootstrap (B = 1,000) with Holm correction over 16 PMT−raw comparisons, random-review triage baseline (20 repeats), stratified single- vs multi-label screening, label-free gate validation on the 40-cell transform table, and the XCM external check.
20. `e15_protocol_v2.py` — protocol revision: regime-based screening rule (PMT-BBSE for multi-label soundscapes, top-1 for single-label focal recordings) replacing the estimated-mass switch, with recording-level cluster bootstrap and Holm correction for regime−raw and PMT−top-1 comparisons, and a check that top-1 predictions are invariant to within-clip monotone score transforms.
21. `dl_zenodo.py` — parallel chunked downloader (HTTP Range requests) used for the large Zenodo files (CEB archives, BirdNET+ V3.0 ONNX).
22. `e16_ceb_scores.py` — zero-shot scores for the external CEB Central European soundscape (Zenodo 21821133; 147 recordings, 5,292 five-second clips, 55 species; 2,161 focal source recordings) with BirdNET v2.4, Perch v2 and BirdNET+ V3.0 Global 12K (Zenodo 24362980), including species mapping by scientific name / eBird code / synonyms and clip labels derived from the strongly labelled sound events.
23. `e17_ceb_eval.py` — external evaluation on CEB: prior estimators, label-free gate, protocol, screening rules, recording-level cluster bootstrap with Holm correction, stratified screening, triage vs random review for the three backbones.
24. `e18_baselines.py` — additional label-shift estimators (adjusted classify-and-count, Beta-MLLS), target-adapted BBSE (TA-BBSE), self-consistent Q-BBSE, and partial-identification conservative PMT on 13 cells.
25. `e19_anchor_ta.py` — screening with anchor and TA-BBSE priors on the 13 cells: recording-level cluster bootstrap with Holm correction over 26 comparisons, plus top-1 invariance.
26. `e20_wus_scores.py` — zero-shot scores on the Western US strongly labelled soundscapes (Zenodo 7050014; 33 one-hour recordings; 54 species mapped in all three backbones; every second 5 s clip; audio decoded with PyAV because libsndfile 1.2.2 loses FLAC sync on four files).
27. `e21_wus_eval.py` — morning-to-evening label-shift control on the Western US soundscapes (27 shared species; 22 morning source recordings, 11 evening target recordings): estimators, gate, protocol selection, screening, triage and recording-level bootstrap.
28. `e22_selection.py` — robust selection rules on the nine cells where both candidate representations pass the gate (anchor rule, prefer-sigmoid, margin rules, candidate averaging, three-way candidate+anchor averaging, oracle), with prior metrics and PMT screening.
29. `e23_protocol_robust.py` — protocol with the three-way-average selection rule recomputed on all 16 cells (BirdSet, CEB, XCM, WUS) with recording-level cluster bootstrap, prior CIs and Holm correction; paired comparison with the anchor rule.
30. `e24_ta_sensitivity.py` — sensitivity of TA-BBSE to the shrinkage weight λ ∈ {0.25, 0.5, 0.75} on 13 cells.
31. `e25_estimator_probe.py` … `e28_agreement_probe.py` — estimator probes (single estimators, consensus ensembles, distribution matching, agreement-weighted combinations).
32. `e29_agme.py` — agreement-gated mean ensemble (AGME): definition, 16-cell evaluation, threshold/weight grid and recording-level bootstrap against mean-score and anchor baselines.
33. `e30_variants.py` — AGME variants with anchor and weight sensitivity of the three-way average.
34. `e31_t2_cdf.py` — CDF-shift (Kolmogorov) bound for tightening T2; `e33_tilt.py` — exponential-tilt bound; both negative.
35. `e32_avg_weights.py` — weight sensitivity of the three-way protocol average and paired bootstrap of r against clip-softmax BBSE.
36. `e34_kenya_scores.py` / `e35_kenya_eval.py` — zero-shot scores and cross-year (2021 → 2022) evaluation on the Kenya soundscape collection (Zenodo 10943500; 35 recordings, 150 mapped species, 45 shared species).
37. `e36_table2.py` — recomputation of the estimator benchmark table (Table 2) with clip-softmax applied to logits; `e37_tableS8.py` — regime rule, estimated-mass switch and PMT-vs-top-1 paired comparisons under the final three-way-average prior (Table S8).
38. `e38_locked.py` — locked-protocol (pre-WUS rule) and leave-one-collection-out evaluation of the prior rules (anchor prior, anchor-agreement rule, three-way average); `e39_t5.py` — joint (T5) sharp bounds on richness, P(L >= 1), P(L >= 2) and pairwise co-occurrence from the marginal T2 intervals, with an LP check.
39. `e40_adaptive.py` — variance-adaptive AGME weights (Proposition 4) and a significance gate, with capped and per-class variants (negative result: the fixed weight acts as a bias cap); `e41_ecology.py` — ecological readouts: morning-to-evening turnover on the Western US control and Shannon entropy / richness of the estimated composition.
40. `ms_figures.py`, `ms_figures_v4.py` and `ms_fig7_agme.py` — manuscript composite figures.
39. `e0_birdset_stats.py`, `e0_birdset_multilabel_fixed.py` — BirdSet metadata statistics (multi-label degree, species counts, shard sizes) used for Table 1; `make_birdnet_emb.py`, `inspect_onnx.py` — export and inspection of the BirdNET v2.4 ONNX model with penultimate embedding output.
40. Xeno-canto pilot pipeline: `e05_classes.py`, `e05_select_species.py`, `e05_match.py`, `e05_download_extract.py`, `e05_download2.py` (species selection and download of the 20 pilot species), `e05_embed.py` (embeddings/logits → `e05_emb.npz`), `e05_pilot_analysis.py` (E0.5 shift diagnostics).
41. PER focal/soundscape score extraction: `e1a_download_per.py`, `e1a_embed.py` (PER test and train BirdNET embeddings → `e1a_test_emb.npz`, `e1a_train_emb.npz`), `e1b_label_map.py`, `e1b_embed.py`, `e1b_merge.py` (PER train embeddings → `e1b_train_birdnet.npz`, `e1b_train_perch.npz`, `e1b_test_perch.npz`), `e2b_zs_logits.py` (zero-shot logits on the first 5 s of every focal recording → `e2b_zs_parts/`).
42. Appendix S1 diagnostic experiments: `e1a_analysis.py`, `e1a_sanity.py`, `e1b_analysis.py` (focal-trained heads vs zero-shot, in-domain sanity), `e2_shift_diagnosis.py`, `e2b_per_shift.py`, `e2b_zs_shift.py` (conformal coverage collapse and its decomposition), `e3_prior_estimation.py` (prior estimation with head vs zero-shot probabilities), `e4_gc_crc.py`, `e4b_in_domain.py`, `e4c_decided.py`, `e4d_per_detection.py` (group-cost selective risk control), `e5_pmt_probe.py`, `e5_prior_correction_probe.py` (PMT and prior-correction probes).

## Environment

Python 3.10 with numpy, scipy, scikit-learn, pandas, matplotlib, librosa, soundfile, onnxruntime (CPU), pyarrow and PyAV (for the Western US FLAC files).

## Models and audio

Model weights are not redistributed here. The scripts expect two ONNX files in `models/`: `birdnet_v24_fp32_emb.onnx` (BirdNET v2.4 with penultimate embedding output; weights CC-BY-NC-SA 4.0, available from BirdNET-Analyzer, https://github.com/birdnet-team/BirdNET-Analyzer; `make_birdnet_emb.py` documents the export) and `perch_v2_no_dft.onnx` (Perch v2; Apache-2.0, Google DeepMind, https://github.com/google-research/perch). BirdNET+ V3.0 Global 12K is available at https://zenodo.org/records/24362980 (Apache-2.0).

Audio recordings are not redistributed. BirdSet soundscapes and focal recordings are obtained with `e6_download.py` from https://huggingface.co/datasets/DBD-research-group/BirdSet (CC-BY-NC-4.0); the CEB, Western US and Kenya collections with `dl_zenodo.py` from the Zenodo records listed above; the Xeno-canto pilot recordings (recording IDs in `scores/e05_emb.npz`, key `ids`) from the Xeno-canto archive. The zero-shot score tables in `scores/` and `results/` allow every reported analysis to be re-run without downloading the audio.

## Licence

Code: MIT. Data: BirdSet CC-BY-NC-4.0. Model weights: BirdNET CC-BY-NC-SA 4.0, Perch Apache-2.0.

