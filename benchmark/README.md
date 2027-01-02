# Benchmark: label-free prevalence estimation and prior-aware screening (v1.2)

This folder defines a reproducible benchmark for estimating species prevalence (relative composition and scale) in unlabelled soundscape clips from frozen bioacoustic classifiers, and for using an estimated prior to screen clips.

## Task

Given
- labelled source data (focal recordings or labelled soundscape recordings) with scores from a frozen backbone,
- unlabelled target clips with scores from the same backbone,

estimate the target prevalence vector q (K species) without target labels, and optionally screen clips with prior-matched thresholds (PMT). Target labels are used only for evaluation.

## Cells

38 cells: 8 BirdSet soundscape cells (PER, NES, UHH, HSN x BirdNET v2.4 / Perch v2), 2 Xeno-canto pilot cells, 4 CEB cells, 4 WUS cells, 4 Kenya cells, 4 ENA cells (Acadia National Park, eastern North America), 4 WGH cells (Western Ghats, India), 4 WABAD ARD cells (Argentina) and 4 A2O cells (eastern Australia), each with BirdNET v2.4, Perch v2, BirdNET+ V3.0 and BirdMAE-XCL (WABAD 51 and A2O 93 of the shared species are mapped to BirdMAE-XCL). `manifest.json` lists K, target recordings, labels per clip, multi-label fraction and prior TV for every cell; `baselines.csv` lists baseline results, including `r_protocol_rule` (the rule selected by the protocol in that cell).

## Metrics

- **Prior ranking:** Pearson r across the K species between the estimated and true target prevalence.
- **Prior composition:** total-variation distance between normalised priors; MAE.
- **Scale:** mass ratio = sum of estimated prevalence / true target mass.
- **Screening:** macro-F1 and micro-F1 of the decision rule on the target clips.
- **Uncertainty:** 95% recording-level cluster bootstrap intervals (B = 1,000), paired differences with one-sided p-values and Holm correction within each collection.

## Baselines (v1.0)

| Rule | Definition | Source |
|---|---|---|
| Source prior | prevalence in the labelled source | E6 / E16 / E34 |
| Mean sigmoid score | mean per-class sigmoid probability on target | E6 / E16 / E34 |
| Mean clip-softmax score | mean within-clip softmax probability on target | E6 / E16 / E34 |
| Anchor | argmax frequency of the sigmoid scores on target | E6 / E16 / E34 |
| BBSE | per-label BBSE, sigmoid and clip-softmax views | E6 / E16 / E34 |
| ACC | adjusted classify-and-count on clip-softmax | E18 |
| TA-BBSE | target-adapted BBSE, clip-softmax, lambda = 0.5 | E19 |
| AGME (A1) | agreement-gated mean ensemble with quantile-matched ACC, cap 0.5, tau = 0.75, w = 0.5 | E46 |
| Protocol (three-way average) | gate, then average of both accepted candidate priors and the anchor; single accepted candidate with anchor guard r >= 0.5 | E23 / E52 |
| Locked rule | gate, then accepted candidate with the highest anchor correlation | E38 / E52 |

## Leaderboard (baseline values, 22 cells)

See `baselines.csv` for per-cell values. Summary:

- AGME (A1): mean r 0.858, minimum 0.440; beats mean sigmoid 19/22, mean clip-softmax 19/22, anchor 16/22.
- Protocol (three-way average): mean r 0.858 over the 22 cells; mass ratio 0.39-0.68 on CEB and 1.64-2.91 on WUS.
- PMT-BBSE: improves macro-F1 over raw 0.5 in 9 of 16 BirdSet comparisons after Holm and in all six tested CEB comparisons; regime rule (PMT for multi-label, top-1 for single-label) gives the best mean macro-F1.
- Additional collections (protocol r): ENA 0.759-0.990 (4/4 backbones), WABAD ARD 0.780-0.865 (4/4), A2O 0.647-0.795 (two of four backbones at or above 0.70), WGH 0.016-0.250 (failed; sparse target, prior TV 0.56). PMT-BBSE improves macro-F1 over raw and top-1 on all four backbones of ENA (except Perch vs raw), WABAD and A2O.

## How to submit

1. Produce a CSV with columns `cell,r_prior,tv,mass_ratio,macro_f1,micro_f1,rule,notes` and, for each cell, the target prior vector in `predictions/<cell>_<rule>.csv` (columns `species,q_hat`).
2. Include the script or a short description sufficient to reproduce the scores and priors.
3. Open an issue or pull request at https://github.com/DFR666/identifiable-without-labels with the files and a one-paragraph method summary. Entries are added to the table with the reported rule and date of submission.

## Evaluation

The reference implementation of every baseline is in `../scripts/` (E6, E16, E18, E19, E23, E38, E46, E52, E54, E61, E63). `../results/` contains the JSON/Markdown tables and `../scores/` the complete score tables needed to reproduce every cell without downloading audio.

## Licence and citation

Code: MIT. Data: BirdSet CC-BY-NC-4.0; CEB, Western US, Kenya, Western Ghats, Acadia and A2O collections CC-BY 4.0; WABAD CC-BY 4.0 in the record (CC-BY-NC 4.0 in its description); model weights follow their own licences. Cite the manuscript (Fengrui Dong, *What is identifiable without labels?*, manuscript v5.14) and the dataset records listed in the repository README.

## Version

v1.2 (38 cells). Adds the two strongly labelled collections of E53/E54 (Acadia National Park, eastern North America; Western Ghats, India) and the two new-continent collections of E60-E63 (WABAD ARD, Argentina; A2O, eastern Australia), scored with all four backbones, and the `r_protocol_rule` column. v1.1 (30 cells) and v1.0 (22 cells) are preserved in the repository history.
