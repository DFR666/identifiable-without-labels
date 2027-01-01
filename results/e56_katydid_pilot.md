# E56 cross-taxa pilot: katydid soundscapes (BCI, Panama)

Source KBH01 (6 recordings), target DPS01 (5 recordings); K=5 shared species; source 360 clips (0.125 labels/clip), target 300 clips (0.113 labels/clip, 0.003 multi-label); prior TV 0.3784.

| Estimator | r | TV | MAE | mass |
|---|---|---|---|---|
| source_prior | 0.4473 | 0.3784 | 0.0172 | 0.125 |
| mean_sig | 0.5807 | 0.3363 | 0.0784 | 0.505 |
| mean_cs | 0.2996 | 0.511 | 0.1773 | 1.0 |
| anchor | 0.1658 | 0.5551 | 0.1787 | 1.0 |
| bbse_sig | 0.4473 | 0.3784 | 0.0172 | 0.125 |
| bbse_cs | 0.4473 | 0.3784 | 0.0172 | 0.125 |
| acc_cs | 0.4473 | 0.3784 | 0.0172 | 0.125 |
| ta_cs | 0.1594 | 0.5596 | 0.3534 | 1.88 |
| agme | 0.3723 | 0.4447 | 0.1773 | 1.0 |

| Candidate | Gate | neg prob | saturation | r | r vs anchor | mass |
|---|---|---|---|---|---|---|
| sigmoid | reject | 0.0566 | 3.6 | 0.4473 | 0.9413 | 0.125 |
| clip_softmax | reject | 0.2067 | 6.88 | 0.4473 | 0.9413 | 0.125 |

Protocol: selected anchor_fallback, r 0.1658, TV 0.5551, mass ratio 8.824.

| Rule | macro-F1 | micro-F1 |
|---|---|---|
| raw_0.5 | 0.0644 | 0.0685 |
| pmt_bbse | 0.0499 | 0.0599 |
| pmt_anchor | 0.0499 | 0.0599 |
| top_1 | 0.0499 | 0.0599 |
| oracle_target_tuned | 0.1125 | 0.0627 |
