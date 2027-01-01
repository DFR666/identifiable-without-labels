# E55 cross-taxa pilot: AnuraSet (INCT17)

K=15; source 160 recordings / 960 clips (3.204 labels/clip); target 194 recordings / 1164 clips (2.502 labels/clip, 0.674 multi-label); prior TV 0.1689.

| Estimator | r | TV | MAE | mass |
|---|---|---|---|---|
| source_prior | 0.8762 | 0.1689 | 0.0728 | 3.204 |
| mean_sig | 0.9852 | 0.0504 | 0.0173 | 2.485 |
| mean_cs | 0.9477 | 0.1435 | 0.1002 | 1.0 |
| anchor | 0.867 | 0.191 | 0.1007 | 1.0 |
| bbse_sig | 0.9769 | 0.0966 | 0.0313 | 2.326 |
| bbse_cs | 0.9683 | 0.0983 | 0.0574 | 3.12 |
| acc_cs | 0.9359 | 0.1423 | 0.0906 | 3.55 |
| ta_cs | 0.9507 | 0.1158 | 0.0511 | 1.795 |
| agme | 0.9879 | 0.0613 | 0.1001 | 1.0 |

| Candidate | Gate | neg prob | saturation | r | r vs anchor | mass |
|---|---|---|---|---|---|---|
| sigmoid | accept | 0.0584 | 0.758 | 0.9769 | 0.8701 | 2.326 |
| clip_softmax | accept | 0.0075 | 0.216 | 0.9683 | 0.9149 | 3.12 |

Protocol: selected average_anchor, r 0.9714, TV 0.0932, mass ratio 0.859.

| Rule | macro-F1 | micro-F1 |
|---|---|---|
| raw_0.5 | 0.2613 | 0.3723 |
| pmt_bbse | 0.501 | 0.7205 |
| pmt_anchor | 0.3324 | 0.5039 |
| top_1 | 0.3297 | 0.5015 |
| oracle_target_tuned | 0.5165 | 0.7216 |
