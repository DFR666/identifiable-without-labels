# E55 cross-taxa pilot: AnuraSet (INCT17)

K=10; source 227 recordings / 1362 clips (2.763 labels/clip); target 245 recordings / 1470 clips (2.067 labels/clip, 0.627 multi-label); prior TV 0.2499.

| Estimator | r | TV | MAE | mass |
|---|---|---|---|---|
| source_prior | 0.8178 | 0.2499 | 0.1085 | 2.763 |
| mean_sig | 0.9648 | 0.107 | 0.0425 | 2.109 |
| mean_cs | 0.9746 | 0.1396 | 0.1067 | 1.0 |
| anchor | 0.925 | 0.207 | 0.1067 | 1.0 |
| bbse_sig | 0.9361 | 0.1494 | 0.0663 | 1.924 |
| bbse_cs | 0.9905 | 0.1794 | 0.1 | 2.446 |
| acc_cs | 0.9788 | 0.1376 | 0.0734 | 2.339 |
| ta_cs | 0.945 | 0.157 | 0.0672 | 1.554 |
| agme | 0.9219 | 0.1674 | 0.1149 | 1.0 |

| Candidate | Gate | neg prob | saturation | r | r vs anchor | mass |
|---|---|---|---|---|---|---|
| sigmoid | accept | 0.0958 | 0.747 | 0.9361 | 0.9102 | 1.924 |
| clip_softmax | accept | 0.0403 | 0.291 | 0.9905 | 0.943 | 2.446 |

Protocol: selected average_anchor, r 0.9805, TV 0.1181, mass ratio 0.866.

| Rule | macro-F1 | micro-F1 |
|---|---|---|
| raw_0.5 | 0.2277 | 0.4541 |
| pmt_bbse | 0.347 | 0.6379 |
| pmt_anchor | 0.2834 | 0.5337 |
| top_1 | 0.2793 | 0.5212 |
| oracle_target_tuned | 0.4002 | 0.6539 |
