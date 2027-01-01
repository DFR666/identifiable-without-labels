# E54 Western Ghats (India): label-free evaluation on an additional strongly labelled soundscape

K=44 shared species; source 809 recordings / 6472 clips (0.272 labels/clip); target 306 recordings / 2448 clips (0.19 labels/clip, 0.018 multi-label); prior TV 0.5563.

## Estimators (Pearson r / TV / MAE / mass)

| Model | Estimator | r | TV | MAE | mass |
|---|---|---|---|---|---|
| birdnet | source_prior | 0.0415 | 0.5563 | 0.0055 | 0.272 |
| birdnet | mean_sig | 0.299 | 0.4405 | 0.0031 | 0.116 |
| birdnet | mean_cs | 0.3002 | 0.3891 | 0.0189 | 1.0 |
| birdnet | anchor | 0.1811 | 0.5485 | 0.02 | 1.0 |
| birdnet | top3 | 0.2003 | 0.5143 | 0.0198 | 1.0 |
| birdnet | em | -0.1667 | 0.7113 | 0.0417 | 1.994 |
| birdnet | bbse_sig | 0.0954 | 0.6553 | 0.0067 | 0.272 |
| birdnet | bbse_cs | 0.2439 | 0.6514 | 0.0118 | 0.527 |
| birdnet | acc_cs | 0.4396 | 0.5942 | 0.0065 | 0.279 |
| birdnet | ta_cs | 0.0517 | 0.5553 | 0.0517 | 2.413 |
| birdnet | agme | 0.4573 | 0.3968 | 0.0188 | 1.0 |
| perch | source_prior | 0.0415 | 0.5563 | 0.0055 | 0.272 |
| perch | mean_sig | -0.1359 | 0.3865 | 0.5446 | 24.154 |
| perch | mean_cs | 0.1731 | 0.4305 | 0.0192 | 1.0 |
| perch | anchor | 0.1821 | 0.5984 | 0.0209 | 1.0 |
| perch | top3 | 0.1637 | 0.5938 | 0.0207 | 1.0 |
| perch | em | 0.0 | 0.3474 | 0.9857 | 43.56 |
| perch | bbse_sig | -0.1034 | 0.3968 | 0.0035 | 0.056 |
| perch | bbse_cs | 0.2931 | 0.637 | 0.0092 | 0.411 |
| perch | acc_cs | 0.4443 | 0.5889 | 0.0057 | 0.241 |
| perch | ta_cs | 0.0671 | 0.5642 | 0.0397 | 1.897 |
| perch | agme | 0.4586 | 0.4146 | 0.0189 | 1.0 |
| birdnetplus | source_prior | 0.0415 | 0.5563 | 0.0055 | 0.272 |
| birdnetplus | mean_sig | 0.2371 | 0.4437 | 0.0061 | 0.355 |
| birdnetplus | mean_cs | 0.166 | 0.4344 | 0.0188 | 1.0 |
| birdnetplus | anchor | -0.0157 | 0.6243 | 0.0204 | 1.0 |
| birdnetplus | top3 | -0.075 | 0.646 | 0.0204 | 1.0 |
| birdnetplus | em | -0.3222 | 0.7067 | 0.2884 | 12.863 |
| birdnetplus | bbse_sig | 0.399 | 0.581 | 0.0051 | 0.201 |
| birdnetplus | bbse_cs | 0.2324 | 0.6302 | 0.0082 | 0.362 |
| birdnetplus | acc_cs | 0.4009 | 0.5694 | 0.0053 | 0.221 |
| birdnetplus | ta_cs | -0.0621 | 0.5706 | 0.0376 | 1.822 |
| birdnetplus | agme | 0.3517 | 0.4031 | 0.0188 | 1.0 |
| birdmae | source_prior | 0.0405 | 0.5688 | 0.0057 | 0.259 |
| birdmae | mean_sig | -0.0769 | 0.3715 | 0.1661 | 6.984 |
| birdmae | mean_cs | -0.0854 | 0.38 | 0.0201 | 1.0 |
| birdmae | anchor | 0.0179 | 0.7435 | 0.0239 | 1.0 |
| birdmae | top3 | -0.1507 | 0.7096 | 0.0237 | 1.0 |
| birdmae | em | 0.0 | 0.351 | 0.9857 | 40.59 |
| birdmae | bbse_sig | 0.6337 | 0.3792 | 0.003 | 0.135 |
| birdmae | bbse_cs | 0.2013 | 0.4677 | 0.0042 | 0.206 |
| birdmae | acc_cs | 0.0362 | 0.5587 | 0.0056 | 0.265 |
| birdmae | ta_cs | 0.0863 | 0.6075 | 0.0072 | 0.329 |
| birdmae | agme | 0.3088 | 0.3825 | 0.0204 | 1.0 |

## Gate and protocol

| Model | Candidate | Gate | neg prob | saturation | r | r vs anchor | mass | Selected | Protocol r [CI] | TV | mass ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birdnet | sigmoid | accept | 0.0037 | 0.246 | 0.0954 | 0.0277 | 0.272 | | | | |
| birdnet | clip_softmax | accept | 0.0216 | 0.723 | 0.2439 | 0.4247 | 0.527 | | | | |
| birdnet | — | — | — | — | — | — | — | average_anchor | 0.2503 [0.0862, 0.3935] | 0.5197 | 3.171 |
| perch | sigmoid | reject | 0.613 | 85.883 | -0.1034 | -0.0795 | 0.056 | | | | |
| perch | clip_softmax | accept | 0.0212 | 0.918 | 0.2931 | -0.0137 | 0.411 | | | | |
| perch | — | — | — | — | — | — | — | anchor_guard | 0.1809 [0.0431, 0.3253] | 0.5921 | 5.318 |
| birdnetplus | sigmoid | accept | 0.0118 | 0.644 | 0.399 | -0.0278 | 0.201 | | | | |
| birdnetplus | clip_softmax | accept | 0.021 | 1.042 | 0.2324 | -0.0282 | 0.362 | | | | |
| birdnetplus | — | — | — | — | — | — | — | average_anchor | 0.1369 [-0.0123, 0.2763] | 0.5228 | 2.765 |
| birdmae | sigmoid | reject | 0.1773 | 0.323 | 0.6337 | -0.0887 | 0.135 | | | | |
| birdmae | clip_softmax | accept | 0.0241 | 0.0 | 0.2013 | -0.0394 | 0.206 | | | | |
| birdmae | — | — | — | — | — | — | — | anchor_guard | 0.0164 [-0.1017, 0.1563] | 0.7326 | 5.78 |

## Screening (macro / micro)

| Model | raw 0.5 | PMT-BBSE | PMT-anchor | PMT-TA | top-1 | oracle |
|---|---|---|---|---|---|---|
| birdnet | 0.0527/0.0889 | 0.0446/0.0465 | 0.0399/0.0442 | 0.0295/0.0234 | 0.0406/0.0453 | 0.0831/0.0085 |
| perch | 0.05/0.1005 | 0.0501/0.0389 | 0.0501/0.0389 | 0.0343/0.0189 | 0.0493/0.046 | 0.0955/0.0146 |
| birdnetplus | 0.0614/0.0984 | 0.0516/0.0646 | 0.059/0.0449 | 0.0389/0.0273 | 0.0482/0.0426 | 0.0983/0.0109 |
| birdmae | 0.0/0.0 | 0.0434/0.0306 | 0.0434/0.0306 | 0.0543/0.067 | 0.0461/0.0334 | 0.0914/0.0081 |

## Paired cluster bootstrap (macro F1 differences)

| Model | PMT−raw [CI] | p | PMT−top1 [CI] | p | PMT-anchor−raw [CI] | p |
|---|---|---|---|---|---|---|
| birdnet | [-0.0193, 0.003] | 0.919 | [-0.0065, 0.0124] | 0.261 | [-0.0268, 0.0033] | 0.94 |
| perch | [-0.0128, 0.0117] | 0.522 | [-0.0012, 0.0028] | 0.19 | [-0.0128, 0.0117] | 0.522 |
| birdnetplus | [-0.0189, -0.0009] | 0.983 | [-0.006, 0.0111] | 0.293 | [-0.0125, 0.007] | 0.668 |
| birdmae | [0.0219, 0.0589] | 0.0 | [-0.0118, 0.0067] | 0.632 | [0.0219, 0.0589] | 0.0 |
