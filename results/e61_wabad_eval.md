# E54 WABAD ARD (Argentina): label-free evaluation on an additional strongly labelled soundscape

K=52 shared species; source 42 recordings / 504 clips (3.169 labels/clip); target 42 recordings / 504 clips (3.444 labels/clip, 0.792 multi-label); prior TV 0.2105.

## Estimators (Pearson r / TV / MAE / mass)

| Model | Estimator | r | TV | MAE | mass |
|---|---|---|---|---|---|
| birdnet | source_prior | 0.8651 | 0.2105 | 0.0272 | 3.169 |
| birdnet | mean_sig | 0.2384 | 0.4655 | 0.0589 | 0.419 |
| birdnet | mean_cs | 0.1818 | 0.4354 | 0.0531 | 1.0 |
| birdnet | anchor | 0.179 | 0.5044 | 0.0549 | 1.0 |
| birdnet | top3 | 0.0503 | 0.5217 | 0.0584 | 1.0 |
| birdnet | em | -0.1777 | 0.7779 | 0.0876 | 2.084 |
| birdnet | bbse_sig | 0.7754 | 0.2567 | 0.0344 | 3.51 |
| birdnet | bbse_cs | 0.7531 | 0.2808 | 0.0365 | 3.36 |
| birdnet | acc_cs | 0.7628 | 0.2909 | 0.0349 | 3.016 |
| birdnet | ta_cs | 0.4332 | 0.3762 | 0.0487 | 3.245 |
| birdnet | agme | 0.2656 | 0.4307 | 0.0515 | 1.0 |
| perch | source_prior | 0.8651 | 0.2105 | 0.0272 | 3.169 |
| perch | mean_sig | 0.1917 | 0.3923 | 0.7943 | 44.75 |
| perch | mean_cs | 0.6534 | 0.2838 | 0.0475 | 1.0 |
| perch | anchor | 0.6676 | 0.2932 | 0.0472 | 1.0 |
| perch | top3 | 0.6879 | 0.2727 | 0.0487 | 1.0 |
| perch | em | 0.0 | 0.3992 | 0.9238 | 51.48 |
| perch | bbse_sig | 0.5633 | 0.3093 | 0.0759 | 6.721 |
| perch | bbse_cs | 0.7799 | 0.2629 | 0.0336 | 3.172 |
| perch | acc_cs | 0.8107 | 0.2546 | 0.0338 | 3.462 |
| perch | ta_cs | 0.6848 | 0.2563 | 0.0358 | 1.979 |
| perch | agme | 0.6181 | 0.2709 | 0.0471 | 1.0 |
| birdnetplus | source_prior | 0.8651 | 0.2105 | 0.0272 | 3.169 |
| birdnetplus | mean_sig | 0.8566 | 0.181 | 0.0271 | 2.429 |
| birdnetplus | mean_cs | 0.8345 | 0.1991 | 0.047 | 1.0 |
| birdnetplus | anchor | 0.7567 | 0.2769 | 0.047 | 1.0 |
| birdnetplus | top3 | 0.8299 | 0.1995 | 0.047 | 1.0 |
| birdnetplus | em | -0.1362 | 0.6601 | 0.1321 | 7.075 |
| birdnetplus | bbse_sig | 0.7982 | 0.2306 | 0.0404 | 4.695 |
| birdnetplus | bbse_cs | 0.7997 | 0.2597 | 0.032 | 2.852 |
| birdnetplus | acc_cs | 0.7629 | 0.2984 | 0.0364 | 2.893 |
| birdnetplus | ta_cs | 0.8311 | 0.2033 | 0.029 | 2.34 |
| birdnetplus | agme | 0.9058 | 0.1561 | 0.047 | 1.0 |
| birdmae | source_prior | 0.8644 | 0.2116 | 0.0276 | 3.145 |
| birdmae | mean_sig | 0.2333 | 0.3872 | 0.1579 | 10.991 |
| birdmae | mean_cs | 0.2998 | 0.3768 | 0.0533 | 1.0 |
| birdmae | anchor | 0.5365 | 0.3295 | 0.0486 | 1.0 |
| birdmae | top3 | 0.5276 | 0.2954 | 0.0515 | 1.0 |
| birdmae | em | -0.7472 | 0.4599 | 0.8728 | 46.248 |
| birdmae | bbse_sig | 0.7638 | 0.3158 | 0.04 | 2.974 |
| birdmae | bbse_cs | 0.8631 | 0.2207 | 0.0289 | 3.207 |
| birdmae | acc_cs | 0.862 | 0.2181 | 0.0282 | 3.114 |
| birdmae | ta_cs | 0.8667 | 0.2081 | 0.0274 | 3.266 |
| birdmae | agme | 0.7214 | 0.2643 | 0.0496 | 1.0 |

## Gate and protocol

| Model | Candidate | Gate | neg prob | saturation | r | r vs anchor | mass | Selected | Protocol r [CI] | TV | mass ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birdnet | sigmoid | accept | 0.0048 | 0.047 | 0.7754 | 0.2418 | 3.51 | | | | |
| birdnet | clip_softmax | accept | 0.0151 | 0.11 | 0.7531 | 0.2797 | 3.36 | | | | |
| birdnet | — | — | — | — | — | — | — | average_anchor | 0.7831 [0.5551, 0.8268] | 0.2606 | 0.763 |
| perch | sigmoid | reject | 0.8429 | 15.816 | 0.5633 | 0.2817 | 6.721 | | | | |
| perch | clip_softmax | accept | 0.009 | 0.224 | 0.7799 | 0.8354 | 3.172 | | | | |
| perch | — | — | — | — | — | — | — | clip_softmax | 0.7799 [0.5542, 0.862] | 0.2629 | 0.921 |
| birdnetplus | sigmoid | accept | 0.0214 | 0.431 | 0.7982 | 0.6296 | 4.695 | | | | |
| birdnetplus | clip_softmax | accept | 0.0087 | 0.159 | 0.7997 | 0.8157 | 2.852 | | | | |
| birdnetplus | — | — | — | — | — | — | — | average_anchor | 0.8645 [0.6946, 0.9104] | 0.1996 | 0.829 |
| birdmae | sigmoid | reject | 0.2096 | 0.213 | 0.7638 | 0.5269 | 2.974 | | | | |
| birdmae | clip_softmax | accept | 0.018 | 0.001 | 0.8631 | 0.5613 | 3.207 | | | | |
| birdmae | — | — | — | — | — | — | — | clip_softmax | 0.8631 [0.3898, 0.8814] | 0.2207 | 0.939 |

## Screening (macro / micro)

| Model | raw 0.5 | PMT-BBSE | PMT-anchor | PMT-TA | top-1 | oracle |
|---|---|---|---|---|---|---|
| birdnet | 0.1188/0.1559 | 0.2204/0.3173 | 0.1823/0.2227 | 0.2205/0.2816 | 0.1756/0.2196 | 0.2781/0.2543 |
| perch | 0.2271/0.2827 | 0.3226/0.4619 | 0.2719/0.3357 | 0.3513/0.4413 | 0.2615/0.3268 | 0.4143/0.4769 |
| birdnetplus | 0.1378/0.2111 | 0.4764/0.5753 | 0.3141/0.3521 | 0.4691/0.5477 | 0.2315/0.3411 | 0.5874/0.6493 |
| birdmae | 0.0019/0.0023 | 0.3836/0.4999 | 0.2895/0.3468 | 0.4014/0.5036 | 0.2677/0.329 | 0.4829/0.3971 |

## Paired cluster bootstrap (macro F1 differences)

| Model | PMT−raw [CI] | p | PMT−top1 [CI] | p | PMT-anchor−raw [CI] | p |
|---|---|---|---|---|---|---|
| birdnet | [0.0684, 0.1226] | 0.0 | [0.0273, 0.0683] | 0.0 | [0.0354, 0.0728] | 0.0 |
| perch | [0.0684, 0.1213] | 0.0 | [0.0413, 0.0848] | 0.0 | [0.0243, 0.0587] | 0.0 |
| birdnetplus | [0.249, 0.3503] | 0.0 | [0.17, 0.2626] | 0.0 | [0.1069, 0.1763] | 0.0 |
| birdmae | [0.3092, 0.3908] | 0.0 | [0.0742, 0.1489] | 0.0 | [0.22, 0.2969] | 0.0 |
