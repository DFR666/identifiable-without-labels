# E65 WABAD ARD (Argentina) focal->soundscape: focal->soundscape evaluation

K=51 shared species; source 1006 recordings / 1006 clips (1.0 labels/clip); target 42 recordings / 504 clips (3.415 labels/clip, 0.79 multi-label); prior TV 0.401.

## Estimators (Pearson r / TV / MAE / mass)

| Model | Estimator | r | TV | MAE | mass |
|---|---|---|---|---|---|
| birdnet | source_prior | -0.0365 | 0.401 | 0.0542 | 1.0 |
| birdnet | mean_sig | 0.2414 | 0.4656 | 0.0597 | 0.409 |
| birdnet | mean_cs | 0.1795 | 0.4381 | 0.0538 | 1.0 |
| birdnet | anchor | 0.1825 | 0.5103 | 0.0554 | 1.0 |
| birdnet | top3 | 0.0442 | 0.5248 | 0.0591 | 1.0 |
| birdnet | em | 0.0639 | 0.514 | 0.0582 | 0.983 |
| birdnet | bbse_sig | 0.233 | 0.4728 | 0.0576 | 0.629 |
| birdnet | bbse_cs | 0.1774 | 0.4802 | 0.0547 | 1.012 |
| birdnet | acc_cs | 0.3167 | 0.5149 | 0.0591 | 0.403 |
| birdnet | ta_cs | 0.1497 | 0.4749 | 0.0541 | 1.337 |
| birdnet | agme | 0.1864 | 0.4808 | 0.0544 | 1.0 |
| perch | source_prior | -0.0365 | 0.401 | 0.0542 | 1.0 |
| perch | mean_sig | 0.1969 | 0.3917 | 0.7926 | 43.839 |
| perch | mean_cs | 0.6775 | 0.2795 | 0.0479 | 1.0 |
| perch | anchor | 0.6984 | 0.287 | 0.0476 | 1.0 |
| perch | top3 | 0.686 | 0.2747 | 0.0491 | 1.0 |
| perch | em | 0.0 | 0.3989 | 0.923 | 50.49 |
| perch | bbse_sig | 0.1981 | 0.3981 | 0.3687 | 22.18 |
| perch | bbse_cs | 0.6762 | 0.3139 | 0.0468 | 1.049 |
| perch | acc_cs | 0.6305 | 0.35 | 0.0511 | 0.81 |
| perch | ta_cs | 0.6899 | 0.2839 | 0.0441 | 1.224 |
| perch | agme | 0.6537 | 0.3045 | 0.0476 | 1.0 |
| birdnetplus | source_prior | -0.0365 | 0.401 | 0.0542 | 1.0 |
| birdnetplus | mean_sig | 0.8565 | 0.178 | 0.0271 | 2.428 |
| birdnetplus | mean_cs | 0.8342 | 0.196 | 0.0473 | 1.0 |
| birdnetplus | anchor | 0.7554 | 0.274 | 0.0473 | 1.0 |
| birdnetplus | top3 | 0.8292 | 0.1962 | 0.0473 | 1.0 |
| birdnetplus | em | 0.6794 | 0.3368 | 0.2371 | 14.812 |
| birdnetplus | bbse_sig | 0.8534 | 0.1945 | 0.0256 | 3.133 |
| birdnetplus | bbse_cs | 0.8082 | 0.251 | 0.0461 | 1.062 |
| birdnetplus | acc_cs | 0.6414 | 0.3671 | 0.0555 | 0.583 |
| birdnetplus | ta_cs | 0.8378 | 0.2183 | 0.0409 | 1.331 |
| birdnetplus | agme | 0.8482 | 0.1814 | 0.0474 | 1.0 |
| birdmae | source_prior | -0.0365 | 0.401 | 0.0542 | 1.0 |
| birdmae | mean_sig | 0.2333 | 0.3872 | 0.1579 | 10.991 |
| birdmae | mean_cs | 0.2998 | 0.3768 | 0.0533 | 1.0 |
| birdmae | anchor | 0.5365 | 0.3295 | 0.0486 | 1.0 |
| birdmae | top3 | 0.5276 | 0.2954 | 0.0515 | 1.0 |
| birdmae | em | 0.0 | 0.3989 | 0.923 | 50.49 |
| birdmae | bbse_sig | 0.2236 | 0.3738 | 0.0867 | 6.722 |
| birdmae | bbse_cs | 0.2194 | 0.4036 | 0.0543 | 1.207 |
| birdmae | acc_cs | -0.0429 | 0.6341 | 0.063 | 0.394 |
| birdmae | ta_cs | 0.3891 | 0.348 | 0.0478 | 1.743 |
| birdmae | agme | 0.3256 | 0.3849 | 0.0514 | 1.0 |

## Gate and protocol

| Model | Candidate | Gate | neg prob | saturation | r | r vs anchor | mass | Selected | Protocol r [CI] | TV | mass ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birdnet | sigmoid | accept | 0.0008 | 0.141 | 0.233 | 0.8427 | 0.629 | | | | |
| birdnet | clip_softmax | accept | 0.0034 | 0.337 | 0.1774 | 0.935 | 1.012 | | | | |
| birdnet | — | — | — | — | — | — | — | average_anchor | 0.1973 [0.068, 0.3852] | 0.4767 | 0.259 |
| perch | sigmoid | reject | 0.7746 | 49.115 | 0.1981 | 0.2529 | 22.18 | | | | |
| perch | clip_softmax | accept | 0.0031 | 0.708 | 0.6762 | 0.9752 | 1.049 | | | | |
| perch | — | — | — | — | — | — | — | clip_softmax | 0.6762 [0.5155, 0.7599] | 0.3139 | 0.307 |
| birdnetplus | sigmoid | accept | 0.0097 | 1.367 | 0.8534 | 0.891 | 3.133 | | | | |
| birdnetplus | clip_softmax | accept | 0.005 | 0.504 | 0.8082 | 0.9666 | 1.062 | | | | |
| birdnetplus | — | — | — | — | — | — | — | average_anchor | 0.8452 [0.7614, 0.8857] | 0.1988 | 0.508 |
| birdmae | sigmoid | reject | 0.151 | 0.669 | 0.2236 | 0.3113 | 6.722 | | | | |
| birdmae | clip_softmax | accept | 0.0145 | 0.004 | 0.2194 | 0.5846 | 1.207 | | | | |
| birdmae | — | — | — | — | — | — | — | clip_softmax | 0.2194 [0.1526, 0.5563] | 0.4036 | 0.353 |

## Screening (macro / micro)

| Model | raw 0.5 | PMT-BBSE | PMT-anchor | PMT-TA | top-1 | oracle |
|---|---|---|---|---|---|---|
| birdnet | 0.1113/0.1523 | 0.1688/0.2108 | 0.1751/0.2197 | 0.1806/0.2281 | 0.1674/0.2157 | 0.2702/0.2486 |
| perch | 0.221/0.283 | 0.2764/0.3565 | 0.2669/0.3371 | 0.2923/0.3754 | 0.2563/0.3281 | 0.4086/0.4745 |
| birdnetplus | 0.1405/0.2127 | 0.4263/0.4996 | 0.3178/0.3537 | 0.3703/0.4293 | 0.236/0.3434 | 0.5907/0.6506 |
| birdmae | 0.0019/0.0023 | 0.2983/0.3049 | 0.2895/0.3468 | 0.361/0.3866 | 0.2677/0.329 | 0.4829/0.3971 |

## Paired cluster bootstrap (macro F1 differences)

| Model | PMT−raw [CI] | p | PMT−top1 [CI] | p | PMT-anchor−raw [CI] | p |
|---|---|---|---|---|---|---|
| birdnet | [0.034, 0.0655] | 0.0 | [-0.0118, 0.0147] | 0.389 | [0.0352, 0.0744] | 0.0 |
| perch | [0.0333, 0.0704] | 0.0 | [0.0069, 0.0287] | 0.0 | [0.0251, 0.0601] | 0.0 |
| birdnetplus | [0.2022, 0.2985] | 0.0 | [0.1268, 0.2012] | 0.0 | [0.1071, 0.1788] | 0.0 |
| birdmae | [0.2336, 0.3069] | 0.0 | [-0.0022, 0.0602] | 0.035 | [0.22, 0.2969] | 0.0 |
