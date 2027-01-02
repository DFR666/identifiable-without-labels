# E65 WGH (India) focal->soundscape: focal->soundscape evaluation

K=41 shared species; source 714 recordings / 714 clips (1.0 labels/clip); target 306 recordings / 2448 clips (0.175 labels/clip, 0.015 multi-label); prior TV 0.3767.

## Estimators (Pearson r / TV / MAE / mass)

| Model | Estimator | r | TV | MAE | mass |
|---|---|---|---|---|---|
| birdnet | source_prior | -0.016 | 0.3767 | 0.0205 | 1.0 |
| birdnet | mean_sig | 0.3133 | 0.4401 | 0.0031 | 0.109 |
| birdnet | mean_cs | 0.3241 | 0.3847 | 0.0205 | 1.0 |
| birdnet | anchor | 0.1994 | 0.544 | 0.0215 | 1.0 |
| birdnet | top3 | 0.2191 | 0.5057 | 0.0212 | 1.0 |
| birdnet | em | -0.0228 | 0.3537 | 0.0066 | 0.413 |
| birdnet | bbse_sig | 0.2371 | 0.511 | 0.0045 | 0.182 |
| birdnet | bbse_cs | 0.3346 | 0.3908 | 0.0213 | 1.039 |
| birdnet | acc_cs | 0.3521 | 0.473 | 0.0047 | 0.238 |
| birdnet | ta_cs | 0.3019 | 0.4021 | 0.0298 | 1.394 |
| birdnet | agme | 0.3607 | 0.4 | 0.0205 | 1.0 |
| perch | source_prior | -0.016 | 0.3767 | 0.0205 | 1.0 |
| perch | mean_sig | -0.179 | 0.3831 | 0.5671 | 23.426 |
| perch | mean_cs | 0.1824 | 0.4135 | 0.0207 | 1.0 |
| perch | anchor | 0.189 | 0.5849 | 0.0221 | 1.0 |
| perch | top3 | 0.1723 | 0.5784 | 0.022 | 1.0 |
| perch | em | 0.0 | 0.351 | 0.9857 | 40.59 |
| perch | bbse_sig | -0.1286 | 0.6036 | 0.0044 | 0.083 |
| perch | bbse_cs | 0.2113 | 0.3991 | 0.0215 | 1.031 |
| perch | acc_cs | 0.4527 | 0.4277 | 0.0047 | 0.25 |
| perch | ta_cs | 0.1815 | 0.4252 | 0.0272 | 1.269 |
| perch | agme | 0.2886 | 0.4309 | 0.0205 | 1.0 |
| birdnetplus | source_prior | -0.016 | 0.3767 | 0.0205 | 1.0 |
| birdnetplus | mean_sig | 0.2439 | 0.4463 | 0.0061 | 0.334 |
| birdnetplus | mean_cs | 0.1658 | 0.4411 | 0.0205 | 1.0 |
| birdnetplus | anchor | -0.0151 | 0.6343 | 0.022 | 1.0 |
| birdnetplus | top3 | -0.0748 | 0.6557 | 0.022 | 1.0 |
| birdnetplus | em | 0.0128 | 0.4282 | 0.0105 | 0.581 |
| birdnetplus | bbse_sig | 0.4667 | 0.4504 | 0.0051 | 0.269 |
| birdnetplus | bbse_cs | 0.2552 | 0.4173 | 0.0209 | 1.014 |
| birdnetplus | acc_cs | 0.4038 | 0.4529 | 0.0061 | 0.325 |
| birdnetplus | ta_cs | 0.1091 | 0.4617 | 0.0268 | 1.26 |
| birdnetplus | agme | 0.2042 | 0.449 | 0.0206 | 1.0 |
| birdmae | source_prior | -0.016 | 0.3767 | 0.0205 | 1.0 |
| birdmae | mean_sig | -0.0769 | 0.3715 | 0.1661 | 6.984 |
| birdmae | mean_cs | -0.0854 | 0.38 | 0.0201 | 1.0 |
| birdmae | anchor | 0.0179 | 0.7435 | 0.0239 | 1.0 |
| birdmae | top3 | -0.1507 | 0.7096 | 0.0237 | 1.0 |
| birdmae | em | 0.0 | 0.351 | 0.9857 | 40.59 |
| birdmae | bbse_sig | -0.0512 | 0.4316 | 0.0528 | 2.312 |
| birdmae | bbse_cs | -0.0536 | 0.4565 | 0.027 | 1.245 |
| birdmae | acc_cs | -0.0448 | 0.4853 | 0.0119 | 0.521 |
| birdmae | ta_cs | 0.0812 | 0.4312 | 0.0319 | 1.468 |
| birdmae | agme | 0.1443 | 0.4283 | 0.0201 | 1.0 |

## Gate and protocol

| Model | Candidate | Gate | neg prob | saturation | r | r vs anchor | mass | Selected | Protocol r [CI] | TV | mass ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birdnet | sigmoid | accept | 0.0011 | 0.065 | 0.2371 | 0.2038 | 0.182 | | | | |
| birdnet | clip_softmax | accept | 0.0048 | 0.193 | 0.3346 | 0.7492 | 1.039 | | | | |
| birdnet | — | — | — | — | — | — | — | average_anchor | 0.2682 [0.1167, 0.3961] | 0.4501 | 4.234 |
| perch | sigmoid | reject | 0.6859 | 23.124 | -0.1286 | -0.0529 | 0.083 | | | | |
| perch | clip_softmax | accept | 0.0059 | 0.25 | 0.2113 | 0.7886 | 1.031 | | | | |
| perch | — | — | — | — | — | — | — | clip_softmax | 0.2113 [0.0469, 0.3473] | 0.3991 | 5.883 |
| birdnetplus | sigmoid | accept | 0.0051 | 0.167 | 0.4667 | 0.2852 | 0.269 | | | | |
| birdnetplus | clip_softmax | accept | 0.0057 | 0.284 | 0.2552 | 0.656 | 1.014 | | | | |
| birdnetplus | — | — | — | — | — | — | — | average_anchor | 0.1182 [-0.008, 0.2465] | 0.4795 | 4.36 |
| birdmae | sigmoid | reject | 0.1496 | 0.084 | -0.0512 | 0.4708 | 2.312 | | | | |
| birdmae | clip_softmax | accept | 0.0192 | 0.0 | -0.0536 | 0.3907 | 1.245 | | | | |
| birdmae | — | — | — | — | — | — | — | anchor_guard | 0.0164 [-0.1017, 0.1563] | 0.7326 | 5.78 |

## Screening (macro / micro)

| Model | raw 0.5 | PMT-BBSE | PMT-anchor | PMT-TA | top-1 | oracle |
|---|---|---|---|---|---|---|
| birdnet | 0.0542/0.0931 | 0.0468/0.0502 | 0.0428/0.0455 | 0.0336/0.0341 | 0.0413/0.0452 | 0.0882/0.0085 |
| perch | 0.0536/0.1037 | 0.0444/0.0372 | 0.0537/0.0477 | 0.0402/0.0301 | 0.0529/0.0466 | 0.1018/0.0142 |
| birdnetplus | 0.0627/0.1013 | 0.0592/0.0514 | 0.0664/0.047 | 0.0468/0.0284 | 0.0536/0.0438 | 0.1091/0.0102 |
| birdmae | 0.0/0.0 | 0.0434/0.0306 | 0.0434/0.0306 | 0.0318/0.0261 | 0.0461/0.0334 | 0.0914/0.0081 |

## Paired cluster bootstrap (macro F1 differences)

| Model | PMT−raw [CI] | p | PMT−top1 [CI] | p | PMT-anchor−raw [CI] | p |
|---|---|---|---|---|---|---|
| birdnet | [-0.0213, 0.0076] | 0.8 | [-0.0026, 0.0129] | 0.084 | [-0.0255, 0.0045] | 0.918 |
| perch | [-0.0226, 0.0058] | 0.872 | [-0.0152, 0.0007] | 0.955 | [-0.0137, 0.0126] | 0.521 |
| birdnetplus | [-0.0168, 0.0091] | 0.679 | [-0.0051, 0.0156] | 0.16 | [-0.0087, 0.0147] | 0.296 |
| birdmae | [0.0219, 0.0589] | 0.0 | [-0.0118, 0.0067] | 0.632 | [0.0219, 0.0589] | 0.0 |
