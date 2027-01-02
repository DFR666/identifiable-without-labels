# E65 A2O (eastern Australia) focal->soundscape: focal->soundscape evaluation

K=93 shared species; source 1212 recordings / 1212 clips (1.0 labels/clip); target 71 recordings / 3849 clips (2.012 labels/clip, 0.546 multi-label); prior TV 0.4011.

## Estimators (Pearson r / TV / MAE / mass)

| Model | Estimator | r | TV | MAE | mass |
|---|---|---|---|---|---|
| birdnet | source_prior | 0.3516 | 0.4011 | 0.0163 | 1.0 |
| birdnet | mean_sig | 0.8229 | 0.2475 | 0.0182 | 0.332 |
| birdnet | mean_cs | 0.8098 | 0.2477 | 0.0127 | 1.0 |
| birdnet | anchor | 0.8258 | 0.2847 | 0.0123 | 1.0 |
| birdnet | top3 | 0.7518 | 0.2962 | 0.0136 | 1.0 |
| birdnet | em | 0.5937 | 0.3584 | 0.0158 | 1.039 |
| birdnet | bbse_sig | 0.7839 | 0.3138 | 0.0163 | 0.558 |
| birdnet | bbse_cs | 0.641 | 0.3311 | 0.0137 | 1.17 |
| birdnet | acc_cs | 0.5863 | 0.425 | 0.017 | 0.467 |
| birdnet | ta_cs | 0.7946 | 0.2784 | 0.0113 | 1.492 |
| birdnet | agme | 0.7854 | 0.2675 | 0.0127 | 1.0 |
| perch | source_prior | 0.3516 | 0.4011 | 0.0163 | 1.0 |
| perch | mean_sig | 0.4731 | 0.3833 | 0.6906 | 66.237 |
| perch | mean_cs | 0.8192 | 0.2357 | 0.0125 | 1.0 |
| perch | anchor | 0.7516 | 0.2644 | 0.0135 | 1.0 |
| perch | top3 | 0.7709 | 0.2925 | 0.0128 | 1.0 |
| perch | em | 0.0 | 0.4163 | 0.9684 | 92.07 |
| perch | bbse_sig | 0.2935 | 0.5573 | 0.0668 | 6.305 |
| perch | bbse_cs | 0.758 | 0.2993 | 0.0129 | 1.063 |
| perch | acc_cs | 0.7325 | 0.3314 | 0.0151 | 0.665 |
| perch | ta_cs | 0.7964 | 0.2501 | 0.0109 | 1.353 |
| perch | agme | 0.7499 | 0.2635 | 0.0128 | 1.0 |
| birdnetplus | source_prior | 0.3516 | 0.4011 | 0.0163 | 1.0 |
| birdnetplus | mean_sig | 0.8729 | 0.2262 | 0.0104 | 1.149 |
| birdnetplus | mean_cs | 0.8364 | 0.2222 | 0.0116 | 1.0 |
| birdnetplus | anchor | 0.7908 | 0.2862 | 0.0126 | 1.0 |
| birdnetplus | top3 | 0.8103 | 0.2607 | 0.0124 | 1.0 |
| birdnetplus | em | 0.6878 | 0.3649 | 0.0284 | 3.904 |
| birdnetplus | bbse_sig | 0.8694 | 0.248 | 0.0102 | 1.178 |
| birdnetplus | bbse_cs | 0.8119 | 0.2638 | 0.0122 | 1.019 |
| birdnetplus | acc_cs | 0.7033 | 0.4077 | 0.015 | 0.645 |
| birdnetplus | ta_cs | 0.8591 | 0.2119 | 0.0093 | 1.376 |
| birdnetplus | agme | 0.8569 | 0.2122 | 0.0116 | 1.0 |
| birdmae | source_prior | 0.3516 | 0.4011 | 0.0163 | 1.0 |
| birdmae | mean_sig | 0.616 | 0.3803 | 0.1288 | 13.989 |
| birdmae | mean_cs | 0.6842 | 0.3641 | 0.0156 | 1.0 |
| birdmae | anchor | 0.8037 | 0.3616 | 0.013 | 1.0 |
| birdmae | top3 | 0.7077 | 0.3694 | 0.0144 | 1.0 |
| birdmae | em | 0.0 | 0.4163 | 0.9684 | 92.07 |
| birdmae | bbse_sig | 0.0686 | 0.4955 | 0.0424 | 5.418 |
| birdmae | bbse_cs | 0.5745 | 0.3468 | 0.0161 | 0.989 |
| birdmae | acc_cs | 0.3084 | 0.4051 | 0.0164 | 0.954 |
| birdmae | ta_cs | 0.7849 | 0.2767 | 0.0121 | 1.506 |
| birdmae | agme | 0.6642 | 0.3157 | 0.0136 | 1.0 |

## Gate and protocol

| Model | Candidate | Gate | neg prob | saturation | r | r vs anchor | mass | Selected | Protocol r [CI] | TV | mass ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birdnet | sigmoid | accept | 0.0011 | 0.15 | 0.7839 | 0.8616 | 0.558 | | | | |
| birdnet | clip_softmax | accept | 0.0028 | 0.385 | 0.641 | 0.8097 | 1.17 | | | | |
| birdnet | — | — | — | — | — | — | — | average_anchor | 0.792 [0.6751, 0.8416] | 0.2919 | 0.454 |
| perch | sigmoid | reject | 0.7174 | 72.612 | 0.2935 | 0.5942 | 6.305 | | | | |
| perch | clip_softmax | accept | 0.0039 | 0.524 | 0.758 | 0.9184 | 1.063 | | | | |
| perch | — | — | — | — | — | — | — | clip_softmax | 0.758 [0.6721, 0.8312] | 0.2993 | 0.528 |
| birdnetplus | sigmoid | accept | 0.006 | 0.618 | 0.8694 | 0.8803 | 1.178 | | | | |
| birdnetplus | clip_softmax | accept | 0.0039 | 0.522 | 0.8119 | 0.9414 | 1.019 | | | | |
| birdnetplus | — | — | — | — | — | — | — | average_anchor | 0.8451 [0.7828, 0.8869] | 0.2478 | 0.534 |
| birdmae | sigmoid | reject | 0.1355 | 0.264 | 0.0686 | 0.1995 | 5.418 | | | | |
| birdmae | clip_softmax | accept | 0.01 | 0.001 | 0.5745 | 0.6693 | 0.989 | | | | |
| birdmae | — | — | — | — | — | — | — | clip_softmax | 0.5745 [0.4091, 0.724] | 0.3468 | 0.491 |

## Screening (macro / micro)

| Model | raw 0.5 | PMT-BBSE | PMT-anchor | PMT-TA | top-1 | oracle |
|---|---|---|---|---|---|---|
| birdnet | 0.1669/0.2798 | 0.2526/0.3881 | 0.262/0.4069 | 0.2785/0.4059 | 0.244/0.3857 | 0.3513/0.4159 |
| perch | 0.2118/0.3755 | 0.3126/0.46 | 0.3181/0.4702 | 0.3427/0.492 | 0.2607/0.4314 | 0.4266/0.5477 |
| birdnetplus | 0.2125/0.3949 | 0.3725/0.5518 | 0.3429/0.5254 | 0.4116/0.5796 | 0.2813/0.464 | 0.4955/0.6349 |
| birdmae | 0.0003/0.001 | 0.2464/0.3441 | 0.2405/0.428 | 0.2855/0.4343 | 0.1777/0.3538 | 0.2893/0.2706 |

## Paired cluster bootstrap (macro F1 differences)

| Model | PMT−raw [CI] | p | PMT−top1 [CI] | p | PMT-anchor−raw [CI] | p |
|---|---|---|---|---|---|---|
| birdnet | [0.0636, 0.0932] | 0.0 | [-0.0031, 0.0166] | 0.088 | [0.0709, 0.1015] | 0.0 |
| perch | [0.0617, 0.1048] | 0.0 | [0.0214, 0.0573] | 0.0 | [0.0712, 0.1094] | 0.0 |
| birdnetplus | [0.1194, 0.1639] | 0.0 | [0.0642, 0.0985] | 0.0 | [0.0963, 0.1309] | 0.0 |
| birdmae | [0.1962, 0.2443] | 0.0 | [0.0445, 0.0828] | 0.0 | [0.1849, 0.2379] | 0.0 |
