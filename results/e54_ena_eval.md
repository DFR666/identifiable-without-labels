# E54 Acadia NP (eastern North America): label-free evaluation on an additional strongly labelled soundscape

K=34 shared species; source 197 recordings / 2955 clips (0.904 labels/clip); target 199 recordings / 2985 clips (1.189 labels/clip, 0.335 multi-label); prior TV 0.3719.

## Estimators (Pearson r / TV / MAE / mass)

| Model | Estimator | r | TV | MAE | mass |
|---|---|---|---|---|---|
| birdnet | source_prior | 0.6586 | 0.3719 | 0.0222 | 0.904 |
| birdnet | mean_sig | 0.7587 | 0.349 | 0.0272 | 0.461 |
| birdnet | mean_cs | 0.5165 | 0.4498 | 0.0304 | 1.0 |
| birdnet | anchor | 0.4648 | 0.4258 | 0.0297 | 1.0 |
| birdnet | top3 | 0.4188 | 0.5303 | 0.0355 | 1.0 |
| birdnet | em | -0.0774 | 0.8304 | 0.1658 | 5.558 |
| birdnet | bbse_sig | 0.6934 | 0.3422 | 0.0375 | 2.026 |
| birdnet | bbse_cs | 0.7333 | 0.339 | 0.0334 | 1.887 |
| birdnet | acc_cs | 0.7883 | 0.2922 | 0.0205 | 1.202 |
| birdnet | ta_cs | 0.7048 | 0.4102 | 0.0303 | 1.69 |
| birdnet | agme | 0.7965 | 0.3386 | 0.024 | 1.0 |
| perch | source_prior | 0.6586 | 0.3719 | 0.0222 | 0.904 |
| perch | mean_sig | 0.2891 | 0.5684 | 0.9363 | 33.023 |
| perch | mean_cs | 0.8739 | 0.2319 | 0.0162 | 1.0 |
| perch | anchor | 0.8707 | 0.2131 | 0.0144 | 1.0 |
| perch | top3 | 0.7985 | 0.314 | 0.0205 | 1.0 |
| perch | em | 0.0 | 0.5709 | 0.955 | 33.66 |
| perch | bbse_sig | -0.0094 | 0.7197 | 0.1034 | 3.72 |
| perch | bbse_cs | 0.9436 | 0.1924 | 0.0123 | 1.085 |
| perch | acc_cs | 0.9105 | 0.1866 | 0.0127 | 1.121 |
| perch | ta_cs | 0.8827 | 0.2086 | 0.0163 | 1.452 |
| perch | agme | 0.9179 | 0.175 | 0.0121 | 1.0 |
| birdnetplus | source_prior | 0.6586 | 0.3719 | 0.0222 | 0.904 |
| birdnetplus | mean_sig | 0.9881 | 0.1218 | 0.0139 | 0.816 |
| birdnetplus | mean_cs | 0.9837 | 0.1637 | 0.0133 | 1.0 |
| birdnetplus | anchor | 0.9622 | 0.1312 | 0.0118 | 1.0 |
| birdnetplus | top3 | 0.9416 | 0.1896 | 0.0132 | 1.0 |
| birdnetplus | em | -0.0637 | 0.7689 | 0.3167 | 11.282 |
| birdnetplus | bbse_sig | 0.9642 | 0.1401 | 0.012 | 1.403 |
| birdnetplus | bbse_cs | 0.9894 | 0.1411 | 0.0076 | 1.029 |
| birdnetplus | acc_cs | 0.9801 | 0.1088 | 0.0076 | 1.153 |
| birdnetplus | ta_cs | 0.9881 | 0.0998 | 0.0064 | 1.319 |
| birdnetplus | agme | 0.9935 | 0.094 | 0.0094 | 1.0 |
| birdmae | source_prior | 0.6586 | 0.3719 | 0.0222 | 0.904 |
| birdmae | mean_sig | 0.6785 | 0.5425 | 0.1959 | 7.849 |
| birdmae | mean_cs | 0.8189 | 0.5135 | 0.0335 | 1.0 |
| birdmae | anchor | 0.8523 | 0.233 | 0.0184 | 1.0 |
| birdmae | top3 | 0.5389 | 0.4181 | 0.0286 | 1.0 |
| birdmae | em | 0.0 | 0.5709 | 0.955 | 33.66 |
| birdmae | bbse_sig | 0.7545 | 0.3474 | 0.0359 | 1.939 |
| birdmae | bbse_cs | 0.8969 | 0.2273 | 0.0146 | 1.074 |
| birdmae | acc_cs | 0.6584 | 0.3701 | 0.0222 | 0.907 |
| birdmae | ta_cs | 0.9082 | 0.2508 | 0.0194 | 1.455 |
| birdmae | agme | 0.8606 | 0.4216 | 0.0278 | 1.0 |

## Gate and protocol

| Model | Candidate | Gate | neg prob | saturation | r | r vs anchor | mass | Selected | Protocol r [CI] | TV | mass ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birdnet | sigmoid | accept | 0.0061 | 0.186 | 0.6934 | 0.3277 | 2.026 | | | | |
| birdnet | clip_softmax | accept | 0.0238 | 0.517 | 0.7333 | 0.3532 | 1.887 | | | | |
| birdnet | — | — | — | — | — | — | — | average_anchor | 0.7586 [0.6796, 0.8157] | 0.3117 | 1.379 |
| perch | sigmoid | reject | 0.9574 | 37.601 | -0.0094 | -0.0257 | 3.72 | | | | |
| perch | clip_softmax | accept | 0.0179 | 0.595 | 0.9436 | 0.9009 | 1.085 | | | | |
| perch | — | — | — | — | — | — | — | clip_softmax | 0.9436 [0.8469, 0.9706] | 0.1924 | 0.912 |
| birdnetplus | sigmoid | accept | 0.0076 | 0.489 | 0.9642 | 0.9057 | 1.403 | | | | |
| birdnetplus | clip_softmax | accept | 0.0184 | 0.638 | 0.9894 | 0.9593 | 1.029 | | | | |
| birdnetplus | — | — | — | — | — | — | — | average_anchor | 0.9904 [0.9808, 0.9936] | 0.0807 | 0.963 |
| birdmae | sigmoid | reject | 0.2209 | 0.496 | 0.7545 | 0.7525 | 1.939 | | | | |
| birdmae | clip_softmax | accept | 0.0278 | 0.008 | 0.8969 | 0.7435 | 1.074 | | | | |
| birdmae | — | — | — | — | — | — | — | clip_softmax | 0.8969 [0.831, 0.9303] | 0.2273 | 0.903 |

## Screening (macro / micro)

| Model | raw 0.5 | PMT-BBSE | PMT-anchor | PMT-TA | top-1 | oracle |
|---|---|---|---|---|---|---|
| birdnet | 0.2314/0.3445 | 0.2973/0.4298 | 0.3325/0.4024 | 0.281/0.415 | 0.2792/0.3927 | 0.451/0.5481 |
| perch | 0.4417/0.5822 | 0.4104/0.6452 | 0.5084/0.628 | 0.4599/0.6054 | 0.4307/0.5717 | 0.6021/0.7224 |
| birdnetplus | 0.4348/0.6263 | 0.5863/0.7713 | 0.583/0.7325 | 0.5577/0.7536 | 0.4844/0.636 | 0.7062/0.7217 |
| birdmae | 0.008/0.0118 | 0.3814/0.6344 | 0.4998/0.6219 | 0.3923/0.6089 | 0.413/0.5689 | 0.5892/0.734 |

## Paired cluster bootstrap (macro F1 differences)

| Model | PMT−raw [CI] | p | PMT−top1 [CI] | p | PMT-anchor−raw [CI] | p |
|---|---|---|---|---|---|---|
| birdnet | [0.0239, 0.1056] | 0.001 | [-0.0127, 0.0604] | 0.103 | [0.0493, 0.1238] | 0.0 |
| perch | [-0.0746, 0.0144] | 0.909 | [-0.055, 0.0157] | 0.886 | [0.0217, 0.1111] | 0.001 |
| birdnetplus | [0.084, 0.1878] | 0.0 | [0.0613, 0.1315] | 0.0 | [0.088, 0.1846] | 0.0 |
| birdmae | [0.3121, 0.3966] | 0.0 | [-0.0652, 0.0149] | 0.903 | [0.4196, 0.506] | 0.0 |
