# E54 A2O annotated soundscapes (eastern Australia): label-free evaluation on an additional strongly labelled soundscape

K=95 shared species; source 84 recordings / 4639 clips (1.887 labels/clip); target 71 recordings / 3849 clips (2.058 labels/clip, 0.549 multi-label); prior TV 0.3141.

## Estimators (Pearson r / TV / MAE / mass)

| Model | Estimator | r | TV | MAE | mass |
|---|---|---|---|---|---|
| birdnet | source_prior | 0.6717 | 0.3141 | 0.0133 | 1.887 |
| birdnet | mean_sig | 0.819 | 0.2505 | 0.0182 | 0.336 |
| birdnet | mean_cs | 0.8056 | 0.2501 | 0.0128 | 1.0 |
| birdnet | anchor | 0.8226 | 0.2863 | 0.0125 | 1.0 |
| birdnet | top3 | 0.7469 | 0.3007 | 0.0137 | 1.0 |
| birdnet | em | -0.044 | 0.442 | 0.0178 | 1.067 |
| birdnet | bbse_sig | 0.6963 | 0.3337 | 0.014 | 1.936 |
| birdnet | bbse_cs | 0.6788 | 0.3323 | 0.0154 | 2.267 |
| birdnet | acc_cs | 0.5806 | 0.3682 | 0.0153 | 1.902 |
| birdnet | ta_cs | 0.8287 | 0.2345 | 0.0107 | 2.353 |
| birdnet | agme | 0.8615 | 0.2129 | 0.0125 | 1.0 |
| perch | source_prior | 0.6717 | 0.3141 | 0.0133 | 1.887 |
| perch | mean_sig | 0.4811 | 0.3831 | 0.6875 | 67.372 |
| perch | mean_cs | 0.817 | 0.2355 | 0.0126 | 1.0 |
| perch | anchor | 0.7499 | 0.2644 | 0.0137 | 1.0 |
| perch | top3 | 0.7706 | 0.2907 | 0.013 | 1.0 |
| perch | em | 0.0 | 0.4184 | 0.9683 | 94.05 |
| perch | bbse_sig | 0.4622 | 0.3965 | 0.0483 | 6.014 |
| perch | bbse_cs | 0.6473 | 0.2949 | 0.013 | 2.121 |
| perch | acc_cs | 0.7946 | 0.2837 | 0.0114 | 1.76 |
| perch | ta_cs | 0.9075 | 0.172 | 0.0075 | 1.932 |
| perch | agme | 0.8298 | 0.2161 | 0.0124 | 1.0 |
| birdnetplus | source_prior | 0.6717 | 0.3141 | 0.0133 | 1.887 |
| birdnetplus | mean_sig | 0.8749 | 0.2229 | 0.0103 | 1.183 |
| birdnetplus | mean_cs | 0.8371 | 0.2184 | 0.0118 | 1.0 |
| birdnetplus | anchor | 0.7892 | 0.2864 | 0.0128 | 1.0 |
| birdnetplus | top3 | 0.8206 | 0.2551 | 0.0123 | 1.0 |
| birdnetplus | em | 0.0754 | 0.5773 | 0.0367 | 3.993 |
| birdnetplus | bbse_sig | 0.7352 | 0.2528 | 0.0126 | 2.578 |
| birdnetplus | bbse_cs | 0.6595 | 0.2901 | 0.0138 | 2.417 |
| birdnetplus | acc_cs | 0.7392 | 0.3064 | 0.0128 | 1.895 |
| birdnetplus | ta_cs | 0.9006 | 0.1678 | 0.0073 | 2.037 |
| birdnetplus | agme | 0.8381 | 0.1907 | 0.0126 | 1.0 |
| birdmae | source_prior | 0.6665 | 0.3203 | 0.0135 | 1.843 |
| birdmae | mean_sig | 0.616 | 0.3803 | 0.1288 | 13.989 |
| birdmae | mean_cs | 0.6842 | 0.3641 | 0.0156 | 1.0 |
| birdmae | anchor | 0.8037 | 0.3616 | 0.013 | 1.0 |
| birdmae | top3 | 0.7077 | 0.3694 | 0.0144 | 1.0 |
| birdmae | em | 0.0 | 0.4163 | 0.9684 | 92.07 |
| birdmae | bbse_sig | 0.5254 | 0.3916 | 0.0209 | 2.88 |
| birdmae | bbse_cs | 0.6684 | 0.3201 | 0.0134 | 1.816 |
| birdmae | acc_cs | 0.6664 | 0.3202 | 0.0135 | 1.845 |
| birdmae | ta_cs | 0.6834 | 0.3099 | 0.0129 | 1.824 |
| birdmae | agme | 0.6668 | 0.3122 | 0.0134 | 1.0 |

## Gate and protocol

| Model | Candidate | Gate | neg prob | saturation | r | r vs anchor | mass | Selected | Protocol r [CI] | TV | mass ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birdnet | sigmoid | accept | 0.0013 | 0.08 | 0.6963 | 0.6451 | 1.936 | | | | |
| birdnet | clip_softmax | accept | 0.0065 | 0.205 | 0.6788 | 0.6216 | 2.267 | | | | |
| birdnet | — | — | — | — | — | — | — | average_anchor | 0.7839 [0.5421, 0.8599] | 0.2651 | 0.845 |
| perch | sigmoid | reject | 0.7 | 39.038 | 0.4622 | 0.3685 | 6.014 | | | | |
| perch | clip_softmax | accept | 0.0054 | 0.279 | 0.6473 | 0.5286 | 2.121 | | | | |
| perch | — | — | — | — | — | — | — | clip_softmax | 0.6473 [0.5482, 0.8416] | 0.2949 | 1.03 |
| birdnetplus | sigmoid | accept | 0.0053 | 0.334 | 0.7352 | 0.6197 | 2.578 | | | | |
| birdnetplus | clip_softmax | accept | 0.005 | 0.273 | 0.6595 | 0.5424 | 2.417 | | | | |
| birdnetplus | — | — | — | — | — | — | — | average_anchor | 0.7948 [0.683, 0.8791] | 0.2244 | 0.975 |
| birdmae | sigmoid | reject | 0.1458 | 0.144 | 0.5254 | 0.5706 | 2.88 | | | | |
| birdmae | clip_softmax | accept | 0.0103 | 0.001 | 0.6684 | 0.6054 | 1.816 | | | | |
| birdmae | — | — | — | — | — | — | — | clip_softmax | 0.6684 [0.4981, 0.7438] | 0.3201 | 0.902 |

## Screening (macro / micro)

| Model | raw 0.5 | PMT-BBSE | PMT-anchor | PMT-TA | top-1 | oracle |
|---|---|---|---|---|---|---|
| birdnet | 0.1649/0.2768 | 0.2738/0.4142 | 0.258/0.404 | 0.2956/0.4154 | 0.2419/0.3845 | 0.3516/0.4181 |
| perch | 0.2081/0.3704 | 0.3224/0.4687 | 0.3134/0.4667 | 0.3703/0.5294 | 0.2583/0.429 | 0.4254/0.5526 |
| birdnetplus | 0.2041/0.3837 | 0.4109/0.5815 | 0.3358/0.5198 | 0.4337/0.5978 | 0.2771/0.4613 | 0.4925/0.6342 |
| birdmae | 0.0003/0.001 | 0.2613/0.4122 | 0.2405/0.428 | 0.2653/0.4155 | 0.1777/0.3538 | 0.2893/0.2706 |

## Paired cluster bootstrap (macro F1 differences)

| Model | PMT−raw [CI] | p | PMT−top1 [CI] | p | PMT-anchor−raw [CI] | p |
|---|---|---|---|---|---|---|
| birdnet | [0.0808, 0.1243] | 0.0 | [0.0146, 0.0481] | 0.0 | [0.069, 0.0995] | 0.0 |
| perch | [0.0776, 0.1262] | 0.0 | [0.0349, 0.0781] | 0.0 | [0.0707, 0.1084] | 0.0 |
| birdnetplus | [0.1505, 0.2171] | 0.0 | [0.0899, 0.1473] | 0.0 | [0.0974, 0.1346] | 0.0 |
| birdmae | [0.2158, 0.2588] | 0.0 | [0.0623, 0.0971] | 0.0 | [0.1849, 0.2379] | 0.0 |
