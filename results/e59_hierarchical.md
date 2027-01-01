# E59 hierarchical recording-level uncertainty

Part A: two-level bootstrap (source conditionals perturbed by their sampling SE + recording-level target bootstrap), B = 1000; widths of 95% intervals relative to target-only bootstrap (ratio > 1 means source uncertainty widens the interval).

| Cell | Selected | r width (target only) | r width (two-level) | Ratio | TV width ratio | Mass width ratio |
|---|---|---|---|---|---|---|
| PER/birdnet | average_anchor | 0.085 | 0.085 | 1.01 | 1.00 | 1.02 |
| PER/perch | clip_softmax | 0.248 | 0.254 | 1.03 | 1.02 | 1.39 |
| NES/birdnet | average_anchor | 0.058 | 0.325 | 5.62 | 2.22 | 2.40 |
| NES/perch | clip_softmax | 0.504 | 0.534 | 1.06 | 1.11 | 2.78 |
| UHH/birdnet | average_anchor | 0.036 | 0.176 | 4.81 | 2.91 | 6.69 |
| UHH/perch | clip_softmax | 0.031 | 0.267 | 8.60 | 5.70 | 13.32 |
| HSN/birdnet | average_anchor | 0.011 | 0.040 | 3.80 | 1.90 | 2.49 |
| HSN/perch | clip_softmax | 0.056 | 0.057 | 1.02 | 1.01 | 2.67 |
| CEB/birdnet | average_anchor | 0.087 | 0.096 | 1.11 | 1.39 | 1.63 |
| CEB/perch | clip_softmax | 0.032 | 0.039 | 1.22 | 1.08 | 3.26 |
| CEB/birdnetplus | average_anchor | 0.038 | 0.051 | 1.34 | 1.28 | 1.26 |
| XCM/birdnet | average_anchor | 0.143 | 0.209 | 1.46 | 1.57 | 1.70 |
| XCM/perch | clip_softmax | 0.038 | 0.049 | 1.28 | 1.50 | 4.60 |
| WUS/birdnet | average_anchor | 0.219 | 0.563 | 2.57 | 1.42 | 3.38 |
| WUS/birdnetplus | average_anchor | 0.459 | 0.615 | 1.34 | 1.36 | 3.52 |
| WUS/perch | clip_softmax | 0.615 | 0.615 | 1.00 | 1.07 | 1.08 |

Mean r-width ratio 2.392 (max 8.597).

Part B: beta-binomial hierarchical posterior 95% credible interval for q_k (uniform priors on q and rho, 50 x 25 grid) versus recording-level cluster bootstrap interval; mean width over species with 0.01 <= p <= 0.99 and at least two positive clips.

| Cell | Species | Mean width (hierarchical) | Mean width (bootstrap) | Width ratio (hier / boot) |
|---|---|---|---|---|
| PER/birdnet | 47 | 0.114 | 0.064 | 2.30 |
| PER/perch | 47 | 0.114 | 0.064 | 2.29 |
| NES/birdnet | 26 | 0.095 | 0.070 | 1.83 |
| NES/perch | 26 | 0.093 | 0.073 | 1.70 |
| WUS/birdnet | 12 | 0.210 | 0.104 | 3.34 |
| WUS/perch | 12 | 0.210 | 0.104 | 3.38 |
| CEB/birdnet | 25 | 0.052 | 0.062 | 0.84 |
| CEB/perch | 25 | 0.052 | 0.061 | 0.85 |
