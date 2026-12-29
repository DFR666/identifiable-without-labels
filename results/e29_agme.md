# E29 一致性门控均值集成（AGME）

默认 tau=0.75, w=0.5；q_cs=0.5*norm(ACC_cs)+0.5*norm(mean_cs)；若 Spearman(mean_sig,q_cs)>=tau 则 q=0.5*norm(mean_sig)+0.5*q_cs，否则 q=q_cs。

| Cell | gated | rho(ms,qcs) | AGME r | mean_sig | mean_cs | anchor |
|---|---|---|---|---|---|---|
| PER/birdnet | True | 0.9687 | 0.9444 | 0.9432 | 0.9454 | 0.9392 |
| PER/perch | True | 0.7889 | 0.6948 | 0.1938 | 0.6652 | 0.6946 |
| NES/birdnet | True | 0.9416 | 0.9767 | 0.9731 | 0.9748 | 0.9748 |
| NES/perch | False | 0.5487 | 0.7181 | 0.0486 | 0.6581 | 0.6988 |
| UHH/birdnet | True | 0.9872 | 0.9508 | 0.9317 | 0.9519 | 0.9488 |
| UHH/perch | True | 0.8901 | 0.8685 | 0.3015 | 0.6359 | 0.6856 |
| HSN/birdnet | True | 0.9909 | 0.9972 | 0.997 | 0.9948 | 0.9942 |
| HSN/perch | False | 0.4416 | 0.954 | 0.031 | 0.9148 | 0.9441 |
| CEB/birdnet | True | 0.9854 | 0.8878 | 0.8935 | 0.8846 | 0.8922 |
| CEB/perch | True | 0.8099 | 0.9817 | 0.2521 | 0.971 | 0.9509 |
| CEB/birdnetplus | True | 0.9502 | 0.9585 | 0.9577 | 0.9562 | 0.9293 |
| XCM/birdnet | False | 0.4602 | 0.9542 | 0.3074 | 0.9271 | 0.9638 |
| XCM/perch | False | 0.0135 | 0.9882 | -0.0384 | 0.9486 | 0.9849 |
| WUS/birdnet | True | 0.9585 | 0.9616 | 0.9621 | 0.8819 | 0.8708 |
| WUS/birdnetplus | True | 0.851 | 0.9683 | 0.9214 | 0.8623 | 0.5246 |
| WUS/perch | False | 0.3694 | 0.7929 | 0.2652 | 0.7617 | 0.3592 |

Summary: {'mean_r': 0.9124, 'min_r': 0.6948, 'beats_best': 11, 'beats_ms': 14, 'beats_mc': 14, 'beats_anchor': 14}

| tau | w | mean r | min r | beats ms | beats mc | beats anchor |
|---|---|---|---|---|---|---|
| 0.6 | 0.3 | 0.9122 | 0.6952 | 12 | 12 | 14 |
| 0.6 | 0.5 | 0.9124 | 0.6948 | 14 | 14 | 14 |
| 0.6 | 0.7 | 0.9084 | 0.6918 | 15 | 15 | 12 |
| 0.7 | 0.3 | 0.9122 | 0.6952 | 12 | 12 | 14 |
| 0.7 | 0.5 | 0.9124 | 0.6948 | 14 | 14 | 14 |
| 0.7 | 0.7 | 0.9084 | 0.6918 | 15 | 15 | 12 |
| 0.75 | 0.3 | 0.9122 | 0.6952 | 12 | 12 | 14 |
| 0.75 | 0.5 | 0.9124 | 0.6948 | 14 | 14 | 14 |
| 0.75 | 0.7 | 0.9084 | 0.6918 | 15 | 15 | 12 |
| 0.8 | 0.3 | 0.9122 | 0.695 | 12 | 12 | 14 |
| 0.8 | 0.5 | 0.9124 | 0.695 | 14 | 14 | 14 |
| 0.8 | 0.7 | 0.9086 | 0.695 | 15 | 15 | 13 |
| 0.85 | 0.3 | 0.9122 | 0.695 | 12 | 12 | 14 |
| 0.85 | 0.5 | 0.9124 | 0.695 | 14 | 14 | 14 |
| 0.85 | 0.7 | 0.9087 | 0.695 | 15 | 15 | 13 |
| 0.9 | 0.3 | 0.9105 | 0.695 | 12 | 12 | 14 |
| 0.9 | 0.5 | 0.9116 | 0.695 | 14 | 14 | 14 |
| 0.9 | 0.7 | 0.9119 | 0.695 | 15 | 15 | 13 |

## Bootstrap AGME − mean_sig (r)
- PER/perch: [0.3053, 0.6623] p_holm 0.0 +
- NES/perch: [0.4299, 0.803] p_holm 0.0 +
- UHH/birdnet: [0.0138, 0.024] p_holm 0.0 +
- UHH/perch: [0.5409, 0.5901] p_holm 0.0 +
- HSN/perch: [0.8703, 0.9694] p_holm 0.0 +
- CEB/perch: [0.6807, 0.7422] p_holm 0.0 +
- XCM/birdnet: [0.4589, 0.7935] p_holm 0.0 +
- XCM/perch: [0.8647, 1.1725] p_holm 0.0 +
- WUS/perch: [0.1763, 0.7563] p_holm 0.0 +
- WUS/birdnetplus: [-0.0001, 0.0774] p_holm 0.182 n.s.
- NES/birdnet: [-0.0011, 0.0175] p_holm 0.486 n.s.
- HSN/birdnet: [-0.0009, 0.0027] p_holm 1.0 n.s.
- PER/birdnet: [-0.0069, 0.0157] p_holm 1.0 n.s.
- WUS/birdnet: [-0.0118, 0.022] p_holm 1.0 n.s.
- CEB/birdnetplus: [-0.0169, 0.0141] p_holm 1.0 n.s.
- CEB/birdnet: [-0.0172, 0.0052] p_holm 1.0 n.s.

## Bootstrap AGME − mean_cs (r)
- NES/perch: [0.0243, 0.1001] p_holm 0.0 +
- UHH/perch: [0.2132, 0.2493] p_holm 0.0 +
- HSN/perch: [0.0237, 0.0646] p_holm 0.0 +
- XCM/birdnet: [0.0117, 0.0428] p_holm 0.0 +
- XCM/perch: [0.0175, 0.0559] p_holm 0.0 +
- WUS/birdnetplus: [0.0373, 0.2173] p_holm 0.0 +
- WUS/birdnet: [0.008, 0.2117] p_holm 0.02 +
- HSN/birdnet: [0.0007, 0.0041] p_holm 0.027 +
- WUS/perch: [-0.2788, 0.194] p_holm 1.0 n.s.
- CEB/birdnetplus: [-0.0047, 0.0081] p_holm 1.0 n.s.
- PER/perch: [-0.0514, 0.0905] p_holm 1.0 n.s.
- NES/birdnet: [-0.0063, 0.0134] p_holm 1.0 n.s.
- CEB/birdnet: [-0.0141, 0.0253] p_holm 1.0 n.s.
- CEB/perch: [-0.0159, 0.0117] p_holm 1.0 n.s.
- PER/birdnet: [-0.0132, 0.004] p_holm 1.0 n.s.
- UHH/birdnet: [-0.0058, 0.0023] p_holm 1.0 n.s.

## Bootstrap AGME − anchor (r)
- UHH/perch: [0.1661, 0.1972] p_holm 0.0 +
- CEB/birdnetplus: [0.0133, 0.0532] p_holm 0.0 +
- WUS/birdnetplus: [0.1737, 0.6784] p_holm 0.0 +
- WUS/perch: [0.0841, 0.6033] p_holm 0.0 +
- WUS/birdnet: [0.0126, 0.2467] p_holm 0.036 +
- HSN/perch: [0.0017, 0.0241] p_holm 0.099 n.s.
- HSN/birdnet: [0.0003, 0.0074] p_holm 0.19 n.s.
- CEB/perch: [-0.0053, 0.0564] p_holm 0.63 n.s.
- NES/perch: [-0.0058, 0.0545] p_holm 0.63 n.s.
- UHH/birdnet: [-0.0037, 0.0074] p_holm 1.0 n.s.
- PER/birdnet: [-0.015, 0.0157] p_holm 1.0 n.s.
- XCM/perch: [-0.0088, 0.0191] p_holm 1.0 n.s.
- NES/birdnet: [-0.0077, 0.0163] p_holm 1.0 n.s.
- PER/perch: [-0.0863, 0.0706] p_holm 1.0 n.s.
- CEB/birdnet: [-0.0277, 0.026] p_holm 1.0 n.s.
- XCM/birdnet: [-0.026, 0.0087] p_holm 1.0 n.s.