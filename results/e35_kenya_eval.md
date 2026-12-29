# E35 Kenya cross-year validation (2021 source -> 2022 target)

K=45; source 15 recordings/4978 clips; target 20 recordings/6698 clips; labels/clip 0.248 -> 0.21; multi-label 0.023.

| Model | mean_sig | mean_cs | anchor | acc_cs | BBSE_cs | TA_cs | AGME | protocol_avg | gate |
|---|---|---|---|---|---|---|---|---|---|
| birdnet | 0.6234 | 0.7339 | 0.7293 | 0.848 | 0.382 | 0.5599 | 0.8629 | 0.5465 | False |
| perch | 0.2941 | 0.7788 | 0.7361 | 0.7694 | 0.6283 | 0.6668 | 0.8131 | 0.736 | False |
| birdnetplus | 0.8963 | 0.8259 | 0.8656 | 0.7126 | 0.1794 | 0.6314 | 0.8969 | 0.5088 | True |

Bootstrap AGME − baseline (r):
- birdnet mean_sig: [-0.0614, 0.4395] p=0.061
- birdnet mean_cs: [0.0026, 0.2523] p=0.022
- birdnet anchor: [-0.002, 0.2955] p=0.028
- perch mean_sig: [0.2685, 0.6168] p=0.001
- perch mean_cs: [-0.0831, 0.134] p=0.282
- perch anchor: [-0.0457, 0.2134] p=0.12
- birdnetplus mean_sig: [-0.0549, 0.0644] p=0.39
- birdnetplus mean_cs: [0.0015, 0.2065] p=0.023
- birdnetplus anchor: [-0.0406, 0.1999] p=0.186