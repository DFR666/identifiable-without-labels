# E7 少标签目标域适配 vs 无标签先验校正（零样本 BirdNET / Perch）

## PER（PER (Amazon Basin, 132 cls)）

| 信号 | 规则 | 标签数 | macro-F1 | micro-F1 | macro-recall | PR-AUC |
|---|---|---|---|---|---|---|
| zeroshot_birdnet | raw_0.5 | 0 | 0.2142 | 0.3586 | 0.1536 | 0.3764 |
| zeroshot_birdnet | prior_corrected_0.5 | 0 | 0.2733 | 0.5116 | 0.2508 | 0.3764 |
| zeroshot_birdnet | pmt_bbse | 0 | 0.2549 | 0.4655 | 0.4461 | 0.3764 |
| zeroshot_birdnet | oracle_prior_0.5 | 0 | 0.2234 | 0.5278 | 0.1935 | 0.3764 |
| zeroshot_birdnet | k-shot tuned | 25 | 0.2293±0.0089 | 0.4556±0.0157 | 0.2459±0.0119 | 0.3791±0.009 |
| zeroshot_birdnet | k-shot head | 25 | 0.0231±0.0038 | 0.2123±0.0483 | 0.0181±0.004 | 0.0503±0.0043 |
| zeroshot_birdnet | k-shot tuned | 100 | 0.258±0.0153 | 0.477±0.0117 | 0.2959±0.0131 | 0.3791±0.009 |
| zeroshot_birdnet | k-shot head | 100 | 0.0698±0.0073 | 0.3787±0.0091 | 0.0532±0.0062 | 0.1288±0.0107 |
| zeroshot_birdnet | k-shot tuned | 500 | 0.2931±0.011 | 0.4988±0.0113 | 0.3321±0.015 | 0.3791±0.009 |
| zeroshot_birdnet | k-shot head | 500 | 0.1749±0.0099 | 0.5641±0.0028 | 0.1404±0.0076 | 0.2654±0.0092 |
| zeroshot_birdnet | in-domain head (70%) | - | 0.3786 | 0.7011 | 0.3809 | 0.5442 |
| zeroshot_perch | raw_0.5 | 0 | 0.0375 | 0.0414 | 0.9964 | 0.2361 |
| zeroshot_perch | prior_corrected_0.5 | 0 | 0.0372 | 0.0407 | 1.0 | 0.2361 |
| zeroshot_perch | pmt_bbse | 0 | 0.0673 | 0.0656 | 0.8016 | 0.2361 |
| zeroshot_perch | oracle_prior_0.5 | 0 | 0.0385 | 0.049 | 0.919 | 0.2361 |
| zeroshot_perch | k-shot tuned | 25 | 0.049±0.0016 | 0.0425±0.0008 | 0.9663±0.0045 | 0.2433±0.0081 |
| zeroshot_perch | k-shot head | 25 | 0.0207±0.0048 | 0.2055±0.0524 | 0.0156±0.004 | 0.0505±0.0044 |
| zeroshot_perch | k-shot tuned | 100 | 0.0571±0.0018 | 0.046±0.0009 | 0.9328±0.0086 | 0.2433±0.0081 |
| zeroshot_perch | k-shot head | 100 | 0.0685±0.0073 | 0.373±0.009 | 0.0508±0.0057 | 0.1272±0.0102 |
| zeroshot_perch | k-shot tuned | 500 | 0.0645±0.0011 | 0.0537±0.0009 | 0.8693±0.0118 | 0.2433±0.0081 |
| zeroshot_perch | k-shot head | 500 | 0.1808±0.01 | 0.5623±0.0028 | 0.1448±0.0072 | 0.2681±0.0096 |
| zeroshot_perch | in-domain head (70%) | - | 0.3619 | 0.7172 | 0.3609 | 0.5305 |

## NES（NES (Columbia-Costa Rica, 89 cls)）

| 信号 | 规则 | 标签数 | macro-F1 | micro-F1 | macro-recall | PR-AUC |
|---|---|---|---|---|---|---|
| zeroshot_birdnet | raw_0.5 | 0 | 0.3025 | 0.5165 | 0.2189 | 0.6112 |
| zeroshot_birdnet | prior_corrected_0.5 | 0 | 0.3521 | 0.6237 | 0.291 | 0.6113 |
| zeroshot_birdnet | pmt_bbse | 0 | 0.3629 | 0.558 | 0.7298 | 0.6112 |
| zeroshot_birdnet | oracle_prior_0.5 | 0 | 0.2709 | 0.6345 | 0.2066 | 0.6113 |
| zeroshot_birdnet | k-shot tuned | 25 | 0.3367±0.0056 | 0.6178±0.0147 | 0.3092±0.0123 | 0.6189±0.0113 |
| zeroshot_birdnet | k-shot head | 25 | 0.0221±0.005 | 0.2273±0.0613 | 0.0181±0.0043 | 0.0452±0.0091 |
| zeroshot_birdnet | k-shot tuned | 100 | 0.3925±0.0117 | 0.6595±0.0126 | 0.3978±0.0192 | 0.6189±0.0113 |
| zeroshot_birdnet | k-shot head | 100 | 0.0777±0.011 | 0.4806±0.0333 | 0.0614±0.0092 | 0.1464±0.0149 |
| zeroshot_birdnet | k-shot tuned | 500 | 0.4546±0.0094 | 0.6887±0.0083 | 0.4846±0.0142 | 0.6189±0.0113 |
| zeroshot_birdnet | k-shot head | 500 | 0.2246±0.0092 | 0.6754±0.0066 | 0.187±0.0073 | 0.3622±0.0177 |
| zeroshot_birdnet | in-domain head (70%) | - | 0.4663 | 0.8261 | 0.5029 | 0.72 |
| zeroshot_perch | raw_0.5 | 0 | 0.0321 | 0.0302 | 0.9893 | 0.4536 |
| zeroshot_perch | prior_corrected_0.5 | 0 | 0.0252 | 0.0268 | 1.0 | 0.4536 |
| zeroshot_perch | pmt_bbse | 0 | 0.1625 | 0.1188 | 0.7525 | 0.4536 |
| zeroshot_perch | oracle_prior_0.5 | 0 | 0.0287 | 0.0415 | 0.9586 | 0.4536 |
| zeroshot_perch | k-shot tuned | 25 | 0.0554±0.0035 | 0.0322±0.001 | 0.9726±0.005 | 0.4826±0.0177 |
| zeroshot_perch | k-shot head | 25 | 0.0244±0.0042 | 0.237±0.0672 | 0.0195±0.0034 | 0.0549±0.0092 |
| zeroshot_perch | k-shot tuned | 100 | 0.0871±0.0036 | 0.0374±0.0007 | 0.9445±0.009 | 0.4826±0.0177 |
| zeroshot_perch | k-shot head | 100 | 0.0887±0.0117 | 0.5151±0.03 | 0.071±0.009 | 0.1617±0.0203 |
| zeroshot_perch | k-shot tuned | 500 | 0.1092±0.0038 | 0.0505±0.0027 | 0.9118±0.0122 | 0.4826±0.0177 |
| zeroshot_perch | k-shot head | 500 | 0.2637±0.0119 | 0.7169±0.0073 | 0.2251±0.0097 | 0.3982±0.0154 |
| zeroshot_perch | in-domain head (70%) | - | 0.4945 | 0.848 | 0.5533 | 0.7529 |

## UHH（UHH (Hawaii, 27 cls)）

| 信号 | 规则 | 标签数 | macro-F1 | micro-F1 | macro-recall | PR-AUC |
|---|---|---|---|---|---|---|
| zeroshot_birdnet | raw_0.5 | 0 | 0.2472 | 0.4805 | 0.1875 | 0.3793 |
| zeroshot_birdnet | prior_corrected_0.5 | 0 | 0.292 | 0.5121 | 0.3723 | 0.3793 |
| zeroshot_birdnet | pmt_bbse | 0 | 0.2888 | 0.5277 | 0.4329 | 0.3793 |
| zeroshot_birdnet | oracle_prior_0.5 | 0 | 0.3018 | 0.5153 | 0.3382 | 0.3793 |
| zeroshot_birdnet | k-shot tuned | 25 | 0.3199±0.0235 | 0.6252±0.0217 | 0.3445±0.0333 | 0.3945±0.0159 |
| zeroshot_birdnet | k-shot head | 25 | 0.0941±0.0124 | 0.5157±0.0497 | 0.0872±0.0136 | 0.1555±0.0203 |
| zeroshot_birdnet | k-shot tuned | 100 | 0.3393±0.0208 | 0.6539±0.0173 | 0.3651±0.0264 | 0.3945±0.0159 |
| zeroshot_birdnet | k-shot head | 100 | 0.1603±0.017 | 0.6354±0.0162 | 0.141±0.0122 | 0.2416±0.0254 |
| zeroshot_birdnet | k-shot tuned | 500 | 0.3582±0.0159 | 0.6588±0.0116 | 0.3944±0.024 | 0.3945±0.0159 |
| zeroshot_birdnet | k-shot head | 500 | 0.2906±0.0105 | 0.7206±0.0048 | 0.2629±0.0126 | 0.3734±0.0145 |
| zeroshot_birdnet | in-domain head (70%) | - | 0.4603 | 0.7944 | 0.4795 | 0.6365 |
| zeroshot_perch | raw_0.5 | 0 | 0.1345 | 0.1435 | 0.9255 | 0.4106 |
| zeroshot_perch | prior_corrected_0.5 | 0 | 0.0912 | 0.1077 | 0.9974 | 0.4106 |
| zeroshot_perch | pmt_bbse | 0 | 0.2651 | 0.4443 | 0.6379 | 0.4106 |
| zeroshot_perch | oracle_prior_0.5 | 0 | 0.1075 | 0.1696 | 0.8042 | 0.4106 |
| zeroshot_perch | k-shot tuned | 25 | 0.2004±0.0133 | 0.1671±0.0065 | 0.8904±0.0217 | 0.4247±0.0107 |
| zeroshot_perch | k-shot head | 25 | 0.1086±0.0119 | 0.5792±0.0351 | 0.0989±0.0106 | 0.1781±0.023 |
| zeroshot_perch | k-shot tuned | 100 | 0.2332±0.0073 | 0.1813±0.009 | 0.8681±0.0124 | 0.4247±0.0107 |
| zeroshot_perch | k-shot head | 100 | 0.1823±0.0183 | 0.6869±0.0151 | 0.1594±0.0126 | 0.2647±0.025 |
| zeroshot_perch | k-shot tuned | 500 | 0.2666±0.0065 | 0.2185±0.013 | 0.8374±0.012 | 0.4247±0.0107 |
| zeroshot_perch | k-shot head | 500 | 0.3246±0.0116 | 0.7683±0.0054 | 0.292±0.014 | 0.4188±0.0184 |
| zeroshot_perch | in-domain head (70%) | - | 0.591 | 0.8355 | 0.6399 | 0.7331 |

## HSN（HSN (High Sierras, 21 cls)）

| 信号 | 规则 | 标签数 | macro-F1 | micro-F1 | macro-recall | PR-AUC |
|---|---|---|---|---|---|---|
| zeroshot_birdnet | raw_0.5 | 0 | 0.3201 | 0.6012 | 0.2207 | 0.5283 |
| zeroshot_birdnet | prior_corrected_0.5 | 0 | 0.2748 | 0.635 | 0.2742 | 0.5283 |
| zeroshot_birdnet | pmt_bbse | 0 | 0.3779 | 0.6967 | 0.632 | 0.5283 |
| zeroshot_birdnet | oracle_prior_0.5 | 0 | 0.2747 | 0.6851 | 0.2601 | 0.5283 |
| zeroshot_birdnet | k-shot tuned | 25 | 0.3524±0.0261 | 0.6902±0.0309 | 0.371±0.0243 | 0.5772±0.0179 |
| zeroshot_birdnet | k-shot head | 25 | 0.097±0.0155 | 0.5117±0.0401 | 0.0837±0.0142 | 0.1663±0.0142 |
| zeroshot_birdnet | k-shot tuned | 100 | 0.4008±0.0221 | 0.7337±0.0086 | 0.42±0.0268 | 0.5772±0.0179 |
| zeroshot_birdnet | k-shot head | 100 | 0.1966±0.024 | 0.6702±0.0237 | 0.1712±0.0256 | 0.2909±0.0241 |
| zeroshot_birdnet | k-shot tuned | 500 | 0.4307±0.0198 | 0.7337±0.0056 | 0.4715±0.0448 | 0.5772±0.0179 |
| zeroshot_birdnet | k-shot head | 500 | 0.304±0.0219 | 0.7651±0.0039 | 0.2787±0.0239 | 0.4143±0.0478 |
| zeroshot_birdnet | in-domain head (70%) | - | 0.444 | 0.8303 | 0.4921 | 0.6325 |
| zeroshot_perch | raw_0.5 | 0 | 0.0938 | 0.1082 | 0.9987 | 0.5544 |
| zeroshot_perch | prior_corrected_0.5 | 0 | 0.0885 | 0.1084 | 1.0 | 0.5544 |
| zeroshot_perch | pmt_bbse | 0 | 0.2109 | 0.3113 | 0.6147 | 0.5544 |
| zeroshot_perch | oracle_prior_0.5 | 0 | 0.0941 | 0.1608 | 0.8714 | 0.5544 |
| zeroshot_perch | k-shot tuned | 25 | 0.1605±0.0137 | 0.1169±0.0033 | 0.9609±0.0117 | 0.6027±0.0159 |
| zeroshot_perch | k-shot head | 25 | 0.1153±0.0167 | 0.5788±0.0297 | 0.0984±0.0131 | 0.199±0.0223 |
| zeroshot_perch | k-shot tuned | 100 | 0.1863±0.0087 | 0.1305±0.0056 | 0.9453±0.0111 | 0.6027±0.0159 |
| zeroshot_perch | k-shot head | 100 | 0.2303±0.023 | 0.747±0.0181 | 0.2037±0.0241 | 0.3237±0.0267 |
| zeroshot_perch | k-shot tuned | 500 | 0.2087±0.0034 | 0.1524±0.0075 | 0.9242±0.0248 | 0.6027±0.0159 |
| zeroshot_perch | k-shot head | 500 | 0.3547±0.0266 | 0.8413±0.0062 | 0.3299±0.0247 | 0.4842±0.0567 |
| zeroshot_perch | in-domain head (70%) | - | 0.5031 | 0.8852 | 0.5637 | 0.7506 |
