# E22 选择阶段稳健化：候选先验规则对比（9 个双候选格）

| 规则 | 平均 r | 最小 r | r≥0.7 格数 | 平均 TV | 平均 MAE | PMT 平均 macro-F1 | PMT 最小 macro-F1 | 最优格数 |
|---|---|---|---|---|---|---|---|---|
| anchor | 0.8806 | 0.6019 | 8 | 0.2286 | 0.024 | 0.3901 | 0.2368 | 4 |
| prefer_sig | 0.8495 | 0.381 | 8 | 0.229 | 0.0211 | 0.3994 | 0.252 | 1 |
| prefer_cs | 0.8806 | 0.6019 | 8 | 0.2286 | 0.024 | 0.3901 | 0.2368 | 4 |
| margin_0.05 | 0.8918 | 0.6019 | 8 | 0.2091 | 0.0212 | 0.4114 | 0.2368 | 3 |
| margin_0.10 | 0.8774 | 0.6019 | 8 | 0.2265 | 0.0231 | 0.4144 | 0.252 | 1 |
| average | 0.8811 | 0.7441 | 9 | 0.214 | 0.02 | 0.4135 | 0.2505 | 0 |
| w_average | 0.8909 | 0.7371 | 9 | 0.2131 | 0.02 | 0.4149 | 0.2504 | 0 |
| avg_anchor | 0.8983 | 0.7022 | 9 | 0.1944 | 0.0173 | 0.4246 | 0.2529 | 4 |
| oracle | 0.932 | 0.8572 | 9 | 0.1941 | 0.0169 | 0.4075 | 0.2368 | 5 |

## 逐格 r（选择规则）

| 格 | anchor | prefer_sig | prefer_cs | margin_0.05 | margin_0.10 | average | w_average | avg_anchor | oracle |
|---|---|---|---|---|---|---|---|---|---|
| PER/birdnet | 0.937 | 0.922 | 0.937 | 0.922 | 0.922 | 0.937 | 0.937 | 0.942 | 0.937 |
| NES/birdnet | 0.977 | 0.919 | 0.977 | 0.977 | 0.919 | 0.957 | 0.958 | 0.971 | 0.977 |
| UHH/birdnet | 0.881 | 0.888 | 0.881 | 0.888 | 0.888 | 0.919 | 0.919 | 0.931 | 0.888 |
| HSN/birdnet | 0.998 | 0.981 | 0.998 | 0.981 | 0.981 | 0.993 | 0.993 | 0.995 | 0.998 |
| CEB/birdnet | 0.857 | 0.785 | 0.857 | 0.857 | 0.785 | 0.810 | 0.811 | 0.826 | 0.857 |
| CEB/birdnetplus | 0.944 | 0.945 | 0.944 | 0.945 | 0.945 | 0.946 | 0.946 | 0.946 | 0.945 |
| XCM/birdnet | 0.962 | 0.381 | 0.962 | 0.962 | 0.962 | 0.744 | 0.858 | 0.849 | 0.962 |
| WUS/birdnet | 0.767 | 0.893 | 0.767 | 0.893 | 0.893 | 0.860 | 0.860 | 0.922 | 0.893 |
| WUS/birdnetplus | 0.602 | 0.932 | 0.602 | 0.602 | 0.602 | 0.765 | 0.737 | 0.702 | 0.932 |

## 逐格 PMT macro-F1

| 格 | anchor | prefer_sig | margin_0.05 | average | avg_anchor | oracle |
|---|---|---|---|---|---|---|
| PER/birdnet | 0.242 | 0.269 | 0.269 | 0.273 | 0.271 | 0.242 |
| NES/birdnet | 0.469 | 0.481 | 0.469 | 0.476 | 0.488 | 0.469 |
| UHH/birdnet | 0.277 | 0.264 | 0.264 | 0.279 | 0.292 | 0.264 |
| HSN/birdnet | 0.454 | 0.490 | 0.490 | 0.496 | 0.502 | 0.454 |
| CEB/birdnet | 0.237 | 0.252 | 0.237 | 0.251 | 0.253 | 0.237 |
| CEB/birdnetplus | 0.387 | 0.480 | 0.480 | 0.453 | 0.438 | 0.480 |
| XCM/birdnet | 0.890 | 0.727 | 0.890 | 0.840 | 0.879 | 0.890 |
| WUS/birdnet | 0.259 | 0.308 | 0.308 | 0.303 | 0.321 | 0.308 |
| WUS/birdnetplus | 0.296 | 0.323 | 0.296 | 0.351 | 0.378 | 0.323 |

## 逐格选中表示

| 格 | anchor | prefer_sig | margin_0.05 | average |
|---|---|---|---|---|
| PER/birdnet | clip_softmax | sigmoid | sigmoid | average |
| NES/birdnet | clip_softmax | sigmoid | clip_softmax | average |
| UHH/birdnet | clip_softmax | sigmoid | sigmoid | average |
| HSN/birdnet | clip_softmax | sigmoid | sigmoid | average |
| CEB/birdnet | clip_softmax | sigmoid | clip_softmax | average |
| CEB/birdnetplus | clip_softmax | sigmoid | sigmoid | average |
| XCM/birdnet | clip_softmax | sigmoid | clip_softmax | average |
| WUS/birdnet | clip_softmax | sigmoid | sigmoid | average |
| WUS/birdnetplus | clip_softmax | sigmoid | clip_softmax | average |