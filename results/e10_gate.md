# E10 门控可靠性预测器（40 格交叉验证）

40 格 = 4 数据集 × 2 模型 × 5 种分数表示；可信 = BBSE Pearson r ≥ 0.7（25 可信 / 15 不可信）。

## 固定规则 vs 拟合预测器

| 规则/模型 | 特征 | 评估 | TP | TN | FP | FN | 准确率 | 平衡准确率 | AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| 固定规则 | neg≤0.1 且 sat≤2 | — | 20 | 15 | 0 | 5 | 0.875 | 0.900 | — | — |
| logistic (2diag) | lneg, lsat | LODO | 20 | 15 | 0 | 5 | 0.875 | 0.900 | 0.984 | 0.068 |
| logistic (2diag) | lneg, lsat | LOMO | 23 | 10 | 5 | 2 | 0.825 | 0.793 | 0.963 | 0.090 |
| logistic (2diag) | lneg, lsat | LORO | 20 | 15 | 0 | 5 | 0.875 | 0.900 | 0.947 | 0.083 |
| logistic (2diag_sep) | lneg, lsat, sep | LODO | 22 | 13 | 2 | 3 | 0.875 | 0.873 | 0.979 | 0.065 |
| logistic (2diag_sep) | lneg, lsat, sep | LOMO | 25 | 13 | 2 | 0 | 0.950 | 0.933 | 0.989 | 0.074 |
| logistic (2diag_sep) | lneg, lsat, sep | LORO | 24 | 15 | 0 | 1 | 0.975 | 0.980 | 0.989 | 0.049 |
| logistic (diag_neg) | lneg | LODO | 20 | 15 | 0 | 5 | 0.875 | 0.900 | 0.837 | 0.123 |
| logistic (diag_neg) | lneg | LOMO | 23 | 2 | 13 | 2 | 0.625 | 0.527 | 0.899 | 0.183 |
| logistic (diag_neg) | lneg | LORO | 20 | 15 | 0 | 5 | 0.875 | 0.900 | 0.861 | 0.118 |
| logistic (diag_sat) | lsat | LODO | 22 | 15 | 0 | 3 | 0.925 | 0.940 | 0.997 | 0.059 |
| logistic (diag_sat) | lsat | LOMO | 23 | 10 | 5 | 2 | 0.825 | 0.793 | 0.965 | 0.094 |
| logistic (diag_sat) | lsat | LORO | 20 | 15 | 0 | 5 | 0.875 | 0.900 | 0.973 | 0.066 |

## 标准化系数（全数据拟合，仅作解释）

- 2diag: lneg=-0.714, lsat=-2.007; intercept=1.405
- 2diag_sep: lneg=-0.563, lsat=-1.754, sep=1.079; intercept=1.445
- diag_neg: lneg=-2.01; intercept=1.11
- diag_sat: lsat=-2.37; intercept=1.094

## 连续 r 的岭回归（交叉验证）

| 特征 | 评估 | R² | MAE | Spearman |
|---|---|---|---|---|
| 2diag | LODO | 0.697 | 0.147 | 0.701 |
| 2diag | LOMO | -0.014 | 0.285 | 0.625 |
| 2diag_sep | LODO | 0.765 | 0.140 | 0.777 |
| 2diag_sep | LOMO | 0.005 | 0.304 | 0.202 |
| diag_neg | LODO | 0.506 | 0.218 | 0.635 |
| diag_neg | LOMO | -0.348 | 0.331 | 0.186 |
| diag_sat | LODO | 0.706 | 0.144 | 0.710 |
| diag_sat | LOMO | -0.020 | 0.286 | 0.624 |
