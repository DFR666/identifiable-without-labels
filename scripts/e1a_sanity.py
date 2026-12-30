"""E1a sanity: in-domain split of PER test clips (70/15/15) to confirm pipeline/labels are sound."""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(0)
np.random.seed(0)
te = np.load(os.path.join(ROOT, "outputs", "e1a_test_emb.npz"))
X, Y = te["emb"].astype(np.float32), te["y"].astype(np.float32)
n = len(X)
rng = np.random.RandomState(0)
perm = rng.permutation(n)
i_tr, i_va, i_te = perm[:int(0.7 * n)], perm[int(0.7 * n):int(0.85 * n)], perm[int(0.85 * n):]
mu, sd = X[i_tr].mean(0), X[i_tr].std(0) + 1e-6
Xn = (X - mu) / sd
model = nn.Sequential(nn.Linear(Xn.shape[1], 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, Y.shape[1]))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
lossf = nn.BCEWithLogitsLoss()
Xt, Yt = torch.from_numpy(Xn[i_tr]), torch.from_numpy(Y[i_tr])
for ep in range(15):
    model.train()
    p = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 256):
        idx = p[i:i + 256]
        opt.zero_grad()
        loss = lossf(model(Xt[idx]), Yt[idx])
        loss.backward()
        opt.step()
model.eval()
with torch.no_grad():
    Pva = torch.sigmoid(model(torch.from_numpy(Xn[i_va]))).numpy()
    Pte = torch.sigmoid(model(torch.from_numpy(Xn[i_te]))).numpy()
Yva, Yte = Y[i_va], Y[i_te]
grid = np.linspace(0.02, 0.9, 60)
thr = np.array([max(grid, key=lambda t: f1_score(Yva[:, k], (Pva[:, k] >= t).astype(int), zero_division=0)) for k in range(Y.shape[1])])
res = {"n_train": int(len(i_tr)), "n_val": int(len(i_va)), "n_test": int(len(i_te)),
       "macro_f1_0.5": round(float(f1_score(Yte, (Pte >= 0.5).astype(int), average="macro", zero_division=0)), 4),
       "macro_f1_tuned": round(float(f1_score(Yte, (Pte >= thr[None]).astype(int), average="macro", zero_division=0)), 4),
       "macro_pr_auc": round(float(np.mean([average_precision_score(Yte[:, k], Pte[:, k]) for k in range(Y.shape[1]) if Yte[:, k].sum() > 0])), 4),
       "test_mean_labels": round(float(Yte.sum(1).mean()), 3)}
with open(os.path.join(ROOT, "outputs", "e1a_sanity.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
