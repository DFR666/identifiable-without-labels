"""E10 (item 11): multi-label-aware BBSE variant (confusion-matrix BBSE, CM-BBSE).

Author: Fengrui Dong

Standard per-label BBSE uses only the diagonal class-conditional means (mu1_k, mu0_k). In multi-label
soundscapes a clip contains several species and each species' score may respond to co-occurring species.
CM-BBSE replaces the diagonal with the full source cross-species response matrix
    A_S[k, j] = E_S[p_k | Y_j = 1]
and solves, for the target score mean m = E_T[p_k],
    min_{q in [0,1]^K} || B_S q - (m - mu0_S) ||^2,   B_S = A_S - mu0_S 1^T   (baseline form)
or  min_q || A_S q - m ||^2                                            (plain form)
with classes lacking source positives fixed at the source prior. We compare BBSE, CM-BBSE (box and
unconstrained), and the oracle-confusion variant (A_T from target labels) on the labelled and full-clip
targets, and report conditioning and the exact perturbation identity q_hat - q = B_S^+ (B_T - B_S) q.
Writes outputs/e10_multilabel.json / .md.
"""
import json
import os

import numpy as np
from scipy.optimize import lsq_linear

from e9_common import OUT, DS, load_logits, sigmoid, _e6_parts
from e6_route1 import bbse, prior_metrics

EPS = 0.01


def _load(ds, mode, full=False):
    d = load_logits(ds, mode)
    mask = d["mask"]
    Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, sigmoid(d["Ls"][:, mask])).astype(np.float64)
    Ys = d["Ys"][:, mask].astype(np.float64)
    Lt, Yt = d["Lt"], d["Yt"]
    if full:
        _, Lu, Yu = _e6_parts(ds, "unlab", mode)
        Lt = np.vstack([Lt, Lu]); Yt = np.vstack([Yt, Yu])
    Pt = np.where(np.isnan(Lt[:, mask]), 0.0, sigmoid(Lt[:, mask])).astype(np.float64)
    Yt = Yt[:, mask].astype(np.float64)
    return Ps, Ys, Pt, Yt


def source_stats(Ps, Ys):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    mu1 = np.zeros(K); mu0 = np.zeros(K); has = np.zeros(K, bool)
    A = np.zeros((K, K))
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            continue
        has[k] = True
        mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean()
        A[:, k] = Ps[m1].mean(0)
    return ps, mu1, mu0, A, has


def cm_solve(A, b, m, cols, eps=EPS, box=True, baseline=True):
    K = A.shape[0]
    B = A[:, cols] - b[:, None] if baseline else A[:, cols]
    rhs = m - b if baseline else m
    if box:
        r = lsq_linear(B, rhs, bounds=(0.0, 1.0), method="trf", tol=1e-10, max_iter=300)
        q = r.x
    else:
        q = np.linalg.lstsq(B, rhs, rcond=None)[0]
    out = np.zeros(K)
    out[cols] = q
    return np.clip(out, eps, 1 - eps), B, rhs


def main():
    res = {"eps": EPS, "cells": {}}
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            for target in ["labelled", "full"]:
                if mode == "perch" and target == "full":
                    continue
                Ps, Ys, Pt, Yt = _load(ds, mode, full=(target == "full"))
                K = Ys.shape[1]
                ps, mu1, mu0, A, has = source_stats(Ps, Ys)
                qt = Yt.mean(0)
                cols = np.where(has)[0]
                q_bbse = bbse(Ps, Ys, Pt)
                # CM variants
                q_box, B, rhs = cm_solve(A, mu0, Pt.mean(0), cols, box=True, baseline=True)
                q_ls, _, _ = cm_solve(A, mu0, Pt.mean(0), cols, box=False, baseline=True)
                q_plain, Bp, rhsp = cm_solve(A, mu0, Pt.mean(0), cols, box=True, baseline=False)
                q_plain_ls, _, _ = cm_solve(A, mu0, Pt.mean(0), cols, box=False, baseline=False)
                # target L-weighted confusion: A_Tw[k,j] = E_T[p_k / L | Y_j=1], L = labels per clip.
                # Then m = E_T[p_k] = sum_j q_j A_Tw[k,j] exactly (law of total expectation), for labelled target.
                Lc = Yt.sum(1)
                ATw = np.zeros((K, K))
                for j in cols:
                    m1 = Yt[:, j] > 0.5
                    if m1.sum() > 0:
                        ATw[:, j] = (Pt[m1] / np.maximum(Lc[m1], 1)[:, None]).mean(0)
                q_or, _, _ = cm_solve(ATw, np.zeros(K), Pt.mean(0), cols, box=False, baseline=False)
                q_or_box, _, _ = cm_solve(ATw, np.zeros(K), Pt.mean(0), cols, box=True, baseline=False)
                resid_AT = float(np.linalg.norm(ATw[:, cols] @ qt[cols] - Pt.mean(0)))
                mnorm = float(np.linalg.norm(Pt.mean(0)))
                # conditioning and exact perturbation identity for the plain form: m = A_T q (exact, labelled target)
                sv = np.linalg.svd(Bp, compute_uv=False)
                cond = float(sv[0] / max(sv[-1], 1e-12))
                Bp_c = Bp  # A_S[:, cols]
                r_model = Pt.mean(0) - Bp @ qt[cols]
                q_unclipped = np.zeros(K); q_unclipped[cols] = np.linalg.lstsq(Bp, Pt.mean(0), rcond=None)[0]
                dq_act = q_unclipped - qt
                pred = np.zeros(K); pred[cols] = np.linalg.pinv(Bp) @ r_model
                # diagonal sanity: BBSE from the same source stats
                q_diag = np.clip(np.where(mu1 - mu0 < 0.05, ps, (Pt.mean(0) - mu0) / np.maximum(mu1 - mu0, 1e-9)), EPS, 1 - EPS)
                cell = {
                    "K": int(K), "n_cols_source": int(len(cols)), "n_target": int(len(Pt)),
                    "true_mass": round(float(qt.sum()), 3),
                    "true_mass_has": round(float(qt[cols].sum()), 3),
                    "cond_B": round(cond, 2),
                    "identity_resid_AT": round(resid_AT, 4), "m_norm": round(mnorm, 4),
                    "bbse": prior_metrics(q_bbse, qt),
                    "bbse_diag_check_maxdiff": round(float(np.max(np.abs(q_diag - q_bbse))), 6),
                    "cm_baseline_box": prior_metrics(q_box, qt),
                    "cm_baseline_ls_clip": prior_metrics(q_ls, qt),
                    "cm_plain_box": prior_metrics(q_plain, qt),
                    "cm_plain_ls_clip": prior_metrics(q_plain_ls, qt),
                    "cm_oracle_ls_clip": prior_metrics(q_or, qt),
                    "cm_oracle_box": prior_metrics(q_or_box, qt),
                    "cm_bound": {
                        "norm_Aplus": round(float(np.linalg.norm(np.linalg.pinv(Bp), 2)), 2),
                        "norm_dq_actual": round(float(np.linalg.norm(dq_act)), 4),
                        "norm_dq_predicted": round(float(np.linalg.norm(pred)), 4),
                        "ratio": round(float(np.linalg.norm(dq_act) / max(np.linalg.norm(pred), 1e-12)), 3),
                        "bound_val": round(float(np.linalg.norm(np.linalg.pinv(Bp), 2) * np.linalg.norm(r_model)), 4),
                    },
                }
                res["cells"][f"{ds}/{mode}/{target}"] = cell
                print(f"[{ds}/{mode}/{target}] r bbse {cell['bbse']['pearson']:.3f} cm_box {cell['cm_baseline_box']['pearson']:.3f} "
                      f"cm_ls {cell['cm_baseline_ls_clip']['pearson']:.3f} plain {cell['cm_plain_box']['pearson']:.3f} "
                      f"oracle {cell['cm_oracle_ls_clip']['pearson']:.3f} | mass true {cell['true_mass']} "
                      f"bbse {cell['bbse']['sum_q']} cm {cell['cm_baseline_box']['sum_q']} cond {cell['cond_B']:.1f}", flush=True)

    with open(os.path.join(OUT, "e10_multilabel.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    L = ["# E10 多标签感知 BBSE 变体：跨物种混淆矩阵 BBSE（CM-BBSE）", "",
         "A_S[k,j] = E_S[p_k | Y_j=1]（源 focal 单物种录音的跨物种响应矩阵）；baseline 形式 B_S = A_S − μ0_S 1ᵀ，",
         "解 min_{q∈[0,1]^K} ||B_S q − (m − μ0_S)||²；plain 形式 min ||A_S q − m||²；oracle 用目标 L 加权条件均值 A_Tw[k,j] = E_T[p_k/L | Y_j=1]（L 为片段标签数；此时 m = A_Tw q 精确成立）。", "",
         "| 数据集/模型/目标 | K | 真值总量 | BBSE r / TV / 总量 | CM-box r / TV / 总量 | CM-LS r / TV / 总量 | CM-plain r / TV / 总量 | Oracle(L-加权) r / TV / 总量 | cond(A_S) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for key, c in res["cells"].items():
        def fmt(m):
            return f"{m['pearson']:.3f} / {m['tv_norm']:.3f} / {m['sum_q']:.2f}"
        L.append(f"| {key} | {c['K']} | {c['true_mass']:.2f} | {fmt(c['bbse'])} | {fmt(c['cm_baseline_box'])} | "
                 f"{fmt(c['cm_baseline_ls_clip'])} | {fmt(c['cm_plain_box'])} | {fmt(c['cm_oracle_ls_clip'])} | {c['cond_B']:.1f} |")
    L += ["", "## 精确扰动恒等式验证（plain 形式，未裁剪 LS：q̂−q = A_S⁺ r_model，r_model = m − A_S q）", "",
          "| 数据集/模型/目标 | ||A_S⁺||₂ | ||q̂−q||₂ 实际 | ||A_S⁺ r||₂ 预测 | 比值 | 上界 ||A_S⁺||₂·||r||₂ | ||A_Tw q − m||₂ |",
          "|---|---|---|---|---|---|---|"]
    for key, c in res["cells"].items():
        b = c["cm_bound"]
        L.append(f"| {key} | {b['norm_Aplus']:.1f} | {b['norm_dq_actual']:.3f} | {b['norm_dq_predicted']:.3f} | {b['ratio']:.2f} | {b['bound_val']:.3f} | {c['identity_resid_AT']:.4f} |")
    with open(os.path.join(OUT, "e10_multilabel.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("saved e10_multilabel.json/.md")


if __name__ == "__main__":
    main()
