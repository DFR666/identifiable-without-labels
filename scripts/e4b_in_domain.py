"""E4b: in-domain soundscape arm of GC-CRC (PER test 70/15/15 by clip).

Author: Fengrui Dong

Same acceptance rule and calibration as E4 (per-species quantile-level thresholds), but the calibration set is
soundscape clips (in-domain) instead of focal recordings -> reference for how GC-CRC behaves without shift.
Signals: soundscape-trained BirdNET head (70% train), BirdNET zero-shot sigmoid, Perch zero-shot sigmoid.
Writes outputs/e4b_in_domain.json / .md.
"""
import json
import os

import numpy as np

from e2b_per_shift import predict, train_mlp
from e4_gc_crc import (ALPHAS, TAU_DET, accept_mask, calibrate_perspecies, eval_metrics, species_risk)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")


def main():
    lm = json.load(open(os.path.join(OUT, "e1b_label_map.json"), encoding="utf-8"))
    te_bn = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
    te_pc = np.load(os.path.join(OUT, "e1b_test_perch.npz"), allow_pickle=True)
    Y = te_bn["y"].astype(np.float32)
    files_bn = np.array([str(f) for f in te_bn["files"]])
    idxp = {str(f): i for i, f in enumerate(te_pc["files"])}
    op = np.array([idxp[f] for f in files_bn])
    Xbn = te_bn["emb"].astype(np.float32)
    Xpc = te_pc["emb"][op].astype(np.float32)
    K = Y.shape[1]
    bn_idx = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
    Lbn = np.full((len(Y), K), np.nan, dtype=np.float32)
    for k, c in enumerate(bn_idx):
        if c >= 0:
            Lbn[:, k] = te_bn["logits"][:, c]
    Pbn = np.where(np.isnan(Lbn), 0.0, 1.0 / (1.0 + np.exp(-np.clip(Lbn, -30, 30)))).astype(np.float32)
    Lpc = te_pc["logits"][op].astype(np.float32)
    Ppc = np.where(np.isnan(Lpc), 0.0, 1.0 / (1.0 + np.exp(-np.clip(Lpc, -30, 30)))).astype(np.float32)

    rng = np.random.RandomState(0)
    idx = rng.permutation(len(Y))
    ntr, nva = int(0.7 * len(Y)), int(0.15 * len(Y))
    itr, iva, ite = idx[:ntr], idx[ntr:ntr + nva], idx[ntr + nva:]

    model, mu, sd = train_mlp(Xbn[itr], Y[itr], seed=0)
    Phead = predict(model, mu, sd, Xbn)

    signals = {
        "head_birdnet_soundscape": Phead,
        "zeroshot_birdnet": Pbn,
        "zeroshot_perch": Ppc,
    }
    res = {"alphas": ALPHAS, "n_train": int(len(itr)), "n_cal": int(len(iva)), "n_test": int(len(ite)), "signals": {}}
    for sname, P in signals.items():
        out = {"by_alpha": {}}
        for alpha in ALPHAS:
            a1 = np.full(K, alpha)
            tau, lam, feas = calibrate_perspecies(P[iva], Y[iva], a1)
            A = accept_mask(P[ite], lam)
            m = eval_metrics(P[ite], Y[ite], A, a1)
            m.update({"tau": round(tau, 3), "feasible_on_cal": feas,
                      "cal_auto_accept": round(float(accept_mask(P[iva], lam).mean()), 4),
                      "cal_violation": eval_metrics(P[iva], Y[iva], accept_mask(P[iva], lam), a1)["viol_frac"]})
            out["by_alpha"][str(alpha)] = m
            print(f"[{sname}] alpha={alpha}: tau={tau:.3f} cal_auto={m['cal_auto_accept']} test_auto={m['auto_accept']} "
                  f"meanR={m['mean_R']} maxR={m['max_R']} viol={m['viol_frac']} nsp={m['n_species_eval']}", flush=True)
        res["signals"][sname] = out
    with open(os.path.join(OUT, "e4b_in_domain.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E4b GC-CRC 同分布（声景内）参照：PER test 70/15/15", "",
             f"- 训练 {res['n_train']} / 校准 {res['n_cal']} / 测试 {res['n_test']} 片段；按类 τ 分位阈值（per-species λ_k），α 同 E4。", "",
             "| 信号 | α | τ | 校准自动上报 | 测试自动上报 | 平均 R_k | 最大 R_k | 违反比例 |",
             "|---|---|---|---|---|---|---|---|"]
    for sname, s in res["signals"].items():
        for alpha in ALPHAS:
            m = s["by_alpha"][str(alpha)]
            lines.append(f"| {sname} | {alpha} | {m['tau']} | {m['cal_auto_accept']} | {m['auto_accept']} | {m['mean_R']} | {m['max_R']} | {m['viol_frac']} |")
    with open(os.path.join(OUT, "e4b_in_domain.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
