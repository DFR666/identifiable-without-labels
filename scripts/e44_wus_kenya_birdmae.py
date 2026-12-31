"""E44: Western US (diel) and Kenya (cross-year) evaluation of the third model family (BirdMAE-XCL).

Mirrors the evaluation used for the other backbones: prior estimators (source prior, mean sigmoid,
mean clip-softmax, anchor, BBSE sigmoid, BBSE clip-softmax, AGME), gate, protocol (three-way average
/ clip-softmax), screening (raw 0.5, PMT-BBSE, top-1) on the shared species of each control.

WUS: all 33 recordings, every second 5 s clip; morning (hour < 12) = labelled source, evening =
unlabelled target; species with positives in both halves (27).
Kenya: 35 recordings, 2021 = source, 2022 = target; species with positives in both years (45).

Writes outputs/e44_wus_kenya_birdmae.json / .md.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics
from e14_protocol import f1_macro_micro
from e17_ceb_eval import gate_diag
from e23_protocol_robust import select_avg, select_anchor
from e29_agme import agme

EPS = 0.001
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bbse(Ps, Ys, Pt, eps=EPS):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    mu1 = np.zeros(K); mu0 = np.zeros(K)
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            mu1[k] = mu0[k] = ps[k]
        else:
            mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean()
    sep = mu1 - mu0
    q = np.where(sep < 0.05, ps, (Pt.mean(0) - mu0) / np.maximum(sep, 1e-9))
    return np.clip(q, eps, 1 - eps), mu1, mu0, sep


def acc_cs(Psc, Ys, Ptc):
    K = Ys.shape[1]
    ps = Ys.mean(0)
    tpr = np.array([Psc[Ys[:, k] > 0.5, k].mean() if (Ys[:, k] > 0.5).any() else 0.0 for k in range(K)])
    fpr = np.array([Psc[Ys[:, k] < 0.5, k].mean() if (Ys[:, k] < 0.5).any() else 0.0 for k in range(K)])
    r_t = (Ptc >= 0.5).mean(0)
    q = np.where((tpr - fpr) > 0.05, (r_t - fpr) / np.maximum(tpr - fpr, 1e-9), ps)
    return np.clip(q, EPS, 1 - EPS)


def pmt_pred(P, q):
    thr = np.array([np.quantile(P[:, k], 1.0 - q[k]) for k in range(P.shape[1])])
    return (P >= thr[None, :]).astype(int)


def evaluate(Ls, Lt, Ys, Yt, label):
    K = Ys.shape[1]
    ps = Ys.mean(0); qt = Yt.mean(0)
    Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
    Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
    anchor = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
    ms, mc = Pts.mean(0), Ptc.mean(0)
    q_sig = bbse(Pss, Ys, Pts)[0]
    q_cs = bbse(Psc, Ys, Ptc)[0]
    a_cs = acc_cs(Psc, Ys, Ptc)
    qa, gated, rho = agme({"acc_cs": a_cs}, ms, mc, a_cs)
    d_sig = gate_diag(Pss, Ys, Pts); d_cs = gate_diag(Psc, Ys, Ptc)
    cands = {"sigmoid": {"q": q_sig, "diag": d_sig, "r_anchor": float(pearsonr(q_sig, anchor)[0])},
             "clip_softmax": {"q": q_cs, "diag": d_cs, "r_anchor": float(pearsonr(q_cs, anchor)[0])}}
    q_avg, rep_avg, acc = select_avg(cands, anchor)
    q_anc, rep_anc, _ = select_anchor(cands, anchor)
    P_avg = Ptc if rep_avg in ("average_anchor", "clip_softmax") else Pts

    def r_of(v):
        return round(float(prior_metrics(v, qt)["pearson"]), 4)

    scr = {}
    for nm, pred in [("raw_0.5", (P_avg >= 0.5).astype(int)), ("pmt_bbse", pmt_pred(P_avg, q_avg)),
                     ("top_1", (np.arange(K)[None, :] == P_avg.argmax(1)[:, None]).astype(int))]:
        mac, mic = f1_macro_micro(pred, Yt)
        scr[nm] = {"macro_f1": mac, "micro_f1": mic}
    res = {"label": label, "K": K, "n_target": int(len(Lt)), "true_mass": round(float(qt.sum()), 3),
           "estimators": {"source_prior": r_of(ps), "mean_sig": r_of(ms), "mean_cs": r_of(mc), "anchor": r_of(anchor),
                          "bbse_sig": r_of(q_sig), "bbse_cs": r_of(q_cs), "acc_cs": r_of(a_cs), "agme": r_of(qa)},
           "gate": {"sigmoid": d_sig, "clip_softmax": d_cs}, "accepted": acc,
           "selection": {"selected": rep_avg, "r": r_of(q_avg), "tv": round(float(prior_metrics(q_avg, qt)["tv_norm"]), 4),
                         "mass_ratio": round(float(q_avg.sum() / qt.sum()), 3)},
           "anchor_rule": {"selected": rep_anc, "r": r_of(q_anc)},
           "screening": scr}
    print(label, json.dumps({k: res[k] for k in ("estimators", "accepted", "selection", "anchor_rule", "screening")}, ensure_ascii=False), flush=True)
    return res


def wus():
    z = np.load(os.path.join(OUT, "e42_wus_birdmae.npz"), allow_pickle=True)
    files = [str(f) for f in z["files"]]; counts = z["counts"]; X = z["logits"].astype(np.float64)
    codes = [str(c) for c in z["species"]]
    ann = pd.read_csv(os.path.join(ROOT, "data", "wus", "annotations.csv"))
    from e20_wus_scores import labels_for_file
    Y = np.vstack([labels_for_file(ann, f, codes)[:int(c)] for f, c in zip(files, counts)])
    hour = np.array([int(f.split("_")[3][:2]) for f in files])
    morn = hour < 12
    rows_m = np.concatenate([np.arange(sum(counts[:i]), sum(counts[:i + 1])) for i, m in enumerate(morn) if m])
    rows_e = np.concatenate([np.arange(sum(counts[:i]), sum(counts[:i + 1])) for i, m in enumerate(morn) if not m])
    Ys, Yt = Y[rows_m], Y[rows_e]
    keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
    print("WUS shared species", int(keep.sum()), "src clips", len(Ys), "tgt clips", len(Yt), flush=True)
    return evaluate(X[rows_m][:, keep], X[rows_e][:, keep], Ys[:, keep], Yt[:, keep], "WUS/birdmae")


def kenya():
    z = np.load(os.path.join(OUT, "e42_kenya_birdmae.npz"), allow_pickle=True)
    files = [str(f) for f in z["files"]]; counts = z["counts"]; X = z["logits"].astype(np.float64)
    z34 = np.load(os.path.join(OUT, "e34_kenya_scores.npz"), allow_pickle=True)
    codes34 = [str(c) for c in z34["codes"]]
    kept = [str(c) for c in z["species"]]
    sel = [codes34.index(c) for c in kept]
    Y = z34["Ys"].astype(np.float64)[:, sel]
    assert len(Y) == len(X), (len(Y), len(X))
    yr = np.array([int(f.split("_")[2][:4]) if len(f.split("_")) > 2 else 0 for f in files])
    print("years", sorted(set(yr.tolist())), "files", len(files), flush=True)
    # fall back to the first 15 recordings (2021) as source, last 20 (2022) as target (as in e34)
    n_src = 15
    cut = sum(counts[:n_src])
    Ys, Yt = Y[:cut], Y[cut:]
    keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
    print("Kenya shared species", int(keep.sum()), "src clips", len(Ys), "tgt clips", len(Yt), flush=True)
    return evaluate(X[:cut][:, keep], X[cut:][:, keep], Ys[:, keep], Yt[:, keep], "Kenya/birdmae")


if __name__ == "__main__":
    res = {"WUS": wus(), "Kenya": kenya()}
    with open(os.path.join(OUT, "e44_wus_kenya_birdmae.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E44 WUS and Kenya with BirdMAE-XCL\n"]
    for k, v in res.items():
        lines.append(f"## {k}\n- estimators r: {v['estimators']}\n- accepted {v['accepted']}; selection {v['selection']}; anchor rule {v['anchor_rule']}\n- screening {v['screening']}\n")
    with open(os.path.join(OUT, "e44_wus_kenya_birdmae.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("wrote e44")
