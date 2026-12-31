"""E51: BirdMAE-XCL CEB/WUS/Kenya - bootstrap CIs for the protocol prior r and BBSE sigmoid mass.

Uses the same priors as E43/E44 (gate -> selection; clip-softmax BBSE for CEB, anchor fallback for
WUS and Kenya).  Recording-level cluster bootstrap (B = 1000).
Writes outputs/e51_bm_ci.json.
"""
import json
import os

import numpy as np
import pandas as pd

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics
from e17_ceb_eval import gate_diag
from e23_protocol_robust import select_avg, select_anchor
from e29_agme import normv
from e20_wus_scores import labels_for_file

EPS = 0.001
B = 1000
RNG = np.random.default_rng(0)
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
    return np.clip(q, eps, 1 - eps)


def protocol(Ls, Lt, Ys):
    Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
    Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
    K = Ys.shape[1]
    anchor = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
    q_sig = bbse(Pss, Ys, Pts); q_cs = bbse(Psc, Ys, Ptc)
    d_sig = gate_diag(Pss, Ys, Pts); d_cs = gate_diag(Psc, Ys, Ptc)
    cands = {"sigmoid": {"q": q_sig, "diag": d_sig, "r_anchor": float(np.corrcoef(q_sig, anchor)[0, 1])},
             "clip_softmax": {"q": q_cs, "diag": d_cs, "r_anchor": float(np.corrcoef(q_cs, anchor)[0, 1])}}
    q_avg, rep, acc = select_avg(cands, anchor)
    q_anc, rep_anc, _ = select_anchor(cands, anchor)
    return {"q_sig": q_sig, "q_cs": q_cs, "q_avg": q_avg, "rep": rep, "q_anc": q_anc, "rep_anc": rep_anc, "anchor": anchor}


def boot_ci(q, Yt, recs, label):
    r = lambda qq, qtt: float(prior_metrics(qq, qtt)["pearson"])
    point = r(q, Yt.mean(0))
    uniq = np.unique(recs)
    vals = []
    for _ in range(B):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([np.where(recs == u)[0] for u in pick])
        vals.append(r(q, Yt[rows].mean(0)))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    print(label, "r", round(point, 4), "CI", [round(lo, 4), round(hi, 4)], "n_rec", len(uniq), flush=True)
    return {"r": round(point, 4), "ci": [round(float(lo), 4), round(float(hi), 4)], "n_recordings": int(len(uniq))}


def main():
    res = {}
    # CEB
    z = np.load(os.path.join(OUT, "e42_ceb_birdmae.npz"), allow_pickle=True)
    z16 = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    Ls, Lt, Ys, Yt = z["bm_s"].astype(float), z["bm_t"].astype(float), z["Ys"].astype(float), z["Yt"].astype(float)
    p = protocol(Ls, Lt, Ys)
    recs = np.array([str(f) for f in z16["tgt_files"]])
    res["CEB"] = {"selected": p["rep"], "final": boot_ci(p["q_avg"], Yt, recs, "CEB"),
                  "mass_sig": round(float(p["q_sig"].sum()), 3), "mass_cs": round(float(p["q_cs"].sum()), 3),
                  "true_mass": round(float(Yt.mean(0).sum()), 3)}
    # WUS
    z = np.load(os.path.join(OUT, "e42_wus_birdmae.npz"), allow_pickle=True)
    files = [str(f) for f in z["files"]]; counts = z["counts"]; X = z["logits"].astype(float)
    codes = [str(c) for c in z["species"]]
    ann = pd.read_csv(os.path.join(ROOT, "data", "wus", "annotations.csv"))
    Y = np.vstack([labels_for_file(ann, f, codes)[:int(c)] for f, c in zip(files, counts)])
    hour = np.array([int(f.split("_")[3][:2]) for f in files]); morn = hour < 12
    rm = np.concatenate([np.arange(sum(counts[:i]), sum(counts[:i + 1])) for i, m in enumerate(morn) if m])
    re = np.concatenate([np.arange(sum(counts[:i]), sum(counts[:i + 1])) for i, m in enumerate(morn) if not m])
    recs_e = np.concatenate([[i] * counts[i] for i in range(len(files)) if not morn[i]])
    Ys, Yt = Y[rm], Y[re]; keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
    p = protocol(X[rm][:, keep], X[re][:, keep], Ys[:, keep])
    res["WUS"] = {"selected": p["rep_anc"], "final": boot_ci(p["q_anc"], Yt[:, keep], recs_e, "WUS"),
                  "mass_sig": round(float(p["q_sig"].sum()), 3), "mass_cs": round(float(p["q_cs"].sum()), 3),
                  "true_mass": round(float(Yt[:, keep].mean(0).sum()), 3)}
    # Kenya
    z = np.load(os.path.join(OUT, "e42_kenya_birdmae.npz"), allow_pickle=True)
    z34 = np.load(os.path.join(OUT, "e34_kenya_scores.npz"), allow_pickle=True)
    c34 = [str(c) for c in z34["codes"]]; kept = [str(c) for c in z["species"]]
    Y = z34["Ys"].astype(float)[:, [c34.index(c) for c in kept]]
    X = z["logits"].astype(float); counts = z["counts"]; cut = int(sum(counts[:15]))
    recs_t = np.concatenate([[i] * counts[15 + i] for i in range(len(counts) - 15)])
    Ys, Yt = Y[:cut], Y[cut:]; keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
    p = protocol(X[:cut][:, keep], X[cut:][:, keep], Ys[:, keep])
    res["Kenya"] = {"selected": p["rep_anc"], "final": boot_ci(p["q_anc"], Yt[:, keep], recs_t, "Kenya"),
                    "mass_sig": round(float(p["q_sig"].sum()), 3), "mass_cs": round(float(p["q_cs"].sum()), 3),
                    "true_mass": round(float(Yt[:, keep].mean(0).sum()), 3)}
    with open(os.path.join(OUT, "e51_bm_ci.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
