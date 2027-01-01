"""E57: triage under imperfect human review (sensitivity/specificity of the reviewer).

The main analysis assumes that reviewing a clip recovers all of its true labels.  Here review of a
clip is modelled as: each true positive label in a reviewed clip is recovered with probability
rho (reviewer sensitivity), and each reported positive label is true with probability pi
(reviewer precision; false positives are added at rate (1 - pi)/pi per reported positive).

For every cell (22 protocol cells + ENA/WGH, four backbones where available) the protocol prior
and clip-softmax probabilities are recomputed, the least-confident fraction b of clips is sent to
review, and effective label recall (true positives auto-reported + true positives recovered from
review, divided by all true positives) is compared with random review of the same budget under
the same reviewer noise.  rho in {1.0, 0.8, 0.6}; pi in {1.0, 0.9, 0.8}; b in {0.1, 0.3, 0.5}.

Writes outputs/e57_triage_noise.json / .md.
"""
import json
import os

import numpy as np
from scipy.special import logit, expit
from scipy.stats import pearsonr

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e23_protocol_robust import select_avg, bbse_params
from e25_estimator_probe import make_cell
from e17_ceb_eval import gate_diag
from e46_agme_repair import birdmae_cells

EPS = 0.001
RHO = [1.0, 0.8, 0.6]
PI = [1.0, 0.9, 0.8]
BUDGETS = [0.1, 0.3, 0.5]
RNG = np.random.default_rng(3)


def protocol_prior(c):
    Pss, Pts, Psc, Ptc = c["Pss"], c["Pts"], c["Psc"], c["Ptc"]
    anchor = c["anchor"]; Ys = c["Ys"]
    cands = {}
    for rn, (Ps_, Pt_) in [("sigmoid", (Pss, Pts)), ("clip_softmax", (Psc, Ptc))]:
        q, mu1, mu0, sep = bbse_params(Ps_, Ys, Pt_)
        dg = gate_diag(Ps_, Ys, Pt_)
        rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
        cands[rn] = {"q": q, "P": Pt_, "diag": dg, "r_anchor": rc}
    q, rep, acc = select_avg(cands, anchor)
    return q, rep


def triage_noise(P, Y, q, ps, recs):
    Pc = expit(logit(np.clip(P, 1e-6, 1 - 1e-6)) + (logit(np.clip(q, 1e-6, 1 - 1e-6)) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :])
    Yb = (Y > 0.5).astype(int); conf = Pc.max(1); pred = (Pc >= 0.5).astype(int)
    tp_clip = (pred * Yb).sum(1); tot = Yb.sum()
    out = {}
    for b in BUDGETS:
        c0 = np.quantile(conf, b); rev = conf <= c0
        tri_tp = tp_clip[~rev].sum() + Yb[rev].sum()   # perfect-review true positives
        # random baseline true positives (mean over 20 repeats)
        rnd = []
        for _ in range(20):
            rv = RNG.random(len(Pc)) < b
            rnd.append((tp_clip[~rv].sum() + Yb[rv].sum()) / max(tot, 1))
        rnd_mean = float(np.mean(rnd))
        # auto positives (assume exact)
        auto_pos = pred[~rev].sum()
        res = {}
        for rho in RHO:
            for pi in PI:
                # true positives recovered from review: rho * true positives in reviewed clips
                tri_tp_n = tp_clip[~rev].sum() + rho * Yb[rev].sum()
                tri_rec = tri_tp_n / max(tot, 1)
                rnd_rec = (tp_clip[~rev].sum() * 0 + rnd_mean * tot * 0)  # placeholder
                # random baseline with same rho: recompute directly
                rr = []
                for _ in range(20):
                    rv = RNG.random(len(Pc)) < b
                    rr.append((tp_clip[~rv].sum() + rho * Yb[rv].sum()) / max(tot, 1))
                rnd_r = float(np.mean(rr))
                # reported positives and precision under pi: auto positives + reviewed true positives / pi
                rep_pos = auto_pos + (rho * Yb[rev].sum()) / max(pi, 1e-9)
                prec = (tp_clip[~rev].sum() + rho * Yb[rev].sum()) / max(rep_pos, 1e-9)
                res[f"rho{rho}_pi{pi}"] = {"triage_recall": round(float(tri_rec), 4),
                                           "random_recall": round(float(rnd_r), 4),
                                           "gain_pp": round(100 * (float(tri_rec) - rnd_r), 2),
                                           "reported_precision": round(float(prec), 4)}
        out[str(b)] = {"perfect_triage_recall": round(float(tri_tp / max(tot, 1)), 4),
                       "perfect_random_recall": round(rnd_mean, 4),
                       "perfect_gain_pp": round(100 * (float(tri_tp / max(tot, 1)) - rnd_mean), 2),
                       "noise": res}
    return out


def main():
    from e25_estimator_probe import load_cells
    cells = {}
    for k, c in load_cells().items():
        cells[k] = c
    for k, (Ls, Lt, Ys, Yt) in birdmae_cells().items():
        if k == "Kenya/birdnetplus":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        # recs: approximate by recording blocks not available here; use clip index groups of 30
        recs = np.arange(len(Lt))
        cells[k] = make_cell(Ls.astype(float), Lt.astype(float), Ys.astype(float), Yt.astype(float), recs)
    for ds, coll in [("ena", "ENA"), ("wgh", "WGH")]:
        z = np.load(os.path.join(OUT, f"e53_{ds}_scores.npz"), allow_pickle=True)
        names = [str(s) for s in z["species"]]; mask = z["bm_mapped"].astype(bool) if "bm_mapped" in z else np.ones(len(names), bool)
        ct = z["counts_tgt"].astype(int); recs = np.repeat(np.arange(len(ct)), ct)
        for key, nm in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus"), ("bm", "birdmae")]:
            if f"{key}_s" not in z: continue
            m = mask if key == "bm" else np.ones(len(names), bool)
            Ls = z[f"{key}_s"].astype(float)[:, m]; Lt = z[f"{key}_t"].astype(float)[:, m]
            if key == "bp":
                Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
                Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
            Ys = z["Ys"].astype(float)[:, m]; Yt = z["Yt"].astype(float)[:, m]
            cells[f"{coll}/{nm}"] = make_cell(Ls, Lt, Ys, Yt, recs)
    res = {"rho": RHO, "pi": PI, "budgets": BUDGETS, "cells": {}}
    rows = []
    for name, c in cells.items():
        q, rep = protocol_prior(c)
        tr = triage_noise(c["Ptc"], c["Yt"], q, c["ps"], c["recs"])
        res["cells"][name] = {"selected": rep, "triage": tr}
        for b in BUDGETS:
            for rho in RHO:
                for pi in PI:
                    v = tr[str(b)]["noise"][f"rho{rho}_pi{pi}"]
                    rows.append({"cell": name, "b": b, "rho": rho, "pi": pi, **v, "perfect_gain_pp": tr[str(b)]["perfect_gain_pp"]})
        print(name, "done", flush=True)
    # summaries: mean gain per (b, rho, pi) across cells, and fraction of cells with gain > 0
    summary = {}
    for b in BUDGETS:
        for rho in RHO:
            for pi in PI:
                vals = [r["gain_pp"] for r in rows if r["b"] == b and r["rho"] == rho and r["pi"] == pi]
                summary[f"b{b}_rho{rho}_pi{pi}"] = {"mean_gain_pp": round(float(np.mean(vals)), 2),
                                                     "min_gain_pp": round(float(np.min(vals)), 2),
                                                     "n_positive": int(sum(v > 0 for v in vals)), "n_cells": len(vals)}
    res["summary"] = summary
    json.dump(res, open(os.path.join(OUT, "e57_triage_noise.json"), "w"), indent=1)
    L = ["# E57 triage under imperfect review", "",
         f"Cells: {len(cells)}; rho = reviewer sensitivity, pi = reviewer precision; gain = triage recall − random review recall (percentage points).", "",
         "| Budget | rho | pi | mean gain (pp) | min gain (pp) | cells with gain > 0 |", "|---|---|---|---|---|---|"]
    for b in BUDGETS:
        for rho in RHO:
            for pi in PI:
                s = summary[f"b{b}_rho{rho}_pi{pi}"]
                L.append(f"| {b} | {rho} | {pi} | {s['mean_gain_pp']} | {s['min_gain_pp']} | {s['n_positive']}/{s['n_cells']} |")
    L += ["", "Per-cell results in `e57_triage_noise.json`."]
    open(os.path.join(OUT, "e57_triage_noise.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("saved e57", flush=True)


if __name__ == "__main__":
    main()
