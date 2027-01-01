"""E38: locked-protocol and leave-one-collection-out (LOCO) evaluation.

Design set: the eight BirdSet cells (4 soundscapes x 2 models), which is where the gate
thresholds, the epsilon floor, the candidate representations, the three-way average and the
regime rule were fixed (Table 7 of the manuscript).

We evaluate, without any re-tuning:
  (A) the pre-WUS rule ("locked"): gate -> keep the accepted candidate with the highest
      anchor correlation (anchor guard r >= 0.5), else anchor.  This rule was fixed on BirdSet
      before CEB/WUS/Kenya were examined.
  (B) the current rule (three-way average of both accepted candidates and the anchor).
  (C) LOCO over the mixing weights: for each held-out collection, the weights
      (w_sig, w_cs, w_anchor) on the simplex are chosen to maximise mean PMT macro-F1 on the
      other three collections, then evaluated on the held-out collection.  The fixed equal
      weights are evaluated on the same held-out cells for comparison.

Writes outputs/e38_locked.json / .md.
"""
import itertools
import json
import os

import numpy as np
from scipy.stats import pearsonr

import e23_protocol_robust as P23
from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax, pmt_thresholds
from e6_route1 import prior_metrics
from e14_protocol import f1_macro_micro

EPS = 0.001
RAW = {}


def _capture(Ls, Lt, Ys, Yt, recs, key, true_mass=None):
    RAW[key] = {"Ls": Ls, "Lt": Lt, "Ys": Ys, "Yt": Yt, "recs": recs}
    return {}


def load_raw():
    P23.process_cell = _capture
    P23.load_all()
    return RAW


def cell_arrays(raw):
    Ls, Lt, Ys, Yt, recs = raw["Ls"], raw["Lt"], raw["Ys"], raw["Yt"], raw["recs"]
    K = Ys.shape[1]
    ps = Ys.mean(0)
    qt = Yt.mean(0)
    reps = {"sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt)),
            "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt))}
    Pts = reps["sigmoid"][1]
    Ptc = reps["clip_softmax"][1]
    anchor = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
    cands = {}
    for rn, (Ps_, Pt_) in reps.items():
        q, mu1, mu0, sep = P23.bbse_params(Ps_, Ys, Pt_)
        dg = P23.gate_diag(Ps_, Ys, Pt_)
        rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
        cands[rn] = {"q": q, "diag": dg, "r_anchor": rc}
    return {"ps": ps, "qt": qt, "reps": reps, "Pts": Pts, "Ptc": Ptc,
            "anchor": anchor, "cands": cands, "Yt": Yt, "recs": recs}


def screening_f1(Pmat, Yt, q, ps):
    thr = pmt_thresholds(Pmat, q)
    pred = (Pmat >= thr[None, :]).astype(int)
    macro, _ = f1_macro_micro(pred, Yt)
    return float(macro)


def rules_for(c):
    """Return per-rule q vectors, representation and PMT macro-F1 for one cell."""
    acc = c["acc"]
    q_anc, rep_anc, _ = P23.select_anchor(c["cands"], c["anchor"])
    q_avg, rep_avg, _ = P23.select_avg(c["cands"], c["anchor"])
    out = {}
    q_anch = np.clip(c["anchor"], EPS, 1 - EPS)
    for name, q, rep in [("anchor", q_anch, "clip_softmax"), ("locked", q_anc, rep_anc), ("avg", q_avg, rep_avg)]:
        Pmat = c["Ptc"] if rep in ("average_anchor", "clip_softmax") else c["Pts"]
        m = prior_metrics(q, c["qt"])
        out[name] = {"r": m["pearson"], "tv": m["tv_norm"], "mass_ratio": float(m["sum_q"] / max(c["qt"].sum(), 1e-9)),
                     "pmt_macro": screening_f1(Pmat, c["Yt"], q, c["ps"]), "selected": rep, "accepted": acc}
    return out


def q_of_weights(c, w):
    w_s, w_c, w_a = w
    q = w_s * c["cands"]["sigmoid"]["q"] + w_c * c["cands"]["clip_softmax"]["q"] + w_a * c["anchor"]
    return np.clip(q, EPS, 1 - EPS)


def eval_weights(c, w):
    q = q_of_weights(c, w)
    Pmat = c["Ptc"] if w[1] > 0 else c["Pts"]
    m = prior_metrics(q, c["qt"])
    return {"r": m["pearson"], "tv": m["tv_norm"], "mass_ratio": float(m["sum_q"] / max(c["qt"].sum(), 1e-9)),
            "pmt_macro": screening_f1(Pmat, c["Yt"], q, c["ps"])}


def grid():
    vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    ws = []
    for a, b, c in itertools.product(vals, repeat=3):
        s = a + b + c
        if s <= 0:
            continue
        ws.append((a / s, b / s, c / s))
    # unique
    uniq = sorted(set((round(x, 4), round(y, 4), round(z, 4)) for x, y, z in ws))
    return uniq


def main():
    raw = load_raw()
    cells = {}
    for key, r in raw.items():
        c = cell_arrays(r)
        acc = []
        for rn, d in c["cands"].items():
            if d["diag"]["accept"]:
                acc.append(rn)
        c["acc"] = acc
        cells[key] = c
        print("loaded", key, "accepted", acc, flush=True)

    coll = {"BirdSet": [k for k in cells if k.split("/")[0] in ("PER", "NES", "UHH", "HSN")],
            "CEB": [k for k in cells if k.startswith("CEB/")],
            "XCM": [k for k in cells if k.startswith("XCM/")],
            "WUS": [k for k in cells if k.startswith("WUS/")]}

    res = {"eps": EPS, "cells": {}, "collections": {k: v for k, v in coll.items()}}
    for k, c in cells.items():
        r = rules_for(c)
        res["cells"][k] = r
        print(f"{k}: locked r {r['locked']['r']:.3f} pmt {r['locked']['pmt_macro']:.3f} | "
              f"avg r {r['avg']['r']:.3f} pmt {r['avg']['pmt_macro']:.3f}", flush=True)

    # ---- summary by collection: locked vs avg -------------------------------------------
    summ = {}
    for name, keys in coll.items():
        for rule in ("locked", "avg"):
            rs = [res["cells"][k][rule]["r"] for k in keys]
            f1 = [res["cells"][k][rule]["pmt_macro"] for k in keys]
            summ.setdefault(name, {})[rule] = {"mean_r": float(np.mean(rs)), "min_r": float(np.min(rs)),
                                               "mean_pmt": float(np.mean(f1))}
    res["summary"] = summ

    # ---- LOCO weights -------------------------------------------------------------------
    G = grid()
    loco = {}
    for held in coll:
        design = [k for k in cells if k not in coll[held]]
        best, bestval = None, -1
        for w in G:
            vals = [eval_weights(cells[k], w)["pmt_macro"] for k in design]
            v = float(np.mean(vals))
            if v > bestval:
                bestval, best = v, w
        test = {k: eval_weights(cells[k], best) for k in coll[held]}
        fixed = {k: eval_weights(cells[k], (1 / 3, 1 / 3, 1 / 3)) for k in coll[held]}
        loco[held] = {"w": best, "design_pmt": bestval,
                      "test_mean_r": float(np.mean([v["r"] for v in test.values()])),
                      "test_mean_pmt": float(np.mean([v["pmt_macro"] for v in test.values()])),
                      "fixed_mean_r": float(np.mean([v["r"] for v in fixed.values()])),
                      "fixed_mean_pmt": float(np.mean([v["pmt_macro"] for v in fixed.values()])),
                      "cells": test}
        print(f"LOCO held {held}: w {best} test r {loco[held]['test_mean_r']:.3f} pmt {loco[held]['test_mean_pmt']:.3f} "
              f"| fixed r {loco[held]['fixed_mean_r']:.3f} pmt {loco[held]['fixed_mean_pmt']:.3f}", flush=True)
    res["loco"] = loco

    # ---- LOCO over the selection rule ---------------------------------------------------
    rule_loco = {}
    for crit, key in [("pmt", "pmt_macro"), ("r", "r")]:
        rule_loco[crit] = {}
        for held in coll:
            design = [k for k in cells if k not in coll[held]]
            scores = {rn: float(np.mean([res["cells"][k][rn][key] for k in design]))
                      for rn in ("anchor", "locked", "avg")}
            pick = max(scores, key=lambda rn: scores[rn])
            rule_loco[crit][held] = {"picked": pick, "design_scores": scores,
                                     "test_r": float(np.mean([res["cells"][k][pick]["r"] for k in coll[held]])),
                                     "test_pmt": float(np.mean([res["cells"][k][pick]["pmt_macro"] for k in coll[held]]))}
    res["rule_loco"] = rule_loco

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "e38_locked.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    lines = ["# E38 locked protocol and LOCO\n",
             "## Locked (pre-WUS) rule vs three-way average\n",
             "| Cell | locked r | locked PMT | avg r | avg PMT |", "|---|---|---|---|---|"]
    for k in cells:
        a, b = res["cells"][k]["locked"], res["cells"][k]["avg"]
        lines.append(f"| {k} | {a['r']:.3f} | {a['pmt_macro']:.3f} | {b['r']:.3f} | {b['pmt_macro']:.3f} |")
    lines.append("\n## LOCO weights\n")
    for held, v in loco.items():
        lines.append(f"- held-out {held}: chosen w = {tuple(round(x, 2) for x in v['w'])}; "
                     f"test r {v['test_mean_r']:.3f}, PMT {v['test_mean_pmt']:.3f}; "
                     f"fixed equal weights r {v['fixed_mean_r']:.3f}, PMT {v['fixed_mean_pmt']:.3f}")
    lines.append("\n## LOCO selection rule (candidates: anchor, locked, avg)\n")
    for crit, d in rule_loco.items():
        for held, v in d.items():
            lines.append(f"- criterion {crit}, held-out {held}: picked {v['picked']} (design {v['design_scores']}); "
                         f"test r {v['test_r']:.3f}, PMT {v['test_pmt']:.3f}")
    with open(os.path.join(OUT, "e38_locked.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote e38_locked.json/.md")


if __name__ == "__main__":
    main()
