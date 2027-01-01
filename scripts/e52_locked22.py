"""E52: locked-protocol and leave-one-collection-out evaluation on all 22 cells
(16 protocol cells + Kenya with BirdNET/Perch/BirdNET+ + BirdMAE-XCL on CEB, WUS and Kenya).

Rules: anchor prior only, locked rule (gate -> accepted candidate with the highest anchor
correlation, anchor guard), three-way average (current protocol).  Collections: BirdSet, CEB,
XCM, WUS, Kenya.  LOCO: choose the rule on the other four collections and evaluate on the
held-out one, with r and with PMT macro-F1 as criteria.

Writes outputs/e52_locked22.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax, pmt_thresholds
from e6_route1 import prior_metrics
from e14_protocol import gate_diag, f1_macro_micro
from e22_selection import bbse_q
from e23_protocol_robust import select_avg, select_anchor
from e25_estimator_probe import load_cells
from e46_agme_repair import birdmae_cells

EPS = 0.001


def cell_stats(Pss, Psc, Pts, Ptc, Ys, Yt, anchor):
    q_sig = bbse_q(Pss, Ys, Pts)
    q_cs = bbse_q(Psc, Ys, Ptc)
    d_sig = gate_diag(Pss, Ys, Pts)
    d_cs = gate_diag(Psc, Ys, Ptc)
    cands = {"sigmoid": {"q": q_sig, "diag": d_sig, "r_anchor": float(pearsonr(q_sig, anchor)[0])},
             "clip_softmax": {"q": q_cs, "diag": d_cs, "r_anchor": float(pearsonr(q_cs, anchor)[0])}}
    q_avg, rep_avg, acc = select_avg(cands, anchor)
    q_anc, rep_anc, _ = select_anchor(cands, anchor)
    qt = Yt.mean(0)

    def pmt(P, q):
        thr = pmt_thresholds(P, q)
        pred = (P >= thr[None, :]).astype(int)
        return float(f1_macro_micro(pred, Yt)[0])

    out = {}
    for name, q, rep in [("anchor", np.clip(anchor, EPS, 1 - EPS), "clip_softmax"), ("locked", q_anc, rep_anc), ("avg", q_avg, rep_avg)]:
        P = Ptc if rep in ("average_anchor", "clip_softmax", "anchor_guard") else Pts
        out[name] = {"r": round(float(prior_metrics(q, qt)["pearson"]), 4), "pmt": round(pmt(P, q), 4),
                     "rep": rep, "accepted": acc}
    return out


def main():
    cells = {}
    for name, c in load_cells().items():
        cells[name] = cell_stats(c["Pss"], c["Psc"], c["Pts"], c["Ptc"], c["Ys"], c["Yt"], c["anchor"])
    for name, (Ls, Lt, Ys, Yt) in birdmae_cells().items():
        if name == "Kenya/birdnetplus":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
        Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
        an = np.bincount(Pts.argmax(1), minlength=Ys.shape[1]) / len(Pts)
        cells[name] = cell_stats(Pss, Psc, Pts, Ptc, Ys, Yt, an)

    coll = {"BirdSet": [k for k in cells if k.split("/")[0] in ("PER", "NES", "UHH", "HSN")],
            "CEB": [k for k in cells if k.startswith("CEB/")],
            "XCM": [k for k in cells if k.startswith("XCM/")],
            "WUS": [k for k in cells if k.startswith("WUS/")],
            "Kenya": [k for k in cells if k.startswith("Kenya/")]}
    res = {"cells": cells, "collections": coll, "summary": {}, "loco": {}}
    for name, keys in coll.items():
        res["summary"][name] = {}
        for rule in ("anchor", "locked", "avg"):
            rs = [cells[k][rule]["r"] for k in keys]
            fs = [cells[k][rule]["pmt"] for k in keys]
            res["summary"][name][rule] = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
                                          "mean_pmt": round(float(np.mean(fs)), 4)}
    for crit, key in [("r", "r"), ("pmt", "pmt")]:
        res["loco"][crit] = {}
        for held in coll:
            design = [k for k in cells if k not in coll[held]]
            scores = {rn: float(np.mean([cells[k][rn][key] for k in design])) for rn in ("anchor", "locked", "avg")}
            pick = max(scores, key=lambda rn: scores[rn])
            res["loco"][crit][held] = {"picked": pick, "design": {k: round(v, 4) for k, v in scores.items()},
                                       "test_r": round(float(np.mean([cells[k][pick]["r"] for k in coll[held]])), 4),
                                       "test_pmt": round(float(np.mean([cells[k][pick]["pmt"] for k in coll[held]])), 4)}
    print(json.dumps(res["summary"], indent=1))
    print(json.dumps(res["loco"], indent=1))
    with open(os.path.join(OUT, "e52_locked22.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E52 locked protocol on 22 cells\n", "| Cell | anchor r | locked r | avg r | anchor PMT | locked PMT | avg PMT |", "|---|---|---|---|---|---|---|"]
    for k, v in cells.items():
        lines.append(f"| {k} | {v['anchor']['r']} | {v['locked']['r']} | {v['avg']['r']} | {v['anchor']['pmt']} | {v['locked']['pmt']} | {v['avg']['pmt']} |")
    lines.append("\n## Summary\n")
    for c, v in res["summary"].items():
        lines.append(f"- {c}: anchor {v['anchor']}, locked {v['locked']}, avg {v['avg']}")
    lines.append("\n## LOCO\n")
    for crit, d in res["loco"].items():
        for h, v in d.items():
            lines.append(f"- {crit} held {h}: picked {v['picked']} (design {v['design']}), test r {v['test_r']} pmt {v['test_pmt']}")
    with open(os.path.join(OUT, "e52_locked22.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
