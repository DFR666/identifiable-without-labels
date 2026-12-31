"""E43: CEB evaluation of the third model family (BirdMAE-XCL): gate, protocol, AGME, screening.

Uses outputs/e42_ceb_birdmae.npz (logits over 55 species for 5,292 target clips and 2,161 focal
source recordings).  BirdMAE-XCL is a 9,736-way softmax classifier, so two score views are used:
  sigmoid  : per-class sigmoid of the logit (as for BirdNET+ V3.0)
  clip-softmax : softmax of the 55 mapped logits within a clip (the protocol's second candidate)
Evaluates the same quantities as Table 4/5 for the other backbones.
Writes outputs/e43_ceb_birdmae.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

from e9_common import OUT, sigmoid
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics
from e14_protocol import f1_macro_micro
from e17_ceb_eval import gate_diag, bbse_final, top_m_pred
from e23_protocol_robust import select_avg, select_anchor, bbse_params
from e29_agme import agme, normv

EPS = 0.001


def pmt_pred(P, q):
    thr = np.array([np.quantile(P[:, k], 1.0 - q[k]) for k in range(P.shape[1])])
    return (P >= thr[None, :]).astype(int)


def main():
    z = np.load(os.path.join(OUT, "e42_ceb_birdmae.npz"), allow_pickle=True)
    Ls = z["bm_s"].astype(np.float64); Lt = z["bm_t"].astype(np.float64)
    Ys = z["Ys"].astype(np.float64); Yt = z["Yt"].astype(np.float64)
    K = Ys.shape[1]
    ps = Ys.mean(0); qt = Yt.mean(0)
    Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
    Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
    anchor = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
    top3 = np.bincount(np.argsort(-Pts, axis=1)[:, :3].ravel(), minlength=K).astype(float) / len(Pts) / 3.0
    ms, mc = Pts.mean(0), Ptc.mean(0)
    q_sig = bbse_final(Pss, Ys, Pts)[0]
    q_cs = bbse_final(Psc, Ys, Ptc)[0]
    # ACC on clip-softmax (source labels only)
    tpr = (Psc[Ys > 0.5].mean(0)) if False else np.array([Psc[Ys[:, k] > 0.5, k].mean() if (Ys[:, k] > 0.5).any() else 0.0 for k in range(K)])
    fpr = np.array([Psc[Ys[:, k] < 0.5, k].mean() if (Ys[:, k] < 0.5).any() else 0.0 for k in range(K)])
    r_t = (Ptc >= 0.5).mean(0)
    acc_cs = np.where((tpr - fpr) > 0.05, (r_t - fpr) / np.maximum(tpr - fpr, 1e-9), ps)
    acc_cs = np.clip(acc_cs, EPS, 1 - EPS)
    qa, gated, rho = agme({"acc_cs": acc_cs}, ms, mc, acc_cs)

    d_sig = gate_diag(Pss, Ys, Pts); d_cs = gate_diag(Psc, Ys, Ptc)
    cands = {"sigmoid": {"q": q_sig, "diag": d_sig, "r_anchor": float(pearsonr(q_sig, anchor)[0])},
             "clip_softmax": {"q": q_cs, "diag": d_cs, "r_anchor": float(pearsonr(q_cs, anchor)[0])}}
    q_avg, rep_avg, acc = select_avg(cands, anchor)
    q_anc, rep_anc, _ = select_anchor(cands, anchor)
    P_avg = Ptc if rep_avg in ("average_anchor", "clip_softmax") else Pts

    def r_of(v):
        return round(float(prior_metrics(v, qt)["pearson"]), 4)

    res = {"cell": "CEB/birdmae", "K": K, "n_target": int(len(Lt)), "true_mass": round(float(qt.sum()), 3),
           "estimators": {"source_prior": r_of(ps), "mean_sig": r_of(ms), "mean_cs": r_of(mc), "anchor": r_of(anchor),
                          "top3": r_of(top3), "bbse_sig": r_of(q_sig), "bbse_cs": r_of(q_cs),
                          "acc_cs": r_of(acc_cs), "agme": r_of(qa)},
           "gate": {"sigmoid": d_sig, "clip_softmax": d_cs}, "accepted": acc,
           "selection": {"selected": rep_avg, "r": r_of(q_avg), "tv": round(float(prior_metrics(q_avg, qt)["tv_norm"]), 4),
                         "mass_ratio": round(float(q_avg.sum() / qt.sum()), 3)},
           "anchor_rule": {"selected": rep_anc, "r": r_of(q_anc)}}
    # screening
    scr = {}
    for nm, pred in [("raw_0.5", (P_avg >= 0.5).astype(int)), ("pmt_bbse", pmt_pred(P_avg, q_avg)),
                     ("top_1", top_m_pred(P_avg, 1)), ("oracle", None)]:
        if pred is None:
            continue
        mac, mic = f1_macro_micro(pred, Yt)
        scr[nm] = {"macro_f1": mac, "micro_f1": mic}
    res["screening"] = scr
    res["triage_gain_b03"] = None
    print(json.dumps(res, indent=1, ensure_ascii=False))
    with open(os.path.join(OUT, "e43_ceb_birdmae.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    lines = ["# E43 CEB BirdMAE-XCL\n",
             f"- estimators r: {res['estimators']}",
             f"- gate: sigmoid accept={d_sig['accept']} (neg {d_sig['source_neg_mean_prob']}, sat {d_sig['saturation_index_lf']}), "
             f"clip-softmax accept={d_cs['accept']} (neg {d_cs['source_neg_mean_prob']}, sat {d_cs['saturation_index_lf']})",
             f"- protocol selected {rep_avg}: r {res['selection']['r']} TV {res['selection']['tv']} mass ratio {res['selection']['mass_ratio']}",
             f"- anchor rule selected {rep_anc}: r {res['anchor_rule']['r']}",
             f"- screening: {scr}"]
    with open(os.path.join(OUT, "e43_ceb_birdmae.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
