"""E22: robust selection rules for the label-free protocol.

Tests alternative selection rules on the cells where both candidate representations
(sigmoid and clip-softmax) pass the gate, i.e. where selection actually decides:
BirdSet BirdNET v2.4 (4 cells), CEB BirdNET v2.4 and BirdNET+ V3.0, XCM BirdNET v2.4,
WUS BirdNET v2.4 and BirdNET+ V3.0 (9 cells). Cells with a single accepted candidate are
unaffected by the selection rule and are not repeated.

Rules compared (all use only source labels and target scores):
  anchor        current protocol: accepted candidate with the highest Pearson correlation
                with the argmax-frequency anchor (tie -> sigmoid; <0.5 -> anchor)
  prefer_sig    sigmoid if accepted, else clip-softmax
  prefer_cs     clip-softmax if accepted, else sigmoid
  margin_0.05   clip-softmax only if its anchor correlation exceeds sigmoid's by >= 0.05
  margin_0.10   same with margin 0.10
  average       mean of the two accepted candidate priors
  w_average     anchor-correlation-weighted mean of the two accepted priors
  avg_anchor    mean of the two accepted priors and the anchor (three-way average)
  oracle        candidate with the higher true Pearson r (upper bound, evaluation only)

Writes outputs/e22_selection.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr

from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e17_ceb_eval import gate_diag
from e6_route1 import prior_metrics, pmt_thresholds

EPS = 0.001


def bbse_q(Ps, Ys, Pt, eps=EPS):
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


def cell_from_logits(Ls, Lt, Ys, Yt):
    reps = {"sigmoid": (apply_sigmoid(Ls), apply_sigmoid(Lt)),
            "clip_softmax": (apply_clip_softmax(Ls), apply_clip_softmax(Lt))}
    anchor = np.bincount(reps["sigmoid"][1].argmax(1), minlength=Ls.shape[1]) / len(Lt)
    out = {"reps": reps, "anchor": anchor, "Ys": Ys, "Yt": Yt, "ps": Ys.mean(0), "qt": Yt.mean(0)}
    for rn, (Ps, Pt) in reps.items():
        q = bbse_q(Ps, Ys, Pt)
        dg = gate_diag(Ps, Ys, Pt)
        rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
        m = prior_metrics(q, Yt.mean(0))
        out[rn] = {"q": q, "diag": dg, "r_anchor": rc, "r": m["pearson"], "tv": m["tv_norm"], "mae": m["mae"]}
    return out


def f1s(pred, Y):
    Yb = (Y > 0.5).astype(int)
    tp = (pred * Yb).sum(0); fp = (pred * (1 - Yb)).sum(0); fn = ((1 - pred) * Yb).sum(0)
    f1k = 2.0 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    return float(np.mean(f1k)), float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1e-12))


def metrics(q, qt):
    m = prior_metrics(np.clip(q, EPS, 1 - EPS), qt)
    return m["pearson"], m["tv_norm"], m["mae"], m["sum_q"]


def select_rule(c, rule):
    sig, cs, anc = c["sigmoid"], c["clip_softmax"], c["anchor"]
    acc_s, acc_c = sig["diag"]["accept"], cs["diag"]["accept"]
    if not acc_s and not acc_c:
        return np.clip(anc, EPS, 1 - EPS), "anchor_fallback"
    if rule == "anchor":
        cands = [rn for rn, v in [("sigmoid", sig), ("clip_softmax", cs)] if v["diag"]["accept"]]
        best = max(cands, key=lambda rn: (sig if rn == "sigmoid" else cs)["r_anchor"])
        v = sig if best == "sigmoid" else cs
        if v["r_anchor"] < 0.5:
            return np.clip(anc, EPS, 1 - EPS), "anchor_guard"
        return v["q"], best
    if rule == "prefer_sig":
        return (sig["q"], "sigmoid") if acc_s else (cs["q"], "clip_softmax")
    if rule == "prefer_cs":
        return (cs["q"], "clip_softmax") if acc_c else (sig["q"], "sigmoid")
    if rule.startswith("margin_"):
        d = float(rule.split("_")[1])
        if acc_s and acc_c:
            if cs["r_anchor"] - sig["r_anchor"] >= d:
                return cs["q"], "clip_softmax"
            return sig["q"], "sigmoid"
        return (sig["q"], "sigmoid") if acc_s else (cs["q"], "clip_softmax")
    if rule in ("average", "w_average", "avg_anchor"):
        if acc_s and acc_c:
            if rule == "average":
                return 0.5 * (sig["q"] + cs["q"]), "average"
            if rule == "w_average":
                ws = max(sig["r_anchor"], 0.0); wc = max(cs["r_anchor"], 0.0)
                if ws + wc <= 0:
                    return 0.5 * (sig["q"] + cs["q"]), "average"
                return (ws * sig["q"] + wc * cs["q"]) / (ws + wc), "w_average"
            return (sig["q"] + cs["q"] + np.clip(anc, EPS, 1 - EPS)) / 3.0, "avg_anchor"
        return (sig["q"], "sigmoid") if acc_s else (cs["q"], "clip_softmax")
    if rule == "oracle":
        return (sig["q"], "sigmoid") if sig["r"] >= cs["r"] else (cs["q"], "clip_softmax")
    raise ValueError(rule)


def load_cells():
    cells = {}
    for ds in DS:
        d = load_logits(ds, "birdnet")
        mask = d["mask"]
        Ls = d["Ls"][:, mask].astype(np.float64); Lt = d["Lt"][:, mask].astype(np.float64)
        Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
        cells[f"{ds}/birdnet"] = cell_from_logits(Ls, Lt, Ys, Yt)
        del d, Ls, Lt, Ys, Yt
        import gc; gc.collect()
    # CEB
    z = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    Ys = z["Ys"].astype(np.float64); Yt = z["Yt"].astype(np.float64)
    for key, name in [("bn", "birdnet"), ("bp", "birdnetplus")]:
        Ls = z[f"{key}_s"].astype(np.float64); Lt = z[f"{key}_t"].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        cells[f"CEB/{name}"] = cell_from_logits(Ls, Lt, Ys, Yt)
    # XCM (BirdNET only; Perch sigmoid is rejected by the gate)
    zx = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species, spdir = meta["species"], meta["spdir"]
    labs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    cols = []
    for c in species:
        sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
        cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
    cols = np.array(cols)
    Yall = np.eye(len(species), dtype=np.float64)[zx["species_idx"]]
    src = zx["realm"] == "Nearctic"; tgt = zx["realm"] == "Neotropical"
    L = zx["bn_logits"][:, cols].astype(np.float64)
    cells["XCM/birdnet"] = cell_from_logits(L[src], L[tgt], Yall[src], Yall[tgt])
    # WUS morning -> evening
    zw = np.load(os.path.join(OUT, "e20_wus_scores.npz"), allow_pickle=True)
    src_files = [str(f) for f in zw["src_files"]]; tgt_files = [str(f) for f in zw["tgt_files"]]
    import av
    audio_dir = os.path.join(os.path.dirname(OUT), "data", "wus", "soundscape_data")

    def nclips(f):
        c = av.open(os.path.join(audio_dir, f)); d = c.duration / 1e6; c.close()
        return (int(d // 5) + 1) // 2

    blocks = {}
    pos = 0
    for f in src_files:
        k = nclips(f)
        blocks[f] = {"Y": zw["Ys"][pos:pos + k], "bn": zw["bn_s"][pos:pos + k], "bp": zw["bp_s"][pos:pos + k]}
        pos += k
    pos = 0
    for f in tgt_files:
        k = nclips(f)
        blocks[f] = {"Y": zw["Yt"][pos:pos + k], "bn": zw["bn_t"][pos:pos + k], "bp": zw["bp_t"][pos:pos + k]}
        pos += k
    hour = lambda f: int(f.split("_")[3][:2])
    morn = sorted([f for f in blocks if hour(f) < 12]); eve = sorted([f for f in blocks if hour(f) >= 12])
    cat = lambda fs, k: np.vstack([blocks[f][k] for f in fs])
    Ys_full = cat(morn, "Y").astype(np.float64); Yt_full = cat(eve, "Y").astype(np.float64)
    keep = (Ys_full.sum(0) > 0) & (Yt_full.sum(0) > 0)
    for key, name in [("bn", "birdnet"), ("bp", "birdnetplus")]:
        Ls = cat(morn, key)[:, keep].astype(np.float64); Lt = cat(eve, key)[:, keep].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        cells[f"WUS/{name}"] = cell_from_logits(Ls, Lt, Ys_full[:, keep], Yt_full[:, keep])
    return cells


def main():
    cells = load_cells()
    rules = ["anchor", "prefer_sig", "prefer_cs", "margin_0.05", "margin_0.10", "average", "w_average",
             "avg_anchor", "oracle"]
    res = {"eps": EPS, "cells": {}, "rules": rules}
    for name, c in cells.items():
        sig, cs = c["sigmoid"], c["clip_softmax"]
        row = {"gate_sig": sig["diag"]["accept"], "gate_cs": cs["diag"]["accept"],
               "r_anchor_sig": round(sig["r_anchor"], 4), "r_anchor_cs": round(cs["r_anchor"], 4),
               "r_sig": round(sig["r"], 4), "r_cs": round(cs["r"], 4),
               "mass_sig": round(float(sig["q"].sum()), 3), "mass_cs": round(float(cs["q"].sum()), 3),
               "true_mass": round(float(c["qt"].sum()), 3), "rules": {}}
        for rule in rules:
            q, sel = select_rule(c, rule)
            r, tv, mae, mass = metrics(q, c["qt"])
            Ptc = c["reps"]["clip_softmax"][1]
            thr = pmt_thresholds(Ptc, np.clip(q, EPS, 1 - EPS))
            mf, mif = f1s((Ptc >= thr[None, :]).astype(int), c["Yt"])
            row["rules"][rule] = {"selected": sel, "r": round(r, 4), "tv": round(tv, 4),
                                  "mae": round(mae, 4), "mass": round(mass, 3),
                                  "mass_ratio": round(mass / max(float(c["qt"].sum()), 1e-9), 3),
                                  "pmt_macro_f1": round(mf, 4), "pmt_micro_f1": round(mif, 4)}
        res["cells"][name] = row
    summary = {}
    for rule in rules:
        rs = [res["cells"][c]["rules"][rule]["r"] for c in res["cells"]]
        tvs = [res["cells"][c]["rules"][rule]["tv"] for c in res["cells"]]
        maes = [res["cells"][c]["rules"][rule]["mae"] for c in res["cells"]]
        pmt = [res["cells"][c]["rules"][rule]["pmt_macro_f1"] for c in res["cells"]]
        summary[rule] = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
                         "mean_tv": round(float(np.mean(tvs)), 4), "mean_mae": round(float(np.mean(maes)), 4),
                         "mean_pmt_macro_f1": round(float(np.mean(pmt)), 4), "min_pmt_macro_f1": round(float(np.min(pmt)), 4),
                         "n_r_ge_0.7": int(sum(r >= 0.7 for r in rs)),
                         "wins": int(sum(res["cells"][c]["rules"][rule]["r"] == max(res["cells"][c]["rules"][k]["r"] for k in rules)
                                         for c in res["cells"]))}
    res["summary"] = summary
    with open(os.path.join(OUT, "e22_selection.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    L = ["# E22 选择阶段稳健化：候选先验规则对比（9 个双候选格）", "",
         "| 规则 | 平均 r | 最小 r | r≥0.7 格数 | 平均 TV | 平均 MAE | PMT 平均 macro-F1 | PMT 最小 macro-F1 | 最优格数 |", "|---|---|---|---|---|---|---|---|---|"]
    for rule in rules:
        s = summary[rule]
        L.append(f"| {rule} | {s['mean_r']} | {s['min_r']} | {s['n_r_ge_0.7']} | {s['mean_tv']} | {s['mean_mae']} | {s['mean_pmt_macro_f1']} | {s['min_pmt_macro_f1']} | {s['wins']} |")
    L += ["", "## 逐格 r（选择规则）", "", "| 格 | anchor | prefer_sig | prefer_cs | margin_0.05 | margin_0.10 | average | w_average | avg_anchor | oracle |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, row in res["cells"].items():
        L.append(f"| {name} | " + " | ".join(f"{row['rules'][k]['r']:.3f}" for k in rules) + " |")
    L += ["", "## 逐格 PMT macro-F1", "", "| 格 | anchor | prefer_sig | margin_0.05 | average | avg_anchor | oracle |", "|---|---|---|---|---|---|---|"]
    for name, row in res["cells"].items():
        L.append(f"| {name} | " + " | ".join(f"{row['rules'][k]['pmt_macro_f1']:.3f}" for k in ["anchor", "prefer_sig", "margin_0.05", "average", "avg_anchor", "oracle"]) + " |")
    L += ["", "## 逐格选中表示", "", "| 格 | anchor | prefer_sig | margin_0.05 | average |", "|---|---|---|---|---|"]
    for name, row in res["cells"].items():
        L.append(f"| {name} | {row['rules']['anchor']['selected']} | {row['rules']['prefer_sig']['selected']} | {row['rules']['margin_0.05']['selected']} | {row['rules']['average']['selected']} |")
    with open(os.path.join(OUT, "e22_selection.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
