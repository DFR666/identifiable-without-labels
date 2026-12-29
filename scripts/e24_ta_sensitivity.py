"""E24: sensitivity of TA-BBSE to the shrinkage weight lambda (0.25, 0.5, 0.75) on the 13 cells.

For each cell: prior metrics (r, TV, mass) and PMT macro/micro-F1 on clip-softmax.
Writes outputs/e24_ta_sensitivity.json / .md.
"""
import gc
import json
import os

import numpy as np

from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics, pmt_thresholds
from e18_baselines import tabbse
from e17_ceb_eval import f1s

EPS = 0.001
LAMS = [0.25, 0.5, 0.75]


def eval_cell(Psc, Ptc, Ys, Yt, name, rows):
    for lam in LAMS:
        q = tabbse(Psc, Ys, Ptc, lam, eps=EPS)
        m = prior_metrics(q, Yt.mean(0))
        thr = pmt_thresholds(Ptc, q)
        pred = (Ptc >= thr[None, :]).astype(int)
        mf, mif = f1s(pred, Yt)
        rows.append({"cell": name, "lam": lam, "r": round(m["pearson"], 4), "tv": round(m["tv_norm"], 4),
                     "mae": round(m["mae"], 4), "sum_q": round(m["sum_q"], 3),
                     "mass_ratio": round(float(m["sum_q"] / max(Yt.mean(0).sum(), 1e-9)), 3),
                     "pmt_macro_f1": round(mf, 4), "pmt_micro_f1": round(mif, 4)})


def main():
    rows = []
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode); mask = d["mask"]
            Ls = d["Ls"][:, mask].astype(np.float64); Lt = d["Lt"][:, mask].astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
            del d; gc.collect()
            eval_cell(apply_clip_softmax(Ls), apply_clip_softmax(Lt), Ys, Yt, f"{ds}/{mode[:2]}", rows)
            print(f"[{ds}/{mode}] done", flush=True)
            del Ls, Lt, Ys, Yt; gc.collect()
    z = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    Ys = z["Ys"].astype(np.float64); Yt = z["Yt"].astype(np.float64)
    for key, name in [("bn", "CEB/BI"), ("pc", "CEB/PE"), ("bp", "CEB/BP")]:
        Ls = z[f"{key}_s"].astype(np.float64); Lt = z[f"{key}_t"].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        eval_cell(apply_clip_softmax(Ls), apply_clip_softmax(Lt), Ys, Yt, name, rows)
        print(f"[{name}] done", flush=True)
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species, spdir = meta["species"], meta["spdir"]
    K = len(species)
    labs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    cols = []
    for c in species:
        sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
        cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
    cols = np.array(cols)
    z5 = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    Yall = np.eye(K)[z5["species_idx"]]
    src = z5["realm"] == "Nearctic"; tgt = z5["realm"] == "Neotropical"
    zp = np.load(os.path.join(OUT, "e10_xcm_perch.npz"), allow_pickle=True)
    for key, name in [("bn", "XCM/BI"), ("pc", "XCM/PE")]:
        L = z5["bn_logits"][:, cols].astype(np.float64) if key == "bn" else zp["logits"].astype(np.float64)
        eval_cell(apply_clip_softmax(L[src]), apply_clip_softmax(L[tgt]), Yall[src], Yall[tgt], name, rows)
        print(f"[{name}] done", flush=True)
    with open(os.path.join(OUT, "e24_ta_sensitivity.json"), "w") as f:
        json.dump({"lams": LAMS, "rows": rows}, f, indent=1)
    cells = []
    for r in rows:
        if r["cell"] not in cells:
            cells.append(r["cell"])
    L = ["# E24 TA-BBSE 收缩权重 λ 敏感性（13 格，clip-softmax）", "",
         "| λ | 平均 r | 平均 TV | 平均 |质量比−1| | PMT 平均 macro-F1 | PMT 平均 micro-F1 |", "|---|---|---|---|---|---|"]
    for lam in LAMS:
        rs = [x for x in rows if x["lam"] == lam]
        L.append(f"| {lam} | {np.mean([x['r'] for x in rs]):.4f} | {np.mean([x['tv'] for x in rs]):.4f} | "
                 f"{np.mean([abs(x['mass_ratio']-1) for x in rs]):.3f} | {np.mean([x['pmt_macro_f1'] for x in rs]):.4f} | "
                 f"{np.mean([x['pmt_micro_f1'] for x in rs]):.4f} |")
    L += ["", "## 逐格 PMT macro-F1", "", "| 格 | λ=0.25 | λ=0.5 | λ=0.75 |", "|---|---|---|---|"]
    for c in cells:
        d = {x["lam"]: x for x in rows if x["cell"] == c}
        L.append(f"| {c} | {d[0.25]['pmt_macro_f1']:.3f} | {d[0.5]['pmt_macro_f1']:.3f} | {d[0.75]['pmt_macro_f1']:.3f} |")
    with open(os.path.join(OUT, "e24_ta_sensitivity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
