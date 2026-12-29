"""Additional manuscript figures (v4): partial-identification intervals (Fig. 5) and external
validation across three backbones (Fig. 6).

Author: Fengrui Dong

Reads BirdNET v2.4 sigmoid scores via e9_common/e9_transforms for the partial-identification curves
and outputs/e17_ceb_eval.json, outputs/e21_wus_eval.json, outputs/e18_baselines.json and
outputs/e19_anchor_ta.json for the external-validation panels.
Writes outputs/figs/ms_fig5_partial.png and ms_fig6_external.png.
"""
import gc
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid
from e13_theory import bounds_from_corners

FIGS = os.path.join(OUT, "figs")
DCOL = {"PER": "#0072B2", "NES": "#E69F00", "UHH": "#009E73", "HSN": "#CC79A7"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
EPS = 0.01


def fig5():
    deltas = np.linspace(0.0, 0.5, 26)
    curves = {}
    for ds in DS:
        d = load_logits(ds, "birdnet")
        mask = d["mask"]
        Ps = apply_sigmoid(d["Ls"][:, mask].astype(np.float64))
        Pt = apply_sigmoid(d["Lt"][:, mask].astype(np.float64))
        Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
        del d; gc.collect()
        K = int(mask.sum())
        mu1 = np.zeros(K); mu0 = np.zeros(K)
        for k in range(K):
            m1 = Ys[:, k] > 0.5
            if m1.sum() == 0 or (~m1).sum() == 0:
                mu1[k] = mu0[k] = Ys[:, k].mean()
            else:
                mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean()
        valid = (mu1 - mu0) > 0.05
        m = Pt.mean(0); qt = Yt.mean(0)
        w = []; cov = []; mlo = []; mhi = []
        for dl in deltas:
            lo, hi = bounds_from_corners(m, mu1, mu0, float(dl), clip=False)
            w.append(float(np.mean((hi - lo)[valid])))
            cov.append(float(np.mean((qt[valid] >= lo[valid] - 1e-12) & (qt[valid] <= hi[valid] + 1e-12))))
            lo_c, hi_c = bounds_from_corners(m, mu1, mu0, float(dl), clip=True)
            mlo.append(float(lo_c.sum())); mhi.append(float(hi_c.sum()))
        curves[ds] = {"width": w, "cov": cov, "mlo": mlo, "mhi": mhi, "true_mass": float(qt.sum()),
                      "obs_shift": float(np.mean(np.abs(mu1[valid] - mu0[valid]) * 0))}
        # observed mean |dmu1| is not used in the figure; the observed shift is reported in Table 3
        del Ps, Pt, Ys, Yt; gc.collect()
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    ax = axes[0]
    for ds in DS:
        ax.plot(deltas, curves[ds]["width"], color=DCOL[ds], lw=1.6, label=ds)
    ax.axhline(0.1, color="k", ls=":", lw=0.9)
    ax.set_xlabel("shift bound $\\delta$"); ax.set_ylabel("mean interval width")
    ax.set_title("(a) Interval width", fontsize=9.5)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    for ds in DS:
        ax.plot(deltas, curves[ds]["cov"], color=DCOL[ds], lw=1.6, label=ds)
    ax.axhline(0.95, color="k", ls=":", lw=0.9)
    ax.set_xlabel("shift bound $\\delta$"); ax.set_ylabel("coverage of true $q_k$")
    ax.set_title("(b) Coverage", fontsize=9.5)
    ax.set_ylim(0.0, 1.02)
    ax = axes[2]
    for ds in DS:
        ax.fill_between(deltas, curves[ds]["mlo"], curves[ds]["mhi"], color=DCOL[ds], alpha=0.16)
        ax.plot(deltas, curves[ds]["mlo"], color=DCOL[ds], lw=0.8)
        ax.plot(deltas, curves[ds]["mhi"], color=DCOL[ds], lw=0.8)
        ax.axhline(curves[ds]["true_mass"], color=DCOL[ds], ls="--", lw=0.9)
    ax.axvline(0.1, color="k", ls=":", lw=0.9)
    ax.set_xlabel("shift bound $\\delta$"); ax.set_ylabel("mass interval $\\Sigma q_L$–$\\Sigma q_U$")
    ax.set_title("(c) Mass interval (dashed: true mass)", fontsize=9.5)
    ax.set_ylim(0, 45)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ms_fig5_partial.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig6():
    e17 = json.load(open(os.path.join(OUT, "e17_ceb_eval.json")))
    e18 = json.load(open(os.path.join(OUT, "e18_baselines.json")))
    e19 = json.load(open(os.path.join(OUT, "e19_anchor_ta.json")))
    e21 = json.load(open(os.path.join(OUT, "e21_wus_eval.json")))
    e23 = json.load(open(os.path.join(OUT, "e23_protocol_robust.json")))
    cells = ["CEB/BI", "CEB/PE", "CEB/BP", "WUS/BI", "WUS/PE", "WUS/BP", "XCM/BI", "XCM/PE"]
    m18 = {}
    for r in e18["rows"]:
        m18[(r["cell"], r["method"])] = r
    pri = {}
    for c in cells:
        if c.startswith("WUS"):
            e = e21["models"][{"BI": "birdnet", "PE": "perch", "BP": "birdnetplus"}[c.split("/")[1]]]["estimators"]
            pri[c] = {"anchor": e["anchor"]["pearson"], "bbse_sig": e["bbse_sig"]["pearson"],
                      "bbse_cs": e["bbse_cs"]["pearson"], "tabbse_cs": e["tabbse_cs"]["pearson"]}
        else:
            pri[c] = {"anchor": m18[(c, "anchor")]["r"], "bbse_sig": m18[(c, "bbse_sig")]["r"],
                      "bbse_cs": m18[(c, "bbse_cs")]["r"], "tabbse_cs": m18[(c, "tabbse_cs")]["r"]}
    scr = {}
    for c in cells:
        if c.startswith("WUS"):
            m = {"BI": "birdnet", "PE": "perch", "BP": "birdnetplus"}[c.split("/")[1]]
            s = dict(e21["models"][m]["screening"])
            if m in e23["cells"]:
                s23 = e23["cells"][m]["screening"]
                s["raw_0.5"] = s23["raw_0.5"]; s["pmt_bbse"] = s23["pmt_bbse"]; s["top_1"] = s23["top_1"]
        else:
            s = e19["cells"][c]["screening"]
        scr[c] = {"raw_0.5": s["raw_0.5"]["macro_f1"], "pmt_bbse": s["pmt_bbse"]["macro_f1"],
                  "pmt_anchor": s["pmt_anchor"]["macro_f1"], "pmt_ta": s["pmt_ta"]["macro_f1"],
                  "top_1": s["top_1"]["macro_f1"]}
    tri = {}
    for c in cells:
        if c.startswith("CEB"):
            tri[c] = e17["models"][{"BI": "birdnet", "PE": "perch", "BP": "birdnetplus"}[c.split("/")[1]]]["triage"]["0.3"]["gain_pp"]
        elif c.startswith("WUS"):
            m = {"BI": "birdnet", "PE": "perch", "BP": "birdnetplus"}[c.split("/")[1]]
            tri[c] = e23["cells"][m]["triage"]["0.3"]["gain_pp"] if m in e23["cells"] else e21["models"][m]["triage"]["0.3"]["gain_pp"]
        else:
            tri[c] = None
    x = np.arange(len(cells)); w = 0.2
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5))
    ax = axes[0]
    for i, (k, col, lab) in enumerate([("anchor", "#999999", "anchor"), ("bbse_sig", "#E69F00", "BBSE sigmoid"),
                                        ("bbse_cs", "#0072B2", "BBSE clip-softmax"), ("tabbse_cs", "#009E73", "TA-BBSE clip-softmax")]):
        ax.bar(x + (i - 1.5) * w, [pri[c][k] for c in cells], w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([c.replace("/", "\n") for c in cells], fontsize=7)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Pearson r")
    ax.set_title("(a) Prior estimation", fontsize=9.5)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    ax = axes[1]
    for i, (k, col, lab) in enumerate([("raw_0.5", "#BBBBBB", "raw 0.5"), ("top_1", "#CC79A7", "top-1"),
                                        ("pmt_bbse", "#0072B2", "PMT-BBSE"), ("pmt_anchor", "#E69F00", "PMT-anchor"),
                                        ("pmt_ta", "#009E73", "PMT-TA")]):
        ax.bar(x + (i - 2) * w, [scr[c][k] for c in cells], w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([c.replace("/", "\n") for c in cells], fontsize=7)
    ax.set_ylim(0, 1.0); ax.set_ylabel("macro-F1")
    ax.set_title("(b) Screening", fontsize=9.5)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2)
    ax = axes[2]
    vals = [tri[c] if tri[c] is not None else 0.0 for c in cells]
    cols = ["#0072B2" if c.startswith("CEB") else "#009E73" if c.startswith("WUS") else "#999999" for c in cells]
    ax.bar(x, vals, 0.6, color=cols)
    for i, c in enumerate(cells):
        if tri[c] is None:
            ax.text(i, 0.1, "n/a", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([c.replace("/", "\n") for c in cells], fontsize=7)
    ax.set_ylabel("triage gain over random (pp)")
    ax.set_title("(c) Triage gain at b = 0.3", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ms_fig6_external.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig5()
    fig6()
    print("saved ms_fig5_partial.png, ms_fig6_external.png")
