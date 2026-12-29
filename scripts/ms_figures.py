"""Manuscript figures (E8): publication-style composite figures from the E6/E7 result files.

Author: Fengrui Dong

Reads outputs/e6_route1.json, outputs/e7_kshot.json (and e6_sensitivity.json if present) and writes
outputs/figs/ms_fig1_prior.png ... ms_fig5_kshot.png.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIGS = os.path.join(OUT, "figs")
DS = ["PER", "NES", "UHH", "HSN"]
DS_NAME = {"PER": "PER (132)", "NES": "NES (89)", "UHH": "UHH (27)", "HSN": "HSN (21)"}
DCOL = {"PER": "#0072B2", "NES": "#E69F00", "UHH": "#009E73", "HSN": "#CC79A7"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})


def fig1(res):
    fig = plt.figure(figsize=(10, 6.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.45, wspace=0.35)
    for j, d in enumerate(DS):
        ax = fig.add_subplot(gs[0, j])
        s = res["datasets"][d]["signals"]["zeroshot_birdnet"]
        qt = np.array(s["q_true"])
        ax.scatter(qt, np.array(s["q_hat"]["source_prior"]), s=10, c="#999999", alpha=0.6, lw=0, label="source prior")
        ax.scatter(qt, np.array(s["q_hat"]["bbse"]), s=12, c=DCOL[d], alpha=0.85, lw=0, label="BBSE")
        lim = max(qt.max(), 0.1) * 1.08
        ax.plot([0, lim], [0, lim], "k:", lw=0.9)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(DS_NAME[d], fontsize=9)
        ax.text(0.04, 0.96, f"r = {s['bbse']['pearson']:.2f}\nTV = {s['bbse']['tv_norm']:.2f}",
                transform=ax.transAxes, va="top", fontsize=8, color=DCOL[d])
        if j == 0:
            ax.set_ylabel("estimated prevalence $\\hat{q}_k$")
            ax.legend(fontsize=6.5, loc="lower right", frameon=False)
        ax.set_xlabel("true prevalence $q_k$")
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(len(DS))
    w = 0.2
    r_src = [res["datasets"][d]["signals"]["zeroshot_birdnet"]["source_prior"]["pearson"] for d in DS]
    r_b = [res["datasets"][d]["signals"]["zeroshot_birdnet"]["bbse"]["pearson"] for d in DS]
    tv_src = [res["datasets"][d]["signals"]["zeroshot_birdnet"]["source_prior"]["tv_norm"] for d in DS]
    tv_b = [res["datasets"][d]["signals"]["zeroshot_birdnet"]["bbse"]["tv_norm"] for d in DS]
    ax.bar(x - 1.5 * w, r_src, w, color="#BBBBBB", label="Pearson r, source prior")
    ax.bar(x - 0.5 * w, r_b, w, color="#0072B2", label="Pearson r, BBSE")
    ax.bar(x + 0.5 * w, tv_src, w, color="#E6E6E6", edgecolor="#888888", hatch="//", label="TV, source prior")
    ax.bar(x + 1.5 * w, tv_b, w, color="#56B4E9", edgecolor="#0072B2", label="TV, BBSE")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([DS_NAME[d] for d in DS])
    ax.set_ylim(-0.2, 1.0); ax.set_ylabel("score")
    ax.legend(fontsize=7.5, ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.13))
    ax.set_title("Prior recovery across soundscapes (BirdNET zero-shot)", fontsize=9.5, pad=22)
    fig.savefig(os.path.join(FIGS, "ms_fig1_prior.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig2(res, tr=None):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, xkey, xlab, logx in [(axes[0], "saturation_index", "saturation index (target labels predicted at 0.5 / true labels)", True),
                                 (axes[1], "source_neg_mean_prob", "source negative mean probability", False)]:
        if tr is not None:
            for c in tr["cells"]:
                if c["transform"] == "sigmoid":
                    continue
                mk = "o" if c["model"] == "birdnet" else "s"
                ax.scatter([c["diag"][xkey]], [c["bbse"]["pearson"]], s=18, marker=mk,
                           facecolor="#BBBBBB", edgecolor="#888888", lw=0.5, alpha=0.75, zorder=1)
        for d in DS:
            for sname, mk, lab in [("zeroshot_birdnet", "o", "BirdNET"), ("zeroshot_perch", "s", "Perch")]:
                s = res["datasets"][d]["signals"][sname]
                xv = s["score_diag"][xkey]
                yv = s["bbse"]["pearson"]
                col = DCOL[d]
                face = col if sname == "zeroshot_birdnet" else "white"
                ax.scatter([xv], [yv], s=55, marker=mk, facecolor=face, edgecolor=col, lw=1.3, zorder=3)
                if sname == "zeroshot_birdnet":
                    offs = {"PER": (-22, 4), "NES": (4, 6), "UHH": (4, -11), "HSN": (-18, 8)}[d]
                else:
                    offs = {"PER": (4, -11), "NES": (4, 4), "UHH": (-18, 6), "HSN": (4, -11)}[d]
                ax.annotate(d, (xv, yv), textcoords="offset points", xytext=offs, fontsize=7, color=col)
        if logx:
            ax.set_xscale("log")
            ax.axvline(2.0, color="#C44E52", ls="--", lw=1)
        else:
            ax.axvline(0.1, color="#C44E52", ls="--", lw=1)
        ax.axhline(0.7, color="#888888", ls=":", lw=1)
        ax.set_xlabel(xlab)
        ax.set_ylabel("BBSE Pearson r (target prior)")
        ax.set_ylim(0, 1.05)
    axes[0].set_title("(a) Saturation gate", fontsize=9.5)
    axes[1].set_title("(b) Negative-probability gate", fontsize=9.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="#555555", label="BirdNET (raw sigmoid)", ms=6),
               Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor="#555555", label="Perch (raw sigmoid)", ms=6),
               Line2D([0], [0], marker="o", color="w", markerfacecolor="#BBBBBB", markeredgecolor="#888888", label="score transformations", ms=4.5)]
    axes[0].legend(handles=handles, fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ms_fig2_gate.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig3(res):
    rules = ["raw_0.5", "prior_corrected_0.5", "pmt_bbse", "source_tuned", "pmt_oracle", "oracle_target_tuned"]
    rlab = ["raw 0.5", "prior-corr.", "PMT-BBSE", "source-tuned", "PMT-oracle", "oracle"]
    cols = ["#999999", "#56B4E9", "#009E73", "#E69F00", "#8172B2", "#C44E52"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, mk, ylab in [(axes[0], "macro_f1", "macro-F1"), (axes[1], "micro_f1", "micro-F1")]:
        x = np.arange(len(DS))
        w = 0.13
        for r, (rn, c, rl) in enumerate(zip(rules, cols, rlab)):
            vals = [res["datasets"][d]["signals"]["zeroshot_birdnet"]["rules"][rn][mk] for d in DS]
            ax.bar(x + (r - 2.5) * w, vals, w, color=c, label=rl)
        ax.set_xticks(x); ax.set_xticklabels([DS_NAME[d] for d in DS], fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 0.82)
    axes[0].legend(fontsize=6.5, ncol=2, loc="upper left", frameon=False)
    axes[0].set_title("(a) Macro-F1", fontsize=9.5)
    axes[1].set_title("(b) Micro-F1", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ms_fig3_screening.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig4(res):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, key, ylab in [(axes[0], "effective_label_recall", "effective label recall"),
                          (axes[1], "auto_precision", "auto-report precision")]:
        for d in DS:
            tr = res["datasets"][d]["signals"]["zeroshot_birdnet"]["triage_prior_corrected"]
            ax.plot(tr["budget"], tr[key], marker="o", ms=3.5, lw=1.6, color=DCOL[d], label=d)
        ax.set_xlabel("review budget (fraction of clips)")
        ax.set_ylabel(ylab)
        ax.set_ylim(0.2, 1.02)
        ax.set_xlim(-0.02, 0.92)
    axes[0].legend(fontsize=7.5, loc="lower right", frameon=False)
    axes[0].set_title("(a) Species occurrences captured", fontsize=9.5)
    axes[1].set_title("(b) Precision of auto-reported labels", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ms_fig4_triage.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig5(res, e7):
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    budgets = e7["budgets"]
    for d in DS:
        x = e7["datasets"][d]["signals"]["zeroshot_birdnet"]
        ys_t, ys_h, es_t, es_h = [], [], [], []
        for n in budgets:
            t = [q["macro_f1"] for q in x["kshot"][str(n)]["tuned"]]
            h = [q["macro_f1"] for q in x["kshot"][str(n)]["head"]]
            ys_t.append(np.mean(t)); es_t.append(np.std(t))
            ys_h.append(np.mean(h)); es_h.append(np.std(h))
        ax.errorbar([0] + budgets, [x["label_free"]["prior_corrected_0.5"]["macro_f1"]] + ys_t,
                    yerr=[0] + es_t, marker="o", ms=4, lw=1.4, capsize=2, color=DCOL[d], label=f"{d} tuned")
        ax.errorbar([0] + budgets, [x["label_free"]["prior_corrected_0.5"]["macro_f1"]] + ys_h,
                    yerr=[0] + es_h, marker="s", ms=3.5, lw=1.2, ls="--", capsize=2, color=DCOL[d], alpha=0.65)
        ax.scatter([2000], [x["in_domain_head"]["macro_f1"]], marker="D", s=34, color=DCOL[d], edgecolor="k", lw=0.4, zorder=4)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(-3, 5000)
    ax.set_xticks([0, 25, 100, 500, 2000])
    ax.set_xticklabels(["0", "25", "100", "500", "in-domain\n(70%)"])
    ax.set_xlabel("number of labelled target clips")
    ax.set_ylabel("macro-F1 on held-out target half")
    ax.set_ylim(0, 0.55)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color="#555555", marker="o", ms=4, label="k-shot threshold tuning"),
               Line2D([0], [0], color="#555555", marker="s", ms=4, ls="--", label="k-shot linear head"),
               Line2D([0], [0], color="w", marker="D", markerfacecolor="#555555", markeredgecolor="k", label="in-domain MLP (70%)")]
    ax.legend(handles=handles, fontsize=7.5, loc="upper left", frameon=False)
    ax.set_title("Label-free prior correction (0 labels) vs k-shot target labels (BirdNET)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ms_fig5_kshot.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    res = json.load(open(os.path.join(OUT, "e6_route1.json"), encoding="utf-8"))
    e7 = json.load(open(os.path.join(OUT, "e7_kshot.json"), encoding="utf-8"))
    trp = os.path.join(OUT, "e9_transforms.json")
    tr = json.load(open(trp, encoding="utf-8")) if os.path.exists(trp) else None
    fig1(res); fig2(res, tr); fig3(res); fig4(res); fig5(res, e7)
    print("saved ms_fig1..5", flush=True)


if __name__ == "__main__":
    main()
