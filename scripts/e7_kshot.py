"""E7: label-free prior-aware screening versus k-shot target-domain adaptation.

Author: Fengrui Dong

For each BirdSet soundscape dataset (PER / NES / UHH / HSN) and score signal (zero-shot BirdNET / Perch):
  label-free rules (0 target labels): raw 0.5, prior-corrected 0.5 (BBSE), PMT-BBSE, oracle prior 0.5;
  k-shot rules (n labelled target clips sampled from an adaptation pool): source-free per-class threshold
  tuning on the n labelled clips, and a per-class logistic-regression head on the target embeddings;
  reference: in-domain supervised MLP head (70/15/15 split of the labelled soundscape clips).
Repeated random splits (eval half vs adaptation pool half).
Writes outputs/e7_kshot.json / .md and outputs/figs/fig_e7_kshot.png.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from e6_route1 import (DATASETS, DS_TITLE, OUT, FIGS, EPS, bbse, logit, sigmoid,
                       screen_metrics, tune_thresholds, pmt_thresholds, load_per, load_e6)

os.makedirs(FIGS, exist_ok=True)


def correct(P, q, p_s):
    return sigmoid(logit(P) + (logit(q) - logit(p_s))[None, :])


def head_predict(Xa, Ya, Xt, seed=0, C=0.1):
    K = Ya.shape[1]
    P = np.zeros((len(Xt), K), dtype=np.float32)
    if len(Xa) > 0:
        sc = StandardScaler().fit(Xa)
        Xas = sc.transform(Xa)
        Xts = sc.transform(Xt)
    for k in range(K):
        y = (Ya[:, k] > 0.5).astype(int)
        if y.sum() < 2 or (1 - y).sum() < 2:
            P[:, k] = y.mean() if len(y) else 0.0
            continue
        clf = LogisticRegression(C=C, max_iter=500, random_state=seed)
        clf.fit(Xas, y)
        P[:, k] = clf.predict_proba(Xts)[:, 1]
    return P


def in_domain_head(X, Y, seed=0):
    rng = np.random.RandomState(seed)
    n = len(X)
    perm = rng.permutation(n)
    a, b = int(0.7 * n), int(0.85 * n)
    tr, va, te = perm[:a], perm[a:b], perm[b:]
    sc = StandardScaler().fit(X[tr])
    clf = MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3, batch_size=128,
                        learning_rate_init=1e-3, max_iter=40, early_stopping=True,
                        random_state=seed)
    clf.fit(sc.transform(X[tr]), Y[tr])
    Pte = clf.predict_proba(sc.transform(X[te])).astype(np.float32)
    return Pte, Y[te]


def eval_condition(ds, sname, g, budgets, repeats, seed=0):
    mask = np.array(g["mapped"][sname], bool)
    s = g["signals"][sname]
    Ps = s["Ps"][:, mask].astype(np.float64)
    Pt = s["Pt"][:, mask].astype(np.float64)
    Ys = g["Ys"][:, mask]
    Yt = g["Yt"][:, mask]
    Es = s["Es"]
    Et = s["Et"]
    ps = Ys.mean(0)
    qt = Yt.mean(0)
    K = mask.sum()
    q_bbse = bbse(Ps, Ys, Pt)
    Pc = correct(Pt, q_bbse, ps)
    Pc_or = correct(Pt, qt, ps)
    one = np.ones(K, bool)
    res = {"K": int(K), "n_target": int(len(Pt)),
           "label_free": {
               "raw_0.5": screen_metrics(Pt, Yt, np.full(K, 0.5), one),
               "prior_corrected_0.5": screen_metrics(Pc, Yt, np.full(K, 0.5), one),
               "pmt_bbse": screen_metrics(Pt, Yt, pmt_thresholds(Pt, q_bbse), one),
               "oracle_prior_0.5": screen_metrics(Pc_or, Yt, np.full(K, 0.5), one),
           },
           "kshot": {}}
    for n in budgets:
        res["kshot"][str(n)] = {"tuned": [], "head": []}
    rng = np.random.RandomState(seed)
    for r in range(repeats):
        perm = rng.permutation(len(Pt))
        half = len(Pt) // 2
        te_idx, pool = perm[:half], perm[half:]
        Pte, Yte, Ete = Pt[te_idx], Yt[te_idx], Et[te_idx]
        # label-free on the evaluation half (prior estimated on the same unlabeled clips)
        q_b = bbse(Ps, Ys, Pte)
        Pc_e = correct(Pte, q_b, ps)
        res.setdefault("label_free_half", {})
        for name, r_ in [("raw_0.5", screen_metrics(Pte, Yte, np.full(K, 0.5), one)),
                         ("prior_corrected_0.5", screen_metrics(Pc_e, Yte, np.full(K, 0.5), one))]:
            res["label_free_half"].setdefault(name, []).append(r_)
        for n in budgets:
            A = rng.choice(pool, size=min(n, len(pool)), replace=False)
            thr = tune_thresholds(Pt[A], Yt[A])
            res["kshot"][str(n)]["tuned"].append(screen_metrics(Pte, Yte, thr, one))
            Ph = head_predict(Et[A], Yt[A], Ete, seed=r)
            res["kshot"][str(n)]["head"].append(screen_metrics(Ph, Yte, np.full(K, 0.5), one))
    # in-domain supervised reference (uses 70% labelled soundscape clips)
    Pid, Yid = in_domain_head(Et, Yt, seed=0)
    res["in_domain_head"] = screen_metrics(Pid, Yid, np.full(K, 0.5), np.ones(K, bool))
    res["in_domain_head"]["n_train_frac"] = 0.7
    print(f"[{ds}/{sname}] label-free raw {res['label_free']['raw_0.5']['macro_f1']} "
          f"pc {res['label_free']['prior_corrected_0.5']['macro_f1']} | "
          + " | ".join(f"n={n}: tuned {np.mean([x['macro_f1'] for x in res['kshot'][str(n)]['tuned']]):.3f} "
                       f"head {np.mean([x['macro_f1'] for x in res['kshot'][str(n)]['head']]):.3f}" for n in budgets)
          + f" | in-domain {res['in_domain_head']['macro_f1']}", flush=True)
    return res


def agg(lst):
    keys = ["macro_f1", "micro_f1", "macro_recall", "macro_pr_auc", "macro_fnr", "macro_fpr", "pred_labels_per_clip"]
    return {k: {"mean": round(float(np.mean([x[k] for x in lst])), 4),
                "std": round(float(np.std([x[k] for x in lst])), 4)} for k in keys}


def make_fig(res, budgets):
    ds_ok = [d for d in DATASETS if d in res["datasets"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, sname in zip(axes, ["zeroshot_birdnet", "zeroshot_perch"]):
        for d in ds_ok:
            r = res["datasets"][d]["signals"][sname]
            xs = [0] + list(budgets)
            ys = [r["label_free"]["prior_corrected_0.5"]["macro_f1"]]
            es = [0.0]
            for n in budgets:
                m = agg(r["kshot"][str(n)]["tuned"])
                ys.append(m["macro_f1"]["mean"]); es.append(m["macro_f1"]["std"])
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=f"{d} tuned")
            yh = [r["label_free"]["prior_corrected_0.5"]["macro_f1"]]
            eh = [0.0]
            for n in budgets:
                m = agg(r["kshot"][str(n)]["head"])
                yh.append(m["macro_f1"]["mean"]); eh.append(m["macro_f1"]["std"])
            ax.errorbar(xs, yh, yerr=eh, marker="s", ls="--", capsize=3, label=f"{d} head")
            ax.axhline(r["label_free"]["prior_corrected_0.5"]["macro_f1"], color="gray", ls=":", lw=1)
            ax.axhline(r["in_domain_head"]["macro_f1"], color="k", ls="-.", lw=1)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel("number of labelled target clips (0 = label-free prior correction)")
        ax.set_ylabel("macro-F1 on held-out target half")
        ax.set_title(f"k-shot vs label-free - {sname.split('_')[1]}", fontsize=10)
        ax.grid(alpha=0.3); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e7_kshot.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--budgets", nargs="*", type=int, default=[25, 100, 500])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    res = {"eps": EPS, "budgets": args.budgets, "repeats": args.repeats, "datasets": {}}
    for d in args.datasets:
        if d == "PER":
            g = load_per()
        else:
            g = load_e6(d)
            if g is None:
                print("skip", d, flush=True)
                continue
        res["datasets"][d] = {"signals": {}}
        for sname in ["zeroshot_birdnet", "zeroshot_perch"]:
            res["datasets"][d]["signals"][sname] = eval_condition(d, sname, g, args.budgets, args.repeats)
    with open(os.path.join(OUT, "e7_kshot.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    make_fig(res, args.budgets)
    # markdown
    L = ["# E7 少标签目标域适配 vs 无标签先验校正（零样本 BirdNET / Perch）", ""]
    for d in DATASETS:
        if d not in res["datasets"]:
            continue
        L.append(f"## {d}（{DS_TITLE[d]}）")
        L.append("")
        L.append("| 信号 | 规则 | 标签数 | macro-F1 | micro-F1 | macro-recall | PR-AUC |")
        L.append("|---|---|---|---|---|---|---|")
        for sname in ["zeroshot_birdnet", "zeroshot_perch"]:
            r = res["datasets"][d]["signals"][sname]
            for name, m in r["label_free"].items():
                L.append(f"| {sname} | {name} | 0 | {m['macro_f1']} | {m['micro_f1']} | {m['macro_recall']} | {m['macro_pr_auc']} |")
            for n in args.budgets:
                for kind in ["tuned", "head"]:
                    m = agg(r["kshot"][str(n)][kind])
                    L.append(f"| {sname} | k-shot {kind} | {n} | {m['macro_f1']['mean']}±{m['macro_f1']['std']} | "
                             f"{m['micro_f1']['mean']}±{m['micro_f1']['std']} | {m['macro_recall']['mean']}±{m['macro_recall']['std']} | "
                             f"{m['macro_pr_auc']['mean']}±{m['macro_pr_auc']['std']} |")
            m = r["in_domain_head"]
            L.append(f"| {sname} | in-domain head (70%) | - | {m['macro_f1']} | {m['micro_f1']} | {m['macro_recall']} | {m['macro_pr_auc']} |")
        L.append("")
    with open(os.path.join(OUT, "e7_kshot.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e7_kshot.json / .md and figure", flush=True)


if __name__ == "__main__":
    main()
