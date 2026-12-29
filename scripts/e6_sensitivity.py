"""E6 sensitivity: include unlabelled soundscape clips (no species recorded) in the target domain.

Author: Fengrui Dong

Target = all 5 s test clips of a soundscape dataset (labelled clips + unlabelled clips with an
all-zero label vector); the zero-shot scores of unlabelled clips are produced by
`e6_scores.py <DS> test <mode> --unlabeled-only`. Prior estimation, prior-aware screening and
triage are re-evaluated on this full-clip target; the true prevalence is (#positive labels)/(#clips).
Writes outputs/e6_sensitivity.json / .md.
"""
import argparse
import glob
import json
import os

import numpy as np

from e6_route1 import (DATASETS, OUT, EPS, bbse, em_prior, logit, sigmoid, prior_metrics,
                       screen_metrics, tune_thresholds, pmt_thresholds, triage_curve, sigmoid0,
                       load_lm, load_per)

SCORES = os.path.join(OUT, "e6_scores")
BUDGETS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_parts(ds, tag, mode):
    parts = sorted(glob.glob(os.path.join(SCORES, f"{ds}_{tag}_{mode}_s*_c*.npz")))
    if not parts:
        return None
    L, F, Y = [], [], []
    for p in parts:
        z = np.load(p, allow_pickle=True)
        L.append(z["logits"])
        Y.append(z["y"])
        F.extend(str(f) for f in z["files"])
    return F, np.concatenate(L), np.concatenate(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    args = ap.parse_args()
    res = {"eps": EPS, "budgets": BUDGETS, "datasets": {}}
    per = None
    for ds in args.datasets:
        lm = load_lm(ds)
        K = len(lm["classes"])
        out_ds = {"K": K, "signals": {}}
        for sname, mode in [("zeroshot_birdnet", "birdnet"), ("zeroshot_perch", "perch")]:
            key = "bn_idx" if mode == "birdnet" else "pc_idx"
            idx = [(-1 if v is None else int(v)) for v in lm[key]]
            mask = np.array([c >= 0 for c in idx], bool)
            un = load_parts(ds, "unlab", mode)
            if un is None:
                print("skip", ds, mode, "(missing unlabelled scores)", flush=True)
                continue
            if ds == "PER":
                if per is None:
                    per = load_per()
                g = per
                Ps = g["signals"][sname]["Ps"][:, mask].astype(np.float64)
                Pt_lab = g["signals"][sname]["Pt"][:, mask].astype(np.float64)
                Ys = g["Ys"][:, mask].astype(np.float64)
                Yt_lab = g["Yt"][:, mask].astype(np.float64)
                n_lab = len(Pt_lab)
            else:
                tr = load_parts(ds, "train", mode)
                te = load_parts(ds, "test", mode)
                if tr is None or te is None:
                    print("skip", ds, mode, "(missing train/test scores)", flush=True)
                    continue
                Ps = sigmoid0(tr[1])[:, mask].astype(np.float64)
                Pt_lab = sigmoid0(te[1])[:, mask].astype(np.float64)
                Ys = tr[2][:, mask].astype(np.float64)
                Yt_lab = te[2][:, mask].astype(np.float64)
                n_lab = len(Pt_lab)
            assert un[1].shape[1] == K, (un[1].shape, K)
            Pt_un = sigmoid0(un[1])[:, mask].astype(np.float64)
            Yt_un = un[2][:, mask].astype(np.float64)
            Pt = np.vstack([Pt_lab, Pt_un])
            Yt = np.vstack([Yt_lab, Yt_un])
            ps = Ys.mean(0)
            qt = Yt.mean(0)
            q_bbse = bbse(Ps, Ys, Pt)
            q_em = em_prior(Ys, Pt)
            priors = {"source_prior": ps, "uniform_checklist": np.full(len(ps), 1.0 / len(ps)),
                      "bbse": q_bbse, "em": q_em}
            rec = {
                "n_source": int(len(Ps)), "n_target_all": int(len(Pt)),
                "n_target_labelled": int(n_lab), "n_target_unlabelled": int(len(Pt_un)),
                "labelled_fraction": round(float(n_lab / len(Pt)), 3),
                "true_prior_sum": round(float(qt.sum()), 3),
                "prior_tv_source_target": round(float(0.5 * np.abs(qt / qt.sum() - ps / ps.sum()).sum()), 4),
            }
            for m, q in priors.items():
                rec[m] = prior_metrics(q, qt)
            rec["q_true"] = [round(float(v), 5) for v in qt]
            rec["q_hat"] = {m: [round(float(v), 5) for v in priors[m]] for m in ["source_prior", "bbse", "em"]}
            rec["richness_true"] = int((qt > 0).sum())
            rec["richness_bbse_0.005"] = int((q_bbse > 0.005).sum())

            def correct(P, q):
                return sigmoid(logit(P) + (logit(q) - logit(ps))[None, :])

            Pc = correct(Pt, q_bbse)
            one = np.ones(mask.sum(), bool)
            rules = {
                "raw_0.5": (Pt, np.full(mask.sum(), 0.5)),
                "source_tuned": (Pt, tune_thresholds(Ps, Ys)),
                "prior_corrected_0.5": (Pc, np.full(mask.sum(), 0.5)),
                "pmt_bbse": (Pt, pmt_thresholds(Pt, q_bbse)),
                "pmt_oracle": (Pt, pmt_thresholds(Pt, qt)),
                "oracle_target_tuned": (Pt, tune_thresholds(Pt, Yt)),
            }
            rec["rules"] = {r: screen_metrics(P, Yt, t, one) for r, (P, t) in rules.items()}
            rec["triage_prior_corrected"] = triage_curve(Pc, Yt, one, BUDGETS)
            out_ds["signals"][sname] = rec
            print(f"[{ds}/{sname}] all n={len(Pt)} (lab {n_lab} + unlab {len(Pt_un)}) | "
                  f"true sum {rec['true_prior_sum']} | src r {rec['source_prior']['pearson']} TV {rec['source_prior']['tv_norm']} "
                  f"| bbse r {rec['bbse']['pearson']} TV {rec['bbse']['tv_norm']} MAE {rec['bbse']['mae']} sum {rec['bbse']['sum_q']} "
                  f"| raw mF1 {rec['rules']['raw_0.5']['macro_f1']} pc {rec['rules']['prior_corrected_0.5']['macro_f1']} "
                  f"pmt {rec['rules']['pmt_bbse']['macro_f1']} oracle {rec['rules']['oracle_target_tuned']['macro_f1']}", flush=True)
        if out_ds["signals"]:
            res["datasets"][ds] = out_ds
    with open(os.path.join(OUT, "e6_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    # markdown
    L = ["# E6 敏感性分析：目标 = 全部声景片段（有标签 + 未标注片段）", ""]
    L.append("| 数据集 | 信号 | 目标片段（有标签/未标注） | 真值先验总量 | 源先验 r / TV | BBSE r / ρ / TV / MAE / 总量 | raw mF1 | 先验校正 mF1 | PMT-BBSE mF1 | oracle mF1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for d in DATASETS:
        if d not in res["datasets"]:
            continue
        for sname in ["zeroshot_birdnet", "zeroshot_perch"]:
            if sname not in res["datasets"][d]["signals"]:
                continue
            x = res["datasets"][d]["signals"][sname]
            L.append(f"| {d} | {sname.split('_')[1]} | {x['n_target_all']}（{x['n_target_labelled']}/{x['n_target_unlabelled']}） | "
                     f"{x['true_prior_sum']} | {x['source_prior']['pearson']} / {x['source_prior']['tv_norm']} | "
                     f"{x['bbse']['pearson']} / {x['bbse']['spearman']} / {x['bbse']['tv_norm']} / {x['bbse']['mae']} / {x['bbse']['sum_q']} | "
                     f"{x['rules']['raw_0.5']['macro_f1']} | {x['rules']['prior_corrected_0.5']['macro_f1']} | "
                     f"{x['rules']['pmt_bbse']['macro_f1']} | {x['rules']['oracle_target_tuned']['macro_f1']} |")
    L.append("")
    with open(os.path.join(OUT, "e6_sensitivity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e6_sensitivity.json / .md", flush=True)


if __name__ == "__main__":
    main()
