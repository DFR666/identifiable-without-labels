"""E2: double-shift diagnosis on XCM pilot (20 species, Nearctic -> Neotropical).

Author: Fengrui Dong

- 2x2 factor design: prior (same / change) x style (same / change)
- prior resampling gradient q_k ~ pi_T(k)^gamma
- methods: split CP (shared LAC), Mondrian (class-conditional) CP, temperature scaling + msp gate, raw msp gate
- exact decomposition of marginal coverage gap into prior term + style term
- Proposition 1 numeric check (fixed acceptance rule, per-class selective risk vs bound)
Writes outputs/e2_shift_diagnosis.json, outputs/e2_shift_diagnosis.md, outputs/figs/fig_*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIGS = os.path.join(OUT, "figs")
os.makedirs(FIGS, exist_ok=True)

ALPHA = 0.10
N_REPEAT = 20
SEED = 0
GAMMAS = [2.0, 1.0, 0.5, 0.0, -0.5, -1.0]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def conformal_quantile(scores, level):
    """Finite-sample split-conformal quantile: ceil((n+1)*level)-th smallest; inf if beyond n."""
    s = np.sort(scores)
    n = len(s)
    k = int(np.ceil((n + 1) * level))
    if k > n:
        return np.inf
    return float(s[k - 1])


def fit_temperature(logp, y):
    def nll(logt):
        t = np.exp(logt)
        z = logp / t
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(np.mean(lse - z[np.arange(len(y)), y]))
    r = minimize_scalar(nll, bounds=(-1.5, 1.5), method="bounded")
    return float(np.exp(r.x))


def main():
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species = meta["species"]
    K = len(species)
    z = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    y = z["species_idx"].astype(int)
    realm = z["realm"]
    src_idx = np.where(realm == "Nearctic")[0]
    tgt_idx = np.where(realm == "Neotropical")[0]
    prior_s = np.bincount(y[src_idx], minlength=K).astype(float) / len(src_idx)
    prior_t = np.bincount(y[tgt_idx], minlength=K).astype(float) / len(tgt_idx)
    tv_pi = float(0.5 * np.abs(prior_t - prior_s).sum())

    # prior gradient family
    grad = []
    for g in GAMMAS:
        q = prior_t ** g if g != 0 else np.ones(K)
        q = q / q.sum()
        grad.append({"gamma": g, "q": q, "tv_vs_source": float(0.5 * np.abs(q - prior_s).sum()),
                     "min_q": float(q.min()), "max_q": float(q.max())})

    res = {
        "alpha": ALPHA, "n_repeat": N_REPEAT, "n_species": K, "species": species,
        "n_source": int(len(src_idx)), "n_target": int(len(tgt_idx)),
        "prior_source": prior_s.round(4).tolist(), "prior_target": prior_t.round(4).tolist(),
        "tv_pi": round(tv_pi, 4),
        "prior_gradient": [{"gamma": d["gamma"], "tv_vs_source": round(d["tv_vs_source"], 4),
                            "min_q": round(d["min_q"], 4), "max_q": round(d["max_q"], 4)} for d in grad],
    }

    backbones = {"birdnet": z["bn_emb"], "perch": z["pc_emb"]}
    for bb, X in backbones.items():
        X = X.astype(np.float64)
        # accumulators: per-class arrays averaged over repeats
        acc = {key: {pool: [] for pool in ["source_test", "target"]} for key in
               ["cov_shared", "cov_mond", "acc_msp", "acc_temp", "risk_msp", "risk_temp", "n"]}
        src_acc, src_risk = [], []
        temp_vals = []
        # accumulators for per-class arrays across repeats
        store = {pool: {key: [] for key in ["cov_shared", "cov_mond", "acc_msp", "acc_temp", "risk_msp", "risk_temp", "recall", "n"]}
                 for pool in ["source_test", "target"]}
        STYLE_ALPHAS = [-2.0, -1.0, 0.0, 1.0, 2.0]
        mu_s = X[src_idx].mean(0)
        mu_t = X[tgt_idx].mean(0)
        style_store = {a: {key: [] for key in ["cov_shared", "cov_mond", "acc_temp", "n"]} for a in STYLE_ALPHAS}
        for r in range(N_REPEAT):
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED + r)
            fit_rel, rest_rel = next(sss1.split(X[src_idx], y[src_idx]))
            fit_idx, rest_idx = src_idx[fit_rel], src_idx[rest_rel]
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED + 1000 + r)
            cal_rel, test_rel = next(sss2.split(X[rest_idx], y[rest_idx]))
            cal_idx, test_idx = rest_idx[cal_rel], rest_idx[test_rel]

            sc = StandardScaler().fit(X[fit_idx])
            clf = LogisticRegression(max_iter=3000, C=1.0)
            clf.fit(sc.transform(X[fit_idx]), y[fit_idx])

            def probs(idx):
                P = clf.predict_proba(sc.transform(X[idx]))
                full = np.zeros((len(idx), K))
                full[:, clf.classes_] = P
                return full

            P_cal, P_test, P_tgt = probs(cal_idx), probs(test_idx), probs(tgt_idx)
            y_cal, y_test, y_tgt = y[cal_idx], y[test_idx], y[tgt_idx]

            # 1) shared LAC CP: score = 1 - p(true class)
            s_cal = 1.0 - P_cal[np.arange(len(y_cal)), y_cal]
            t_shared = conformal_quantile(s_cal, 1 - ALPHA)
            # 2) Mondrian LAC CP per class
            t_mond = np.full(K, np.inf)
            for k in range(K):
                sk = 1.0 - P_cal[y_cal == k, k]
                if len(sk) > 0:
                    t_mond[k] = conformal_quantile(sk, 1 - ALPHA)
            # 3) raw msp gate calibrated to source coverage 1-alpha
            msp_cal = P_cal.max(axis=1)
            t_msp = float(np.quantile(msp_cal, ALPHA))
            # 4) temperature scaling + msp gate
            logp_cal = np.log(np.clip(P_cal, 1e-12, 1.0))
            T = fit_temperature(logp_cal, y_cal)
            temp_vals.append(T)
            Pt_cal = softmax(logp_cal / T)
            t_temp = float(np.quantile(Pt_cal.max(axis=1), ALPHA))

            for pool, P, yy in [("source_test", P_test, y_test), ("target", P_tgt, y_tgt)]:
                pred = P.argmax(axis=1)
                correct = (pred == yy)
                covered_shared = P[np.arange(len(yy)), yy] >= 1.0 - t_shared
                covered_mond = P[np.arange(len(yy)), yy] >= 1.0 - t_mond[yy]
                Pt = softmax(np.log(np.clip(P, 1e-12, 1.0)) / T)
                a_msp = P.max(axis=1) >= t_msp
                a_temp = Pt.max(axis=1) >= t_temp
                for k in range(K):
                    m = yy == k
                    n_k = int(m.sum())
                    store[pool]["n"].append(n_k)
                    if n_k == 0:
                        for key in ["cov_shared", "cov_mond", "acc_msp", "acc_temp", "risk_msp", "risk_temp", "recall"]:
                            store[pool][key].append(np.nan)
                        continue
                    store[pool]["cov_shared"].append(float(covered_shared[m].mean()))
                    store[pool]["cov_mond"].append(float(covered_mond[m].mean()))
                    store[pool]["acc_msp"].append(float(a_msp[m].mean()))
                    store[pool]["acc_temp"].append(float(a_temp[m].mean()))
                    store[pool]["recall"].append(float(correct[m].mean()))
                    mm = m & a_msp
                    store[pool]["risk_msp"].append(float((~correct[mm]).mean()) if mm.sum() > 0 else np.nan)
                    mt = m & a_temp
                    store[pool]["risk_temp"].append(float((~correct[mt]).mean()) if mt.sum() > 0 else np.nan)

            # style gradient: shift target embeddings along the source-target mean difference
            for a in STYLE_ALPHAS:
                Xt = X[tgt_idx] + a * (mu_s - mu_t)
                Pt = clf.predict_proba(sc.transform(Xt))
                full = np.zeros((len(tgt_idx), K))
                full[:, clf.classes_] = Pt
                yy = y_tgt
                covered_shared = full[np.arange(len(yy)), yy] >= 1.0 - t_shared
                covered_mond = full[np.arange(len(yy)), yy] >= 1.0 - t_mond[yy]
                a_temp = softmax(np.log(np.clip(full, 1e-12, 1.0)) / T).max(axis=1) >= t_temp
                for k in range(K):
                    m = yy == k
                    n_k = int(m.sum())
                    style_store[a]["n"].append(n_k)
                    if n_k == 0:
                        for key in ["cov_shared", "cov_mond", "acc_temp"]:
                            style_store[a][key].append(np.nan)
                        continue
                    style_store[a]["cov_shared"].append(float(covered_shared[m].mean()))
                    style_store[a]["cov_mond"].append(float(covered_mond[m].mean()))
                    style_store[a]["acc_temp"].append(float(a_temp[m].mean()))

        # reshape per-class arrays (N_REPEAT, K) and average
        P_cls = {}
        for pool in ["source_test", "target"]:
            P_cls[pool] = {}
            for key in ["cov_shared", "cov_mond", "acc_msp", "acc_temp", "risk_msp", "risk_temp", "recall", "n"]:
                arr = np.array(store[pool][key], dtype=float).reshape(N_REPEAT, K)
                P_cls[pool][key] = np.nanmean(arr, axis=0)
                P_cls[pool][key + "_std"] = np.nanstd(arr, axis=0)

        # style gradient aggregation + style classifier AUC (3-fold logistic on embeddings)
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        style_curve = []
        for a in STYLE_ALPHAS:
            Xt = X[tgt_idx] + a * (mu_s - mu_t)
            Xall = np.vstack([X[src_idx], Xt])
            yall = np.r_[np.zeros(len(src_idx)), np.ones(len(tgt_idx))]
            clf_s = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            prob = cross_val_predict(clf_s, Xall, yall, cv=StratifiedKFold(3, shuffle=True, random_state=0),
                                     method="predict_proba")[:, 1]
            auc = float(roc_auc_score(yall, prob))
            row = {"alpha": a, "style_auc": round(auc, 4)}
            for key in ["cov_shared", "cov_mond", "acc_temp"]:
                arr = np.array(style_store[a][key], dtype=float).reshape(N_REPEAT, K)
                pk = np.nanmean(arr, axis=0)
                ok = ~np.isnan(pk)
                row[key + "_priorT"] = round(float(np.sum(prior_t[ok] * pk[ok]) / prior_t[ok].sum()), 4)
                row[key + "_priorS"] = round(float(np.sum(prior_s[ok] * pk[ok]) / prior_s[ok].sum()), 4)
            style_curve.append(row)

        def marg(pool, key, q):
            v = P_cls[pool][key]
            ok = ~np.isnan(v)
            return float(np.sum(q[ok] * v[ok]) / np.sum(q[ok]))

        def marg_risk(pool, q):
            a = P_cls[pool]["acc_msp"]
            r = P_cls[pool]["risk_msp"]
            ok = (~np.isnan(a)) & (~np.isnan(r))
            num = np.sum(q[ok] * a[ok] * r[ok])
            den = np.sum(q[ok] * a[ok])
            return float(num / den) if den > 0 else None

        # ---- 2x2 cells for each method ----
        def cell(q, pool, key):
            return round(marg(pool, key, q), 4)

        cells = {}
        for key in ["cov_shared", "cov_mond", "acc_msp", "acc_temp"]:
            cells[key] = {
                "same_prior_same_style": cell(prior_s, "source_test", key),
                "change_prior_same_style": cell(prior_t, "source_test", key),
                "same_prior_change_style": cell(prior_s, "target", key),
                "change_prior_change_style": cell(prior_t, "target", key),
            }
        # gaps vs nominal (1-alpha) for coverage; for gates vs 1-alpha auto-report
        gap_cells = {}
        for key in cells:
            gap_cells[key] = {kk: round(1 - ALPHA - v, 4) for kk, v in cells[key].items()}

        # ---- exact decomposition of marginal coverage change (target q_T vs source p) ----
        decomp = {}
        for key in ["cov_shared", "cov_mond"]:
            cs = P_cls["source_test"][key]
            ct = P_cls["target"][key]
            ok = ~np.isnan(cs) & ~np.isnan(ct)
            cs0, ct0 = cs[ok], ct[ok]
            ps, pt = prior_s[ok], prior_t[ok]
            ps = ps / ps.sum()
            pt = pt / pt.sum()
            total = float(np.sum(pt * ct0) - np.sum(ps * cs0))
            prior_term = float(np.sum((pt - ps) * cs0))
            style_term = float(np.sum(pt * (ct0 - cs0)))
            decomp[key] = {"total_change": round(total, 4), "prior_term": round(prior_term, 4),
                           "style_term": round(style_term, 4),
                           "source_marginal": round(float(np.sum(ps * cs0)), 4),
                           "target_marginal": round(float(np.sum(pt * ct0)), 4)}

        # ---- prior gradient curves ----
        grad_curves = []
        for d in grad:
            q = d["q"]
            row = {"gamma": d["gamma"], "tv_vs_source": round(d["tv_vs_source"], 4),
                   "min_q": round(d["min_q"], 4)}
            for key in ["cov_shared", "cov_mond", "acc_msp", "acc_temp"]:
                row[key + "_style_same"] = round(marg("source_test", key, q), 4)
                row[key + "_style_change"] = round(marg("target", key, q), 4)
                row[key + "_gap_style_change"] = round(1 - ALPHA - marg("target", key, q), 4)
            row["risk_msp_style_same"] = None if marg_risk("source_test", q) is None else round(marg_risk("source_test", q), 4)
            row["risk_msp_style_change"] = None if marg_risk("target", q) is None else round(marg_risk("target", q), 4)
            grad_curves.append(row)

        # ---- per-class coverage/risk on target and source test ----
        per_class = {}
        for k in range(K):
            per_class[species[k]] = {
                "n_source": int(round(P_cls["source_test"]["n"][k])),
                "n_target": int(round(P_cls["target"]["n"][k])),
                "cov_shared_source": round(float(P_cls["source_test"]["cov_shared"][k]), 4),
                "cov_shared_target": round(float(P_cls["target"]["cov_shared"][k]), 4),
                "cov_mond_source": round(float(P_cls["source_test"]["cov_mond"][k]), 4),
                "cov_mond_target": round(float(P_cls["target"]["cov_mond"][k]), 4),
                "risk_msp_source": None if np.isnan(P_cls["source_test"]["risk_msp"][k]) else round(float(P_cls["source_test"]["risk_msp"][k]), 4),
                "risk_msp_target": None if np.isnan(P_cls["target"]["risk_msp"][k]) else round(float(P_cls["target"]["risk_msp"][k]), 4),
                "recall_source": round(float(P_cls["source_test"]["recall"][k]), 4),
                "recall_target": round(float(P_cls["target"]["recall"][k]), 4),
            }
        ranges = {}
        for key in ["cov_shared", "cov_mond"]:
            for pool in ["source_test", "target"]:
                v = P_cls[pool][key]
                ranges[f"{key}_{pool}"] = {"min": round(float(np.nanmin(v)), 4), "max": round(float(np.nanmax(v)), 4),
                                            "range": round(float(np.nanmax(v) - np.nanmin(v)), 4)}
        # noise floor of the per-class range under equal true coverage 0.90 (binomial with observed n_k)
        rng = np.random.default_rng(SEED)
        noise_floor = {}
        for pool in ["source_test", "target"]:
            nk = np.round(P_cls[pool]["n"]).astype(int)
            sims = []
            for _ in range(2000):
                draws = rng.binomial(nk, 1 - ALPHA) / nk
                sims.append(draws.max() - draws.min())
            noise_floor[pool] = {"mean_range_under_null": round(float(np.mean(sims)), 4),
                                 "q95_range_under_null": round(float(np.quantile(sims, 0.95)), 4)}

        # H1 check: per-class recall drop vs prior ratio
        rec_s = P_cls["source_test"]["recall"]
        rec_t = P_cls["target"]["recall"]
        ratio = prior_t / np.maximum(prior_s, 1e-9)
        from scipy.stats import spearmanr
        okr = ~np.isnan(rec_s) & ~np.isnan(rec_t)
        h1 = {
            "macro_recall_source": round(float(np.nanmean(rec_s)), 4),
            "macro_recall_target": round(float(np.nanmean(rec_t)), 4),
            "spearman_recall_drop_vs_prior_ratio": round(float(spearmanr(rec_t[okr] - rec_s[okr], ratio[okr]).correlation), 3),
            "spearman_recall_target_vs_prior_ratio": round(float(spearmanr(rec_t[okr], ratio[okr]).correlation), 3),
            "spearman_recall_target_vs_inv_piT": round(float(spearmanr(rec_t[okr], 1.0 / prior_t[okr]).correlation), 3),
        }

        # ---- Prop 1 numeric check (fixed rule = msp gate calibrated on source) ----
        # R^S_k on source test, R^T_k on target (per-class selective FNR among accepted)
        rs = P_cls["source_test"]["risk_msp"]
        rt = P_cls["target"]["risk_msp"]
        acc_t = P_cls["target"]["acc_msp"]
        p_abstain_t = float(1.0 - np.sum(prior_t * np.nan_to_num(acc_t)))
        bound = []
        for k in range(K):
            denom = prior_t[k] - p_abstain_t
            b = float(2 * tv_pi / denom) if denom > 0 else None
            diff = None if (np.isnan(rs[k]) or np.isnan(rt[k])) else float(abs(rt[k] - rs[k]))
            bound.append({
                "species": species[k], "pi_T": round(float(prior_t[k]), 4),
                "R_source": None if np.isnan(rs[k]) else round(float(rs[k]), 4),
                "R_target": None if np.isnan(rt[k]) else round(float(rt[k]), 4),
                "abs_diff": None if diff is None else round(diff, 4),
                "denominator_piT_minus_abstain": round(float(denom), 4),
                "bound": None if b is None else round(b, 4),
                "holds": None if (b is None or diff is None) else bool(diff <= b),
                "diff_over_bound": None if (b is None or diff is None or b == 0) else round(diff / b, 4),
            })
        valid = [b for b in bound if b["bound"] is not None and b["abs_diff"] is not None]
        prop1 = {
            "tv_pi": round(tv_pi, 4),
            "p_abstain_target": round(p_abstain_t, 4),
            "n_classes": K,
            "n_bound_defined": len(valid),
            "n_bound_vacuous": int(sum(1 for b in bound if b["bound"] is None)),
            "max_abs_diff": round(float(max(b["abs_diff"] for b in bound if b["abs_diff"] is not None)), 4),
            "mean_abs_diff": round(float(np.mean([b["abs_diff"] for b in bound if b["abs_diff"] is not None])), 4),
            "all_defined_hold": bool(all(b["holds"] for b in valid)) if valid else None,
            "per_class": bound,
        }

        res[bb] = {
            "temp_mean": round(float(np.mean(temp_vals)), 4),
            "cells": cells, "gap_vs_nominal": gap_cells,
            "decomposition": decomp,
            "gradient": grad_curves,
            "per_class": per_class,
            "per_class_ranges": ranges,
            "per_class_range_noise_floor": noise_floor,
            "h1_recall": h1,
            "style_gradient": style_curve,
            "prop1": prop1,
        }
        print(f"[{bb}] done. shared cov (变,变)={cells['cov_shared']['change_prior_change_style']}, "
              f"mond (变,变)={cells['cov_mond']['change_prior_change_style']}, "
              f"msp acc (变,变)={cells['acc_msp']['change_prior_change_style']}, T={np.mean(temp_vals):.3f}",
              flush=True)

    with open(os.path.join(OUT, "e2_shift_diagnosis.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    # ---------------- figures ----------------
    # fig_shift_decomposition
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, bb in zip(axes, ["birdnet", "perch"]):
        d = res[bb]["decomposition"]
        keys = ["cov_shared", "cov_mond"]
        x = np.arange(len(keys))
        prior_t = [d[k]["prior_term"] * 100 for k in keys]
        style_t = [d[k]["style_term"] * 100 for k in keys]
        ax.bar(x - 0.18, prior_t, width=0.36, label="prior term", color="#4C72B0")
        ax.bar(x + 0.18, style_t, width=0.36, label="style term", color="#DD8452")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(["shared LAC CP", "Mondrian CP"])
        ax.set_ylabel("coverage change (pp)")
        ax.set_title(f"{bb}: marginal coverage change (target vs source)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_shift_decomposition.png"), dpi=150)
    plt.close(fig)

    # fig_coverage_collapse
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, bb in zip(axes, ["birdnet", "perch"]):
        g = res[bb]["gradient"]
        tv = [row["tv_vs_source"] for row in g]
        ax.plot(tv, [row["cov_shared_style_same"] for row in g], "o-", label="shared CP, style same", color="#4C72B0")
        ax.plot(tv, [row["cov_shared_style_change"] for row in g], "o--", label="shared CP, style change", color="#4C72B0", alpha=0.6)
        ax.plot(tv, [row["cov_mond_style_change"] for row in g], "s-", label="Mondrian CP, style change", color="#DD8452")
        ax.plot(tv, [row["acc_temp_style_change"] for row in g], "^-", label="temp+msp gate, style change", color="#55A868")
        ax.axhline(1 - ALPHA, color="k", ls=":", lw=1, label="nominal 1-alpha")
        ax.set_xlabel("TV(q, pi_S)")
        ax.set_ylabel("coverage / auto-report fraction")
        ax.set_title(f"{bb}: coverage vs prior shift")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_coverage_collapse.png"), dpi=150)
    plt.close(fig)

    # fig_bias_bound
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, bb in zip(axes, ["birdnet", "perch"]):
        p1 = res[bb]["prop1"]
        pis = np.array([b["pi_T"] for b in p1["per_class"]])
        diffs = np.array([b["abs_diff"] if b["abs_diff"] is not None else np.nan for b in p1["per_class"]])
        bnd = np.array([b["bound"] if b["bound"] is not None else np.nan for b in p1["per_class"]])
        order = np.argsort(pis)
        ax.plot(pis[order], diffs[order], "o", label="|R_T - R_S| (per class)", color="#4C72B0")
        ax.plot(pis[order], bnd[order], "s--", label="bound 2TV/(pi_T(k)-P(abstain))", color="#C44E52", alpha=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("pi_T(k)")
        ax.set_ylabel("value")
        ax.set_title(f"{bb}: Prop 1 check (rule = msp gate)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_bias_bound.png"), dpi=150)
    plt.close(fig)

    # fig_style_gradient
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, bb in zip(axes, ["birdnet", "perch"]):
        sg = res[bb]["style_gradient"]
        auc = [row["style_auc"] for row in sg]
        ax.plot(auc, [row["cov_shared_priorT"] for row in sg], "o-", label="shared CP coverage", color="#4C72B0")
        ax.plot(auc, [row["cov_mond_priorT"] for row in sg], "s-", label="Mondrian CP coverage", color="#DD8452")
        ax.plot(auc, [row["acc_temp_priorT"] for row in sg], "^-", label="temp+msp auto-report", color="#55A868")
        ax.axhline(1 - ALPHA, color="k", ls=":", lw=1)
        ax.set_xlabel("style classifier AUC (source vs shifted target)")
        ax.set_ylabel("coverage / auto-report fraction")
        ax.set_title(f"{bb}: style gradient")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_style_gradient.png"), dpi=150)
    plt.close(fig)

    # ---------------- markdown ----------------
    lines = ["# E2 双重偏移分解与失效诊断（BirdSet-XCM pilot，Nearctic → Neotropical）", "",
             f"- 物种 {K}，源域 Nearctic {res['n_source']} 条，目标域 Neotropical {res['n_target']} 条；"
             f"TV(π_T, π_S) = {res['tv_pi']}；α = {ALPHA}，重复 {N_REPEAT} 次分层划分（头 50% / 校准 25% / 源测试 25%）。",
             "- 2×2 格子：(同,同)=源测试+π_S；(变,同)=源测试+π_T；(同,变)=目标+π_S；(变,变)=目标+π_T。",
             "- 覆盖/自动上报的“名义值”= 1−α = 0.90。", ""]
    for bb in ["birdnet", "perch"]:
        r = res[bb]
        lines.append(f"## {bb}（温度 T 均值 {r['temp_mean']}）")
        lines.append("")
        lines.append("| 方法 | (同,同) | (变,同) | (同,变) | (变,变) | 缺口(变,变) |")
        lines.append("|---|---|---|---|---|---|")
        for key, name in [("cov_shared", "共享 LAC CP 覆盖"), ("cov_mond", "Mondrian CP 覆盖"),
                          ("acc_msp", "msp 门控自动上报"), ("acc_temp", "温度+msp 门控自动上报")]:
            c = r["cells"][key]
            g = r["gap_vs_nominal"][key]["change_prior_change_style"]
            lines.append(f"| {name} | {c['same_prior_same_style']} | {c['change_prior_same_style']} | "
                         f"{c['same_prior_change_style']} | {c['change_prior_change_style']} | {g} |")
        lines.append("")
        d = r["decomposition"]
        lines.append(f"- 分解（目标 π_T/目标风格 vs 源）：shared CP 总变化 {d['cov_shared']['total_change']} = "
                     f"先验项 {d['cov_shared']['prior_term']} + 风格项 {d['cov_shared']['style_term']}；"
                     f"Mondrian CP 总变化 {d['cov_mond']['total_change']} = 先验项 {d['cov_mond']['prior_term']} + 风格项 {d['cov_mond']['style_term']}。")
        rg = r["per_class_ranges"]
        lines.append(f"- 按类覆盖极差：shared CP 源 {rg['cov_shared_source_test']['range']} / 目标 {rg['cov_shared_target']['range']}；"
                     f"Mondrian CP 源 {rg['cov_mond_source_test']['range']} / 目标 {rg['cov_mond_target']['range']}。")
        p1 = r["prop1"]
        lines.append(f"- Prop 1：P_T(abstain)={p1['p_abstain_target']}，界有定义 {p1['n_bound_defined']}/{p1['n_classes']} 类，"
                     f"空泛（分母≤0）{p1['n_bound_vacuous']} 类；|R_T−R_S| 均值 {p1['mean_abs_diff']}、最大 {p1['max_abs_diff']}；"
                     f"有定义类上界全部成立：{p1['all_defined_hold']}。")
        nf = r["per_class_range_noise_floor"]
        lines.append(f"- 按类极差的噪声底（真实覆盖全为 0.90 的二项抽样，2000 次）：源 {nf['source_test']['mean_range_under_null']}"
                     f"（95% 分位 {nf['source_test']['q95_range_under_null']}），目标 {nf['target']['mean_range_under_null']}"
                     f"（95% 分位 {nf['target']['q95_range_under_null']}）。")
        h1 = r["h1_recall"]
        lines.append(f"- H1：macro recall 源 {h1['macro_recall_source']} → 目标 {h1['macro_recall_target']}；"
                     f"目标 recall 与先验比 Spearman {h1['spearman_recall_target_vs_prior_ratio']}、与 1/π_T {h1['spearman_recall_target_vs_inv_piT']}。")
        sg = r["style_gradient"]
        lines.append("- 风格梯度（目标嵌入沿源-目标均值差平移 α(μ_S−μ_T)，α>0 减小风格差，α<0 放大）：")
        lines.append("")
        lines.append("| α | 风格 AUC | shared CP 覆盖(π_T) | Mondrian CP 覆盖(π_T) | 温度+msp 自动上报(π_T) |")
        lines.append("|---|---|---|---|---|")
        for row in sg:
            lines.append(f"| {row['alpha']} | {row['style_auc']} | {row['cov_shared_priorT']} | "
                         f"{row['cov_mond_priorT']} | {row['acc_temp_priorT']} |")
        lines.append("")
    with open(os.path.join(OUT, "e2_shift_diagnosis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
