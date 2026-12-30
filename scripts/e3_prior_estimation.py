"""E3: species-prior estimation under shift (BBSE / EM / SAPE / checklist) on two grids.

Author: Fengrui Dong

Grids:
  per : PER focal train (source, 132 classes, single label) -> PER soundscape test (target, 5 s clips, multi-label)
  xcm : BirdSet-XCM Nearctic (source) -> Neotropical (target), 20 shared species, single label
Score signals:
  head_<backbone>      : focal/source-trained MLP head (5-fold cross-fitted source probs, fold-averaged target probs)
  zeroshot_<backbone>  : frozen model sigmoid probabilities (PER: BirdNET / Perch; XCM: BirdNET only)
Methods: source prior, uniform checklist, per-label BBSE, per-label EM, SAPE-BBSE, SAPE-EM (style density-ratio weights).
Metrics: MAE, RMSE, Pearson, Spearman, normalized TV, total mass, prevalence-stratum MAE; ESS / ESS-n / style AUC;
         truncation-eps and target-size ablations; bootstrap stability.
Writes outputs/e3_prior_estimation.json / .md and outputs/figs/fig_prior_estimation.png, fig_style_diagnostics.png.
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from e2b_per_shift import predict, train_mlp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIGS = os.path.join(OUT, "figs")
os.makedirs(FIGS, exist_ok=True)
EPS = 0.01


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def classes():
    txt = open(os.path.join(ROOT, "data", "birdset_classes.py"), encoding="utf-8").read()
    m = re.search(r"^BIRD_NAMES_AMAZON_BASIN\s*=\s*\[", txt, re.M)
    s = m.end()
    e = txt.find("]", s)
    return [x.strip().strip("'\"") for x in txt[s:e].split(",") if x.strip()]


def load_per():
    lm = json.load(open(os.path.join(OUT, "e1b_label_map.json"), encoding="utf-8"))
    K = len(lm["classes"])
    tr = np.load(os.path.join(OUT, "e1b_train_birdnet.npz"), allow_pickle=True)
    m0 = np.array([str(f).endswith("#0") for f in tr["files"]])
    files_s = np.array([str(f)[:-2] for f in tr["files"][m0]])
    Xs_bn, Ys = tr["emb"][m0].astype(np.float32), tr["y"][m0].astype(np.float32)
    trp = np.load(os.path.join(OUT, "e1b_train_perch.npz"), allow_pickle=True)
    files_p = np.array([str(f).split("#")[0] for f in trp["files"]])
    idx = {f: i for i, f in enumerate(files_p)}
    order = np.array([idx[f] for f in files_s])
    Xs_p = trp["emb"][order].astype(np.float32)
    assert np.array_equal(trp["y"][order], Ys)
    te_bn = np.load(os.path.join(OUT, "e1a_test_emb.npz"), allow_pickle=True)
    te_pc = np.load(os.path.join(OUT, "e1b_test_perch.npz"), allow_pickle=True)
    files_t = np.array([str(f) for f in te_bn["files"]])
    idxp = {str(f): i for i, f in enumerate(te_pc["files"])}
    op = np.array([idxp[f] for f in files_t])
    Xt_bn, Xt_p, Yt = te_bn["emb"].astype(np.float32), te_pc["emb"][op].astype(np.float32), te_bn["y"].astype(np.float32)
    assert np.array_equal(te_pc["y"][op], Yt)

    def zs_src(mode):
        parts = sorted(glob.glob(os.path.join(OUT, "e2b_zs_parts", f"zs_{mode}_s*.npz")))
        L, F = [], []
        for p in parts:
            z = np.load(p, allow_pickle=True)
            L.append(z["logits"]); F.append(z["files"])
        L = np.concatenate(L); F = np.array([str(f) for f in np.concatenate(F)])
        o = np.array([{f: i for i, f in enumerate(F)}[f] for f in files_s])
        return np.where(np.isnan(L[o]), 0.0, sigmoid(L[o])).astype(np.float32)

    bn_idx = [(-1 if v is None else int(v)) for v in lm["bn_idx"]]
    Lt_bn = np.full((len(Yt), K), np.nan, dtype=np.float32)
    for k, c in enumerate(bn_idx):
        if c >= 0:
            Lt_bn[:, k] = te_bn["logits"][:, c]
    Lt_p = te_pc["logits"][op].astype(np.float32)
    return {
        "n_source": len(Xs_bn), "n_target": len(Xt_bn), "K": K,
        "groups_s": files_s,
        "signals": {
            "head_birdnet": {"Xs": Xs_bn, "Xt": Xt_bn, "Ps": None, "Pt": None, "kind": "head"},
            "head_perch": {"Xs": Xs_p, "Xt": Xt_p, "Ps": None, "Pt": None, "kind": "head"},
            "zeroshot_birdnet": {"Xs": None, "Xt": None, "Ps": zs_src("birdnet"),
                                 "Pt": np.where(np.isnan(Lt_bn), 0.0, sigmoid(Lt_bn)).astype(np.float32), "kind": "zs"},
            "zeroshot_perch": {"Xs": None, "Xt": None, "Ps": zs_src("perch"),
                               "Pt": np.where(np.isnan(Lt_p), 0.0, sigmoid(Lt_p)).astype(np.float32), "kind": "zs"},
        },
        "Ys": Ys, "Yt": Yt,
    }


def load_xcm():
    z = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species = meta["species"]
    keep = np.isin(z["realm"], ["Nearctic", "Neotropical"])
    y = z["species_idx"][keep]
    realm = z["realm"][keep]
    ids = z["ids"][keep]
    bn, pc, lg = z["bn_emb"][keep], z["pc_emb"][keep], z["bn_logits"][keep]
    src = realm == "Nearctic"
    tgt = realm == "Neotropical"
    Y = np.eye(len(species), dtype=np.float32)[y]
    labs = [l.strip() for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    spdir = meta["spdir"]
    cols = []
    for c in species:
        sci = spdir[c].replace("_", " ").capitalize()
        cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
    L = lg[:, cols].astype(np.float32)
    return {
        "n_source": int(src.sum()), "n_target": int(tgt.sum()), "K": len(species),
        "groups_s": ids[src], "species": species,
        "signals": {
            "head_birdnet": {"Xs": bn[src].astype(np.float32), "Xt": bn[tgt].astype(np.float32), "kind": "head"},
            "head_perch": {"Xs": pc[src].astype(np.float32), "Xt": pc[tgt].astype(np.float32), "kind": "head"},
            "zeroshot_birdnet": {"Ps": sigmoid(L[src]), "Pt": sigmoid(L[tgt]), "kind": "zs"},
        },
        "Ys": Y[src], "Yt": Y[tgt],
    }


def crossfit_probs(Xs, Ys, groups, Xt, seed=0, n_folds=5):
    ug = np.unique(groups)
    perm = np.random.RandomState(seed).permutation(ug)
    fold_of = {g: i % n_folds for i, g in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    oof = np.zeros((len(Xs), Ys.shape[1]), dtype=np.float32)
    Pt = np.zeros((len(Xt), Ys.shape[1]), dtype=np.float32)
    for k in range(n_folds):
        tr, va = f != k, f == k
        model, mu, sd = train_mlp(Xs[tr], Ys[tr], seed=seed * 10 + k)
        oof[va] = predict(model, mu, sd, Xs[va])
        Pt += predict(model, mu, sd, Xt) / n_folds
    return oof, Pt


def style_weights(Xs, Xt, seed=0, n_folds=5):
    X = np.vstack([Xs, Xt]).astype(np.float32)
    d = np.r_[np.zeros(len(Xs), int), np.ones(len(Xt), int)]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    for tr, va in skf.split(X, d):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        pipe.fit(X[tr], d[tr])
        oof[va] = pipe.predict_proba(X[va])[:, 1]
    auc = float(roc_auc_score(d, oof))
    p = np.clip(oof[:len(Xs)], 1e-4, 1 - 1e-4)
    w = (p / (1 - p)) * (len(Xs) / len(Xt))
    w = np.clip(w, 0.05, 20.0)
    w = w / w.mean()
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    return w, auc, ess, ess / len(w)


def bbse(p_s, Y, p_t, eps=EPS, w=None):
    K = Y.shape[1]
    q = np.zeros(K)
    prior = Y.mean(0)
    if w is None:
        w = np.ones(len(Y))
    w = w / w.mean()
    for k in range(K):
        m1 = Y[:, k] > 0.5
        if m1.sum() == 0 or (~m1).sum() == 0:
            q[k] = prior[k]
            continue
        mu1 = float(np.sum(w[m1] * p_s[m1, k]) / np.sum(w[m1]))
        mu0 = float(np.sum(w[~m1] * p_s[~m1, k]) / np.sum(w[~m1]))
        m = float(p_t[:, k].mean())
        d = mu1 - mu0
        q[k] = prior[k] if d < 0.05 else (m - mu0) / d
    return np.clip(q, eps, 1 - eps)


def em_prior(Y, p_t, eps=EPS, iters=120, q_init=None, tol=1e-5):
    """Per-label Saerens EM under label shift (uses the source prior p_s in the posterior ratio)."""
    p_s = np.clip(Y.mean(0), 1e-6, 1 - 1e-6)
    q = (p_s if q_init is None else np.asarray(q_init)).astype(np.float64).copy()
    for _ in range(iters):
        a = (q / p_s)[None, :] * p_t
        b = ((1 - q) / (1 - p_s))[None, :] * (1 - p_t)
        post = a / (a + b + 1e-12)
        q_new = np.clip(post.mean(0), eps, 1 - eps)
        if np.max(np.abs(q_new - q)) < tol:
            q = q_new
            break
        q = q_new
    return q


def metrics(q, qt, eps=1e-12):
    qn = q / max(q.sum(), eps)
    qtn = qt / max(qt.sum(), eps)
    order = np.argsort(qt)
    tert = np.array_split(order, 3)
    return {
        "mae": round(float(np.mean(np.abs(q - qt))), 4),
        "rmse": round(float(np.sqrt(np.mean((q - qt) ** 2))), 4),
        "pearson": round(float(pearsonr(q, qt)[0]), 4) if q.std() > 0 else 0.0,
        "spearman": round(float(spearmanr(q, qt)[0]), 4) if q.std() > 0 else 0.0,
        "tv_norm": round(float(0.5 * np.abs(qn - qtn).sum()), 4),
        "sum_q": round(float(q.sum()), 3),
        "mae_rare": round(float(np.mean(np.abs(q[tert[0]] - qt[tert[0]]))), 4),
        "mae_mid": round(float(np.mean(np.abs(q[tert[1]] - qt[tert[1]]))), 4),
        "mae_common": round(float(np.mean(np.abs(q[tert[2]] - qt[tert[2]]))), 4),
    }


def evaluate_grid(name, g):
    Ys, Yt = g["Ys"], g["Yt"]
    qt = Yt.mean(0)
    p_s = Ys.mean(0)
    K = Ys.shape[1]
    res = {"n_source": int(g["n_source"]), "n_target": int(g["n_target"]), "n_classes": int(K),
           "true_prior_sum": round(float(qt.sum()), 3),
           "prior_tv_source_target": round(float(0.5 * np.abs(qt / qt.sum() - p_s / p_s.sum()).sum()), 4),
           "signals": {}}
    cdir = os.path.join(OUT, "e3_cache")
    os.makedirs(cdir, exist_ok=True)
    for sname, s in g["signals"].items():
        cp = os.path.join(cdir, f"{name}_{sname}.npz")
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=True)
            Ps, Pt, w = z["Ps"], z["Pt"], z["w"]
            auc, ess, ess_ratio = float(z["auc"]), float(z["ess"]), float(z["ess_ratio"])
        else:
            if s["kind"] == "head":
                Ps, Pt = crossfit_probs(s["Xs"], Ys, g["groups_s"], s["Xt"], seed=0)
                emb = (s["Xs"], s["Xt"])
            else:
                Ps, Pt = s["Ps"], s["Pt"]
                emb = g["zs_emb"][sname.split("_", 1)[1]]
            w, auc, ess, ess_ratio = style_weights(emb[0], emb[1])
            np.savez(cp, Ps=Ps, Pt=Pt, w=w, auc=auc, ess=ess, ess_ratio=ess_ratio)
        out = {"style": {"auc": round(auc, 4), "ess": round(ess, 1), "ess_ratio": round(ess_ratio, 3),
                         "fallback_triggered": bool(ess < 30)}}
        q_sb = bbse(Ps, Ys, Pt, w=w)
        methods = {
            "oracle": qt,
            "source_prior": p_s,
            "uniform_checklist": np.full(K, 1.0 / K),
            "bbse": bbse(Ps, Ys, Pt),
            "em": em_prior(Ys, Pt),
            "sape_bbse": q_sb,
            "sape_em": em_prior(Ys, Pt, q_init=q_sb),
        }
        for m, q in methods.items():
            out[m] = metrics(q, qt)
        out["q_true"] = [round(float(v), 5) for v in qt]
        out["q_hat"] = {m: [round(float(v), 5) for v in methods[m]]
                        for m in ["source_prior", "bbse", "em", "sape_bbse", "sape_em"]}
        abl = {}
        for eps in [0.001, 0.01, 0.05]:
            qs = bbse(Ps, Ys, Pt, eps=eps, w=w)
            abl[str(eps)] = {"bbse": metrics(bbse(Ps, Ys, Pt, eps=eps), qt)["mae"],
                             "em": metrics(em_prior(Ys, Pt, eps=eps), qt)["mae"],
                             "sape_bbse": metrics(qs, qt)["mae"],
                             "sape_em": metrics(em_prior(Ys, Pt, eps=eps, q_init=qs), qt)["mae"]}
        out["ablation_eps_mae"] = abl
        abl_n = {}
        rng = np.random.RandomState(0)
        for n in [500, 2000, len(Pt)]:
            idx = rng.choice(len(Pt), size=min(n, len(Pt)), replace=False)
            pt_sub = Pt[idx]
            qs = bbse(Ps, Ys, pt_sub, w=w)
            abl_n[str(n)] = {"bbse": metrics(bbse(Ps, Ys, pt_sub), qt)["mae"],
                             "em": metrics(em_prior(Ys, pt_sub), qt)["mae"],
                             "sape_bbse": metrics(qs, qt)["mae"],
                             "sape_em": metrics(em_prior(Ys, pt_sub, q_init=qs), qt)["mae"]}
        out["ablation_target_n_mae"] = abl_n
        boot = []
        for b in range(10):
            idx = rng.choice(len(Pt), size=len(Pt), replace=True)
            boot.append(em_prior(Ys, Pt[idx]))
        boot = np.stack(boot)
        out["bootstrap_em"] = {"mean_std_over_labels": round(float(boot.std(0).mean()), 4),
                               "mean_pearson": round(float(np.mean([pearsonr(boot[i], qt)[0] for i in range(len(boot))])), 4)}
        res["signals"][sname] = out
        print(f"[{name}/{sname}] style auc {out['style']['auc']} ess_ratio {out['style']['ess_ratio']} | "
              f"MAE src {out['source_prior']['mae']} bbse {out['bbse']['mae']} em {out['em']['mae']} "
              f"sape_bbse {out['sape_bbse']['mae']} sape_em {out['sape_em']['mae']} "
              f"| pearson em {out['em']['pearson']} sape_em {out['sape_em']['pearson']}", flush=True)
    return res


def main():
    per = load_per()
    # embeddings for zero-shot style weights
    per["zs_emb"] = {"birdnet": (per["signals"]["head_birdnet"]["Xs"], per["signals"]["head_birdnet"]["Xt"]),
                     "perch": (per["signals"]["head_perch"]["Xs"], per["signals"]["head_perch"]["Xt"])}
    xcm = load_xcm()
    xcm["zs_emb"] = {"birdnet": (xcm["signals"]["head_birdnet"]["Xs"], xcm["signals"]["head_birdnet"]["Xt"])}
    res = {"alpha": None, "eps_default": EPS,
           "grids": {"per": evaluate_grid("per", per), "xcm": evaluate_grid("xcm", xcm)}}
    with open(os.path.join(OUT, "e3_prior_estimation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    lines = ["# E3 先验估计：BBSE / EM / SAPE / checklist（两格 × 两套分数信号）", ""]
    for gname, gl in [("per", "PER focal→soundscape（132 类，多标签）"), ("xcm", "XCM Nearctic→Neotropical（20 物种，单标签）")]:
        g = res["grids"][gname]
        lines.append(f"## {gname}: {gl}")
        lines.append("")
        lines.append(f"- 源 {g['n_source']} / 目标 {g['n_target']}；目标先验总量 {g['true_prior_sum']}；源-目标先验 TV {g['prior_tv_source_target']}。")
        lines.append("")
        lines.append("| 信号 | 方法 | MAE | Pearson | Spearman | TV(归一) | 估计总量 | 稀有/中/常见 MAE |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for sname, s in g["signals"].items():
            for m in ["source_prior", "uniform_checklist", "bbse", "em", "sape_bbse", "sape_em", "oracle"]:
                if m not in s:
                    continue
                r = s[m]
                lines.append(f"| {sname} | {m} | {r['mae']} | {r['pearson']} | {r['spearman']} | {r['tv_norm']} | {r['sum_q']} | "
                             f"{r['mae_rare']}/{r['mae_mid']}/{r['mae_common']} |")
            st = s["style"]
            lines.append(f"| {sname} | style AUC {st['auc']} / ESS {st['ess']} (ESS/n {st['ess_ratio']}) / fallback {st['fallback_triggered']} | | | | | | |")
        lines.append("")
    with open(os.path.join(OUT, "e3_prior_estimation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # figure: true vs estimated per-label prior on PER (four signals)
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    per = res["grids"]["per"]
    styles = [("source_prior", "#999999", "o"), ("bbse", "#4C72B0", "^"), ("em", "#DD8452", "s"), ("sape_em", "#55A868", "d")]
    for ax, sname in zip(axes.ravel(), ["zeroshot_birdnet", "zeroshot_perch", "head_birdnet", "head_perch"]):
        s = per["signals"][sname]
        qt = np.array(s["q_true"])
        for m, c, mk in styles:
            if m not in s["q_hat"]:
                continue
            ax.scatter(qt, np.array(s["q_hat"][m]), s=12, c=c, marker=mk, alpha=0.7, label=m)
        lim = max(qt.max(), 0.35) * 1.05
        ax.plot([0, lim], [0, lim], "k:", lw=1)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(f"PER {sname} (MAE: em {s['em']['mae']}, sape_em {s.get('sape_em', {}).get('mae')})", fontsize=9)
        ax.set_xlabel("true target prevalence q_k"); ax.set_ylabel("estimated q_k")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_prior_estimation.png"), dpi=150)
    plt.close(fig)

    # figure: style diagnostics (AUC, ESS ratio) and MAE comparison
    labels, aucs, essr, mae_src, mae_em, mae_sape = [], [], [], [], [], []
    for gname in ["per", "xcm"]:
        for sname, s in res["grids"][gname]["signals"].items():
            labels.append(f"{gname}/{sname}")
            aucs.append(s["style"]["auc"] or 0.0)
            essr.append(s["style"]["ess_ratio"] or 0.0)
            mae_src.append(s["source_prior"]["mae"])
            mae_em.append(s["em"]["mae"])
            mae_sape.append(s.get("sape_em", {}).get("mae", np.nan))
    x = np.arange(len(labels)); w = 0.38
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7))
    a1.bar(x - w / 2, aucs, w, label="style AUC", color="#4C72B0")
    a1.bar(x + w / 2, essr, w, label="ESS / n (style weights)", color="#C44E52")
    a1.set_xticks(x); a1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    a1.set_ylim(0, 1.05); a1.legend(fontsize=8); a1.set_title("Style diagnostics (E3)")
    a2.bar(x - w, mae_src, w, label="source prior", color="#999999")
    a2.bar(x, mae_em, w, label="EM", color="#DD8452")
    a2.bar(x + w, mae_sape, w, label="SAPE-EM", color="#55A868")
    a2.set_xticks(x); a2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    a2.set_ylabel("MAE vs oracle prior"); a2.legend(fontsize=8); a2.set_title("Prior estimation error (E3)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_style_diagnostics.png"), dpi=150)
    plt.close(fig)
    print("saved figures", flush=True)


if __name__ == "__main__":
    main()
