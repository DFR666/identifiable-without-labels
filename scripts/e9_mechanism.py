"""E9 (items 9-10): label-free baselines, mass-overestimation mechanism and light corrections.

Author: Fengrui Dong

Part A  prior-estimation baselines: source prior, uniform, BBSE, EM, naive mean score, argmax frequency,
        clip-softmax mean, top-3 frequency; screening baselines: top-1, top-m (m from BBSE mass or source mass).
Part B  mechanism: source vs target class-conditional score means (mu1, mu0), multi-label dilution,
        oracle-confusion BBSE, first-order bias decomposition.
Part C  corrections: iterative reweighted BBSE (IR-BBSE, target-side self-consistent mu1/mu0),
        background-subtracted BBSE (BS-BBSE, using unlabelled/absence clips as target negatives).
Writes outputs/e9_mechanism.json / .md.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score

from e9_common import OUT, DS, load_logits, sigmoid, _e6_parts
from e6_route1 import bbse, em_prior, logit, prior_metrics, pmt_thresholds, screen_metrics

EPS = 0.01


def clip_softmax_mean(P):
    """mean over clips of within-clip softmax probability of P (P already probabilities)."""
    L = np.log(np.clip(P, 1e-12, 1.0))
    Z = L - L.max(1, keepdims=True)
    E = np.exp(Z)
    S = E / E.sum(1, keepdims=True)
    return S.mean(0)


def argmax_freq(P):
    idx = P.argmax(1)
    return np.bincount(idx, minlength=P.shape[1]) / len(P)


def topk_freq(P, k):
    order = np.argsort(-P, axis=1)[:, :k]
    out = np.zeros(P.shape[1])
    for j in range(k):
        np.add.at(out, order[:, j], 1)
    return out / len(P)


def eval_prior(q, qt):
    return prior_metrics(np.clip(q, EPS, 1 - EPS), qt)


def eval_rules(P, Y, q, ps, mask):
    one = np.ones(P.shape[1], bool)
    K = P.shape[1]
    m_bbse = int(round(float(np.clip(q, EPS, 1 - EPS).sum())))
    m_src = int(round(float(ps.sum())))
    rules = {
        "raw_0.5": (P, np.full(K, 0.5)),
        "prior_corrected_0.5": (sigmoid(logit(P) + (logit(np.clip(q, EPS, 1 - EPS)) - logit(np.clip(ps, 1e-4, 1 - 1e-4)))[None, :]), np.full(K, 0.5)),
        "pmt_bbse": (P, pmt_thresholds(P, np.clip(q, EPS, 1 - EPS))),
    }
    out = {r: screen_metrics(Pa, Y, t, one) for r, (Pa, t) in rules.items()}
    # top-m rules
    for name, m in [("top1", 1), ("top_m_bbse", max(m_bbse, 1)), ("top_m_source", max(m_src, 1))]:
        order = np.argsort(-P, axis=1)[:, :min(m, K)]
        pred = np.zeros_like(P, dtype=int)
        rows = np.repeat(np.arange(len(P)), order.shape[1])
        pred[rows, order.ravel()] = 1
        Yb = (Y > 0.5).astype(int)
        out[name] = {"macro_f1": round(float(f1_score(Yb, pred, average="macro", zero_division=0)), 4),
                     "micro_f1": round(float(f1_score(Yb, pred, average="micro", zero_division=0)), 4),
                     "pred_labels_per_clip": round(float(pred.sum(1).mean()), 3)}
    return out


def ir_bbse(Ps, Ys, Pt, iters=25, eps=EPS):
    """Iterative reweighted BBSE: target-side self-consistent re-estimation of mu1/mu0 from soft posteriors."""
    K = Ys.shape[1]
    prior = Ys.mean(0)
    q = bbse(Ps, Ys, Pt).astype(np.float64)
    for _ in range(iters):
        qc = np.clip(q, eps, 1 - eps)
        num = qc[None, :] * Pt
        den = num + (1 - qc)[None, :] * (1 - Pt) + 1e-12
        w = num / den  # posterior presence probability
        q_new = np.zeros(K)
        for k in range(K):
            wk = w[:, k]
            m = Pt[:, k].mean()
            if wk.sum() < 1e-6 or (1 - wk).sum() < 1e-6:
                q_new[k] = prior[k]
                continue
            mu1 = float((wk * Pt[:, k]).sum() / wk.sum())
            mu0 = float(((1 - wk) * Pt[:, k]).sum() / (1 - wk).sum())
            d = mu1 - mu0
            q_new[k] = prior[k] if d < 0.05 else (m - mu0) / d
        q_new = np.clip(q_new, eps, 1 - eps)
        if np.max(np.abs(q_new - q)) < 1e-6:
            q = q_new
            break
        q = q_new
    return q


def main():
    res = {"partA_baselines": {}, "partB_mechanism": {}, "partC_corrections": {}}
    for ds in DS:
        res["partA_baselines"][ds] = {}
        res["partC_corrections"][ds] = {}
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode)
            mask = d["mask"]
            Ps = sigmoid(d["Ls"][:, mask]).astype(np.float64)
            Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, Ps)
            Lt = d["Lt"][:, mask]
            Pt = np.where(np.isnan(Lt), 0.0, sigmoid(Lt)).astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64)
            Yt = d["Yt"][:, mask].astype(np.float64)
            ps, qt = Ys.mean(0), Yt.mean(0)
            q_bbse = bbse(Ps, Ys, Pt)
            q_em = em_prior(Ys, Pt)
            priors = {
                "source_prior": ps,
                "uniform": np.full(len(ps), 1.0 / len(ps)),
                "naive_mean_score": Pt.mean(0),
                "argmax_freq": argmax_freq(Pt),
                "clip_softmax_mean": clip_softmax_mean(Pt),
                "top3_freq": topk_freq(Pt, 3),
                "bbse": q_bbse,
                "em": q_em,
            }
            partA = {"K": int(mask.sum()), "n_target": int(len(Pt)), "true_mass": round(float(qt.sum()), 3),
                     "priors": {m: eval_prior(q, qt) for m, q in priors.items()},
                     "screening": eval_rules(Pt, Yt, q_bbse, ps, mask)}
            res["partA_baselines"][ds][mode] = partA

            # corrections
            q_ir = ir_bbse(Ps, Ys, Pt)
            corr = {"bbse": {"prior": eval_prior(q_bbse, qt), "screening": partA["screening"]},
                    "ir_bbse": {"prior": eval_prior(q_ir, qt), "screening": eval_rules(Pt, Yt, q_ir, ps, mask)}}
            # background-subtracted BBSE on full-clip target (requires unlabelled clips)
            if ds == "PER" or True:
                try:
                    _, Lu, Yu = _e6_parts(ds, "unlab", mode)
                    Lu_m = Lu[:, mask]
                    Pt_u = np.where(np.isnan(Lu_m), 0.0, sigmoid(Lu_m)).astype(np.float64)
                    Yt_u = Yu[:, mask].astype(np.float64)
                    Pt_all = np.vstack([Pt, Pt_u])
                    Yt_all = np.vstack([Yt, Yt_u])
                    qt_all = Yt_all.mean(0)
                    q_bbse_all = bbse(Ps, Ys, Pt_all)
                    # BS-BBSE: mu0 from unlabelled target clips; mu1 from source positives; m from all target
                    mu1 = np.array([Ps[Ys[:, k] > 0.5, k].mean() if (Ys[:, k] > 0.5).sum() > 0 else 0.0 for k in range(Ps.shape[1])])
                    mu0_t = Pt_u.mean(0)
                    m_all = Pt_all.mean(0)
                    d_sep = mu1 - mu0_t
                    q_bs = np.where(d_sep < 0.05, ps, (m_all - mu0_t) / np.maximum(d_sep, 1e-6))
                    q_bs = np.clip(q_bs, EPS, 1 - EPS)
                    corr["full_clip"] = {
                        "n_all": int(len(Pt_all)), "true_mass": round(float(qt_all.sum()), 3),
                        "bbse": {"prior": eval_prior(q_bbse_all, qt_all),
                                 "screening": eval_rules(Pt_all, Yt_all, q_bbse_all, ps, mask)},
                        "bs_bbse": {"prior": eval_prior(q_bs, qt_all),
                                    "screening": eval_rules(Pt_all, Yt_all, q_bs, ps, mask)},
                    }
                except Exception as e:  # unlabelled parts missing
                    corr["full_clip"] = {"error": str(e)}
            res["partC_corrections"][ds][mode] = corr
            print(f"[{ds}/{mode}] A: r bbse {partA['priors']['bbse']['pearson']} naive {partA['priors']['naive_mean_score']['pearson']} "
                  f"em {partA['priors']['em']['pearson']} softmax {partA['priors']['clip_softmax_mean']['pearson']} | "
                  f"C: ir r {corr['ir_bbse']['prior']['pearson']} mass {corr['ir_bbse']['prior']['sum_q']} vs bbse {partA['priors']['bbse']['sum_q']} "
                  f"(true {partA['true_mass']})", flush=True)

        # Part B mechanism on BirdNET
        d = load_logits(ds, "birdnet")
        mask = d["mask"]
        Ps = np.where(np.isnan(d["Ls"][:, mask]), 0.0, sigmoid(d["Ls"][:, mask])).astype(np.float64)
        Pt = np.where(np.isnan(d["Lt"][:, mask]), 0.0, sigmoid(d["Lt"][:, mask])).astype(np.float64)
        Ys = d["Ys"][:, mask].astype(np.float64)
        Yt = d["Yt"][:, mask].astype(np.float64)
        K = mask.sum()
        qt = Yt.mean(0)
        q_bbse = bbse(Ps, Ys, Pt)
        mu1s, mu0s, mu1t, mu0t, dil, n_co = [], [], [], [], [], []
        n_labels_clip = Yt.sum(1)
        for k in range(K):
            m1s = Ys[:, k] > 0.5
            m1t = Yt[:, k] > 0.5
            if m1s.sum() == 0 or (~m1s).sum() == 0 or m1t.sum() == 0 or (~m1t).sum() == 0:
                continue
            a1, a0 = Ps[m1s, k].mean(), Ps[~m1s, k].mean()
            b1, b0 = Pt[m1t, k].mean(), Pt[~m1t, k].mean()
            mu1s.append(a1); mu0s.append(a0); mu1t.append(b1); mu0t.append(b0)
            # dilution: among target clips with Y_k=1, p_k for single-label vs multi-label clips
            single = m1t & (n_labels_clip <= 1)
            multi = m1t & (n_labels_clip >= 2)
            if single.sum() > 0 and multi.sum() > 0:
                dil.append(Pt[single, k].mean() - Pt[multi, k].mean())
                n_co.append(k)
        mu1s, mu0s, mu1t, mu0t = map(np.array, (mu1s, mu0s, mu1t, mu0t))
        delta1, delta0 = mu1t - mu1s, mu0t - mu0s
        ks = [k for k in range(K) if (Ys[:, k] > 0.5).sum() > 0 and (Ys[:, k] <= 0.5).sum() > 0
              and (Yt[:, k] > 0.5).sum() > 0 and (Yt[:, k] <= 0.5).sum() > 0]
        # oracle-confusion BBSE on all classes (target class-conditional means, diagnostic only)
        q_oc = np.zeros(K)
        for k in range(K):
            m1s = Ys[:, k] > 0.5
            m1t = Yt[:, k] > 0.5
            if m1s.sum() == 0 or (~m1s).sum() == 0 or m1t.sum() == 0 or (~m1t).sum() == 0:
                q_oc[k] = q_bbse[k]
                continue
            b1, b0 = Pt[m1t, k].mean(), Pt[~m1t, k].mean()
            d_ = b1 - b0
            q_oc[k] = Ys.mean(0)[k] if d_ < 0.05 else (Pt[:, k].mean() - b0) / d_
        q_oc = np.clip(q_oc, EPS, 1 - EPS)
        bias = q_bbse - qt
        denom = mu1s - mu0s
        pred_bias = np.array([(qt[k] * delta1[j] + (1 - qt[k]) * delta0[j]) / max(denom[j], 1e-6) for j, k in enumerate(ks)])
        bias_sub = q_bbse[ks] - qt[ks]
        r_pb = float(pearsonr(pred_bias, bias_sub)[0]) if pred_bias.std() > 0 and bias_sub.std() > 0 else 0.0
        res["partB_mechanism"][ds] = {
            "n_classes": int(K),
            "mean_mu1_source": round(float(mu1s.mean()), 4),
            "mean_mu1_target": round(float(mu1t.mean()), 4),
            "mean_mu0_source": round(float(mu0s.mean()), 4),
            "mean_mu0_target": round(float(mu0t.mean()), 4),
            "mean_delta1": round(float(delta1.mean()), 4),
            "mean_delta0": round(float(delta0.mean()), 4),
            "mean_dilution_single_minus_multi": round(float(np.mean(dil)), 4) if dil else None,
            "n_classes_with_dilution": int(len(dil)),
            "frac_multi_label_clips": round(float((n_labels_clip >= 2).mean()), 3),
            "bbse": eval_prior(q_bbse, qt),
            "oracle_confusion_bbse": eval_prior(q_oc, qt),
            "bias_mean": round(float(bias.mean()), 4),
            "pred_bias_mean": round(float(pred_bias.mean()), 4),
            "bias_corr_predicted": round(r_pb, 4),
            "mass_bbse": round(float(q_bbse.sum()), 3), "mass_oracle_confusion": round(float(q_oc.sum()), 3),
            "mass_true": round(float(qt.sum()), 3),
        }
        print(f"[{ds}] B mechanism: mu1 S->T {mu1s.mean():.3f}->{mu1t.mean():.3f}, mu0 S->T {mu0s.mean():.4f}->{mu0t.mean():.4f}, "
              f"dilution {np.mean(dil) if dil else float('nan'):.3f}, oracle-conf r {res['partB_mechanism'][ds]['oracle_confusion_bbse']['pearson']} "
              f"mass {q_oc.sum():.2f} vs bbse {q_bbse.sum():.2f} vs true {qt.sum():.2f}, bias corr {r_pb:.3f}", flush=True)

    with open(os.path.join(OUT, "e9_mechanism.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    # markdown
    L = ["# E9 基线、质量高估机制与轻量修正", ""]
    L.append("## A. 先验估计基线（BirdNET）")
    L.append("")
    L.append("| 数据集 | 方法 | r | ρ | TV | MAE | 总量（真值） |")
    L.append("|---|---|---|---|---|---|---|")
    for ds in DS:
        a = res["partA_baselines"][ds]["birdnet"]
        for m, r in a["priors"].items():
            L.append(f"| {ds} | {m} | {r['pearson']} | {r['spearman']} | {r['tv_norm']} | {r['mae']} | {r['sum_q']} ({a['true_mass']}) |")
    L.append("")
    L.append("## A. 筛选基线（BirdNET，macro-F1 / micro-F1 / 标签每片段）")
    L.append("")
    L.append("| 数据集 | raw 0.5 | 先验校正 0.5 | PMT-BBSE | top1 | top-m (BBSE 总量) | top-m (源先验总量) |")
    L.append("|---|---|---|---|---|---|---|")
    for ds in DS:
        s = res["partA_baselines"][ds]["birdnet"]["screening"]
        L.append(f"| {ds} | {s['raw_0.5']['macro_f1']} / {s['raw_0.5']['micro_f1']} / {s['raw_0.5']['pred_labels_per_clip']} | "
                 f"{s['prior_corrected_0.5']['macro_f1']} / {s['prior_corrected_0.5']['micro_f1']} / {s['prior_corrected_0.5']['pred_labels_per_clip']} | "
                 f"{s['pmt_bbse']['macro_f1']} / {s['pmt_bbse']['micro_f1']} / {s['pmt_bbse']['pred_labels_per_clip']} | "
                 f"{s['top1']['macro_f1']} / {s['top1']['micro_f1']} / {s['top1']['pred_labels_per_clip']} | "
                 f"{s['top_m_bbse']['macro_f1']} / {s['top_m_bbse']['micro_f1']} / {s['top_m_bbse']['pred_labels_per_clip']} | "
                 f"{s['top_m_source']['macro_f1']} / {s['top_m_source']['micro_f1']} / {s['top_m_source']['pred_labels_per_clip']} |")
    L.append("")
    L.append("## B. 总质量高估机制（BirdNET）")
    L.append("")
    L.append("| 数据集 | μ1 源→目标 | μ0 源→目标 | 稀释（单标签−多标签） | BBSE r / 总量 | oracle-confusion BBSE r / 总量 | 真值总量 | 偏差相关（预测 vs 实际） |")
    L.append("|---|---|---|---|---|---|---|---|")
    for ds in DS:
        b = res["partB_mechanism"][ds]
        L.append(f"| {ds} | {b['mean_mu1_source']} → {b['mean_mu1_target']} | {b['mean_mu0_source']} → {b['mean_mu0_target']} | "
                 f"{b['mean_dilution_single_minus_multi']} | {b['bbse']['pearson']} / {b['mass_bbse']} | "
                 f"{b['oracle_confusion_bbse']['pearson']} / {b['mass_oracle_confusion']} | {b['mass_true']} | {b['bias_corr_predicted']} |")
    L.append("")
    L.append("## C. 轻量修正（BirdNET：BBSE vs IR-BBSE；全片段目标：BBSE vs BS-BBSE）")
    L.append("")
    L.append("| 数据集 | BBSE r / TV / 总量 | IR-BBSE r / TV / 总量 | 全片段 BBSE r / 总量 | 全片段 BS-BBSE r / 总量 | 全片段真值总量 |")
    L.append("|---|---|---|---|---|---|")
    for ds in DS:
        c = res["partC_corrections"][ds]["birdnet"]
        fc = c.get("full_clip", {})
        L.append(f"| {ds} | {c['bbse']['prior']['pearson']} / {c['bbse']['prior']['tv_norm']} / {c['bbse']['prior']['sum_q']} | "
                 f"{c['ir_bbse']['prior']['pearson']} / {c['ir_bbse']['prior']['tv_norm']} / {c['ir_bbse']['prior']['sum_q']} | "
                 f"{fc.get('bbse', {}).get('prior', {}).get('pearson', '-')} / {fc.get('bbse', {}).get('prior', {}).get('sum_q', '-')} | "
                 f"{fc.get('bs_bbse', {}).get('prior', {}).get('pearson', '-')} / {fc.get('bs_bbse', {}).get('prior', {}).get('sum_q', '-')} | "
                 f"{fc.get('true_mass', '-')} |")
    L.append("")
    with open(os.path.join(OUT, "e9_mechanism.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved outputs/e9_mechanism.json/.md", flush=True)


if __name__ == "__main__":
    main()
