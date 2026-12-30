"""E0.5 pilot analysis: source(Nearctic) -> target(Neotropical) shift diagnostics.

Metrics: macro-F1 gap, per-class recall, TV(pi_T, pi_S), style AUC (embedding), BirdNET zero-shot acc,
source-calibrated coverage collapse, oracle-weight ESS. Writes outputs/e0_5_pilot.json + .md.
"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.join(ROOT, "outputs", "e05_emb.npz"), allow_pickle=True)
meta = json.load(open(os.path.join(ROOT, "outputs", "e05_species_final.json"), encoding="utf-8"))
species = meta["species"]
spdir = meta["spdir"]
y = z["species_idx"]
realm = z["realm"]
X_bn = z["bn_emb"]
X_pc = z["pc_emb"]

# keep only the two realms of interest
keep = np.isin(realm, ["Nearctic", "Neotropical"])
y, realm, X_bn, X_pc = y[keep], realm[keep], X_bn[keep], X_pc[keep]
bn_logits = z["bn_logits"][keep]
n_dropped_other = int((~keep).sum())

src = realm == "Nearctic"
tgt = realm == "Neotropical"
res = {"n_total": int(len(y)), "n_source": int(src.sum()), "n_target": int(tgt.sum()),
       "n_species": len(species), "species": species,
       "n_dropped_non_target_realm": n_dropped_other,
       "min_n_per_realm_for_head": 5}

# per species counts
cnt = {c: {"Nearctic": int(((y == i) & src).sum()), "Neotropical": int(((y == i) & tgt).sum())}
       for i, c in enumerate(species)}
res["counts"] = cnt
p = np.array([cnt[c]["Nearctic"] for c in species], float)
q = np.array([cnt[c]["Neotropical"] for c in species], float)
p_s = p / p.sum()
q_t = q / q.sum()
res["pi_source"] = p_s.round(4).tolist()
res["pi_target"] = q_t.round(4).tolist()
res["tv_pi"] = round(float(0.5 * np.abs(q_t - p_s).sum()), 4)
res["max_prior_ratio"] = round(float((q_t / np.maximum(p_s, 1e-9)).max()), 2)
res["min_prior_ratio"] = round(float((q_t / np.maximum(p_s, 1e-9)).min()), 4)

# oracle weight ESS on source
w = q_t[y[src]] / np.maximum(p_s[y[src]], 1e-9)
res["oracle_weight_ess"] = round(float(w.sum() ** 2 / (w ** 2).sum()), 1)
res["oracle_weight_ess_ratio"] = round(float(w.sum() ** 2 / (w ** 2).sum() / len(w)), 3)

# linear head on embeddings (restricted to species with >=5 recordings in BOTH realms)
min_n = res["min_n_per_realm_for_head"]
ok = np.array([min(cnt[c]["Nearctic"], cnt[c]["Neotropical"]) >= min_n for c in species])
ok_idx = np.where(ok)[0]
res["head_species"] = [species[i] for i in ok_idx]
res["head_excluded"] = [species[i] for i in np.where(~ok)[0]]
src_h = src & ok[y]
tgt_h = tgt & ok[y]
n_src_min = int(min(cnt[species[i]]["Nearctic"] for i in ok_idx)) if len(ok_idx) else 0


def eval_head(X, name, C=1.0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C))
    # source CV macro-F1 (folds capped by smallest source class so every class appears in every fold)
    n_splits = max(2, min(5, n_src_min))
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=0)
    pred_cv = cross_val_predict(clf, X[src_h], y[src_h], cv=skf, method="predict")
    f1_src = f1_score(y[src_h], pred_cv, average="macro")
    rec_src = recall_score(y[src_h], pred_cv, average="macro", zero_division=0)
    clf.fit(X[src_h], y[src_h])
    pred_t = clf.predict(X[tgt_h])
    f1_tgt = f1_score(y[tgt_h], pred_t, average="macro")
    rec_tgt = recall_score(y[tgt_h], pred_t, average="macro", zero_division=0)
    rec_t_per = recall_score(y[tgt_h], pred_t, average=None, labels=ok_idx, zero_division=0)
    acc_src = float((pred_cv == y[src_h]).mean())
    acc_tgt = float((pred_t == y[tgt_h]).mean())
    # source-calibrated coverage collapse: threshold on max prob to keep 80% of source
    # use out-of-fold source probabilities for the threshold so it is not inflated by in-sample overconfidence
    proba_s_cv = cross_val_predict(clf, X[src_h], y[src_h], cv=skf, method="predict_proba")
    ps = proba_s_cv.max(axis=1)
    pt = clf.predict_proba(X[tgt_h]).max(axis=1)
    thr = np.quantile(ps, 0.20)
    cov_s = float((ps >= thr).mean())
    cov_t = float((pt >= thr).mean())
    pred_s_full = clf.classes_[proba_s_cv.argmax(axis=1)]
    acc_s_acc = float((pred_s_full[ps >= thr] == y[src_h][ps >= thr]).mean())
    acc_t_acc = float((pred_t[pt >= thr] == y[tgt_h][pt >= thr]).mean()) if (pt >= thr).any() else None
    return {
        "cv_folds": n_splits,
        "n_source": int(src_h.sum()), "n_target": int(tgt_h.sum()),
        "macro_f1_source_cv": round(float(f1_src), 4), "macro_f1_target": round(float(f1_tgt), 4),
        "macro_f1_gap": round(float(f1_src - f1_tgt), 4),
        "macro_recall_source_cv": round(float(rec_src), 4), "macro_recall_target": round(float(rec_tgt), 4),
        "acc_source_cv": round(acc_src, 4), "acc_target": round(acc_tgt, 4),
        "per_class_recall_target": {species[i]: round(float(r), 3) for i, r in zip(ok_idx, rec_t_per)},
        "coverage_at_source80": {"source": round(cov_s, 4), "target": round(cov_t, 4),
                                 "gap": round(cov_s - cov_t, 4)},
        "selective_acc_at_source80": {"source": round(acc_s_acc, 4), "target": None if acc_t_acc is None else round(acc_t_acc, 4)},
    }


res["birdnet_head"] = eval_head(X_bn, "birdnet")
res["perch_head"] = eval_head(X_pc, "perch")

# style classifier AUC (realm from embedding), 5-fold CV
def style_auc(X):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    prob = cross_val_predict(clf, X, realm, cv=skf, method="predict_proba")[:, 1]
    return round(float(roc_auc_score((realm == "Neotropical").astype(int), prob)), 4)


res["style_auc_birdnet"] = style_auc(X_bn)
res["style_auc_perch"] = style_auc(X_pc)

# BirdNET zero-shot over the 25 species (map scientific name -> label index)
lab = [l.strip() for l in open(os.path.join(ROOT, "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
idx_map = {}
for c in species:
    sci = spdir[c].replace("_", " ").capitalize()
    hit = [i for i, l in enumerate(lab) if l.startswith(sci + "_")]
    if hit:
        idx_map[c] = hit[0]
if len(idx_map) == len(species):
    cols = [idx_map[c] for c in species]
    zs = bn_logits[:, cols]
    pred_zs = zs.argmax(axis=1)
    res["birdnet_zeroshot"] = {
        "acc_source": round(float((pred_zs[src] == y[src]).mean()), 4),
        "acc_target": round(float((pred_zs[tgt] == y[tgt]).mean()), 4),
        "macro_f1_source": round(float(f1_score(y[src], pred_zs[src], average="macro")), 4),
        "macro_f1_target": round(float(f1_score(y[tgt], pred_zs[tgt], average="macro")), 4),
    }
else:
    res["birdnet_zeroshot"] = {"mapped": len(idx_map), "missing": [c for c in species if c not in idx_map]}

# go/no-go criteria
crit = {
    "macro_f1_gap_ge_0.10": res["birdnet_head"]["macro_f1_gap"] >= 0.10 or res["perch_head"]["macro_f1_gap"] >= 0.10,
    "tv_ge_0.15": res["tv_pi"] >= 0.15,
    "style_auc_ge_0.70": max(res["style_auc_birdnet"], res["style_auc_perch"]) >= 0.70,
}
res["go_criteria"] = crit
res["go_count"] = int(sum(crit.values()))
res["decision"] = "GO" if sum(crit.values()) >= 2 else "NO-GO/PIVOT"

with open(os.path.join(ROOT, "outputs", "e0_5_pilot.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)

lines = ["# E0.5 pilot 结果（Nearctic → Neotropical，BirdSet-XCM）", "",
         f"- 录音总数 {res['n_total']}（Nearctic {res['n_source']} / Neotropical {res['n_target']}），物种 {len(species)}",
         f"- TV(π_T, π_S) = {res['tv_pi']}；先验比 max {res['max_prior_ratio']} / min {res['min_prior_ratio']}；oracle 权重 ESS/n = {res['oracle_weight_ess_ratio']}",
         f"- BirdNET 线性头：source CV macro-F1 {res['birdnet_head']['macro_f1_source_cv']} → target {res['birdnet_head']['macro_f1_target']}（gap {res['birdnet_head']['macro_f1_gap']}）",
         f"- Perch 线性头：source CV macro-F1 {res['perch_head']['macro_f1_source_cv']} → target {res['perch_head']['macro_f1_target']}（gap {res['perch_head']['macro_f1_gap']}）",
         f"- 源校准 80% 覆盖下目标覆盖：BirdNET {res['birdnet_head']['coverage_at_source80']['target']}（gap {res['birdnet_head']['coverage_at_source80']['gap']}）；Perch {res['perch_head']['coverage_at_source80']['target']}（gap {res['perch_head']['coverage_at_source80']['gap']}）",
         f"- 风格分类器 AUC：BirdNET {res['style_auc_birdnet']}，Perch {res['style_auc_perch']}",
         f"- BirdNET 零样本（{len(species)} 类）：source acc {res['birdnet_zeroshot'].get('acc_source')} → target acc {res['birdnet_zeroshot'].get('acc_target')}",
         f"- 线性头物种：{len(res['head_species'])} 个（剔除 {res['head_excluded']}，两界各 <5 条）",
         f"- go 判据：{crit} → **{res['decision']}**（满足 {res['go_count']} 条）", ""]
with open(os.path.join(ROOT, "outputs", "e0_5_pilot.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
