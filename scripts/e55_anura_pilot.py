"""E55: cross-taxa pilot on AnuraSet (Neotropical anurans; Zenodo 8342596).

Site INCT17 (346 one-minute recordings, 17-19 species).  Source = first half of the recording
dates (166 recordings), target = second half (180 recordings).  Every 10 s, the 5 s clip
(t = 0, 10, ..., 50 s) is labelled positive for a species if a strong-label call overlaps the
window by > 0.05 s.

No frozen anuran foundation model is available, so the scorer is a source-trained multi-label
logistic regression on frozen BirdMAE-XCL embeddings (768-d, penultimate layer of the bird
masked-autoencoder).  Source probabilities are out-of-fold (5 folds grouped by recording);
target probabilities come from the model fitted on all source clips.  The label-free estimators,
gate, protocol and AGME are then evaluated exactly as for the bird collections.

Writes outputs/e55_anura_pilot.json / .md.
"""
import csv
import glob
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax, logit
from e6_route1 import prior_metrics, pmt_thresholds, tune_thresholds
from e17_ceb_eval import f1s, gate_diag
from e23_protocol_robust import select_avg, bbse_params
from e25_estimator_probe import make_cell
from e46_agme_repair import acc_quantile, agme_variants

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "anura")
SITE = "INCT17"
EPS = 0.001
B = 500
RNG = np.random.default_rng(11)


def load_events():
    ev = {}
    for p in glob.glob(os.path.join(D, "strong_labels", SITE, "*.txt")):
        f = os.path.basename(p)[:-4] + ".wav"
        rows = []
        for ln in open(p):
            a = ln.strip().split("\t")
            if len(a) >= 3:
                rows.append((float(a[0]), float(a[1]), a[2].split("_")[0]))
        ev[f] = rows
    return ev


def main():
    ev = load_events()
    files = sorted(ev)
    dates = sorted(set(f.split("_")[1] for f in files))
    d_src = set(dates[:len(dates) // 2])
    src_files = [f for f in files if f.split("_")[1] in d_src]
    tgt_files = [f for f in files if f.split("_")[1] not in d_src]
    sp_all = sorted(set(c for f in files for _, _, c in ev[f]))
    Yall = {}
    for f in files:
        v = ev[f]
        rows = []
        for t in range(0, 60, 10):
            s = set(c for a, b, c in v if min(b, t + 5) - max(a, t) > 0.05)
            rows.append(s)
        Yall[f] = rows
    keep = [k for k in sp_all if any(k in s for f in src_files for s in Yall[f]) and any(k in s for f in tgt_files for s in Yall[f])]
    K = len(keep); k2i = {k: i for i, k in enumerate(keep)}
    print("species", K, keep, "src", len(src_files), "tgt", len(tgt_files), flush=True)

    # audio paths
    path_of = {}
    for root, _, fs in os.walk(os.path.join(D, "raw_data")):
        for fn in fs:
            if fn.lower().endswith(".wav"):
                path_of[fn] = os.path.join(root, fn)
    print("audio files found", len(path_of), flush=True)

    # BirdMAE embeddings
    from e42_birdmae_scores import load_model
    fe, model, _ = load_model()
    recs = []; split = []; Y = []; E = []
    buf = []; meta = []
    def flush():
        if not buf:
            return
        x = np.stack(buf).astype(np.float32)
        f = fe(x).cuda()
        with torch.no_grad():
            h = model.model(f).last_hidden_state.float().cpu().numpy()
        E.append(h)
        buf.clear()
    for f in src_files + tgt_files:
        p = path_of[f]
        y, sr = sf.read(p, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(1)
        if sr != 32000:
            y = librosa.resample(y, orig_sr=sr, target_sr=32000)
        for ci, t in enumerate(range(0, 60, 10)):
            seg = y[t * 32000:(t + 5) * 32000]
            if len(seg) < 160000:
                seg = np.pad(seg, (0, 160000 - len(seg)))
            buf.append(seg); meta.append((f, ci))
            if len(buf) >= 64:
                flush()
        for ci in range(6):
            row = np.zeros(K, dtype=np.float32)
            for k in Yall[f][ci]:
                if k in k2i:
                    row[k2i[k]] = 1.0
            Y.append(row); recs.append(f); split.append("s" if f in set(src_files) else "t")
    flush()
    E = np.vstack(E); Y = np.array(Y); split = np.array(split); recs = np.array(recs)
    print("embeddings", E.shape, "labels", Y.shape, "labels/clip src %.3f tgt %.3f" % (Y[split == "s"].sum(1).mean(), Y[split == "t"].sum(1).mean()), flush=True)

    # source-trained multi-label logistic regression on frozen embeddings
    Xs, Ys = E[split == "s"], Y[split == "s"]; Xt, Yt = E[split == "t"], Y[split == "t"]
    sc = StandardScaler().fit(Xs)
    Xs_s = sc.transform(Xs); Xt_s = sc.transform(Xt)
    Ps = np.zeros_like(Ys); Pt = np.zeros_like(Yt)
    groups = recs[split == "s"]
    gkf = GroupKFold(n_splits=5)
    for k in range(K):
        y = Ys[:, k]
        oof = np.zeros(len(y))
        for tr, va in gkf.split(Xs_s, y, groups):
            if len(np.unique(y[tr])) < 2:
                oof[va] = float(y[tr].mean())
            else:
                clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xs_s[tr], y[tr])
                oof[va] = clf.predict_proba(Xs_s[va])[:, 1]
        Ps[:, k] = oof
        if len(np.unique(y)) < 2:
            Pt[:, k] = float(y.mean())
        else:
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xs_s, y)
            Pt[:, k] = clf.predict_proba(Xt_s)[:, 1]
    Ps = np.clip(Ps, 1e-4, 1 - 1e-4); Pt = np.clip(Pt, 1e-4, 1 - 1e-4)
    Ls = logit(Ps); Lt = logit(Pt)
    recs_t = np.array([int(r.split("_")[1] + r.split("_")[2].split(".")[0]) for r in recs[split == "t"]])
    c = make_cell(Ls, Lt, Ys.astype(float), Yt.astype(float), recs_t)
    Pss, Pts, Psc, Ptc = c["Pss"], c["Pts"], c["Psc"], c["Ptc"]
    ps, qt, anchor = c["ps"], c["qt"], c["anchor"]
    ms, mc = c["mean_sig"], c["mean_cs"]
    acc_q = acc_quantile(Psc, Ys, Ptc, cap=0.5)
    agme_q = agme_variants(ms, mc, c["q"]["acc_cs"], acc_q, qt)[0]["agme_accq"]
    est = {"source_prior": ps, "mean_sig": ms, "mean_cs": mc, "anchor": anchor, "bbse_sig": c["q"]["bbse_sig"],
           "bbse_cs": c["q"]["bbse_cs"], "acc_cs": c["q"]["acc_cs"], "ta_cs": c["q"]["ta_cs"], "agme": agme_q}
    out = {"site": SITE, "K": K, "species": keep, "n_source_recordings": len(src_files), "n_target_recordings": len(tgt_files),
           "n_source_clips": int(len(Ys)), "n_target_clips": int(len(Yt)),
           "source_labels_per_clip": round(float(Ys.sum(1).mean()), 3), "target_labels_per_clip": round(float(Yt.sum(1).mean()), 3),
           "target_multilabel_frac": round(float((Yt.sum(1) >= 2).mean()), 3),
           "prior_tv": round(float(0.5 * np.abs(ps / ps.sum() - qt / qt.sum()).sum()), 4), "estimators": {}}
    for en, q in est.items():
        m = prior_metrics(q, qt)
        out["estimators"][en] = {"pearson": round(float(m["pearson"]), 4), "tv": round(float(m["tv_norm"]), 4),
                                 "mae": round(float(m["mae"]), 4), "sum_q": round(float(m["sum_q"]), 3)}
    cands = {}
    for rn, (Ps_, Pt_) in [("sigmoid", (Pss, Pts)), ("clip_softmax", (Psc, Ptc))]:
        q, mu1, mu0, sep = bbse_params(Ps_, Ys, Pt_)
        dg = gate_diag(Ps_, Ys, Pt_)
        rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
        cands[rn] = {"q": q, "P": Pt_, "diag": dg, "r_anchor": rc}
        out.setdefault("candidates", {})[rn] = {"gate": bool(dg["accept"]), "source_neg_mean_prob": round(float(dg["source_neg_mean_prob"]), 4),
                                                 "saturation": round(float(dg["saturation_index_lf"]), 3),
                                                 "pearson": round(float(prior_metrics(q, qt)["pearson"]), 4),
                                                 "r_vs_anchor": round(rc, 4), "sum_q": round(float(q.sum()), 3)}
    q_avg, rep, acc_list = select_avg(cands, anchor)
    m = prior_metrics(q_avg, qt)
    out["protocol"] = {"accepted": acc_list, "selected": rep, "pearson": round(float(m["pearson"]), 4),
                       "tv": round(float(m["tv_norm"]), 4), "sum_q": round(float(m["sum_q"]), 3),
                       "mass_ratio": round(float(m["sum_q"] / max(qt.sum(), 1e-9)), 3)}
    rules = {"raw_0.5": (Ptc >= 0.5).astype(int),
             "pmt_bbse": (Ptc >= pmt_thresholds(Ptc, q_avg)[None, :]).astype(int),
             "pmt_anchor": (Ptc >= pmt_thresholds(Ptc, np.clip(anchor, EPS, 1 - EPS))[None, :]).astype(int),
             "top_1": np.zeros_like(Yt, dtype=int)}
    rules["top_1"][np.arange(len(Ptc)), Ptc.argmax(1)] = 1
    rules["oracle_target_tuned"] = (Ptc >= tune_thresholds(Ptc, Yt)[None, :]).astype(int)
    out["screening"] = {rn: dict(zip(["macro_f1", "micro_f1"], [round(float(v), 4) for v in f1s(pr, Yt)])) for rn, pr in rules.items()}
    with open(os.path.join(OUT, "e55_anura_pilot.json"), "w") as f:
        json.dump(out, f, indent=1)
    L = ["# E55 cross-taxa pilot: AnuraSet (INCT17)", "",
         f"K={K}; source {len(src_files)} recordings / {len(Ys)} clips ({out['source_labels_per_clip']} labels/clip); "
         f"target {len(tgt_files)} recordings / {len(Yt)} clips ({out['target_labels_per_clip']} labels/clip, {out['target_multilabel_frac']} multi-label); prior TV {out['prior_tv']}.", "",
         "| Estimator | r | TV | MAE | mass |", "|---|---|---|---|---|"]
    for en, v in out["estimators"].items():
        L.append(f"| {en} | {v['pearson']} | {v['tv']} | {v['mae']} | {v['sum_q']} |")
    L += ["", "| Candidate | Gate | neg prob | saturation | r | r vs anchor | mass |", "|---|---|---|---|---|---|---|"]
    for rn, v in out["candidates"].items():
        L.append(f"| {rn} | {'accept' if v['gate'] else 'reject'} | {v['source_neg_mean_prob']} | {v['saturation']} | {v['pearson']} | {v['r_vs_anchor']} | {v['sum_q']} |")
    p = out["protocol"]
    L += ["", f"Protocol: selected {p['selected']}, r {p['pearson']}, TV {p['tv']}, mass ratio {p['mass_ratio']}.", "",
          "| Rule | macro-F1 | micro-F1 |", "|---|---|---|"]
    for rn, v in out["screening"].items():
        L.append(f"| {rn} | {v['macro_f1']} | {v['micro_f1']} |")
    with open(os.path.join(OUT, "e55_anura_pilot.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("saved e55_anura_pilot", json.dumps(out["estimators"], indent=0), flush=True)


if __name__ == "__main__":
    main()
