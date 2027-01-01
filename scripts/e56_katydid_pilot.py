"""E56: cross-taxa pilot on insect (katydid) soundscapes (Zenodo 7591959).

27 ten-minute 96 kHz recordings from two sites on Barro Colorado Island (KBH01: 16 recordings;
DPS01: 10 recordings) with strong call annotations (Raven selection tables).  Source = KBH01,
target = DPS01; 16 shared species.  Every 10 s a 5 s clip is scored (60 per recording); a clip is
positive if an annotated call overlaps it by > 0.05 s.

No frozen insect foundation model is available and the calls are ultrasonic (26-46 kHz), so the
scorer is a source-trained multi-label logistic regression on log-mel features computed at the
native 96 kHz rate (64 mels, 10-48 kHz, 32 pooled time bins; 2,048 features).  Source
probabilities are out-of-fold (5 folds grouped by recording); target probabilities come from the
model fitted on all source clips.  Estimators, gate, protocol, AGME and screening are computed as
in E55.
"""
import csv
import glob
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
from scipy.special import logit
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics, pmt_thresholds, tune_thresholds
from e17_ceb_eval import f1s, gate_diag
from e23_protocol_robust import select_avg, bbse_params
from e25_estimator_probe import make_cell
from e46_agme_repair import acc_quantile, agme_variants

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "katydid")
EPS = 0.001
VALID = {"AMAJOR", "ACURV", "AGFEST", "ACOLO", "AD", "AFURC", "AS", "AW/HS", "AW", "CD", "CM", "DG", "DL",
         "ED", "EA", "EI", "EL", "HI", "IP", "MC", "MB", "PQ", "PT", "TS", "VB"}


def parse_ann():
    ev = {}
    for p in sorted(glob.glob(os.path.join(D, "*_FINAL_v5.txt"))):
        rows = []
        with open(p, encoding="utf-8", errors="ignore") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                tag = (r.get("Analyst Tag") or "").strip().replace("AW or HS", "AW/HS")
                if tag == "AW":
                    tag = "AW/HS"
                if tag not in VALID:
                    continue
                try:
                    rows.append((float(r["Begin Time (s)"]), float(r["End Time (s)"]), tag))
                except Exception:
                    pass
        base = os.path.basename(p)
        site = "KBH01" if "KBH01" in base else "DPS01"
        clip = base.split("_BCI_")[0] + "_BCI.wav"
        ev[clip] = {"site": site, "rows": rows}
    return ev


def feats(y):
    m = librosa.feature.melspectrogram(y=y, sr=96000, n_fft=2048, hop_length=2048, n_mels=64, fmin=10000, fmax=48000, power=2.0)
    m = np.log1p(m)
    T = m.shape[1]
    bins = np.linspace(0, T, 33).astype(int)
    out = np.zeros((64, 32), dtype=np.float32)
    for i in range(32):
        a, b = bins[i], max(bins[i] + 1, bins[i + 1])
        out[:, i] = m[:, a:b].mean(1)
    return out.ravel()


def main():
    ev = parse_ann()
    files = sorted(f for f in ev if os.path.exists(os.path.join(D, f)))
    print("available wavs", len(files), flush=True)
    src = [f for f in files if ev[f]["site"] == "KBH01"]
    tgt = [f for f in files if ev[f]["site"] == "DPS01"]
    # shared species by clip labels (5 s every 10 s)
    def clip_labels(f, codes=None):
        rows = ev[f]["rows"]; out = []
        for t in range(0, 600, 10):
            s = set(c for a, b, c in rows if min(b, t + 5) - max(a, t) > 0.05)
            out.append(s)
        return out
    sp_s = set(c for f in src for s in clip_labels(f) for c in s)
    sp_t = set(c for f in tgt for s in clip_labels(f) for c in s)
    keep = sorted(sp_s & sp_t)
    print("files", len(src), len(tgt), "shared", len(keep), keep, flush=True)
    k2i = {k: i for i, k in enumerate(keep)}
    X, Y, rec, split = [], [], [], []
    for f in src + tgt:
        y, sr = sf.read(os.path.join(D, f), dtype="float32", always_2d=False)
        if y.ndim > 1: y = y.mean(1)
        assert sr == 96000
        labs = clip_labels(f)
        for ci, t in enumerate(range(0, 600, 10)):
            seg = y[t * 96000:(t + 5) * 96000]
            if len(seg) < 480000: seg = np.pad(seg, (0, 480000 - len(seg)))
            X.append(feats(seg))
            row = np.zeros(len(keep), dtype=np.float32)
            for c in labs[ci]:
                if c in k2i: row[k2i[c]] = 1.0
            Y.append(row); rec.append(f); split.append("s" if f in set(src) else "t")
        print("feat", f, len(X), flush=True)
    X = np.array(X); Y = np.array(Y); split = np.array(split); rec = np.array(rec)
    Xs, Ys = X[split == "s"], Y[split == "s"]; Xt, Yt = X[split == "t"], Y[split == "t"]
    sc = StandardScaler().fit(Xs); Xs = sc.transform(Xs); Xt = sc.transform(Xt)
    Ps = np.zeros_like(Ys); Pt = np.zeros_like(Yt)
    gkf = GroupKFold(n_splits=5)
    for k in range(len(keep)):
        y = Ys[:, k]; oof = np.zeros(len(y))
        for tr, va in gkf.split(Xs, y, rec[split == "s"]):
            if len(np.unique(y[tr])) < 2: oof[va] = y[tr].mean()
            else:
                clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(Xs[tr], y[tr])
                oof[va] = clf.predict_proba(Xs[va])[:, 1]
        Ps[:, k] = oof
        if len(np.unique(y)) < 2: Pt[:, k] = y.mean()
        else:
            clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(Xs, y)
            Pt[:, k] = clf.predict_proba(Xt)[:, 1]
    Ps = np.clip(Ps, 1e-4, 1 - 1e-4); Pt = np.clip(Pt, 1e-4, 1 - 1e-4)
    Ls = logit(Ps); Lt = logit(Pt)
    recs_t = np.array([int(r.replace("Clip", "").replace("_BCI.wav", "")) for r in rec[split == "t"]])
    c = make_cell(Ls, Lt, Ys.astype(float), Yt.astype(float), recs_t)
    Pss, Pts, Psc, Ptc = c["Pss"], c["Pts"], c["Psc"], c["Ptc"]
    ps, qt, anchor = c["ps"], c["qt"], c["anchor"]; ms, mc = c["mean_sig"], c["mean_cs"]
    acc_q = acc_quantile(Psc, Ys, Ptc, cap=0.5)
    agme_q = agme_variants(ms, mc, c["q"]["acc_cs"], acc_q, qt)[0]["agme_accq"]
    est = {"source_prior": ps, "mean_sig": ms, "mean_cs": mc, "anchor": anchor, "bbse_sig": c["q"]["bbse_sig"],
           "bbse_cs": c["q"]["bbse_cs"], "acc_cs": c["q"]["acc_cs"], "ta_cs": c["q"]["ta_cs"], "agme": agme_q}
    out = {"site_source": "KBH01", "site_target": "DPS01", "K": len(keep), "species": keep,
           "n_source_recordings": len(src), "n_target_recordings": len(tgt), "n_source_clips": int(len(Ys)),
           "n_target_clips": int(len(Yt)), "source_labels_per_clip": round(float(Ys.sum(1).mean()), 3),
           "target_labels_per_clip": round(float(Yt.sum(1).mean()), 3),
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
    json.dump(out, open(os.path.join(OUT, "e56_katydid_pilot.json"), "w"), indent=1)
    L = ["# E56 cross-taxa pilot: katydid soundscapes (BCI, Panama)", "",
         f"Source KBH01 ({len(src)} recordings), target DPS01 ({len(tgt)} recordings); K={len(keep)} shared species; "
         f"source {len(Ys)} clips ({out['source_labels_per_clip']} labels/clip), target {len(Yt)} clips ({out['target_labels_per_clip']} labels/clip, {out['target_multilabel_frac']} multi-label); prior TV {out['prior_tv']}.", "",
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
    open(os.path.join(OUT, "e56_katydid_pilot.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("saved e56", json.dumps(out["estimators"]), flush=True)


if __name__ == "__main__":
    main()
