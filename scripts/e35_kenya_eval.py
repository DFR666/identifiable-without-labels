"""E35: external cross-year validation on the Kenya soundscape collection (2021 source -> 2022 target)."""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

from e9_common import OUT
from e6_route1 import prior_metrics, pmt_thresholds
from e17_ceb_eval import gate_diag, f1s
from e18_baselines import tabbse
from e22_selection import bbse_q
from e23_protocol_robust import select_avg
from e25_estimator_probe import norm
from e29_agme import agme

EPS = 0.001
B = 1000


def pmt_macro(P, Y, q):
    thr = pmt_thresholds(P, np.clip(q, EPS, 1 - EPS))
    return f1s((P >= thr[None, :]).astype(int), Y)[0]


def main():
    z = np.load(os.path.join(OUT, "e34_kenya_scores.npz"), allow_pickle=True)
    files = [str(f) for f in z["files"]]
    years = np.array([int(f.split("_")[2][:4]) for f in files])
    import av
    audio_dir = os.path.join(os.path.dirname(OUT), "data", "kenya", "soundscape_data")
    def nclips(f):
        c = av.open(os.path.join(audio_dir, f)); d = c.duration / 1e6; c.close()
        return (int(d // 5) + 1) // 2
    counts = [nclips(f) for f in files]
    starts = np.concatenate([[0], np.cumsum(counts)])
    src_files = [f for f, y in zip(files, years) if y == 2021]
    tgt_files = [f for f, y in zip(files, years) if y == 2022]
    def rows_for(fs):
        idx = []
        for f in fs:
            i = files.index(f); idx.extend(range(starts[i], starts[i + 1]))
        return np.array(idx)
    si = rows_for(src_files); ti = rows_for(tgt_files)
    Yall = z["Ys"].astype(np.float64)
    Ys = Yall[si]; Yt = Yall[ti]
    keep = (Ys.sum(0) > 0) & (Yt.sum(0) > 0)
    Ys = Ys[:, keep]; Yt = Yt[:, keep]
    K = int(keep.sum())
    recs = np.concatenate([[i] * counts[files.index(f)] for i, f in enumerate(tgt_files)])
    print("K", K, "src", len(src_files), len(Ys), "tgt", len(tgt_files), len(Yt), flush=True)
    res = {"K": K, "n_source_recordings": len(src_files), "n_target_recordings": len(tgt_files),
           "n_source_clips": int(len(Ys)), "n_target_clips": int(len(Yt)),
           "source_labels_per_clip": round(float(Ys.sum(1).mean()), 3),
           "target_labels_per_clip": round(float(Yt.sum(1).mean()), 3),
           "target_multilabel_frac": round(float((Yt.sum(1) >= 2).mean()), 3), "models": {}}
    for key, name in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus")]:
        Ls = z[f"{key}_s"][si][:, keep].astype(np.float64); Lt = z[f"{key}_s"][ti][:, keep].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        from e9_transforms import apply_sigmoid, apply_clip_softmax
        Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
        Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
        anchor = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
        qs = bbse_q(Pss, Ys, Pts); qc = bbse_q(Psc, Ys, Ptc)
        from e18_baselines import acc
        acc_cs = acc(Psc, Ys, Ptc)
        qa, gated, rho = agme({"acc_cs": acc_cs}, Pts.mean(0), Ptc.mean(0), acc_cs)
        qt = Yt.mean(0)
        ms, mc = Pts.mean(0), Ptc.mean(0)
        est = {"mean_sig": ms, "mean_cs": mc, "anchor": anchor, "acc_cs": acc_cs, "bbse_cs": qc, "ta_cs": tabbse(Psc, Ys, Ptc, 0.5), "agme": qa}
        # protocol avg (gate + selection)
        cands = {}
        for rn, (Ps_, Pt_) in [("sigmoid", (Pss, Pts)), ("clip_softmax", (Psc, Ptc))]:
            q_, mu1, mu0, sep = bbse_q(Ps_, Ys, Pt_), None, None, None
            # recompute params for select_avg
            m1s = [Ys[:, k] > 0.5 for k in range(K)]
            mu1 = np.array([Ps_[m1s[k], k].mean() if m1s[k].sum() else Ys[:, k].mean() for k in range(K)])
            mu0 = np.array([Ps_[~m1s[k], k].mean() if (~m1s[k]).sum() else Ys[:, k].mean() for k in range(K)])
            sep = mu1 - mu0
            cands[rn] = {"q": q_, "diag": gate_diag(Ps_, Ys, Pt_), "r_anchor": float(spearmanr(q_, anchor)[0]), "mu1": mu1, "mu0": mu0, "sep": sep}
        q_avg, rep, acc = select_avg(cands, anchor)
        est["protocol_avg"] = q_avg
        out = {"accepted": acc, "selected": rep, "rho_gate": round(rho, 3), "gated": gated, "estimators": {}}
        for en, q in est.items():
            m = prior_metrics(q, qt)
            out["estimators"][en] = {"r": round(m["pearson"], 4), "rho": round(m["spearman"], 4),
                                     "tv": round(m["tv_norm"], 4), "mass": round(m["sum_q"], 3)}
        out["screening"] = {"raw_0.5": round(pmt_macro(Ptc, Yt, np.ones(K) / K), 4),
                            "pmt_agme": round(pmt_macro(Ptc, Yt, qa), 4),
                            "pmt_protocol": round(pmt_macro(Ptc, Yt, q_avg), 4)}
        # bootstrap r(agme) - r(baseline), recording-level
        urec, ridx = np.unique(recs, return_inverse=True); R = len(urec); n = len(Yt)
        M = np.zeros((R, n)); M[ridx, np.arange(n)] = 1.0
        SPs = M @ Pts; SPc = M @ Ptc; SY = M @ Yt; nrec = M.sum(1)
        A = np.zeros((n, K)); A[np.arange(n), np.argmax(Pts, 1)] = 1.0; SA = M @ A
        I = (Ptc >= 0.5).astype(float); SI = M @ I
        ps = Ys.mean(0); tpr = np.zeros(K); fpr = np.zeros(K)
        for k in range(K):
            m1 = Ys[:, k] > 0.5
            if m1.sum() and (~m1).sum():
                tpr[k] = (Psc[m1, k] >= 0.5).mean(); fpr[k] = (Psc[~m1, k] >= 0.5).mean()
        rng = np.random.RandomState(23); C = rng.multinomial(R, np.ones(R) / R, size=B).astype(float)
        nb = C @ nrec; msb = (C @ SPs) / nb[:, None]; mcb = (C @ SPc) / nb[:, None]; qtb = (C @ SY) / nb[:, None]
        ab = (C @ SA) / nb[:, None]; rb_rate = (C @ SI) / nb[:, None]
        sep = tpr - fpr
        accb = np.clip(np.where(sep[None, :] < 0.05, ps[None, :], (rb_rate - fpr[None, :]) / np.maximum(sep[None, :], 1e-9)), EPS, 1 - EPS)
        qcsb = 0.5 * accb / accb.sum(1, keepdims=True) + 0.5 * mcb / mcb.sum(1, keepdims=True)
        qab = 0.5 * msb / msb.sum(1, keepdims=True) + 0.5 * qcsb if gated else qcsb
        ra = np.array([pearsonr(qab[i], qtb[i])[0] for i in range(B)])
        rb_ms = np.array([pearsonr(msb[i], qtb[i])[0] for i in range(B)])
        rb_mc = np.array([pearsonr(mcb[i], qtb[i])[0] for i in range(B)])
        rb_an = np.array([pearsonr(ab[i], qtb[i])[0] for i in range(B)])
        out["boot"] = {}
        for nm, rb_ in [("mean_sig", rb_ms), ("mean_cs", rb_mc), ("anchor", rb_an)]:
            d = ra - rb_
            out["boot"][nm] = {"ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                               "p": round(float((d <= 0).mean()), 4)}
        res["models"][name] = out
        print(name, {k: out["estimators"][k]["r"] for k in ["mean_sig", "mean_cs", "anchor", "acc_cs", "agme", "protocol_avg"]},
              "boot", {k: v["ci"] for k, v in out["boot"].items()}, flush=True)
    json.dump(res, open(os.path.join(OUT, "e35_kenya_eval.json"), "w"), indent=1)
    L = ["# E35 Kenya cross-year validation (2021 source -> 2022 target)", "",
         f"K={K}; source {len(src_files)} recordings/{len(Ys)} clips; target {len(tgt_files)} recordings/{len(Yt)} clips; labels/clip {res['source_labels_per_clip']} -> {res['target_labels_per_clip']}; multi-label {res['target_multilabel_frac']}.", "",
         "| Model | mean_sig | mean_cs | anchor | acc_cs | BBSE_cs | TA_cs | AGME | protocol_avg | gate |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, o in res["models"].items():
        e = o["estimators"]
        L.append(f"| {n} | {e['mean_sig']['r']} | {e['mean_cs']['r']} | {e['anchor']['r']} | {e['acc_cs']['r']} | {e['bbse_cs']['r']} | {e['ta_cs']['r']} | {e['agme']['r']} | {e['protocol_avg']['r']} | {o['gated']} |")
    L += ["", "Bootstrap AGME − baseline (r):"] + [f"- {n} {k}: {v['ci']} p={v['p']}" for n, o in res["models"].items() for k, v in o["boot"].items()]
    open(os.path.join(OUT, "e35_kenya_eval.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
