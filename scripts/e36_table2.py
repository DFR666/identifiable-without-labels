"""Regenerate Table 2 values (10 cells: BirdSet 8 + XCM 2) from current label maps and scores."""
import json, os, gc
import numpy as np
from scipy.stats import pearsonr
from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import em_prior, prior_metrics

def metrics(q, qt):
    m = prior_metrics(q, qt); return round(m["pearson"], 3), round(m["tv_norm"], 3), round(m["sum_q"], 2)

rows = {}
for ds in DS:
    for mode in ["birdnet", "perch"]:
        d = load_logits(ds, mode); mask = d["mask"]
        Ls = d["Ls"][:, mask].astype(np.float64); Lt = d["Lt"][:, mask].astype(np.float64)
        Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
        del d; gc.collect()
        ps = Ys.mean(0); qt = Yt.mean(0)
        Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
        Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
        def bbse(Ps, Pt, eps):
            K = Ys.shape[1]; mu1 = np.zeros(K); mu0 = np.zeros(K)
            for k in range(K):
                m1 = Ys[:, k] > 0.5
                if m1.sum() == 0 or (~m1).sum() == 0: mu1[k] = mu0[k] = ps[k]
                else: mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean()
            sep = mu1 - mu0
            return np.clip(np.where(sep < 0.05, ps, (Pt.mean(0) - mu0) / np.maximum(sep, 1e-9)), eps, 1 - eps)
        qsig = bbse(Pss, Pts, 0.01); qcs = bbse(Psc, Ptc, 0.01)
        em = np.clip(em_prior(Ys, Pts), 0.01, 0.99)
        anchor = np.bincount(Pts.argmax(1), minlength=Ys.shape[1]) / len(Pts)
        top3 = np.bincount(np.argsort(-Pts, axis=1)[:, :3].ravel(), minlength=Ys.shape[1]).astype(float) / len(Pts) / 3.0
        r, tv, mass = metrics(qcs, qt)
        rows[f"{ds}/{mode}"] = {"src": round(float(pearsonr(ps, qt)[0]), 3), "mean": round(float(pearsonr(Pts.mean(0), qt)[0]), 3),
                                "anchor": round(float(pearsonr(anchor, qt)[0]), 3), "mean_cs": round(float(pearsonr(Ptc.mean(0), qt)[0]), 3),
                                "top3": round(float(pearsonr(top3, qt)[0]), 3), "em": round(float(pearsonr(em, qt)[0]), 3),
                                "bbse_sig": round(float(pearsonr(qsig, qt)[0]), 3), "bbse_cs": r, "tv": tv, "mass": mass, "true_mass": round(float(qt.sum()), 2)}
        print(ds, mode, rows[f"{ds}/{mode}"], flush=True)
# XCM (eps 0.001 per Table 2 caption)
z5 = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
species, spdir = meta["species"], meta["spdir"]
K = len(species)
labs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
cols = []
for c in species:
    sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
    cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
cols = np.array(cols)
Yall = np.eye(K)[z5["species_idx"]]; src = z5["realm"] == "Nearctic"; tgt = z5["realm"] == "Neotropical"
zp = np.load(os.path.join(OUT, "e10_xcm_perch.npz"), allow_pickle=True)
for key, mode in [("bn", "birdnet"), ("pc", "perch")]:
    L = z5["bn_logits"][:, cols].astype(np.float64) if key == "bn" else zp["logits"].astype(np.float64)
    Ls, Lt, Ys, Yt = L[src], L[tgt], Yall[src], Yall[tgt]
    ps = Ys.mean(0); qt = Yt.mean(0)
    Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt); Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
    def bbse(Ps, Pt, eps):
        K = Ys.shape[1]; mu1 = np.zeros(K); mu0 = np.zeros(K)
        for k in range(K):
            m1 = Ys[:, k] > 0.5
            if m1.sum() == 0 or (~m1).sum() == 0: mu1[k] = mu0[k] = ps[k]
            else: mu1[k] = Ps[m1, k].mean(); mu0[k] = Ps[~m1, k].mean()
        sep = mu1 - mu0
        return np.clip(np.where(sep < 0.05, ps, (Pt.mean(0) - mu0) / np.maximum(sep, 1e-9)), eps, 1 - eps)
    qsig = bbse(Pss, Pts, 0.001); qcs = bbse(Psc, Ptc, 0.001)
    em = np.clip(em_prior(Ys, Pts), 0.01, 0.99)
    anchor = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
    top3 = np.bincount(np.argsort(-Pts, axis=1)[:, :3].ravel(), minlength=K).astype(float) / len(Pts) / 3.0
    r, tv, mass = metrics(qcs, qt)
    rows[f"XCM/{mode}"] = {"src": round(float(pearsonr(ps, qt)[0]), 3), "mean": round(float(pearsonr(Pts.mean(0), qt)[0]), 3),
                            "anchor": round(float(pearsonr(anchor, qt)[0]), 3), "mean_cs": round(float(pearsonr(Ptc.mean(0), qt)[0]), 3),
                            "top3": round(float(pearsonr(top3, qt)[0]), 3), "em": round(float(pearsonr(em, qt)[0]), 3),
                            "bbse_sig": round(float(pearsonr(qsig, qt)[0]), 3), "bbse_cs": r, "tv": tv, "mass": mass, "true_mass": round(float(qt.sum()), 2)}
    print("XCM", mode, rows[f"XCM/{mode}"], flush=True)
json.dump(rows, open(os.path.join(OUT, "e36_table2.json"), "w"), indent=1)
