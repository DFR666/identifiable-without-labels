"""E25 probe: candidate label-free estimators for ranking, evaluated on all 16 cells.

Goal: find an estimator that stably beats both naive mean score and argmax-frequency anchor.
All estimators use only source labels (where needed) and target scores.
"""
import gc
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

from e9_common import OUT, DS, load_logits
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e6_route1 import prior_metrics
from e18_baselines import tabbse, acc
from e22_selection import bbse_q
from e14_protocol import target_files, rec_id


def load_cells():
    cells = {}
    for ds in DS:
        for mode in ["birdnet", "perch"]:
            d = load_logits(ds, mode); mask = d["mask"]
            Ls = d["Ls"][:, mask].astype(np.float64); Lt = d["Lt"][:, mask].astype(np.float64)
            Ys = d["Ys"][:, mask].astype(np.float64); Yt = d["Yt"][:, mask].astype(np.float64)
            F = target_files(ds, mode); assert len(F) == len(Lt)
            recs = np.array([rec_id(f) for f in F])
            cells[f"{ds}/{mode}"] = make_cell(Ls, Lt, Ys, Yt, recs)
            del d, Ls, Lt, Ys, Yt; gc.collect()
    z = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    Ys = z["Ys"].astype(np.float64); Yt = z["Yt"].astype(np.float64)
    for key, name in [("bn", "birdnet"), ("pc", "perch"), ("bp", "birdnetplus")]:
        Ls = z[f"{key}_s"].astype(np.float64); Lt = z[f"{key}_t"].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        ok = np.isfinite(Ls).all(0) & np.isfinite(Lt).all(0)
        cells[f"CEB/{name}"] = make_cell(Ls[:, ok], Lt[:, ok], Ys[:, ok], Yt[:, ok], np.array([str(f) for f in z["tgt_files"]]))
    zx = np.load(os.path.join(OUT, "e05_emb.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(OUT, "e05_species_final.json"), encoding="utf-8"))
    species, spdir = meta["species"], meta["spdir"]
    labs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                "models", "birdnet_v24_labels.txt"), encoding="utf-8")]
    cols = []
    for c in species:
        sci = " ".join([spdir[c].split("_")[0].capitalize()] + spdir[c].split("_")[1:])
        cols.append(next(i for i, l in enumerate(labs) if l.startswith(sci + "_")))
    cols = np.array(cols)
    Yall = np.eye(len(species), dtype=np.float64)[zx["species_idx"]]
    src = zx["realm"] == "Nearctic"; tgt = zx["realm"] == "Neotropical"
    zp = np.load(os.path.join(OUT, "e10_xcm_perch.npz"), allow_pickle=True)
    for mode, L in [("birdnet", zx["bn_logits"][:, cols].astype(np.float64)), ("perch", zp["logits"].astype(np.float64))]:
        cells[f"XCM/{mode}"] = make_cell(L[src], L[tgt], Yall[src], Yall[tgt], np.arange(int(tgt.sum())))
    zw = np.load(os.path.join(OUT, "e20_wus_scores.npz"), allow_pickle=True)
    src_files = [str(f) for f in zw["src_files"]]; tgt_files = [str(f) for f in zw["tgt_files"]]
    import av
    audio_dir = os.path.join(os.path.dirname(OUT), "data", "wus", "soundscape_data")

    def nclips(f):
        c = av.open(os.path.join(audio_dir, f)); d = c.duration / 1e6; c.close()
        return (int(d // 5) + 1) // 2

    blocks = {}
    pos = 0
    for f in src_files:
        k = nclips(f); blocks[f] = {"Y": zw["Ys"][pos:pos + k], "bn": zw["bn_s"][pos:pos + k], "bp": zw["bp_s"][pos:pos + k], "pc": zw["pc_s"][pos:pos + k]}; pos += k
    pos = 0
    for f in tgt_files:
        k = nclips(f); blocks[f] = {"Y": zw["Yt"][pos:pos + k], "bn": zw["bn_t"][pos:pos + k], "bp": zw["bp_t"][pos:pos + k], "pc": zw["pc_t"][pos:pos + k]}; pos += k
    hour = lambda f: int(f.split("_")[3][:2])
    morn = sorted([f for f in blocks if hour(f) < 12]); eve = sorted([f for f in blocks if hour(f) >= 12])
    cat = lambda fs, k: np.vstack([blocks[f][k] for f in fs])
    Ys_full = cat(morn, "Y").astype(np.float64); Yt_full = cat(eve, "Y").astype(np.float64)
    keep = (Ys_full.sum(0) > 0) & (Yt_full.sum(0) > 0)
    for key, name in [("bn", "birdnet"), ("bp", "birdnetplus"), ("pc", "perch")]:
        Ls = cat(morn, key)[:, keep].astype(np.float64); Lt = cat(eve, key)[:, keep].astype(np.float64)
        if key == "bp":
            Ls = np.log(np.clip(Ls, 1e-7, 1 - 1e-7) / (1 - np.clip(Ls, 1e-7, 1 - 1e-7)))
            Lt = np.log(np.clip(Lt, 1e-7, 1 - 1e-7) / (1 - np.clip(Lt, 1e-7, 1 - 1e-7)))
        recs_w = np.concatenate([[i] * blocks[f]["Y"].shape[0] for i, f in enumerate(eve)])
        cells[f"WUS/{name}"] = make_cell(Ls, Lt, Ys_full[:, keep], Yt_full[:, keep], recs_w)
    return cells


def make_cell(Ls, Lt, Ys, Yt, recs=None):
    K = Ls.shape[1]
    Pss, Pts = apply_sigmoid(Ls), apply_sigmoid(Lt)
    Psc, Ptc = apply_clip_softmax(Ls), apply_clip_softmax(Lt)
    anchor = np.bincount(Pts.argmax(1), minlength=K) / len(Pts)
    top3 = np.bincount(np.argsort(-Pts, axis=1)[:, :3].ravel(), minlength=K).astype(float) / len(Pts) / 3.0
    q = {"bbse_sig": bbse_q(Pss, Ys, Pts), "bbse_cs": bbse_q(Psc, Ys, Ptc),
         "ta_cs": tabbse(Psc, Ys, Ptc, 0.5), "acc_cs": acc(Psc, Ys, Ptc),
         "acc_sig": acc(Pss, Ys, Pts)}
    return {"K": K, "Ys": Ys, "Yt": Yt, "qt": Yt.mean(0), "ps": Ys.mean(0),
            "Pss": Pss, "Psc": Psc, "Pts": Pts, "Ptc": Ptc, "anchor": anchor, "top3": top3, "recs": recs,
            "mean_sig": Pts.mean(0), "mean_cs": Ptc.mean(0), "q": q}


def norm(x):
    x = np.clip(np.asarray(x, float), 0, None)
    s = x.sum()
    return x / s if s > 0 else x


def rankvec(x):
    return (np.argsort(np.argsort(x)) + 1.0) / len(x)


def estimators(c):
    anchor = c["anchor"]; ms = c["mean_sig"]; mc = c["mean_cs"]; q = c["q"]
    E = {"mean_sig": ms, "mean_cs": mc, "anchor": anchor, "top3": c["top3"],
         "bbse_sig": q["bbse_sig"], "bbse_cs": q["bbse_cs"], "ta_cs": q["ta_cs"],
         "acc_cs": q["acc_cs"], "acc_sig": q["acc_sig"]}
    # normalized compositions
    E["avg_anchor"] = (q["bbse_sig"] + q["bbse_cs"] + anchor) / 3.0
    E["ens_mean_anchor"] = 0.5 * norm(mc) + 0.5 * norm(anchor)
    E["ens_msig_anchor"] = 0.5 * norm(ms) + 0.5 * norm(anchor)
    E["ens_mean_anchor_bbse"] = (norm(mc) + norm(anchor) + norm(q["bbse_cs"])) / 3.0
    E["ens3_ta"] = (norm(mc) + norm(anchor) + norm(q["ta_cs"])) / 3.0
    E["ens_rank4"] = (rankvec(ms) + rankvec(mc) + rankvec(anchor) + rankvec(q["bbse_cs"])) / 4.0
    E["ens_rank_all"] = (rankvec(ms) + rankvec(mc) + rankvec(anchor) + rankvec(q["bbse_cs"]) + rankvec(q["ta_cs"]) + rankvec(q["acc_cs"])) / 6.0
    E["median_rank"] = np.median(np.stack([rankvec(ms), rankvec(mc), rankvec(anchor), rankvec(q["bbse_cs"]), rankvec(q["ta_cs"])]), axis=0)
    E["mean_rank4"] = (rankvec(mc) + rankvec(anchor) + rankvec(q["bbse_cs"]) + rankvec(q["ta_cs"])) / 4.0
    return E


def main():
    cells = load_cells()
    rows = {}
    for name, c in cells.items():
        E = estimators(c)
        rows[name] = {k: round(prior_metrics(v, c["qt"])["pearson"], 4) for k, v in E.items()}
        print(name, {k: round(rows[name][k], 3) for k in ["mean_sig", "mean_cs", "anchor", "bbse_cs", "ta_cs", "avg_anchor", "ens_mean_anchor", "ens3_ta", "ens_rank4", "median_rank"]}, flush=True)
    keys = list(next(iter(rows.values())).keys())
    base = {n: max(rows[n]["mean_sig"], rows[n]["mean_cs"], rows[n]["anchor"]) for n in rows}
    summary = {}
    for k in keys:
        rs = [rows[n][k] for n in rows]
        summary[k] = {"mean_r": round(float(np.mean(rs)), 4), "min_r": round(float(np.min(rs)), 4),
                      "beats_best_baseline": int(sum(rows[n][k] > base[n] + 1e-9 for n in rows)),
                      "beats_mean_sig": int(sum(rows[n][k] > rows[n]["mean_sig"] for n in rows)),
                      "beats_mean_cs": int(sum(rows[n][k] > rows[n]["mean_cs"] for n in rows)),
                      "beats_anchor": int(sum(rows[n][k] > rows[n]["anchor"] for n in rows))}
    out = {"rows": rows, "summary": summary}
    json.dump(out, open(os.path.join(OUT, "e25_estimator_probe.json"), "w"), indent=1)
    print("\n=== summary ===")
    for k, v in sorted(summary.items(), key=lambda kv: -kv[1]["mean_r"]):
        print(k, v)
    L = ["| Estimator | mean r | min r | beats best baseline | beats mean_sig | beats mean_cs | beats anchor |", "|---|---|---|---|---|---|---|"]
    for k, v in sorted(summary.items(), key=lambda kv: -kv[1]["mean_r"]):
        L.append(f"| {k} | {v['mean_r']} | {v['min_r']} | {v['beats_best_baseline']}/16 | {v['beats_mean_sig']}/16 | {v['beats_mean_cs']}/16 | {v['beats_anchor']}/16 |")
    open(os.path.join(OUT, "e25_estimator_probe.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
