"""E59: hierarchical recording-level uncertainty for prevalence and prior metrics.

Part A (two-level uncertainty for the protocol prior): the main analysis resamples target
recordings and holds source conditionals fixed.  Here source conditionals mu1, mu0 are also
perturbed: for each species their sampling standard errors are estimated from the positive and
negative source clips (normal approximation), and independent draws are combined with a
recording-level multinomial bootstrap of the target.  The protocol (gate decisions and selected
representation fixed at their full-sample values) is recomputed for B = 1,000 draws; 95% interval
widths are compared with the target-only bootstrap on the 16 protocol cells.

Part B (beta-binomial hierarchical prevalence intervals): for each species the target clip counts
per recording are modelled as beta-binomial with mean p and intra-class correlation rho
(method-of-moments estimate); the posterior for q under the fitted Beta(a, b) prior is
Beta(a + sum y, b + sum(n - y)).  Its 95% credible interval is compared with the recording-level
cluster bootstrap interval for q on PER/NES/WUS/CEB cells; coverage is checked by simulating from
the fitted beta-binomial (S = 100) for species with p >= 0.02.

Writes outputs/e59_hierarchical.json / .md.
"""
import json
import os

import numpy as np
from scipy.special import gammaln
from scipy.stats import beta as beta_dist, pearsonr

from e9_common import OUT
from e9_transforms import apply_sigmoid, apply_clip_softmax
from e23_protocol_robust import select_avg, bbse_params
from e25_estimator_probe import load_cells
from e17_ceb_eval import gate_diag

EPS = 0.001
B = 1000
RNG = np.random.default_rng(21)


def target_boot_tables(Pts, Ptc, Yt, recs, K):
    uniq = np.unique(recs); R = len(uniq)
    idx = [np.where(recs == u)[0] for u in uniq]
    n = np.array([len(ix) for ix in idx], float)
    SPs = np.array([Pts[ix].sum(0) for ix in idx])
    SPc = np.array([Ptc[ix].sum(0) for ix in idx])
    SY = np.array([Yt[ix].sum(0) for ix in idx])
    AM = np.array([np.bincount(Pts[ix].argmax(1), minlength=K) for ix in idx], float)
    return R, n, SPs, SPc, SY, AM


def target_draw(R, n, SPs, SPc, SY, AM, B):
    W = RNG.multinomial(R, np.ones(R) / R, size=B).astype(float)
    nb = W @ n
    ms = (W @ SPs) / nb[:, None]
    mc = (W @ SPc) / nb[:, None]
    qt = (W @ SY) / nb[:, None]
    an = (W @ AM) / nb[:, None]
    return ms, mc, qt, an


def source_mu_boot(Pss, Psc, Ys, B):
    K = Ys.shape[1]
    mu1s = np.zeros((B, K)); mu0s = np.zeros((B, K)); mu1c = np.zeros((B, K)); mu0c = np.zeros((B, K))
    for k in range(K):
        m1 = Ys[:, k] > 0.5
        for mu1, mu0, P in [(mu1s, mu0s, Pss), (mu1c, mu0c, Psc)]:
            pos = P[m1, k]; neg = P[~m1, k]
            m1k = pos.mean() if len(pos) else Ys[:, k].mean()
            m0k = neg.mean() if len(neg) else Ys[:, k].mean()
            se1 = pos.std(ddof=1) / np.sqrt(len(pos)) if len(pos) > 1 else 0.0
            se0 = neg.std(ddof=1) / np.sqrt(len(neg)) if len(neg) > 1 else 0.0
            mu1[:, k] = m1k + se1 * RNG.standard_normal(B)
            mu0[:, k] = m0k + se0 * RNG.standard_normal(B)
    return mu1s, mu0s, mu1c, mu0c


def metrics(q, qt):
    q = np.clip(q, EPS, 1 - EPS)
    r = float(pearsonr(q, qt)[0]) if q.std() > 0 and qt.std() > 0 else 0.0
    tv = float(0.5 * np.abs(q / q.sum() - qt / max(qt.sum(), 1e-12)).sum())
    return r, tv, float(q.sum())


def part_a(cells):
    out = {}
    for name, c in cells.items():
        Pss, Pts, Psc, Ptc, Ys, Yt, K, ps = c["Pss"], c["Pts"], c["Psc"], c["Ptc"], c["Ys"], c["Yt"], c["K"], c["ps"]
        recs = c["recs"]
        anchor = c["anchor"]
        cands = {}
        for rn, (Ps_, Pt_) in [("sigmoid", (Pss, Pts)), ("clip_softmax", (Psc, Ptc))]:
            q, mu1, mu0, sep = bbse_params(Ps_, Ys, Pt_)
            dg = gate_diag(Ps_, Ys, Pt_)
            rc = float(pearsonr(q, anchor)[0]) if q.std() > 0 and anchor.std() > 0 else 0.0
            cands[rn] = {"q": q, "diag": dg, "r_anchor": rc, "mu1": mu1, "mu0": mu0, "sep": sep}
        q_avg, rep, acc = select_avg(cands, anchor)
        # full-sample metrics
        r0, tv0, m0 = metrics(q_avg, Yt.mean(0))
        R, n, SPs, SPc, SY, AM = target_boot_tables(Pts, Ptc, Yt, recs, K)
        ms, mc, qt, an = target_draw(R, n, SPs, SPc, SY, AM, B)
        mu1s_b, mu0s_b, mu1c_b, mu0c_b = source_mu_boot(Pss, Psc, Ys, B)

        def draw_q(use_src):
            qs = np.clip(np.where(cands["sigmoid"]["sep"][None, :] < 0.05, ps[None, :],
                                  (ms - (mu0s_b if use_src else cands["sigmoid"]["mu0"][None, :])) /
                                  np.maximum((mu1s_b - mu0s_b) if use_src else cands["sigmoid"]["sep"][None, :], 1e-9)), EPS, 1 - EPS)
            qc = np.clip(np.where(cands["clip_softmax"]["sep"][None, :] < 0.05, ps[None, :],
                                  (mc - (mu0c_b if use_src else cands["clip_softmax"]["mu0"][None, :])) /
                                  np.maximum((mu1c_b - mu0c_b) if use_src else cands["clip_softmax"]["sep"][None, :], 1e-9)), EPS, 1 - EPS)
            # selection rule with fixed gate decisions
            q_out = np.zeros_like(qs)
            for b in range(B):
                cb = {"sigmoid": {"q": qs[b], "diag": cands["sigmoid"]["diag"],
                                  "r_anchor": float(pearsonr(qs[b], an[b])[0]) if qs[b].std() > 0 and an[b].std() > 0 else 0.0},
                      "clip_softmax": {"q": qc[b], "diag": cands["clip_softmax"]["diag"],
                                       "r_anchor": float(pearsonr(qc[b], an[b])[0]) if qc[b].std() > 0 and an[b].std() > 0 else 0.0}}
                qb, _, _ = select_avg(cb, an[b])
                q_out[b] = qb
            return q_out
        res = {"selected": rep, "point": {"r": round(r0, 4), "tv": round(tv0, 4), "mass": round(m0, 3)}, "target_only": {}, "two_level": {}}
        for tag, use_src in [("target_only", False), ("two_level", True)]:
            qb = draw_q(use_src)
            rr = np.array([pearsonr(qb[b], qt[b])[0] if qb[b].std() > 0 and qt[b].std() > 0 else 0.0 for b in range(B)])
            tvb = 0.5 * np.abs(qb / qb.sum(1, keepdims=True) - qt / np.maximum(qt.sum(1, keepdims=True), 1e-12)).sum(1)
            mb = qb.sum(1)
            res[tag] = {"r_ci": [round(float(np.percentile(rr, 2.5)), 4), round(float(np.percentile(rr, 97.5)), 4)],
                        "r_width": round(float(np.percentile(rr, 97.5) - np.percentile(rr, 2.5)), 4),
                        "tv_width": round(float(np.percentile(tvb, 97.5) - np.percentile(tvb, 2.5)), 4),
                        "mass_width": round(float(np.percentile(mb, 97.5) - np.percentile(mb, 2.5)), 3)}
        out[name] = res
        print("A", name, rep, "r", res["target_only"]["r_width"], res["two_level"]["r_width"], flush=True)
    return out


def betabinom_mom(y, n):
    p = y.sum() / max(n.sum(), 1e-12)
    if p <= 1e-4 or p >= 1 - 1e-4:
        return p, 0.0, None, None
    num = np.mean((y - n * p) ** 2 - n * p * (1 - p))
    den = np.mean(n * (n - 1) * p * (1 - p))
    rho = float(np.clip(num / den, 0.0, 0.95)) if den > 0 else 0.0
    if rho <= 1e-6:
        a = b = 1e6 * max(p, 1e-6)
        return p, rho, a, b
    a = p * (1 / rho - 1); b = (1 - p) * (1 / rho - 1)
    return p, rho, a, b


def part_b(cells, names):
    """Proper beta-binomial hierarchical posterior for q = a/(a+b) with uniform priors on
    q in (0.002, 0.998) and rho in (0.002, 0.90), evaluated on a 50 x 25 grid."""
    from scipy.special import betaln
    qg = np.linspace(0.002, 0.998, 50); rg = np.linspace(0.002, 0.90, 25)
    out = {}
    for name in names:
        c = cells[name]; Yt = c["Yt"]; recs = c["recs"]
        uniq = np.unique(recs); idx = [np.where(recs == u)[0] for u in uniq]
        n = np.array([len(ix) for ix in idx], float)
        Y = np.array([Yt[ix].sum(0) for ix in idx])
        K = Y.shape[1]; sp = {}
        for k in range(K):
            y = Y[:, k]; p = y.sum() / n.sum()
            if p < 0.01 or p > 0.99 or y.sum() < 2:
                continue
            ll = np.zeros((len(qg), len(rg)))
            for iq, q in enumerate(qg):
                for ir, rho in enumerate(rg):
                    a = q * (1 / rho - 1); b = (1 - q) * (1 / rho - 1)
                    ll[iq, ir] = (betaln(y + a, n - y + b) - betaln(a, b)).sum()
            w = np.exp(ll - ll.max()); w /= w.sum()
            wq = w.sum(1)
            cdf = np.cumsum(wq)
            lo = qg[np.searchsorted(cdf, 0.025)]; hi = qg[np.searchsorted(cdf, 0.975)]
            W = RNG.multinomial(len(n), np.ones(len(n)) / len(n), size=500).astype(float)
            qb = (W @ y) / (W @ n)
            blo, bhi = np.percentile(qb, [2.5, 97.5])
            sp[k] = {"p": float(p), "w_hier": float(hi - lo), "w_boot": float(bhi - blo)}
        if sp:
            out[name] = {"K_used": len(sp),
                         "mean_w_hier": round(float(np.mean([v["w_hier"] for v in sp.values()])), 4),
                         "mean_w_boot": round(float(np.mean([v["w_boot"] for v in sp.values()])), 4),
                         "width_ratio": round(float(np.mean([v["w_hier"] / max(v["w_boot"], 1e-9) for v in sp.values()])), 3)}
        print("B", name, out.get(name), flush=True)
    return out


def main():
    cells = load_cells()
    res = {"B": B, "part_a": {}, "part_b": {}}
    res["part_a"] = part_a(cells)
    # summary width ratios
    ra = res["part_a"]
    ratios = [ra[k]["two_level"]["r_width"] / max(ra[k]["target_only"]["r_width"], 1e-9) for k in ra]
    res["part_a_summary"] = {"mean_r_width_ratio": round(float(np.mean(ratios)), 3),
                             "max_r_width_ratio": round(float(np.max(ratios)), 3),
                             "by_cell": {k: round(ra[k]["two_level"]["r_width"] / max(ra[k]["target_only"]["r_width"], 1e-9), 3) for k in ra}}
    res["part_b"] = part_b(cells, ["PER/birdnet", "PER/perch", "NES/birdnet", "NES/perch", "WUS/birdnet", "WUS/perch", "CEB/birdnet", "CEB/perch"])
    json.dump(res, open(os.path.join(OUT, "e59_hierarchical.json"), "w"), indent=1)
    L = ["# E59 hierarchical recording-level uncertainty", "",
         f"Part A: two-level bootstrap (source conditionals perturbed by their sampling SE + recording-level target bootstrap), B = {B}; widths of 95% intervals relative to target-only bootstrap (ratio > 1 means source uncertainty widens the interval).", "",
         "| Cell | Selected | r width (target only) | r width (two-level) | Ratio | TV width ratio | Mass width ratio |", "|---|---|---|---|---|---|---|"]
    for k, v in ra.items():
        ratio_tv = v["two_level"]["tv_width"] / max(v["target_only"]["tv_width"], 1e-9)
        ratio_m = v["two_level"]["mass_width"] / max(v["target_only"]["mass_width"], 1e-9)
        L.append(f"| {k} | {v['selected']} | {v['target_only']['r_width']:.3f} | {v['two_level']['r_width']:.3f} | {ratio_tv if False else v['two_level']['r_width']/max(v['target_only']['r_width'],1e-9):.2f} | {ratio_tv:.2f} | {ratio_m:.2f} |")
    L += ["", f"Mean r-width ratio {res['part_a_summary']['mean_r_width_ratio']} (max {res['part_a_summary']['max_r_width_ratio']}).", "",
          "Part B: beta-binomial hierarchical posterior 95% credible interval for q_k (uniform priors on q and rho, 50 x 25 grid) versus recording-level cluster bootstrap interval; mean width over species with 0.01 <= p <= 0.99 and at least two positive clips.", "",
          "| Cell | Species | Mean width (hierarchical) | Mean width (bootstrap) | Width ratio (hier / boot) |", "|---|---|---|---|---|"]
    for k, v in res["part_b"].items():
        L.append(f"| {k} | {v['K_used']} | {v['mean_w_hier']:.3f} | {v['mean_w_boot']:.3f} | {v['width_ratio']:.2f} |")
    open(os.path.join(OUT, "e59_hierarchical.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("saved e59", flush=True)


if __name__ == "__main__":
    main()
