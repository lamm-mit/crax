#!/usr/bin/env python3
"""Statistics of the virtual SENT specimens: SI Table S17 and the K_Q numbers of main-text Fig. 3a.

Produces, per design, on the specific apparent toughness K_Q / rho_bin (12 lattice angles x 4 realizations): the rose
mean (mean of the 12 direction means) with a 95 % t interval over the 4 realization-level rose means (3 degrees of
freedom), the worst direction mean and its load direction phi, CVaR_0.5 over the 48 tests, the swing (max/min
direction mean), D with its bias-centred interval from the exhaustive bootstrap over the 4 realizations (all 256
index tuples, jointly across angles, widened by f = t_{0.975,3} sqrt(4/3) / z_{0.975} = 1.875), and the rose mean
over the plane-strain toughness of the solid, K_s = sqrt(E G_c / (1 - nu^2)) = 0.4297. Then CRAX-WΩ / design - 1:
rose mean with a Fieller interval and a paired t test (3 dof); worst direction and CVaR_0.5 by the exhaustive paired
bootstrap (worst direction re-selected in each resample, t-widened percentile interval, two-sided p floored at
2/256); realizations won; Holm across the five full-rose references (squashed honeycomb, regular hexagon, running
bond, Voronoi foam, SIMP-KΩ); CRAX-WU, CRAX-WU-LV and CRAX-MWΩ as unadjusted context. SIMP-KΩ was not run at L = 0
(phi = 90): its rose is completed by four-fold symmetry (L = 0 := L = 90). SIMP-KU is not compared (no transverse
load path). The regular hexagon is paired by (seed, sample) with the square cells (its fields correlate at r = 0.96).
All resampling is exhaustive, so the stored rows reproduce the paper's numbers exactly.

Inputs: rows of ``sent.py`` (default ``data/cracked_specimens/sent_rows.csv``), ``designs/<key>/metadata.json``
(specific divisors). Outputs: ``reproduce/results/sent/kq_statistics.json``, ``tables.md``. Cost: seconds on a CPU.

Example::

    python reproduce/analyze_sent.py [--rows reproduce/results/sent/sent_rows.csv]
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sst

import common
from crax import statistics as S

LABELS = list(range(0, 180, 15))
N = 4
SEED = 424242
W_SPEC, A_CRACK, Y_CAL = 8.0, 3.6, 0.991
PEAK_TO_KQ = Y_CAL * math.sqrt(math.pi * A_CRACK) / W_SPEC
K_SOLID = math.sqrt(210.0 * 8.0e-4 / (1 - 0.3 ** 2))
FAC = float(sst.t.ppf(0.975, N - 1) / sst.norm.ppf(0.975) * math.sqrt(N / (N - 1)))
T975 = float(sst.t.ppf(0.975, N - 1))
IDX = np.array(list(itertools.product(range(N), repeat=N)))
P_FLOOR, P_FLOOR_1S = 2.0 / len(IDX), 1.0 / len(IDX)
DESIGNS = ("crax_womega", "crax_wu", "crax_wu_lv", "squashed_honeycomb", "regular_hexagon", "running_bond",
           "voronoi_foam", "simp_komega", "simp_ku", "crax_mwomega")
PRIMARY = ("squashed_honeycomb", "regular_hexagon", "running_bond", "voronoi_foam", "simp_komega")
CONTEXT = ("crax_wu", "crax_wu_lv", "crax_mwomega")


def phi_of(L, period=180):
    return int((L + 90) % period)


def boot_arr(Y):
    return np.moveaxis(Y[:, IDX], 0, 1)


def b_rose(X):
    return X.mean((1, 2))


def b_worst(X):
    return X.mean(2).min(1)


def b_cvar(X):
    Z = np.sort(X.reshape(X.shape[0], -1), axis=1)
    return Z[:, : Z.shape[1] // 2].mean(1)


def d2_estimate(Y):
    X = np.log(Y)
    n, A = X.shape[-1], X.shape[-2]
    w = np.full(A, 1.0 / A)
    m = X.mean(-1)
    mc = m - (m * w).sum(-1, keepdims=True)
    V = (w * mc ** 2).sum(-1)
    R = X - m[..., None]
    Rc = R - (w[:, None] * R).sum(-2, keepdims=True)
    noise = (w[:, None] * Rc ** 2).sum((-2, -1)) / (n * (n - 1))
    return V - noise, V, noise


def sq(x):
    return float(math.sqrt(max(float(x), 0.0)))


def d_summary(Y):
    d2, V, nz = (float(x) for x in d2_estimate(Y))
    e = d2_estimate(boot_arr(Y))[0] - V
    q = np.percentile(FAC * e, [2.5, 97.5, 95.0])
    return dict(D=sq(d2), D2=d2, D_ci95=[sq(d2 + q[0]), sq(d2 + q[1])], D_ub95_one_sided=sq(d2 + q[2])), e


def fieller(a, b, df=N - 1):
    """Paired Fieller 95 % interval of mean(a)/mean(b) and the paired t test of equal means."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    ma, mb = a.mean(), b.mean()
    t = float(sst.t.ppf(0.975, df))
    C = np.cov(np.vstack([a, b]), ddof=1)
    vaa, vbb, vab = C[0, 0] / n, C[1, 1] / n, C[0, 1] / n
    A2, B2, C2 = mb ** 2 - t ** 2 * vbb, ma * mb - t ** 2 * vab, ma ** 2 - t ** 2 * vaa
    disc = B2 ** 2 - A2 * C2
    ci = None if (A2 <= 0 or disc < 0) else [float((B2 - math.sqrt(disc)) / A2), float((B2 + math.sqrt(disc)) / A2)]
    se = math.sqrt(max(vaa + vbb - 2 * vab, 1e-300))
    tt = (ma - mb) / se
    return dict(ratio=float(ma / mb), ci=ci, t=float(tt), p=float(2 * sst.t.sf(abs(tt), df)))


def boot_ratio(Ya, Yb, fn):
    """Exhaustive paired bootstrap of log fn(a)/fn(b); t-widened percentile interval, p by inverting it."""
    lr = np.log(fn(boot_arr(Ya))) - np.log(fn(boot_arr(Yb)))
    obs = float(np.log(fn(Ya[None])[0]) - np.log(fn(Yb[None])[0]))
    e = lr - obs
    q = np.quantile(FAC * e, [0.025, 0.975])
    p_raw = float(min(1.0, 2 * min(np.mean(FAC * e <= -obs), np.mean(FAC * e >= -obs))))
    return dict(ratio=float(math.exp(obs)), ci=[float(math.exp(obs + q[0])), float(math.exp(obs + q[1]))],
                p=max(p_raw, P_FLOOR), p_unfloored=p_raw)


def load(path: Path, vol: dict):
    """{design: (specific K_Q (labels, 4), raw K_Q, labels)} from SENT rows (seed 424242)."""
    peaks = defaultdict(dict)
    for r in common.read_rows(path):
        if int(r["seed"]) != SEED or r["design"] not in DESIGNS:
            continue
        peaks[r["design"]][(int(float(r["angle_label_deg"])), int(r["sample"]))] = float(r["peak_load"])
    out = {}
    for key, c in peaks.items():
        P = np.full((len(LABELS), N), np.nan)
        for (L, k), p in c.items():
            if L in LABELS and k < N:
                P[LABELS.index(L), k] = p
        if key == "simp_komega" and np.isnan(P[0]).all():     # four-fold symmetry: L = 0 (phi 90) := L = 90 (phi 0)
            P[0] = P[LABELS.index(90)]
        present = [i for i in range(len(LABELS)) if not np.isnan(P[i]).any()]
        K = PEAK_TO_KQ * P[present]
        out[key] = (K / vol[key], K, [LABELS[i] for i in present])
    return out


def profile(Ks, K, labs, period):
    m = Ks.mean(1)
    iw = int(m.argmin())
    dsum, _ = d_summary(Ks)
    se = Ks.mean(0).std(ddof=1) / math.sqrt(N)
    out = dict(n_labels=len(labs), rose_mean=float(m.mean()),
               rose_mean_ci95_t3=[float(Ks.mean(0).mean() - T975 * se), float(Ks.mean(0).mean() + T975 * se)],
               worst=float(m[iw]), worst_phi=phi_of(labs[iw]), worst_phi_mod_period=phi_of(labs[iw], period),
               cvar50=float(S.cvar50(Ks.ravel())), swing=float(m.max() / m.min()),
               rose_mean_over_Ksolid=float(K.mean(1).mean() / K_SOLID), angle_means=[float(v) for v in m],
               labels=labs, **dsum)
    return out


def compare(Ya, Yb, labs_a, labs_b):
    out = {"rose_mean": fieller(Ya.mean(0), Yb.mean(0)), "worst": boot_ratio(Ya, Yb, b_worst),
           "cvar50": boot_ratio(Ya, Yb, b_cvar)}
    common_l = sorted(set(labs_a) & set(labs_b))
    A_ = Ya[[labs_a.index(L) for L in common_l]]
    B_ = Yb[[labs_b.index(L) for L in common_l]]
    out["wins"] = dict(won=int((A_ > B_).sum()), of=int(A_.size))
    da, ea = d_summary(Ya)
    db, eb = d_summary(Yb)
    delta = db["D2"] - da["D2"]
    eD = eb - ea
    out["D_contrast"] = dict(delta_D2=float(delta), p_one_sided=float(max(np.mean(FAC * eD <= -delta), P_FLOOR_1S)))
    return out


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--rows", type=Path, default=None)
    args = ap.parse_args()
    rows = args.rows or common.DATA / "cracked_specimens" / "sent_rows.csv"
    vol = {k: json.loads((common.DESIGNS / k / "metadata.json").read_text(encoding="utf-8"))["specific_value_divisor"]
           for k in DESIGNS}
    data = load(rows, vol)
    out = args.out or common.output_dir("sent", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    res = {"rows": str(rows), "designs": {}, "vs_womega": {}}
    for key in DESIGNS:
        if key in data:
            Ks, K, labs = data[key]
            res["designs"][key] = dict(name=common.paper_name(key),
                                       **profile(Ks, K, labs, 60 if key == "regular_hexagon" else 180))
    if "crax_womega" in data:
        Ya, _, la = data["crax_womega"]
        for ref in PRIMARY + CONTEXT:
            if ref in data:
                Yb, _, lb = data[ref]
                res["vs_womega"][ref] = dict(name=common.paper_name(ref), **compare(Ya, Yb, la, lb))
        fam = [r for r in PRIMARY if r in res["vs_womega"]]
        for st in ("rose_mean", "worst", "cvar50"):
            for r, p in zip(fam, S.holm([res["vs_womega"][r][st]["p"] for r in fam])):
                res["vs_womega"][r][st]["p_holm"] = float(p)
        for r, p in zip(fam, S.holm([res["vs_womega"][r]["D_contrast"]["p_one_sided"] for r in fam])):
            res["vs_womega"][r]["D_contrast"]["p_holm"] = float(p)
    common.write_json(out / "kq_statistics.json", res)
    lines = ["Design | rose mean [95 % CI] | worst (phi) | CVaR50 | swing | D [95 % CI] | K/K_s", "---|---|---|---|---|---|---"]
    for k, d in res["designs"].items():
        lines.append(f"{d['name']} | {d['rose_mean']:.3f} [{d['rose_mean_ci95_t3'][0]:.3f}, {d['rose_mean_ci95_t3'][1]:.3f}]"
                     f" | {d['worst']:.3f} ({d['worst_phi']}) | {d['cvar50']:.3f} | {d['swing']:.2f} | {d['D']:.2f} "
                     f"[{d['D_ci95'][0]:.2f}, {d['D_ci95'][1]:.2f}] | {d['rose_mean_over_Ksolid']:.2f}")
    lines += ["", "CRAX-WΩ / design - 1 | rose mean [CI] p_Holm | worst [CI] p_Holm | CVaR50 [CI] p_Holm | won",
              "---|---|---|---|---"]
    for r, c in res["vs_womega"].items():
        f = lambda d: (f"{100 * (d['ratio'] - 1):+.1f} % [{100 * (d['ci'][0] - 1):+.1f}, {100 * (d['ci'][1] - 1):+.1f}] "
                       f"{d.get('p_holm', d['p']):.3f}{'' if 'p_holm' in d else '*'}")
        lines.append(f"{c['name']} | {f(c['rose_mean'])} | {f(c['worst'])} | {f(c['cvar50'])} | "
                     f"{c['wins']['won']}/{c['wins']['of']}")
    text = "\n".join(lines) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
