"""Step 10: sensitivity of the direction dependence to the 23 imputed tests (SI Section S18.3, "Sensitivity to the
imputed tests").

The direction-dependence size D (step 9) of specific work and of the elastic modulus is re-estimated on the 54 tests with
a valid video track alone (50 lattice tests with work), with the primary estimator of step 9: log y on design-direction
cells plus a common test-day term, D^2 = m'Am - s^2 tr(A C), over the directions that keep at least one tracked test
(weights renormalized if a direction is empty; every rose direction keeps at least one). Intervals: parametric
bootstrap of the fitted model, 4000 draws (numpy default_rng(20261014)). Peak stress needs no correction.
The rose-mean specific work of CRAX-WΩ over the honeycomb and the hexagon, and the ratio of the weakest tracked
directions, are recomputed on the tracked tests with the estimators of steps 7 and 8 (raw ratios: pooled sd of the
test-day model fitted to the tracked lattice tests).

Input : results/values.csv (step 7), results/tests_corrected.csv (step 5)
Output: results/sensitivity_tracked_only.json
"""
import math
from collections import defaultdict

import numpy as np

from common import DESIGN_ORDER, LATTICES, RESULTS, ROSE_WEIGHTS, read_csv, tq, write_json

ROSE = {"crax_womega": {a: 1.0 for a in range(0, 180, 15)}, "squashed_honeycomb": {0: 1, 30: 2, 60: 2, 90: 1},
        "regular_hexagon": {0: 1, 15: 2, 30: 1}}


def tests(vals, vc, q, measured_only):
    out = []
    for k, r in vals.items():
        if r["design"] not in LATTICES or r["use_work"] != "True" or r[q] in ("", None):
            continue
        if measured_only and vc[k]["gauge_source"] != "measured":
            continue
        out.append(dict(design=r["design"], angle=int(r["raster_angle"]), day=r["day"], y=math.log(float(r[q]))))
    return out


def fit(ts):
    cells = sorted({(t["design"], t["angle"]) for t in ts})
    X = np.column_stack([[(t["design"], t["angle"]) == c for t in ts] for c in cells]
                        + [[t["day"] == "D2" for t in ts]]).astype(float)
    y = np.array([t["y"] for t in ts])
    C = np.linalg.inv(X.T @ X); b = C @ X.T @ y; e = y - X @ b; nu = len(y) - X.shape[1]
    return cells, X, y, b, C, math.sqrt(float(e @ e) / nu), nu


def D_of(cells, b, C, s, d):
    labs = [a for a in ROSE[d] if (d, a) in cells]
    idx = [cells.index((d, a)) for a in labs]
    w = np.array([ROSE[d][a] for a in labs], float); w /= w.sum()
    A = np.diag(w) - np.outer(w, w)
    m = b[idx]
    D2 = float(m @ A @ m - s * s * np.trace(A @ C[np.ix_(idx, idx)]))
    return math.sqrt(max(D2, 0.0)), labs


def tracked_work_ratios(vals, vc):
    """rose-mean and weakest-direction specific-work ratios of CRAX-WΩ on the tracked lattice tests (raw, as steps 7-8)"""
    ts = [dict(design=r["design"], angle=int(r["raster_angle"]), day=r["day"], y=float(r["spec_W"]))
          for k, r in vals.items() if r["design"] in LATTICES and r["use_work"] == "True" and vc[k]["gauge_source"] == "measured"]
    cells = sorted({(t["design"], t["angle"]) for t in ts}, key=lambda c: (DESIGN_ORDER.index(c[0]), c[1]))
    y = np.log([t["y"] for t in ts])
    X = np.column_stack([[(t["design"], t["angle"]) == c for t in ts] for c in cells]
                        + [[t["day"] == "D2" for t in ts]]).astype(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
    dof = len(y) - np.linalg.matrix_rank(X); s = math.sqrt(float(e @ e / dof)); t975 = tq(dof)

    def groups(d):
        g = defaultdict(list)
        for t in ts:
            if t["design"] == d:
                g[t["angle"]].append(t["y"])
        return dict(sorted(g.items()))

    def rose(d):
        g = groups(d)
        w = {a: (ROSE_WEIGHTS[d][a] if d in ROSE_WEIGHTS else 1.0) for a in g}; ws = sum(w.values())
        mean = sum(w[a] / ws * float(np.mean(v)) for a, v in g.items())
        return mean, s * math.sqrt(sum((w[a] / ws) ** 2 / len(v) for a, v in g.items())), g
    out = dict(n_tests=len(ts), dof=dof, model_s=s)
    mw, sew, gw = rose("crax_womega")
    for ref in ("squashed_honeycomb", "regular_hexagon"):
        mr, ser, gr = rose(ref)
        r = mw / mr; se = math.sqrt(sew ** 2 + ser ** 2)
        aw = min(gw, key=lambda a: np.mean(gw[a])); ar = min(gr, key=lambda a: np.mean(gr[a]))
        rw = float(np.mean(gw[aw]) / np.mean(gr[ar])); sw = s * math.sqrt(1 / len(gw[aw]) + 1 / len(gr[ar]))
        out[ref] = dict(rose_mean_ratio=r, rose_ci95=[r * math.exp(-t975 * se), r * math.exp(t975 * se)],
                        weakest=dict(crax_womega_raster_angle=aw, n_crax_womega=len(gw[aw]), reference_raster_angle=ar,
                                     n_reference=len(gr[ar]), ratio=rw,
                                     ci95=[rw * math.exp(-t975 * sw), rw * math.exp(t975 * sw)]))
    return out


def main():
    vals = {r["test"]: r for r in read_csv(RESULTS / "values.csv")}
    vc = {r["test"]: r for r in read_csv(RESULTS / "tests_corrected.csv")}
    rng = np.random.default_rng(20261014)
    res = {}
    for q in ("spec_W", "k_20_60"):
        res[q] = {}
        for mo in (False, True):
            ts = tests(vals, vc, q, mo)
            cells, X, y, b, C, s, nu = fit(ts)
            est = {d: D_of(cells, b, C, s, d) for d in ROSE}
            boot = {d: [] for d in ROSE}
            mu = X @ b
            for _ in range(4000):
                yb = mu + rng.normal(0, s, len(y))
                bb = C @ X.T @ yb; eb = yb - X @ bb; sb = math.sqrt(float(eb @ eb) / nu)
                for d in ROSE:
                    boot[d].append(D_of(cells, bb, C, sb, d)[0])
            tag = "tracked_only" if mo else "all_tests"
            res[q][tag] = {d: dict(D=est[d][0], ci95=[float(np.percentile(boot[d], 2.5)), float(np.percentile(boot[d], 97.5))],
                                   directions=len(est[d][1]), n=sum(t["design"] == d for t in ts)) for d in ROSE}
            res[q][tag]["n_tests"] = len(ts); res[q][tag]["s"] = s; res[q][tag]["dof"] = nu
    res["spec_W_ratios_tracked_only"] = tracked_work_ratios(vals, vc)
    write_json(RESULTS / "sensitivity_tracked_only.json", res)
    for q in ("spec_W", "k_20_60"):
        for tag, dd in res[q].items():
            print(q, tag, f"n {dd['n_tests']}", "  ".join(f"{d} D {dd[d]['D']:.3f} [{dd[d]['ci95'][0]:.3f}, "
                                                          f"{dd[d]['ci95'][1]:.3f}]" for d in ROSE))
    tr = res["spec_W_ratios_tracked_only"]
    for ref in ("squashed_honeycomb", "regular_hexagon"):
        x = tr[ref]
        print(f"tracked only, CRAX-WΩ / {ref}: rose {x['rose_mean_ratio']:.3f} [{x['rose_ci95'][0]:.2f}, {x['rose_ci95'][1]:.2f}];"
              f" weakest {x['weakest']['ratio']:.3f} [{x['weakest']['ci95'][0]:.2f}, {x['weakest']['ci95'][1]:.2f}]")


if __name__ == "__main__":
    main()
