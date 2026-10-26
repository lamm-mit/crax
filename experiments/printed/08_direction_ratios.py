"""Step 8: ratios between single printed directions (SI Section S18.5, Table S35 and its text).

All ratios use the test-day model of step 7 (log y = beta_(design, direction) + delta [day 2], all lattice tests):
  raw           ratio of the two direction means, log standard error s (1/n1 + 1/n2)^(1/2) with the model's residual sd
  day-adjusted  the model contrast exp(beta_1 - beta_2) with its covariance (the day term cancels)
1. Weakest directions: CRAX-WΩ's weakest printed direction over the weakest direction of the squashed honeycomb and of
   the regular hexagon, in specific peak stress and specific work, with Holm adjustments over the two work contrasts
   and over all four (the expected ratios for equal, isotropic designs are in statistics.json, step 7).
2. Single directions over CRAX-WU along its optimization direction (phi = 0): running bond with its bricks along the
   load (phi = 90 deg), the squashed honeycomb at phi = 0 and 90 deg, and CRAX-MWΩ at phi = 0 and 90 deg, in specific
   and nominal peak stress and in specific and absolute work.

Input : results/values.csv (step 7)
Output: results/direction_ratios.json
"""
import math
from collections import OrderedDict

import numpy as np
from scipy import stats

from common import CRAX_WU_RASTER_ANGLE, DESIGN_ORDER, LATTICES, RESULTS, fnum, read_csv, truthy, tq, write_json

PEAK_M = {"peak_N", "sigma_MPa", "spec_sigma"}
WU = ("crax_wu", CRAX_WU_RASTER_ANGLE)

TESTS = []
for r in read_csv(RESULTS / "values.csv"):
    TESTS.append(dict(test=r["test"], day=r["day"], design=r["design"],
                      angle=int(r["raster_angle"]) if r["raster_angle"] != "" else None,
                      use_peak=truthy(r["use_peak"]), use_work=truthy(r["use_work"]),
                      sigma_MPa=float(r["sigma_MPa"]), W_fail_mJ=float(r["W_fail_mJ"]), spec_sigma=float(r["spec_sigma"]),
                      spec_W=float(r["spec_W"]), k_20_60=fnum(r["k_20_60"])))


def pick(m, designs=LATTICES):
    use = "use_peak" if m in PEAK_M else "use_work"
    return [t for t in TESTS if t[use] and t[m] is not None and t["design"] in designs]


def day_model(m):
    ts = pick(m)
    cells = sorted({(t["design"], t["angle"]) for t in ts}, key=lambda c: (DESIGN_ORDER.index(c[0]), c[1]))
    y = np.log([t[m] for t in ts])
    X = np.column_stack([[(t["design"], t["angle"]) == c for t in ts] for c in cells]
                        + [[t["day"] == "D2" for t in ts]]).astype(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b; dof = len(y) - np.linalg.matrix_rank(X); s2 = float(e @ e / dof)
    return dict(ts=ts, cells=cells, b=b, cov=s2 * np.linalg.pinv(X.T @ X), s=math.sqrt(s2), dof=int(dof), n=len(y))


def cell_values(dm, cell):
    return [t[dm["m"]] for t in dm["ts"] if (t["design"], t["angle"]) == cell]


def cell_ratio(dm, num, den):
    vn, vd = cell_values(dm, num), cell_values(dm, den)
    r = float(np.mean(vn) / np.mean(vd)); se = dm["s"] * math.sqrt(1 / len(vn) + 1 / len(vd)); df = dm["dof"]
    i1, i2 = dm["cells"].index(num), dm["cells"].index(den)
    g = np.zeros(len(dm["b"])); g[i1], g[i2] = 1, -1
    ra = math.exp(dm["b"][i1] - dm["b"][i2]); sea = float(math.sqrt(g @ dm["cov"] @ g))
    return OrderedDict(numerator=dict(design=num[0], raster_angle=num[1], load_direction=(num[1] - 90) % 180),
                       denominator=dict(design=den[0], raster_angle=den[1], load_direction=(den[1] - 90) % 180),
                       n_numerator=len(vn), n_denominator=len(vd), mean_numerator=float(np.mean(vn)),
                       mean_denominator=float(np.mean(vd)), raw=r,
                       ci95=[r * math.exp(-tq(df) * se), r * math.exp(tq(df) * se)],
                       p_raw=float(2 * stats.t.sf(abs(math.log(r)) / se, df)), day_adjusted=ra,
                       ci95_adj=[ra * math.exp(-tq(df) * sea), ra * math.exp(tq(df) * sea)],
                       p_adj=float(2 * stats.t.sf(abs(math.log(ra)) / sea, df)), df=df, model_s=dm["s"], model_n=dm["n"])


def weakest(dm, design):
    angs = sorted({t["angle"] for t in dm["ts"] if t["design"] == design})
    return design, min(angs, key=lambda a: np.mean(cell_values(dm, (design, a))))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def main():
    out = OrderedDict()
    models = {}
    for m in ("spec_sigma", "spec_W", "sigma_MPa", "W_fail_mJ"):
        models[m] = day_model(m); models[m]["m"] = m
    wk = OrderedDict()
    for m in ("spec_sigma", "spec_W"):
        dm = models[m]
        wk[m] = OrderedDict((ref, cell_ratio(dm, weakest(dm, "crax_womega"), weakest(dm, ref)))
                            for ref in ("squashed_honeycomb", "regular_hexagon"))
    refs = ("squashed_honeycomb", "regular_hexagon")
    for tag, key in (("raw", "p_raw"), ("day_adjusted", "p_adj")):
        p_work = [wk["spec_W"][r][key] for r in refs]
        p_all = [wk[m][r][key] for m in ("spec_sigma", "spec_W") for r in refs]
        wk[f"holm_{tag}"] = dict(work_two_contrasts=dict(zip(refs, holm(p_work))),
                                 all_four_contrasts=dict(zip([f"{m}|{r}" for m in ("spec_sigma", "spec_W") for r in refs],
                                                             holm(p_all))))
    out["weakest_directions"] = wk
    single = OrderedDict()
    for m in ("spec_sigma", "spec_W", "sigma_MPa", "W_fail_mJ"):
        dm = models[m]
        single[m] = OrderedDict((f"{d}_phi{(a - 90) % 180}", cell_ratio(dm, (d, a), WU))
                                for d, a in (("running_bond", 0), ("squashed_honeycomb", 90), ("squashed_honeycomb", 0),
                                             ("crax_mwomega", 90), ("crax_mwomega", 0)))
    out["single_direction_over_crax_wu"] = single
    write_json(RESULTS / "direction_ratios.json", out)
    for m in ("spec_sigma", "spec_W"):
        for ref, x in wk[m].items():
            print(f"weakest {m:10s} CRAX-WΩ L{x['numerator']['raster_angle']:03d} / {ref} L{x['denominator']['raster_angle']:03d}"
                  f" n {x['n_numerator']}/{x['n_denominator']}: raw {x['raw']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
                  f" p {x['p_raw']:.3f} | day-adj {x['day_adjusted']:.3f} p {x['p_adj']:.3f}")
    print("Holm:", {k: v for k, v in wk.items() if k.startswith("holm")})
    for m in ("spec_sigma", "spec_W", "sigma_MPa"):
        for k, x in single[m].items():
            print(f"{m:10s} {k:24s} / CRAX-WU phi0: raw {x['raw']:.3f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}] p {x['p_raw']:.3f}"
                  f" | day-adj {x['day_adjusted']:.3f} [{x['ci95_adj'][0]:.2f}, {x['ci95_adj'][1]:.2f}]")


if __name__ == "__main__":
    main()
