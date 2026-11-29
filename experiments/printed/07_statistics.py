"""Step 7: specific values and statistics of the printed tests (SI Sections S18.2, S18.4, S18.5; Tables S32, S34-S37,
S40, S41; main Fig. 4).

Definitions (SI Section S18.2):
  sigma        = P / A0, A0 = 13.0 x 3.2 = 41.6 mm^2 (gross gauge section)
  spec_sigma   = sigma / (rho_bar rho_s) [kN m/kg], rho_s = 1.195 g/cm^3 (listed resin density), rho_bar = designed
                 gauge solid fraction (step 2)
  spec_W       = W / (rho_s rho_bar V_g) [J/kg], V_g = 50 x 13 x 3.2 = 2080 mm^3, W = w_g V_g the gauge work (step 5)
  eps          = u / 115 mm with u = eps_g x 115 mm: the gauge strain; E_app = k_20_60 x 115 / A0 = E_g, the elastic modulus
Statistics (SI Section S18.4):
  test-day model   log y = beta_(design, direction) + delta [day 2] + error, least squares over all lattice tests;
                   day-adjusted values are its predictions for day 2 (the day of every solid test)
  design means     sum_phi w_phi ybar_phi, symmetry weights for the honeycomb (1:2:2:1) and the hexagon (1:2:1); raw
                   intervals from the pooled model sd, day-adjusted by the delta method; solids: own sd, t(n - 1)
  ratios           raw: log se from the two design means; day-adjusted between lattices: model contrasts; weakest
                   directions with the expected ratio for equal, isotropic designs (40 000 Monte Carlo draws)
  direction tests  one-way ANOVA, noise-corrected coefficient of variation, swing (max/min) with a 10 000-permutation
                   test, raw and day-adjusted; for CRAX-WΩ the direction effect given the day (nested F test)
  solids           vertical against flat: Welch t test on logs
  predictions      measured against simulated finite dogbones (Spearman), SI Table S41
Random streams: numpy default_rng(20261011) for the permutation tests and the weakest-direction expectations, in the
order of the original analysis; default_rng(20261014) for the hexagon-over-honeycomb weakest-direction expectation.

Input : results/tests_corrected.csv (step 5), results/gauge_solid_fraction.csv (step 2),
        data/printed/simulated_dogbones.csv (finite-dogbone simulations at l_ch/L = 0.103)
Output: results/values.csv              per test: specific values (rounded to 6 decimals; read by steps 8-10)
        results/statistics.json         design means, ratios, test-day model, direction profiles, solids, predictions
        results/direction_means.csv     mean / sd / n of every metric per design and direction
"""
import math
from collections import OrderedDict, defaultdict

import numpy as np
from scipy import stats

from common import (A0_MM2, COVERAGE, CRAX_WU_RASTER_ANGLE, DATA, DESIGN_ORDER, GRIP_SEPARATION_MM, LATTICES,
                    PAPER_NAME, RESULTS, RHO_RESIN_G_CM3, ROSE_WEIGHTS, V_GAUGE_MM3, fnum, load_direction, read_csv,
                    spearman_exact, truthy, tq, write_csv, write_json)

RNG = np.random.default_rng(20261011)
NPERM = 10000
A0, V_G, RHO, L_GRIP = A0_MM2, V_GAUGE_MM3, RHO_RESIN_G_CM3, GRIP_SEPARATION_MM
RHO_KG_MM3 = RHO * 1e-6
PEAK_M = {"peak_N", "sigma_MPa", "spec_sigma"}
WORK_M = ["W_fail_mJ", "Wv_kJ_m3", "spec_W", "eps_peak_pct", "eps_fail_pct", "k_20_60", "E_app_MPa", "k0_N_per_mm"]
METRICS = ["peak_N", "sigma_MPa", "spec_sigma"] + WORK_M
WOMEGA, HC, HEX, WU = "crax_womega", "squashed_honeycomb", "regular_hexagon", "crax_wu"

# ---------------------------------------------------------------- load
geom = {(r["design"], int(r["raster_angle"]) if r["raster_angle"] else None): r
        for r in read_csv(RESULTS / "gauge_solid_fraction.csv")}
tests = []
for r in read_csv(RESULTS / "tests_corrected.csv"):
    d = r["design"]; a = int(r["raster_angle"]) if r["raster_angle"] != "" else None
    phi = float(geom[(d, a)]["phi_gauge50"])
    P, W, k0, k2060 = float(r["peak_N"]), float(r["W_fail_mJ"]), fnum(r["k0_N_per_mm"]), fnum(r["k_20_60"])
    sig = P / A0
    tests.append(dict(
        test=r["test"], session=r["session"], test_number=int(r["test_number"]), day=("D2" if r["day"] == "2" else "D1"),
        specimen_id=r["specimen_id"], design=d, angle=a, load_direction=(load_direction(a) if d in LATTICES else None),
        use_peak=truthy(r["used_for_peak"]), use_work=truthy(r["used_for_work"]),
        sens_peak=truthy(r["sensitivity_peak"]), sens_work=truthy(r["sensitivity_work"]),
        grip_event=truthy(r["grip_event"]), reloaded_after_slip=truthy(r["reloaded_after_slip"]),
        gauge_source=("measured" if r["gauge_source"] == "measured" else "design ratio"),
        phi_solid=phi, peak_N=P, sigma_MPa=sig, spec_sigma=sig / (phi * RHO),
        W_fail_mJ=W, Wv_kJ_m3=W / V_G * 1e3, spec_W=(W * 1e-3) / (RHO_KG_MM3 * phi * V_G),
        eps_peak_pct=100 * float(r["u_peak_mm"]) / L_GRIP, eps_fail_pct=100 * float(r["u_fail_mm"]) / L_GRIP,
        k_20_60=k2060, E_app_MPa=(k2060 * L_GRIP / A0 if k2060 else None), k0_N_per_mm=k0,
        k_50_300=fnum(r["k_50_300"]), d_start=float(r["d_start"])))
VALUE_COLUMNS = {"angle": "raster_angle"}
write_csv(RESULTS / "values.csv",
          [{VALUE_COLUMNS.get(k, k): (round(v, 6) if isinstance(v, float) else ("" if v is None else v))
            for k, v in t.items()} for t in tests])


# ---------------------------------------------------------------- selections
def sel_primary(t, m):
    return t["use_peak"] if m in PEAK_M else t["use_work"]


def pick(m, sel, designs=None):
    return [t for t in tests if sel(t, m) and t[m] is not None and (designs is None or t["design"] in designs)]


def label_groups(ts, d):
    g = defaultdict(list)
    for t in ts:
        if t["design"] == d:
            g[t["angle"]].append(t)
    return dict(sorted(g.items(), key=lambda kv: (kv[0] is None, kv[0])))


# ---------------------------------------------------------------- test-day model on the lattices
def day_model(m, sel, designs=LATTICES):
    ts = pick(m, sel, designs)
    cells = sorted({(t["design"], t["angle"]) for t in ts}, key=lambda c: (DESIGN_ORDER.index(c[0]), c[1]))
    y = np.log([t[m] for t in ts])
    days = sorted({t["day"] for t in ts})
    cols = [[(t["design"], t["angle"]) == c for t in ts] for c in cells]
    has_day = len(days) > 1
    if has_day:
        cols.append([t["day"] == "D2" for t in ts])
    X = np.column_stack(cols).astype(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b; dof = len(y) - np.linalg.matrix_rank(X); s2 = float(e @ e / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    bd = float(b[-1]) if has_day else 0.0
    se_d = float(math.sqrt(cov[-1, -1])) if has_day else None
    return dict(cells=cells, b=b, cov=cov, s=math.sqrt(s2), dof=int(dof), n=len(y), has_day=has_day, b_day=bd,
                se_day=se_d, day_ratio=math.exp(bd),
                day_ci=([math.exp(bd - tq(dof) * se_d), math.exp(bd + tq(dof) * se_d)] if has_day else None),
                day_p=(float(2 * stats.t.sf(abs(bd / se_d), dof)) if has_day else None), tests=[t["test"] for t in ts])


def adj_value(dm, design, angles_w):
    """day-2-referenced design value D = sum_a w_a exp(b_a + b_day) and the gradient of log D in the coefficients"""
    idx = [dm["cells"].index((design, a)) for a in angles_w]
    w = np.array(list(angles_w.values()), float); w /= w.sum()
    ex = np.exp(dm["b"][idx] + dm["b_day"])
    D = float((w * ex).sum())
    g = np.zeros(len(dm["b"]))
    g[idx] = w * ex / D
    if dm["has_day"]:
        g[-1] = 1.0
    return D, g


# ---------------------------------------------------------------- design summary
def design_summary(m, sel):
    dm = day_model(m, sel)
    ts = pick(m, sel)
    out = OrderedDict()
    for d in DESIGN_ORDER:
        g = label_groups(ts, d)
        if not g:
            continue
        angs = list(g)
        wts = {a: (ROSE_WEIGHTS[d][a] if d in ROSE_WEIGHTS else 1.0) for a in angs}
        wsum = sum(wts.values()); wn = {a: wts[a] / wsum for a in angs}
        lm = {a: float(np.mean([t[m] for t in g[a]])) for a in angs}
        n_a = {a: len(g[a]) for a in angs}
        mean = sum(wn[a] * lm[a] for a in angs)
        if d in LATTICES:
            s, df = dm["s"], dm["dof"]
            se = s * math.sqrt(sum(wn[a] ** 2 / n_a[a] for a in angs))
            D, gr = adj_value(dm, d, wts)
            se_adj = float(math.sqrt(gr @ dm["cov"] @ gr))
            adj = dict(mean_day2_ref=D, ci95=[D * math.exp(-tq(df) * se_adj), D * math.exp(tq(df) * se_adj)], se_log=se_adj)
        else:
            lv = np.log([t[m] for t in ts if t["design"] == d])
            n = lv.size
            s = float(lv.std(ddof=1)) if n > 1 else float("nan"); df = n - 1
            se = s / math.sqrt(n) if n > 1 else float("nan")
            adj = dict(mean_day2_ref=mean, ci95=([mean * math.exp(-tq(df) * se), mean * math.exp(tq(df) * se)]
                                                 if n > 1 else None),
                       se_log=se, note="all tests on day 2: no adjustment")
        ci = [mean * math.exp(-tq(df) * se), mean * math.exp(tq(df) * se)] if df > 0 and se == se else None
        worst_a = min(lm, key=lm.get)
        out[d] = OrderedDict(name=PAPER_NAME[d], coverage=COVERAGE[d], n=sum(n_a.values()), raster_angles=angs,
                             load_directions=[load_direction(a) if d in LATTICES else None for a in angs],
                             n_per_direction=[n_a[a] for a in angs], direction_means=[lm[a] for a in angs],
                             weights=[wn[a] for a in angs], mean=mean, ci95=ci, se_log=se, df=df,
                             interval="pooled t (lattice model, log)" if d in LATTICES else f"own sd, t({df})",
                             day_adjusted=adj, weakest_raster_angle=worst_a, weakest_direction_mean=lm[worst_a],
                             days={"day1": sum(1 for t in ts if t["design"] == d and t["day"] == "D1"),
                                   "day2": sum(1 for t in ts if t["design"] == d and t["day"] == "D2")})
    return out, dm


def ratio(ds, a, b):
    """raw ratio of design means with a t interval from the two log standard errors"""
    A, B = ds[a], ds[b]
    r = A["mean"] / B["mean"]; se = math.sqrt(A["se_log"] ** 2 + B["se_log"] ** 2); df = min(A["df"], B["df"])
    return dict(ratio=r, ci95=[r * math.exp(-tq(df) * se), r * math.exp(tq(df) * se)], df=df)


def ratio_adj(ds, dm, a, b):
    """day-adjusted ratio (day-2 reference); both lattices -> model contrast; solid comparator -> independent"""
    if a in LATTICES and b in LATTICES:
        Da, ga = adj_value(dm, a, {x: (ROSE_WEIGHTS[a][x] if a in ROSE_WEIGHTS else 1.0) for x in ds[a]["raster_angles"]})
        Db, gb = adj_value(dm, b, {x: (ROSE_WEIGHTS[b][x] if b in ROSE_WEIGHTS else 1.0) for x in ds[b]["raster_angles"]})
        g = ga - gb
        se = float(math.sqrt(g @ dm["cov"] @ g)); r = Da / Db; df = dm["dof"]
    else:
        Da, Db = ds[a]["day_adjusted"]["mean_day2_ref"], ds[b]["day_adjusted"]["mean_day2_ref"]
        se = math.sqrt(ds[a]["day_adjusted"]["se_log"] ** 2 + ds[b]["day_adjusted"]["se_log"] ** 2)
        r = Da / Db; df = min(ds[a]["df"], ds[b]["df"])
    return dict(ratio=r, ci95=[r * math.exp(-tq(df) * se), r * math.exp(tq(df) * se)], df=df,
                p_ne_1=float(2 * stats.t.sf(abs(math.log(r)) / se, df)))


def weakest_bias(ds, d, s, nsim=40000, rng=None):
    """expected log shift of the minimum direction mean under isotropy (per-direction se = s / sqrt(n), log scale)"""
    n_a = np.array(ds[d]["n_per_direction"], float)
    z = (RNG if rng is None else rng).standard_normal((nsim, n_a.size)) * (s / np.sqrt(n_a))
    return float(np.mean(z.min(axis=1)))


# ---------------------------------------------------------------- direction profiles
def anova_profile(vals_by_label, nperm=NPERM):
    angs = list(vals_by_label)
    vals = [np.asarray(vals_by_label[a], float) for a in angs]
    k = len(vals); n_i = np.array([v.size for v in vals]); N = int(n_i.sum())
    if N - k < 2:
        return None
    allv = np.concatenate(vals); gm = allv.mean(); means = np.array([v.mean() for v in vals])
    ssb = float((n_i * (means - gm) ** 2).sum()); ssw = float(sum(((v - v.mean()) ** 2).sum() for v in vals))
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    var_b = max(0.0, (msb - msw) / n0)
    F = msb / msw
    swing = float(means.max() / means.min())
    cuts = np.cumsum(n_i)[:-1]
    ns = np.empty(nperm); nF = np.empty(nperm)
    for j in range(nperm):
        pv = RNG.permutation(allv); parts = np.split(pv, cuts)
        mm = np.array([q.mean() for q in parts]); ns[j] = mm.max() / mm.min()
        sb = (n_i * (mm - pv.mean()) ** 2).sum() / (k - 1); sw = sum(((q - q.mean()) ** 2).sum() for q in parts) / (N - k)
        nF[j] = sb / sw
    sp = math.sqrt(msw); tcrit = tq(N - k)
    return dict(raster_angles=angs, n_per_direction=n_i.tolist(), means=means.tolist(), grand_mean=float(gm),
                ci95_pooled_t=[[float(mu - tcrit * sp / math.sqrt(n)), float(mu + tcrit * sp / math.sqrt(n))]
                               for mu, n in zip(means, n_i)],
                pooled_sd=sp, df_within=int(N - k), swing_max_over_min=swing, swing_null_median=float(np.median(ns)),
                swing_null_95pct=float(np.percentile(ns, 95)), swing_perm_p=float((ns >= swing).mean()),
                strongest_raster_angle=angs[int(np.argmax(means))], weakest_raster_angle=angs[int(np.argmin(means))],
                F=float(F), df=[k - 1, N - k], p_F=float(stats.f.sf(F, k - 1, N - k)), p_perm_F=float((nF >= F).mean()),
                cv_raw=float(means.std(ddof=1) / means.mean()), cv_corrected=float(math.sqrt(var_b) / gm))


def direction_given_day_F(ts, m):
    y = np.log([t[m] for t in ts]); angs = sorted({t["angle"] for t in ts})
    d2 = np.array([t["day"] == "D2" for t in ts], float)
    X1 = np.column_stack([np.ones(len(ts)), d2] + [[t["angle"] == a for t in ts] for a in angs[1:]]).astype(float)
    X0 = np.column_stack([np.ones(len(ts)), d2])
    r1 = y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]; r0 = y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]
    df1 = len(y) - np.linalg.matrix_rank(X1); dfa = np.linalg.matrix_rank(X1) - 2
    F = ((r0 @ r0 - r1 @ r1) / dfa) / ((r1 @ r1) / df1)
    return dict(F=float(F), df=[int(dfa), int(df1)], p=float(stats.f.sf(F, dfa, df1)), n=len(y))


def profiles(m, sel, dm):
    out = OrderedDict()
    ts = pick(m, sel)
    for d in (WOMEGA, HC, HEX, "crax_mwomega"):
        g = label_groups(ts, d)
        if len(g) < 2:
            continue
        raw = anova_profile({a: [t[m] for t in v] for a, v in g.items()})
        if raw is None:
            continue
        f = dm["day_ratio"]
        adj = anova_profile({a: [t[m] * (f if t["day"] == "D1" else 1.0) for t in v] for a, v in g.items()})
        e = OrderedDict(raw=raw, day_adjusted=adj)
        if d == WOMEGA:
            e["direction_given_day"] = direction_given_day_F([t for t in ts if t["design"] == WOMEGA], m)
        out[d] = e
    return out


# ---------------------------------------------------------------- predictions (finite dogbones, l_ch/L = 0.103)
sim = [r for r in read_csv(DATA / "simulated_dogbones.csv")]
pred = defaultdict(list)
for r in sim:
    pred[(r["design"], int(r["raster_angle"]))].append((float(r["peak_load"]) / float(r["solid_fraction"]),
                                                        float(r["work"]) / float(r["solid_fraction"])))
pred = {k: dict(spec_P=float(np.mean([x[0] for x in v])), spec_W=float(np.mean([x[1] for x in v])), n=len(v))
        for k, v in pred.items()}


def meas_vs_pred(sel, dms):
    tsP, tsW = pick("spec_sigma", sel), pick("spec_W", sel)
    rows = []
    for (d, a), p in pred.items():
        vP = [t["spec_sigma"] for t in tsP if t["design"] == d and t["angle"] == a]
        vW = [t["spec_W"] for t in tsW if t["design"] == d and t["angle"] == a]
        if not vP:
            continue
        row = dict(design=d, raster_angle=a, n_peak=len(vP), n_work=len(vW), meas_spec_sigma=float(np.mean(vP)),
                   meas_spec_W=float(np.mean(vW)), pred_spec_P=p["spec_P"], pred_spec_W=p["spec_W"])
        for mk, m in (("adj_spec_sigma", "spec_sigma"), ("adj_spec_W", "spec_W")):
            dm = dms[m]
            row[mk] = (float(math.exp(dm["b"][dm["cells"].index((d, a))] + dm["b_day"])) if d in LATTICES
                       else row["meas_" + m])
        rows.append(row)
    rows.sort(key=lambda r: (DESIGN_ORDER.index(r["design"]), r["raster_angle"]))
    sol = next(r for r in rows if r["design"] == "solid_vertical")
    for r in rows:
        r["meas_sigma_over_solid"] = r["meas_spec_sigma"] / sol["meas_spec_sigma"]
        r["pred_P_over_solid"] = r["pred_spec_P"] / sol["pred_spec_P"]
        r["meas_W_over_solid"] = r["meas_spec_W"] / sol["meas_spec_W"]
        r["pred_W_over_solid"] = r["pred_spec_W"] / sol["pred_spec_W"]

    def sp(rr, a, b):
        if len(rr) < 3:
            return None
        rho, p = spearman_exact([r[a] for r in rr], [r[b] for r in rr])      # exact p up to nine points
        return dict(rho=rho, p=p, n=len(rr))
    lat = [r for r in rows if r["design"] != "solid_vertical"]
    womega_rows = [r for r in rows if r["design"] == WOMEGA]; m3 = [r for r in rows if r["design"] == "crax_mwomega"]
    spear = OrderedDict()
    for tag, rr in (("all", rows), ("lattices", lat), ("crax_womega_directions", womega_rows), ("crax_mwomega_directions", m3)):
        spear[tag] = dict(peak=sp(rr, "meas_spec_sigma", "pred_spec_P"), work=sp(rr, "meas_spec_W", "pred_spec_W"),
                          peak_dayadj=sp(rr, "adj_spec_sigma", "pred_spec_P"),
                          work_dayadj=sp(rr, "adj_spec_W", "pred_spec_W"))
    shape = []
    if womega_rows:
        ms, ps = np.mean([r["meas_spec_sigma"] for r in womega_rows]), np.mean([r["pred_spec_P"] for r in womega_rows])
        mw, pw = np.mean([r["meas_spec_W"] for r in womega_rows]), np.mean([r["pred_spec_W"] for r in womega_rows])
        for r in womega_rows:
            shape.append(dict(raster_angle=r["raster_angle"], meas_sigma_rel=r["meas_spec_sigma"] / ms,
                              pred_P_rel=r["pred_spec_P"] / ps, meas_W_rel=r["meas_spec_W"] / mw,
                              pred_W_rel=r["pred_spec_W"] / pw))
    return dict(rows=rows, spearman=spear, crax_womega_rose_shape=shape)


# ---------------------------------------------------------------- full analysis
def analyse(sel):
    res = OrderedDict()
    ds, dms = {}, {}
    for m in ("spec_sigma", "spec_W", "k_20_60", "eps_fail_pct", "sigma_MPa", "W_fail_mJ"):
        ds[m], dms[m] = design_summary(m, sel)
    res["n_peak"] = len(pick("spec_sigma", sel)); res["n_work"] = len(pick("spec_W", sel))
    res["n_by_design_peak"] = {d: sum(1 for t in pick("spec_sigma", sel) if t["design"] == d) for d in DESIGN_ORDER}
    res["design"] = ds
    res["day_model"] = {m: {k: v for k, v in dm.items() if k not in ("b", "cov", "tests", "cells")} for m, dm in dms.items()}
    comp = OrderedDict()
    for m in ("spec_sigma", "spec_W"):
        e = OrderedDict()
        for d in (HC, HEX, "solid_vertical"):
            if d in ds[m]:
                rw = ds[m][WOMEGA]["weakest_direction_mean"] / ds[m][d]["weakest_direction_mean"]
                s = dms[m]["s"]
                bias = weakest_bias(ds[m], WOMEGA, s) - weakest_bias(ds[m], d, s) if d in LATTICES else None
                e[d] = dict(raw=ratio(ds[m], WOMEGA, d), day_adjusted=ratio_adj(ds[m], dms[m], WOMEGA, d),
                            weakest_direction_ratio=rw,
                            weakest_ratio_expected_under_equal_isotropy=(math.exp(bias) if bias is not None else None))
        comp[m] = e
    res["crax_womega_rose_over"] = comp
    hh, rng_hh = OrderedDict(), np.random.default_rng(20261014)       # own stream: no other Monte Carlo result moves
    for m in ("spec_sigma", "spec_W"):
        rw = ds[m][HEX]["weakest_direction_mean"] / ds[m][HC]["weakest_direction_mean"]
        s_ = dms[m]["s"]
        bias = weakest_bias(ds[m], HEX, s_, rng=rng_hh) - weakest_bias(ds[m], HC, s_, rng=rng_hh)
        hh[m] = dict(raw=ratio(ds[m], HEX, HC), day_adjusted=ratio_adj(ds[m], dms[m], HEX, HC), weakest_direction_ratio=rw,
                     weakest_ratio_expected_under_equal_isotropy=math.exp(bias))
    res["regular_hexagon_rose_over_squashed_honeycomb"] = hh
    # single directions over CRAX-WU along its optimization direction (phi = 0, raster angle 90): the honeycomb and
    # CRAX-MWΩ at phi = 0, and the vertical solid
    anc = OrderedDict()
    for m in ("spec_sigma", "spec_W"):
        ts = pick(m, sel); dm = dms[m]
        wu = [t[m] for t in ts if t["design"] == WU]
        e = OrderedDict()
        for d, a in ((HC, 90), ("crax_mwomega", 90), ("solid_vertical", 0)):
            v = [t[m] for t in ts if t["design"] == d and t["angle"] == a]
            if not v or not wu:
                continue
            r = np.mean(v) / np.mean(wu)
            if d in LATTICES:
                se = dm["s"] * math.sqrt(1 / len(v) + 1 / len(wu)); df = dm["dof"]
                i1, i2 = dm["cells"].index((d, a)), dm["cells"].index((WU, CRAX_WU_RASTER_ANGLE))
                g = np.zeros(len(dm["b"])); g[i1], g[i2] = 1, -1
                ra = math.exp(dm["b"][i1] - dm["b"][i2]); sea = float(math.sqrt(g @ dm["cov"] @ g))
            else:
                lv = np.log(v); se = math.sqrt(lv.var(ddof=1) / len(v) + dm["s"] ** 2 / len(wu)); df = len(v) - 1
                i2 = dm["cells"].index((WU, CRAX_WU_RASTER_ANGLE))
                ra = np.mean(v) / math.exp(dm["b"][i2] + dm["b_day"])
                sea = math.sqrt(lv.var(ddof=1) / len(v) + float(dm["cov"][i2, i2]))
            e[d] = dict(raster_angle=a, n=len(v), n_crax_wu=len(wu), raw=float(r),
                        ci95=[float(r * math.exp(-tq(df) * se)), float(r * math.exp(tq(df) * se))],
                        day_adjusted=float(ra),
                        ci95_adj=[float(ra * math.exp(-tq(df) * sea)), float(ra * math.exp(tq(df) * sea))])
        anc[m] = e
    res["single_direction_over_crax_wu"] = anc
    res["profiles"] = OrderedDict((m, profiles(m, sel, dms[m])) for m in ("spec_sigma", "spec_W", "k_20_60", "eps_fail_pct"))
    # vertical against flat solids
    vf = OrderedDict()
    v = [t for t in tests if t["design"] == "solid_vertical" and sel(t, "sigma_MPa")]
    fl = [t for t in tests if t["design"] == "solid_flat" and sel(t, "sigma_MPa")]
    keys = ("sigma_MPa", "peak_N", "k_20_60", "k_50_300", "k0_N_per_mm", "W_fail_mJ", "spec_W", "eps_fail_pct", "d_start")
    vf["vertical"] = [dict(test=t["test"], specimen_id=t["specimen_id"], gauge_source=t["gauge_source"],
                           **{k: t[k] for k in keys}) for t in v]
    vf["flat"] = [dict(test=t["test"], specimen_id=t["specimen_id"], gauge_source=t["gauge_source"],
                       **{k: t[k] for k in keys}) for t in fl]
    for m in ("k_20_60", "k_50_300", "sigma_MPa", "W_fail_mJ"):
        a = np.log([t[m] for t in v]); b = np.log([t[m] for t in fl])
        if len(a) > 1 and len(b) > 1:
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            r = math.exp(b.mean() - a.mean())
            vf[m] = dict(ratio_flat_over_vertical_geo=r, ci95=[r * math.exp(-tq(df) * se), r * math.exp(tq(df) * se)],
                         welch_df=df, p=float(2 * stats.t.sf(abs(math.log(r)) / se, df)),
                         ratio_of_means=float(np.mean([t[m] for t in fl]) / np.mean([t[m] for t in v])))
    vf["vertical_mean_sigma"] = float(np.mean([t["sigma_MPa"] for t in v]))
    vf["vertical_mean_specW"] = float(np.mean([t["spec_W"] for t in v]))
    vf["flat_each_over_vertical_mean_sigma"] = {t["specimen_id"]: t["sigma_MPa"] / vf["vertical_mean_sigma"] for t in fl}
    lat_start = [t["d_start"] for t in tests if t["use_peak"] and t["design"] in LATTICES]
    vf["lattice_start_position_mm"] = dict(median=float(np.median(lat_start)), min=float(np.min(lat_start)),
                                           max=float(np.max(lat_start)))
    res["vertical_vs_flat"] = vf
    res["measured_vs_predicted"] = meas_vs_pred(sel, dms)
    da = []
    for d in DESIGN_ORDER:
        angs = sorted({t["angle"] for t in tests if t["design"] == d}, key=lambda a: (a is None, a))
        for a in angs:
            row = OrderedDict(design=d, raster_angle=a, load_direction=(load_direction(a) if d in LATTICES else None))
            for m in METRICS:
                v_ = [t[m] for t in tests if t["design"] == d and t["angle"] == a and sel(t, m) and t[m] is not None]
                row[m] = dict(mean=float(np.mean(v_)) if v_ else None,
                              sd=float(np.std(v_, ddof=1)) if len(v_) > 1 else None, n=len(v_))
            row["specimens"] = [t["specimen_id"] for t in tests if t["design"] == d and t["angle"] == a
                                and sel(t, "spec_sigma")]
            da.append(row)
    res["direction_means"] = da
    return res


# ---------------------------------------------------------------- run
S = OrderedDict()
S["geometry"] = dict(A0_mm2=A0, V_gauge_mm3=V_G, rho_resin_g_cm3=RHO, grip_separation_mm=L_GRIP,
                     gauge_solid_fraction={f"{k[0]}_{k[1]}": float(v["phi_gauge50"]) for k, v in geom.items()})
S["primary"] = analyse(sel_primary)
tdb = OrderedDict()
tdb["tests_by_design_day"] = {d: {"day1": sum(1 for t in tests if t["design"] == d and t["day"] == "D1" and t["use_peak"]),
                                  "day2": sum(1 for t in tests if t["design"] == d and t["day"] == "D2" and t["use_peak"])}
                              for d in DESIGN_ORDER}
tdb["lattice_model"] = {m: {k: v for k, v in day_model(m, sel_primary).items() if k not in ("b", "cov", "tests", "cells")}
                        for m in ("spec_sigma", "k_20_60", "eps_fail_pct", "spec_W")}
tdb["crax_womega_only_model"] = {m: {k: v for k, v in day_model(m, sel_primary, designs=[WOMEGA]).items()
                                     if k not in ("b", "cov", "tests", "cells")}
                                 for m in ("spec_sigma", "k_20_60", "eps_fail_pct", "spec_W")}
ses = defaultdict(list)
for t in tests:
    if t["design"] == WOMEGA and t["use_work"]:
        ses[t["session"]].append(t)
tdb["crax_womega_session_medians"] = {
    s: dict(n=len(v), k_20_60=float(np.median([t["k_20_60"] for t in v])), peak_N=float(np.median([t["peak_N"] for t in v])),
            eps_fail_pct=float(np.median([t["eps_fail_pct"] for t in v]))) for s, v in sorted(ses.items())}
lab_ratio = defaultdict(dict)
for m in ("spec_sigma", "k_20_60", "eps_fail_pct", "spec_W"):
    for a in range(0, 180, 15):
        day1 = [t[m] for t in tests if t["design"] == WOMEGA and t["angle"] == a and t["day"] == "D1" and sel_primary(t, m)]
        day2 = [t[m] for t in tests if t["design"] == WOMEGA and t["angle"] == a and t["day"] == "D2" and sel_primary(t, m)]
        if day1 and day2:
            lab_ratio[m][a] = float(np.mean(day2) / np.mean(day1))
tdb["crax_womega_direction_day2_over_day1"] = lab_ratio
S["test_day"] = tdb
write_json(RESULTS / "statistics.json", S)

hdr = ["design", "raster_angle", "load_direction", "specimens"]
for m in METRICS:
    hdr += [f"{m}_mean", f"{m}_sd", f"{m}_n"]
rows = []
for r in S["primary"]["direction_means"]:
    row = [r["design"], r["raster_angle"], r["load_direction"], " ".join(r["specimens"])]
    for m in METRICS:
        row += [None if r[m]["mean"] is None else round(r[m]["mean"], 4),
                None if r[m]["sd"] is None else round(r[m]["sd"], 4), r[m]["n"]]
    rows.append(dict(zip(hdr, row)))
write_csv(RESULTS / "direction_means.csv", rows, hdr)

# ---------------------------------------------------------------- digest
P = S["primary"]


def fci(c, nd=2):
    return "-" if c is None else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


print(f"n_peak {P['n_peak']} n_work {P['n_work']}")
for m in ("spec_sigma", "spec_W"):
    print(f"\n== design means {m} (raw, pooled-t CI | day-adjusted, day-2 reference) ==")
    for d, r in P["design"][m].items():
        a = r["day_adjusted"]
        print(f"  {d:20s} n {r['n']:2d}  {r['mean']:9.2f} {fci(r['ci95'])}  adj {a['mean_day2_ref']:9.2f} {fci(a['ci95'])}")
    for d, e in P["crax_womega_rose_over"][m].items():
        print(f"  CRAX-WΩ/{d}: raw {e['raw']['ratio']:.3f} {fci(e['raw']['ci95'], 3)}  day-adj "
              f"{e['day_adjusted']['ratio']:.3f} {fci(e['day_adjusted']['ci95'], 3)} p {e['day_adjusted']['p_ne_1']:.2g}"
              f"  weakest {e['weakest_direction_ratio']:.3f} (expected {e['weakest_ratio_expected_under_equal_isotropy']})")
for m in ("spec_sigma", "spec_W"):
    for d, e in P["profiles"][m].items():
        p = e["raw"]
        print(f"profile {d} {m}: swing {p['swing_max_over_min']:.3f} (perm p {p['swing_perm_p']:.3f}) F {p['F']:.2f} "
              f"p {p['p_F']:.3g} cv {p['cv_corrected']:.3f}")
print("\nday model (lattices):", {m: (round(v["day_ratio"], 3), [round(x, 3) for x in v["day_ci"]], f"{v['day_p']:.2g}",
                                    round(v["s"], 3), v["dof"]) for m, v in tdb["lattice_model"].items()})
print("spearman:", {k: (round(v["peak"]["rho"], 2), round(v["work"]["rho"], 2))
                    for k, v in P["measured_vs_predicted"]["spearman"].items() if v["peak"]})
print(f"wrote {RESULTS / 'values.csv'}, statistics.json, direction_means.csv")
