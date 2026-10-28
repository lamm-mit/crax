"""Step 9: size of the direction effect D in the printed dogbones, CRAX-WΩ against the full-rose reference lattices
(SI Sections S18.4 and S18.5 "Size of the direction effect", Table S38 printed rows with stiffness, main Fig. 4g).

Index:      D^2 = sum_phi w_phi (mu_phi - mubar_w)^2 over the rose directions, mu_phi the true mean of log y in direction
            phi, weights covering the full rose (CRAX-WΩ 12 x 1/12; honeycomb raster angles 0/30/60/90 = 1:2:2:1;
            hexagon 0/15/30 = 1:2:1). D approximates the fractional variation between directions.
Estimator:  D2u = m'Am - s^2 tr(A C_dd) (unbiased), A = diag(w) - ww', m the cell coefficients of the test-day model
            (log y on design-direction cells + a common day-2 term, all lattice tests) and C its (X'X)^-1 block; the
            reported D = sqrt(max(D2u, 0)); inference uses D2u.
Quantities: specific peak stress (all tests of record), specific work (tests used for work), and stiffness = elastic
            modulus per designed solid fraction (k_20_60 / rho_bar), fitted on the three rose designs only (in the
            all-lattice model the three CRAX-WU tests carry an opposite day effect that inflates the pooled s); the
            two records reloaded after an early grip slip keep their stiffness (the 20-60 N window precedes the slip,
            checked here on their load records).
Intervals:  inversion of a studentised parametric simulation of the refit (20 000 draws, common random numbers).
Contrasts:  one-sided p for D_WΩ < D_ref from the composite-null studentised Z test (sup over the boundary
            D_WΩ = D_ref = c, c in [0, 1.2], and the t limit), Holm over the 6 primary contrasts (3 quantities x 2
            references); constrained-bootstrap and Berger-Boos p values are reported alongside.
Checks:     size of the sup-Z test and coverage on simulated data; power of the isotropy test (80 % power at D_WΩ);
            distribution of the one-sided 95 % upper bound of D_WΩ under true isotropy; leave-one-test-out influence;
            sensitivity to the model (raw, roses only, own sd, design-specific day term, session term, day 2 only) and
            to the test whose specimen identifier was corrected (dropped).
Random streams: numpy SeedSequence(20261011), children spawned in a fixed order; every analysis below runs in the order
of the original analysis, so that every Monte Carlo number is reproduced exactly.

Input : results/values.csv (step 7), results/statistics.json (self-check), data/printed/load_records/ (reload check)
Output: results/direction_dependence.json
Runtime about 28 min on one CPU core:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python 09_direction_dependence.py
B_DRAWS, N_CAL, N_POW, N_BB and N_CZ (environment) reduce the Monte Carlo sizes for a quick look (numbers then differ).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, math, time
from collections import OrderedDict
import numpy as np
from scipy import stats

from common import LATTICES, RESULTS, fnum, read_csv, read_load_record, truthy, write_json

SEED = 20261011
B = int(os.environ.get("B_DRAWS", 20000))   # draws per analysis (common random numbers across all grid points)
N_CAL = int(os.environ.get("N_CAL", 4000))       # simulated datasets per calibration configuration
N_POW = int(os.environ.get("N_POW", 2000))        # simulated datasets per power grid point
T0 = time.time()

WOMEGA, HC, HEX = "crax_womega", "squashed_honeycomb", "regular_hexagon"
LATT = LATTICES
ROSE = OrderedDict([(WOMEGA, OrderedDict((a, 1.0) for a in range(0, 180, 15))),
                    (HC, OrderedDict([(0, 1.0), (30, 2.0), (60, 2.0), (90, 1.0)])),
                    (HEX, OrderedDict([(0, 1.0), (15, 2.0), (30, 1.0)]))])
REFS = [HC, HEX]
QUANT = OrderedDict([
    ("spec_sigma", dict(sel="use_peak", cons="sens_peak", label="specific peak stress sigma_peak/(rho_bar rho_s) [kN m/kg]")),
    ("spec_W", dict(sel="use_work", cons="sens_work", label="specific work w_g/(rho_s rho_bar) [J/kg]")),
    ("spec_k", dict(sel="use_peak", cons="sens_peak", label="specific stiffness k_20_60/rho_bar (elastic modulus per solid fraction)")),
    ("k_20_60", dict(sel="use_peak", cons="sens_peak", label="gauge stiffness k_20_60 (= specific stiffness with one rho_bar per design)")),
])
SS = np.random.SeedSequence(SEED)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def phi_print(d, a):
    return (a - 90) % 60 if d == HEX else (a - 90) % 180


# ------------------------------------------------------------------ data
T = []
for r in read_csv(RESULTS / "values.csv"):
    if r["design"] not in LATT:
        continue
    k, phi = fnum(r["k_20_60"]), float(r["phi_solid"])
    T.append(dict(test=r["test"], specimen_id=r["specimen_id"], day=r["day"], session=r["session"], design=r["design"],
                  angle=int(r["raster_angle"]), use_peak=truthy(r["use_peak"]), use_work=truthy(r["use_work"]),
                  sens_peak=truthy(r["sens_peak"]), sens_work=truthy(r["sens_work"]), phi=phi,
                  spec_sigma=float(r["spec_sigma"]), spec_W=float(r["spec_W"]), k_20_60=k, spec_k=(k / phi if k else None)))
S_FINAL = json.load(open(RESULTS / "statistics.json"))
PHI = {(t["design"], t["angle"]): t["phi"] for t in T}


# ------------------------------------------------------------------ model
def fit(q, sel, designs=LATT, day="common", drop=(), only_day=None):
    """OLS of log y on design-label cells (+ day). day: 'common' | None | 'by_design' (one D2 term per design with both days)"""
    ts = [t for t in T if t[sel] and t[q] is not None and t["design"] in designs and t["test"] not in drop
          and (only_day is None or t["day"] == only_day)]
    cells = sorted({(t["design"], t["angle"]) for t in ts}, key=lambda c: (LATT.index(c[0]), c[1]))
    y = np.log([t[q] for t in ts])
    cols = [[(t["design"], t["angle"]) == c for t in ts] for c in cells]
    day_terms = []
    if day == "common":
        cols.append([t["day"] == "D2" for t in ts]); day_terms = ["D2"]
    elif day == "session":
        sess = sorted({t["session"] for t in ts})
        for se in sess[1:]:
            cols.append([t["session"] == se for t in ts]); day_terms.append(f"S:{se}")
    elif day == "by_design":
        for d in designs:
            if len({t["day"] for t in ts if t["design"] == d}) > 1:
                cols.append([t["day"] == "D2" and t["design"] == d for t in ts]); day_terms.append(f"D2:{d}")
    X = np.column_stack(cols).astype(float)
    assert np.linalg.matrix_rank(X) == X.shape[1], "rank deficient"
    C = np.linalg.inv(X.T @ X)
    b = C @ (X.T @ y)
    e = y - X @ b
    nu = len(y) - X.shape[1]
    s = math.sqrt(float(e @ e) / nu)
    H = np.einsum("ij,jk,ik->i", X, C, X)
    return dict(q=q, sel=sel, ts=ts, cells=cells, X=X, y=y, b=b, C=C, e=e, nu=nu, s=s, lev=H, day_terms=day_terms,
                b_day={k: float(b[len(cells) + i]) for i, k in enumerate(day_terms)})


def block(cells, b, C, d):
    idx = [cells.index((d, a)) for a in ROSE[d]]
    w = np.array(list(ROSE[d].values()), float); w /= w.sum()
    A = np.diag(w) - np.outer(w, w)
    Cdd = C[np.ix_(idx, idx)]
    return dict(idx=idx, w=w, A=A, Cdd=Cdd, t=float(np.trace(A @ Cdd)), m=b[idx].copy())


def model_blocks(M):
    return OrderedDict((d, block(M["cells"], M["b"], M["C"], d)) for d in ROSE)


def own_sd_model(q, sel, b_day):
    """each rose design on its own: day-adjusted (lattice-wide day coefficient, day-2 reference) one-way model, own sd"""
    out = OrderedDict()
    for d in ROSE:
        ts = [t for t in T if t[sel] and t[q] is not None and t["design"] == d]
        y = np.log([t[q] for t in ts]) + np.array([b_day if t["day"] == "D1" else 0.0 for t in ts])
        angs = list(ROSE[d]); n = np.array([sum(t["angle"] == a for t in ts) for a in angs], float)
        m = np.array([np.mean([yy for yy, t in zip(y, ts) if t["angle"] == a]) for a in angs])
        res = np.concatenate([[yy - m[angs.index(t["angle"])] for yy, t in zip(y, ts)]])
        nu = int(len(y) - len(angs)); s = math.sqrt(float(res @ res) / nu)
        w = np.array(list(ROSE[d].values()), float); w /= w.sum()
        A = np.diag(w) - np.outer(w, w); Cdd = np.diag(1.0 / n)
        out[d] = dict(w=w, A=A, Cdd=Cdd, t=float(np.trace(A @ Cdd)), m=m, s=s, nu=nu, n=n.astype(int).tolist())
    return out


# ------------------------------------------------------------------ simulation engine
def make_draws(groups, blocks, rng, nb=B):
    """groups: list of (designs, nu). Joint e ~ N(0, C_JJ) (unit sigma) over the designs of a group, one chi2_nu/nu per draw
    shared by the group. Returns per design G = E_d A_d (nb x K), q0 = e'Ae (unit sigma) and chi."""
    out = {}
    for designs, nu in groups:
        Cj = np.zeros((sum(len(ROSE[d]) for d in designs),) * 2)
        pos, off = {}, 0
        for d in designs:
            pos[d] = off; off += len(ROSE[d])
        # joint covariance: within one regression the cross-blocks come from C; own-sd groups have one design each
        for d1 in designs:
            for d2 in designs:
                Cj[pos[d1]:pos[d1] + len(ROSE[d1]), pos[d2]:pos[d2] + len(ROSE[d2])] = blocks["_C"][np.ix_(blocks[d1]["idx"], blocks[d2]["idx"])] \
                    if "_C" in blocks else (blocks[d1]["Cdd"] if d1 == d2 else 0.0)
        L = np.linalg.cholesky(Cj)
        E = rng.standard_normal((nb, Cj.shape[0])) @ L.T
        chi = rng.chisquare(nu, nb) / nu
        for d in designs:
            Ed = E[:, pos[d]:pos[d] + len(ROSE[d])]
            G = Ed @ blocks[d]["A"]
            out[d] = dict(G=G, q0=np.einsum("ij,ij->i", G, Ed), E=Ed, chi=chi)
    return out


def est(m, blk, s):
    dev = m - blk["w"] @ m
    V = float(blk["w"] @ dev ** 2)
    D2u = V - s * s * blk["t"]
    u = dev / math.sqrt(V) if V > 0 else np.zeros_like(dev)
    return D2u, V, u


def pack(D2u, u, s, blk, dr):
    """simulation pack of one design for an observed (D2u, shape u) with residual sd s (the generating sigma)"""
    return dict(D2u=D2u, u=u, g=s * (dr["G"] @ u), q=s * s * dr["q0"], chi=dr["chi"], ft=s * s * blk["t"])


def cut(P, n):
    return P if n is None else {k: (v[:n] if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == B else v) for k, v in P.items()}


def sim(P, D):
    """STUDENTISED simulated estimate on the observed scale: (D2u* / s*^2) s^2 = (m*'Am*)/chi - s^2 t, with
    m*'Am* = D^2 + 2 D g + q for a generating level D (scalar, or a (K,) array -> K x nb)"""
    if np.ndim(D) == 0:
        return (D * D + 2 * D * P["g"] + P["q"]) / P["chi"] - P["ft"]
    D = np.asarray(D, float)[:, None]
    return (D * D + 2 * D * P["g"][None, :] + P["q"][None, :]) / P["chi"][None, :] - P["ft"]


GRID_D = np.linspace(0.0, 2.0, 8001)


def invert_single(P, alpha=0.05):
    """F(D0) = P(sim(D0) <= obs) = P(D0^2 + 2 g D0 + q - chi (obs + s^2 t) <= 0), exact over draws via the quadratic's roots.
    Studentising (each simulated estimate scaled by its own s*) makes the isotropy test exact (F-type pivot)."""
    obs, g = P["D2u"], P["g"]
    c = P["q"] - P["chi"] * (obs + P["ft"])
    disc = g * g - c
    ok = disc >= 0
    sq = np.sqrt(disc[ok])
    r1 = np.sort(-g[ok] - sq); r2 = np.sort(-g[ok] + sq)
    F = (np.searchsorted(r1, GRID_D, side="right") - np.searchsorted(r2, GRID_D, side="left")) / g.size
    acc = (F >= alpha / 2) & (F <= 1 - alpha / 2)
    ci = [float(GRID_D[acc].min()), float(GRID_D[acc].max())] if acc.any() else None
    ub = GRID_D[F >= 0.05]
    ub95 = float(ub.max()) if ub.size else 0.0
    p_iso = float(np.mean(P["q"] / P["chi"] - P["ft"] >= obs))
    return dict(ci95=ci, ub95_one_sided=ub95, p_isotropy=p_iso, ci_hits_grid_edge=bool(acc[-1]))


def bisect(F, target, lo, hi, it=24):
    """F decreasing; returns x with F(x) ~ target inside [lo, hi] (expanded if needed)"""
    k = 0
    while F(lo) < target and k < 30:
        lo -= (hi - lo); k += 1
    k = 0
    while F(hi) > target and k < 30:
        hi += (hi - lo); k += 1
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if F(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


BB_GAMMA = 0.01
R_GRID = np.concatenate([np.linspace(0.0, 2.0, 201), np.geomspace(2.02, 25.0, 80)])


def contrast(Pw, Pr, full=True, ratio=True, ci=True, bb=False, bb_ratio=False, nbb=None, n_nuis=41, bb_gamma=BB_GAMMA):
    Dw, Dr = Pw["D2u"], Pr["D2u"]
    aw, ar = math.sqrt(max(Dw, 0.0)), math.sqrt(max(Dr, 0.0))
    vw = float(np.var(sim(Pw, aw))); vr = float(np.var(sim(Pr, ar)))
    dobs = Dr - Dw

    def cfg(d0):
        x = (Dw / vw + (Dr - d0) / vr) / (1 / vw + 1 / vr)
        x = max(x, 0.0, -d0)
        return math.sqrt(x), math.sqrt(x + d0)

    def stat(a, b_):
        return sim(Pr, b_) - sim(Pw, a)

    def F(d0):
        a, b_ = cfg(d0)
        return float(np.mean(stat(a, b_) <= dobs))

    a0, b0 = cfg(0.0)
    p_one = float(np.mean(stat(a0, b0) >= dobs))
    sd = math.sqrt(vw + vr)
    if ci:
        lo = bisect(F, 0.975, dobs - 6 * sd, dobs + 6 * sd)
        hi = bisect(F, 0.025, dobs - 6 * sd, dobs + 6 * sd)
    else:
        lo = hi = None
    out = OrderedDict(delta_hat=dobs, delta_ci95=[lo, hi], p_one_sided=p_one, null_common_D=a0,
                      var_D2u_crax_womega=vw, var_D2u_ref=vr)
    if ratio:
        def Fr(r0):
            y = (r0 ** 2 * Dw / vw + Dr / vr) / (r0 ** 4 / vw + 1 / vr)
            b_ = math.sqrt(max(y, 0.0)); a = r0 * b_
            Tm = sim(Pw, a) - r0 ** 2 * sim(Pr, b_)
            return float(np.mean(Tm <= Dw - r0 ** 2 * Dr))
        Fv = np.array([Fr(r0) for r0 in R_GRID])
        acc = (Fv >= 0.025) & (Fv <= 0.975)
        out["ratio_hat"] = (aw / ar) if ar > 0 else None
        out["ratio_ci95"] = [float(R_GRID[acc].min()), (float(R_GRID[acc].max()) if not acc[-1] else None)] if acc.any() else None
        out["ratio_ci_upper_unbounded"] = bool(acc[-1]) if acc.any() else None
        ub = R_GRID[Fv >= 0.05]
        out["ratio_ub95_one_sided"] = (float(ub.max()) if ub.size and ub.max() < R_GRID[-1] else None)
    if bb:
        # Berger-Boos (1994). Nuisance set = Bonferroni joint 1-gamma confidence set for (D_womega, D_ref): each design's own
        # (1 - gamma/2) interval, intersected with the null curve (b^2 - a^2 = delta0, resp. a = r0 b) or, for the test, with H0
        # (a >= b). p_BB = sup p over the set + gamma (= gamma if the set misses H0); an interval value is accepted if some (a, b)
        # in the set gives a two-sided p > alpha - gamma. Valid by construction.
        gam = bb_gamma; al = 0.05 - gam
        Pw_, Pr_ = cut(Pw, nbb), cut(Pr, nbb)
        ca = invert_single(Pw_, alpha=gam / 2)["ci95"] or [0.0, 0.0]
        cb = invert_single(Pr_, alpha=gam / 2)["ci95"] or [0.0, 0.0]
        out["berger_boos"] = dict(gamma=gam, set_D_crax_womega=ca, set_D_ref=cb)
        ag = np.linspace(ca[0], ca[1], n_nuis); bg = np.linspace(cb[0], cb[1], n_nuis)
        inA = lambda x: (x >= ca[0] - 1e-12) & (x <= ca[1] + 1e-12)
        inB = lambda x: (x >= cb[0] - 1e-12) & (x <= cb[1] + 1e-12)

        def Tpairs(a_, b_, r2=1.0):
            return sim(Pw_, a_) - r2 * sim(Pr_, b_)
        # p: sup over the part of the joint set inside H0 (a >= b): the 2-D grid with a >= b plus the diagonal a = b = D_c over
        # the overlap of the two sets; empty (every D_womega in the set below every D_ref) -> p_BB = gamma
        A2, B2 = np.meshgrid(ag, bg, indexing="ij"); keep = A2 >= B2 - 1e-12
        pa, pb = A2[keep], B2[keep]
        lo_c, hi_c = max(ca[0], cb[0]), min(ca[1], cb[1])
        if lo_c <= hi_c:
            dc = np.linspace(lo_c, hi_c, n_nuis)
            pa, pb = np.concatenate([pa, dc]), np.concatenate([pb, dc])
        if pa.size:
            out["p_one_sided_berger_boos"] = min(1.0, float(np.max(np.mean(-Tpairs(pa, pb) >= dobs, axis=1))) + gam)
        else:
            out["p_one_sided_berger_boos"] = gam
        out["berger_boos"]["boundary_common_D_range"] = [lo_c, hi_c] if lo_c <= hi_c else None

        def pairs_delta(d0):
            b1 = np.sqrt(np.maximum(ag ** 2 + d0, 0.0)); k1 = (ag ** 2 + d0 >= 0) & inB(b1)
            a2 = np.sqrt(np.maximum(bg ** 2 - d0, 0.0)); k2 = (bg ** 2 - d0 >= 0) & inA(a2)
            return np.concatenate([ag[k1], a2[k2]]), np.concatenate([b1[k1], bg[k2]])
        dmin, dmax = cb[0] ** 2 - ca[1] ** 2, cb[1] ** 2 - ca[0] ** 2

        def G(d0, which):
            if d0 < dmin:
                return 1.0
            if d0 > dmax:
                return 0.0
            a_, b_ = pairs_delta(d0)
            if a_.size == 0:
                return 1.0 if which == "lo" else 0.0
            Fm = np.mean(-Tpairs(a_, b_) <= dobs, axis=1)
            return float(Fm.min() if which == "lo" else Fm.max())
        lo = bisect(lambda x: G(x, "lo"), 1 - al / 2, dobs - 6 * sd, dobs + 6 * sd)
        hi = bisect(lambda x: G(x, "hi"), al / 2, dobs - 6 * sd, dobs + 6 * sd)
        out["delta_ci95_berger_boos"] = [lo, hi] if lo <= hi else None
        if bb_ratio:
            accr = np.zeros(R_GRID.size, bool)
            for j, r0 in enumerate(R_GRID):
                a1 = r0 * bg; k1 = inA(a1)
                if r0 > 0:
                    b2 = ag / r0; k2 = inB(b2)
                    a_ = np.concatenate([a1[k1], ag[k2]]); b_ = np.concatenate([bg[k1], b2[k2]])
                else:
                    a_, b_ = a1[k1], bg[k1]
                if a_.size == 0:
                    continue
                Fm = np.mean(Tpairs(a_, b_, r2=r0 ** 2) <= Dw - r0 ** 2 * Dr, axis=1)
                accr[j] = bool(np.any((Fm >= al / 2) & (Fm <= 1 - al / 2)))
            out["ratio_ci95_berger_boos"] = ([float(R_GRID[accr].min()), (float(R_GRID[accr].max()) if not accr[-1] else None)]
                                             if accr.any() else None)
    if full:
        # monotonicity of F(delta0) on a grid (inversion assumes F decreasing)
        grid = np.linspace(dobs - 5 * sd, dobs + 5 * sd, 201)
        Fg = np.array([F(x) for x in grid])
        out["delta_F_max_increase_on_grid"] = float(np.max(np.diff(Fg)))
        # basic/percentile bootstrap from the noise-corrected (shrunk) profiles
        dstar = stat(aw, ar); dgen = ar * ar - aw * aw
        q025, q975 = np.percentile(dstar - dgen, [2.5, 97.5])
        out["boot_basic_delta_ci95"] = [dobs - q975, dobs - q025]
        out["boot_basic_p_one_sided"] = float(np.mean(dstar - dgen >= dobs))
        Dws = np.sqrt(np.maximum(sim(Pw, aw), 0)); Drs = np.sqrt(np.maximum(sim(Pr, ar), 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            rs = np.where(Drs > 0, Dws / Drs, np.inf)
        qq = np.percentile(np.where(np.isfinite(rs), rs, 1e9), [2.5, 97.5])
        out["boot_percentile_ratio_ci95"] = [float(x) if x < 1e8 else None for x in qq]   # None = unbounded (D_ref* = 0)
        out["boot_P_ratio_lt_1"] = float(np.mean(Dws < Drs))
        out["boot_sd_delta"] = float(np.std(dstar))
    return out


def analyse_dataset(ms, svals, blocks, draws, full=True, ratio=True):
    res = OrderedDict(); gh = {}
    for d in ROSE:
        s = svals[d]
        D2u, V, u = est(ms[d], blocks[d], s)
        P = pack(D2u, u, s, blocks[d], draws[d])
        inv = invert_single(P)
        res[d] = OrderedDict(D=math.sqrt(max(D2u, 0.0)), D2u=D2u, D_uncorrected=math.sqrt(V),
                             noise_floor_sd=s * math.sqrt(blocks[d]["t"]), **inv)
        gh[d] = P
    for r in REFS:
        res[f"crax_womega_vs_{r}"] = contrast(gh[WOMEGA], gh[r], full=full, ratio=ratio, bb=full, bb_ratio=full)
    return res, gh


def alt_shape_ub(D2u, s, blk, draws_d, angles):
    """one-sided 95 % upper bound of D_WΩ under other profile shapes (the observed D2u is shape-free)"""
    phis = np.radians([phi_print(WOMEGA, a) for a in angles])
    shapes = OrderedDict([("cos2phi", np.cos(2 * phis)), ("sin2phi", np.sin(2 * phis)), ("cos4phi", np.cos(4 * phis)),
                          ("single_label_090", np.array([1.0 if a == 90 else 0.0 for a in angles])),
                          ("single_label_015", np.array([1.0 if a == 15 else 0.0 for a in angles]))])
    out = OrderedDict()
    for k, c in shapes.items():
        dev = c - blk["w"] @ c; u = dev / math.sqrt(float(blk["w"] @ dev ** 2))
        out[k] = invert_single(pack(D2u, u, s, blk, draws_d))["ub95_one_sided"]
    return out


# ------------------------------------------------------------------ one full analysis
def run_analysis(tag, q, M=None, own=None, rng=None, full=True):
    if own is None:
        blocks = model_blocks(M); blocks["_C"] = M["C"]
        draws = make_draws([(list(ROSE), M["nu"])], blocks, rng)
        svals = {d: M["s"] for d in ROSE}
        nu = {d: M["nu"] for d in ROSE}
    else:
        blocks = own
        draws = make_draws([([d], own[d]["nu"]) for d in ROSE], blocks, rng)
        svals = {d: own[d]["s"] for d in ROSE}
        nu = {d: own[d]["nu"] for d in ROSE}
    ms = {d: blocks[d]["m"] for d in ROSE}
    res, gh = analyse_dataset(ms, svals, blocks, draws, full=full)
    for d in ROSE:
        angs = list(ROSE[d])
        ref = (M["b_day"].get("D2", 0.0) if M is not None else 0.0)
        res[d]["labels"] = angs
        res[d]["phi_print"] = [phi_print(d, a) for a in angs]
        res[d]["weights"] = blocks[d]["w"].tolist()
        res[d]["cell_geomean"] = [float(math.exp(x + (ref if (M is not None and M["day_terms"] == ["D2"]) else 0.0))) for x in blocks[d]["m"]]
        res[d]["cell_ref"] = ("day-2 referenced" if (M is None or M["day_terms"] == ["D2"]) else
                              ("raw (no day term)" if not M["day_terms"] else "reference level of the nuisance terms (first day / first session)"))
        res[d]["s_used"] = svals[d]; res[d]["nu"] = nu[d]
        if M is not None:
            res[d]["n_per_label"] = [sum(1 for t in M["ts"] if t["design"] == d and t["angle"] == a) for a in angs]
        else:
            res[d]["n_per_label"] = own[d]["n"]
    if full:
        res[WOMEGA]["ub95_alt_shapes"] = alt_shape_ub(res[WOMEGA]["D2u"], svals[WOMEGA], blocks[WOMEGA], draws[WOMEGA], list(ROSE[WOMEGA]))
    return res, blocks, draws, svals, gh


# ------------------------------------------------------------------ explicit-refit check of the engine
def refit_check(M, rng, nb=B):
    blocks = model_blocks(M)
    bgen = M["b"].copy()
    gen_D = {}
    for d in ROSE:
        blk = blocks[d]
        D2u, V, u = est(blk["m"], blk, M["s"])
        Dp = math.sqrt(max(D2u, 0.0)); gen_D[d] = Dp
        bgen[blk["idx"]] = blk["w"] @ blk["m"] + Dp * u
    X = M["X"]; P = M["C"] @ X.T
    out = OrderedDict()
    chunks = []
    for j in range(0, nb, 5000):
        n = min(5000, nb - j)
        Y = (X @ bgen)[:, None] + M["s"] * rng.standard_normal((X.shape[0], n))
        Bh = P @ Y; R = Y - X @ Bh; s2 = (R * R).sum(0) / M["nu"]
        row = {}
        for d in ROSE:
            blk = blocks[d]; mm = Bh[blk["idx"], :]
            dev = mm - (blk["w"] @ mm)[None, :]
            est_ = (blk["w"][:, None] * dev ** 2).sum(0) - s2 * blk["t"]
            row[d] = (est_, est_ / s2 * M["s"] ** 2)
        chunks.append(row)
    blocks["_C"] = M["C"]
    dr = make_draws([(list(ROSE), M["nu"])], blocks, np.random.default_rng(rng.integers(1 << 31)), nb)
    for d in ROSE:
        ref = np.concatenate([c[d][0] for c in chunks]); ref_st = np.concatenate([c[d][1] for c in chunks])
        blk = blocks[d]
        D2u, V, u = est(blk["m"], blk, M["s"])
        P = pack(D2u, u, M["s"], blk, dr[d])
        fast = gen_D[d] ** 2 + 2 * gen_D[d] * P["g"] + P["q"] - P["chi"] * P["ft"]
        fast_st = sim(P, gen_D[d])
        out[d] = dict(D_gen=gen_D[d], refit_mean=float(ref.mean()), fast_mean=float(fast.mean()), refit_sd=float(ref.std()),
                      fast_sd=float(fast.std()), refit_q=[float(x) for x in np.percentile(ref, [2.5, 50, 97.5])],
                      fast_q=[float(x) for x in np.percentile(fast, [2.5, 50, 97.5])],
                      ks_p=float(stats.ks_2samp(ref, fast).pvalue),
                      studentised_refit_q=[float(x) for x in np.percentile(ref_st, [2.5, 50, 97.5])],
                      studentised_fast_q=[float(x) for x in np.percentile(fast_st, [2.5, 50, 97.5])],
                      studentised_ks_p=float(stats.ks_2samp(ref_st, fast_st).pvalue))
    return out


# ------------------------------------------------------------------ calibration
N_BB = int(os.environ.get("N_BB", 500)); NB_BB = 10000


def calibrate(M, blocks, draws, cfg_D, cfg_u, rng, n_out, ratio=False):
    """simulate n_out datasets from the fitted design with true profiles mbar + D u, re-run the whole procedure on each"""
    J = list(ROSE)
    outer = make_draws([(J, M["nu"])], blocks, rng, n_out)
    mgen = {d: (blocks[d]["w"] @ blocks[d]["m"]) + cfg_D[d] * cfg_u[d] for d in J}
    true_delta = {r: cfg_D[r] ** 2 - cfg_D[WOMEGA] ** 2 for r in REFS}
    true_ratio = {r: (cfg_D[WOMEGA] / cfg_D[r] if cfg_D[r] > 0 else None) for r in REFS}
    tally = {d: dict(cov95=0, cov_ub=0, rej_iso=0, empty=0) for d in J}
    tally.update({f"crax_womega_vs_{r}": dict(rej_one=0, cov_delta=0, cov_ratio=0, n_ratio=0, rej_bb=0, cov_delta_bb=0) for r in REFS})
    n_bb = min(N_BB, n_out)
    for i in range(n_out):
        s_obs = M["s"] * math.sqrt(outer[WOMEGA]["chi"][i])
        ms = {d: mgen[d] + M["s"] * outer[d]["E"][i] for d in J}
        res, gh = analyse_dataset(ms, {d: s_obs for d in J}, blocks, draws, full=False, ratio=ratio)
        if i < n_bb:
            for r in REFS:
                cb = contrast(gh[WOMEGA], gh[r], full=False, ratio=False, ci=False, bb=True, nbb=NB_BB, n_nuis=11)
                tally[f"crax_womega_vs_{r}"]["rej_bb"] += cb["p_one_sided_berger_boos"] < 0.05
                ci_bb = cb["delta_ci95_berger_boos"]
                tally[f"crax_womega_vs_{r}"]["cov_delta_bb"] += bool(ci_bb is not None and ci_bb[0] <= true_delta[r] <= ci_bb[1])
        for d in J:
            ci = res[d]["ci95"]
            if ci is None:
                tally[d]["empty"] += 1
            elif ci[0] - 1e-9 <= cfg_D[d] <= ci[1] + 1e-9:
                tally[d]["cov95"] += 1
            tally[d]["cov_ub"] += cfg_D[d] <= res[d]["ub95_one_sided"] + 1e-9
            tally[d]["rej_iso"] += res[d]["p_isotropy"] < 0.05
        for r in REFS:
            c = res[f"crax_womega_vs_{r}"]; tt = tally[f"crax_womega_vs_{r}"]
            tt["rej_one"] += c["p_one_sided"] < 0.05
            tt["cov_delta"] += c["delta_ci95"][0] <= true_delta[r] <= c["delta_ci95"][1]
            if ratio and true_ratio[r] is not None and c.get("ratio_ci95") is not None:
                tt["n_ratio"] += 1
                hi = c["ratio_ci95"][1] if c["ratio_ci95"][1] is not None else np.inf
                tt["cov_ratio"] += c["ratio_ci95"][0] <= true_ratio[r] <= hi
            elif ratio and true_ratio[r] is not None:
                tt["n_ratio"] += 1
    out = OrderedDict(n_datasets=n_out, true_D=cfg_D, true_delta=true_delta, true_ratio=true_ratio,
                      H0_true={f"crax_womega_vs_{r}": bool(cfg_D[WOMEGA] >= cfg_D[r] - 1e-12) for r in REFS})
    for d in J:
        t = tally[d]
        out[d] = dict(coverage_ci95=t["cov95"] / n_out, coverage_ub95=t["cov_ub"] / n_out,
                      rejection_isotropy_at_0p05=t["rej_iso"] / n_out, empty_ci=t["empty"] / n_out)
    for r in REFS:
        t = tally[f"crax_womega_vs_{r}"]
        out[f"crax_womega_vs_{r}"] = dict(rejection_one_sided_at_0p05=t["rej_one"] / n_out, coverage_delta_ci95=t["cov_delta"] / n_out,
                                 coverage_ratio_ci95=(t["cov_ratio"] / t["n_ratio"] if ratio and t["n_ratio"] else None),
                                 berger_boos=dict(n_datasets=n_bb, draws=NB_BB, nuisance_grid=11, gamma=BB_GAMMA,
                                                  rejection_one_sided_at_0p05=t["rej_bb"] / n_bb, coverage_delta_ci95=t["cov_delta_bb"] / n_bb))
    return out


def power_iso(M, blocks, draws, u, Ds, rng, n_out, d=WOMEGA):
    """power of the isotropy test (p_iso < 0.05) of design d vs its true D with profile shape u"""
    outer = make_draws([(list(ROSE), M["nu"])], blocks, rng, n_out)
    crit = np.quantile(draws[d]["q0"] / draws[d]["chi"] - blocks[d]["t"], 0.95)   # studentised (exact) isotropy test
    blk = blocks[d]; out = []
    for D in Ds:
        mgen = blk["w"] @ blk["m"] + D * u
        rej = 0
        for i in range(n_out):
            s2 = M["s"] ** 2 * outer[d]["chi"][i]
            D2u, _, _ = est(mgen + M["s"] * outer[d]["E"][i], blk, math.sqrt(s2))
            rej += D2u / s2 > crit
        out.append(rej / n_out)
    return out


def power_contrast(M, blocks, draws, r, u, cfg_D, Ds, rng, n_out):
    """power of the one-sided WΩ<ref test vs D_ref (shape = observed ref shape) with D_WΩ = 0"""
    outer = make_draws([(list(ROSE), M["nu"])], blocks, rng, n_out)
    out = []
    for Dr in Ds:
        cD = dict(cfg_D); cD[WOMEGA] = 0.0; cD[r] = Dr
        mgen = {d: (blocks[d]["w"] @ blocks[d]["m"]) + cD[d] * u[d] for d in ROSE}
        rej = 0
        for i in range(n_out):
            s_obs = M["s"] * math.sqrt(outer[WOMEGA]["chi"][i])
            vals = {}
            for d in (WOMEGA, r):
                D2u, V, uu = est(mgen[d] + M["s"] * outer[d]["E"][i], blocks[d], s_obs)
                vals[d] = pack(D2u, uu, s_obs, blocks[d], draws[d])
            c = contrast(vals[WOMEGA], vals[r], full=False, ratio=False, ci=False)
            rej += c["p_one_sided"] < 0.05
        out.append(rej / n_out)
    return out


def interp_cross(xs, ps, target=0.8):
    for i in range(1, len(xs)):
        if ps[i - 1] < target <= ps[i]:
            return float(xs[i - 1] + (target - ps[i - 1]) * (xs[i] - xs[i - 1]) / (ps[i] - ps[i - 1]))
    return None if ps[-1] < target else float(xs[0])


# ------------------------------------------------------------------ composite-null studentised Z test
CGRID = np.concatenate([np.linspace(0.0, 0.3, 61), np.linspace(0.32, 1.2, 45)])
CGRID_COARSE = np.concatenate([np.linspace(0.0, 0.3, 13), np.linspace(0.4, 1.2, 9)])
ROSES = list(ROSE)


def pair_mats(M, blocks, r):
    C = M["C"]; bw, br = blocks[WOMEGA], blocks[r]
    Cww = C[np.ix_(bw["idx"], bw["idx"])]; Crr = C[np.ix_(br["idx"], br["idx"])]; Cwr = C[np.ix_(bw["idx"], br["idx"])]
    Aw, Ar = bw["A"], br["A"]
    return dict(Qww=Aw @ Cww @ Aw, Qrr=Ar @ Crr @ Ar, Qwr=Aw @ Cwr @ Ar,
                tww=float(np.trace(Aw @ Cww @ Aw @ Cww)), trr=float(np.trace(Ar @ Crr @ Ar @ Crr)),
                twr=float(np.trace(Aw @ Cwr @ Ar @ Cwr.T)), tw=bw["t"], tr=br["t"], nu=M["nu"])


def var_delta(pm, s2, mw, mr):
    """plug-in moments of (D2u_womega, D2u_ref): normal quadratic forms in the cell means (cov s^2 C) + the s^2 term
    (Var s^2 = 2 s^4 / nu). mw, mr: (K,) or (nb, K); s2 scalar or (nb,). Returns Var(Delta), Var_w, Var_r, Cov."""
    q = lambda a, Q, b: np.einsum("...i,ij,...j->...", a, Q, b)
    xww = np.maximum(q(mw, pm["Qww"], mw) - s2 * pm["tww"], 0.0)
    xrr = np.maximum(q(mr, pm["Qrr"], mr) - s2 * pm["trr"], 0.0)
    xwr = q(mw, pm["Qwr"], mr) - s2 * pm["twr"]
    k = 2 * s2 * s2 / pm["nu"]
    vW = 2 * s2 * s2 * pm["tww"] + 4 * s2 * xww + pm["tw"] ** 2 * k
    vR = 2 * s2 * s2 * pm["trr"] + 4 * s2 * xrr + pm["tr"] ** 2 * k
    cWR = 2 * s2 * s2 * pm["twr"] + 4 * s2 * xwr + pm["tw"] * pm["tr"] * k
    return vW + vR - 2 * cWR, vW, vR, cWR


def supz(ms, s, pm, blocks, draws, r, cgrid=CGRID, nb=None, fieller=True):
    """H0: D_womega >= D_ref. Z = Delta_hat / SE_hat; p(c) = P(Z* >= Z_obs) with D_womega = D_ref = c (generating shapes = the
    observed ones), studentised draws (m* = c u + s E, s*^2 = s^2 chi); p_supZ = max over c and the c -> inf limit t_nu."""
    bw, br = blocks[WOMEGA], blocks[r]
    mw, mr = np.asarray(ms[WOMEGA]), np.asarray(ms[r]); s2 = s * s
    Dw = float(mw @ bw["A"] @ mw - s2 * bw["t"]); Dr = float(mr @ br["A"] @ mr - s2 * br["t"])
    v, vW, vR, cWR = (float(x) for x in var_delta(pm, s2, mw, mr))
    Z = (Dr - Dw) / math.sqrt(v)
    uw = est(mw, bw, s)[2]; ur = est(mr, br, s)[2]
    Ew = draws[WOMEGA]["E"][:nb]; Er = draws[r]["E"][:nb]; chi = draws[WOMEGA]["chi"][:nb]; s2s = s2 * chi
    ps = []
    for c in cgrid:
        a = c * uw[None, :] + s * Ew; b = c * ur[None, :] + s * Er
        Dws = np.einsum("bi,ij,bj->b", a, bw["A"], a) - s2s * bw["t"]
        Drs = np.einsum("bi,ij,bj->b", b, br["A"], b) - s2s * br["t"]
        Zs = (Drs - Dws) / np.sqrt(np.maximum(var_delta(pm, s2s, a, b)[0], 1e-300))
        ps.append(float((1 + np.sum(Zs >= Z)) / (Zs.size + 1)))
    p_lim = float(stats.t.sf(Z, pm["nu"]))
    i = int(np.argmax(ps))
    out = OrderedDict(delta=Dr - Dw, se_plugin=math.sqrt(v), Z=Z, p_supZ=max(ps[i], p_lim),
                      c_at_sup=("inf (t limit)" if p_lim >= ps[i] else float(cgrid[i])), p_at_c0=ps[0], p_t_limit=p_lim,
                      p_wald_normal=float(stats.norm.sf(Z)), wald_ci95=[Dr - Dw - 1.96 * math.sqrt(v), Dr - Dw + 1.96 * math.sqrt(v)])
    if fieller and Dr > 0:
        acc2, acc1 = [], []
        for r0 in np.linspace(0.0, 6.0, 6001):
            T = Dw - r0 * r0 * Dr
            vt = vW + r0 ** 4 * vR - 2 * r0 * r0 * cWR
            sd = math.sqrt(max(vt, 1e-300))
            if abs(T) <= 1.96 * sd:
                acc2.append(r0)
            if T >= -1.645 * sd:
                acc1.append(r0)
        out["ratio_wald_fieller_ci95"] = [min(acc2), (max(acc2) if max(acc2) < 5.999 else None)] if acc2 else None
        out["ratio_wald_fieller_ub95_one_sided"] = (max(acc1) if acc1 and max(acc1) < 5.999 else None)
    return out


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def studentised_resid(M):
    r_ = M["e"] / (M["s"] * np.sqrt(np.clip(1 - M["lev"], 1e-12, None)))
    keep = M["lev"] < 0.999
    i = int(np.argmax(np.where(keep, np.abs(r_), -1)))
    return dict(shapiro_p=float(stats.shapiro(r_[keep]).pvalue), max_abs=float(abs(r_[i])), max_record=M["ts"][i]["specimen_id"],
                max_design=M["ts"][i]["design"], n_used=int(keep.sum()))


def ub_null(M, blocks, draws, rng, obs_ub, n=1000, d=WOMEGA):
    """distribution of the one-sided 95 % UB of D_d over datasets simulated with true D_d = 0 (studentised, as observed)"""
    outer = make_draws([(ROSES, M["nu"])], blocks, rng, n)
    blk = blocks[d]; ubs = np.empty(n)
    for i in range(n):
        s_i = M["s"] * math.sqrt(outer[d]["chi"][i])
        m_i = blk["w"] @ blk["m"] + M["s"] * outer[d]["E"][i]
        D2u_i, _, u_i = est(m_i, blk, s_i)
        ubs[i] = invert_single(pack(D2u_i, u_i, s_i, blk, draws[d]))["ub95_one_sided"]
    return dict(n=n, median=float(np.median(ubs)), q25=float(np.quantile(ubs, 0.25)), q75=float(np.quantile(ubs, 0.75)),
                frac_at_or_below_observed=float(np.mean(ubs <= obs_ub + 1e-12)), observed=obs_ub)


def calib_supz(M, blocks, cfg_D, u, rng, n_out, nb_in=4000):
    """size / power of the sup-Z test (p_supZ < 0.05) on datasets simulated from the fitted design"""
    inner = make_draws([(ROSES, M["nu"])], blocks, rng, nb_in)
    outer = make_draws([(ROSES, M["nu"])], blocks, rng, n_out)
    mgen = {d: blocks[d]["w"] @ blocks[d]["m"] + cfg_D[d] * u[d] for d in ROSES}
    pms = {r: pair_mats(M, blocks, r) for r in REFS}
    rej = {r: 0 for r in REFS}; rej_t = {r: 0 for r in REFS}
    for i in range(n_out):
        s_obs = M["s"] * math.sqrt(outer[WOMEGA]["chi"][i])
        ms = {d: mgen[d] + M["s"] * outer[d]["E"][i] for d in ROSES}
        for r in REFS:
            o = supz(ms, s_obs, pms[r], blocks, inner, r, cgrid=CGRID_COARSE, fieller=False)
            rej[r] += o["p_supZ"] < 0.05; rej_t[r] += o["p_t_limit"] < 0.05
    return OrderedDict(n_datasets=n_out, inner_draws=nb_in, true_D=cfg_D,
                       H0_true={r: bool(cfg_D[WOMEGA] >= cfg_D[r] - 1e-12) for r in REFS},
                       rejection_supZ_at_0p05={r: rej[r] / n_out for r in REFS},
                       rejection_t_limit_only_at_0p05={r: rej_t[r] / n_out for r in REFS})


def summarize(res, sz=None):
    o = OrderedDict()
    for d in ROSES:
        x = res[d]
        o[d] = OrderedDict(D=x["D"], D2u=x["D2u"], ci95=x["ci95"], ub95=x["ub95_one_sided"], p_isotropy=x["p_isotropy"],
                           n_per_label=x["n_per_label"], cell_geomean=x["cell_geomean"])
    for r in REFS:
        c = res[f"crax_womega_vs_{r}"]
        o[f"crax_womega_vs_{r}"] = OrderedDict((k, c.get(k)) for k in (
            "ratio_hat", "ratio_ci95", "ratio_ub95_one_sided", "ratio_ci95_berger_boos", "delta_hat", "delta_ci95",
            "delta_ci95_berger_boos", "p_one_sided", "p_one_sided_berger_boos"))
        if sz is not None and r in sz:
            o[f"crax_womega_vs_{r}"]["supZ"] = sz[r]
    return o


# ------------------------------------------------------------------ run
OUTJ = OrderedDict()
OUTJ["provenance"] = dict(script="09_direction_dependence.py",
                          inputs=["results/values.csv", "results/statistics.json (self-check)", "data/printed/load_records (reload check)"],
                          seed=SEED, draws_per_analysis=B, n_calibration=N_CAL, n_power=N_POW)
OUTJ["definitions"] = OrderedDict(
    D="weighted SD over the rose of the true direction means of log y; D2u = m'Am - s^2 tr(A C_dd) (unbiased), D = sqrt(max(D2u,0))",
    weights={d: dict(ROSE[d]) for d in ROSE}, weights_keyed_by="raster angle L", phi_print="(L - 90) mod 180 (hexagon: mod 60)",
    selection=dict(spec_sigma="use_peak", spec_W="use_work",
                   spec_k="use_peak + k present (the two records reloaded after a grip slip included: their k window precedes the slip)"),
    primary_model=dict(spec_sigma="all-lattice day-adjusted (step 7)", spec_W="all-lattice day-adjusted (step 7)",
                       spec_k="day-adjusted, fitted on the three rose designs only"),
    p_primary="p_supZ: composite-null studentised Z (sup over the H0 boundary c in [0, 1.2] and the t_nu limit)",
    family="the 6 primary contrasts (3 quantities x 2 references); Holm over the family",
    running_bond="printed in one direction only: no printed direction dependence; enters only through simulations")

# self-check against the test-day model of step 7
chk = OrderedDict()
for q, sel in (("spec_sigma", "use_peak"), ("spec_W", "use_work"), ("k_20_60", "use_work")):
    M = fit(q, sel); dm = S_FINAL["primary"]["day_model"][q]
    chk[q] = dict(s=M["s"], s_statistics=dm["s"], dof=M["nu"], dof_statistics=dm["dof"],
                  max_abs_diff=max(abs(M["s"] - dm["s"]), abs(M["nu"] - dm["dof"]), abs(M["b_day"]["D2"] - dm["b_day"])))
OUTJ["self_check_vs_statistics"] = chk
log("self-check", {q: round(v["max_abs_diff"], 7) for q, v in chk.items()})

# reload check: the 20-60 N window lies before the partial drop
rl = OrderedDict()
for t in T:
    if t["use_peak"] and not t["use_work"]:
        a = read_load_record(t["test"]); F = a[:, 2]
        i60 = int(np.argmax(F >= 60.0)); ipk = int(np.argmax(F)); rm = np.maximum.accumulate(F)
        drop = np.nonzero((rm - F > 5.0) & (np.arange(F.size) > i60))[0]
        rl[t["specimen_id"]] = dict(key=t["test"], day=t["day"], k_20_60=t["k_20_60"], idx_first_60N=i60,
                           idx_first_drop_gt5N=int(drop[0]) if drop.size else None,
                           running_max_at_drop_N=float(rm[drop[0]]) if drop.size else None, peak_N=float(F[ipk]),
                           min_force_between_60N_and_peak=float(F[i60:ipk + 1].min()),
                           k_window_precedes_drop=bool(drop.size and drop[0] > i60 and F[i60:ipk + 1].min() >= 60.0 - 1e-6))
OUTJ["reload_records_k_check"] = rl
log("reload check", {k: v["k_window_precedes_drop"] for k, v in rl.items()})

rng_main = np.random.default_rng(SS.spawn(1)[0])
ANALYSES = OrderedDict(); PRIMARY = {}; SUPZ = OrderedDict()


def do(q, tag, sp, full, primary=False):
    res, blocks, draws, svals, gh = run_analysis(tag, q, M=sp.get("M"), own=sp.get("own"), rng=rng_main, full=full)
    Mx = sp.get("M")
    res["model"] = (dict(n=len(Mx["y"]), n_cells=len(Mx["cells"]), nu=Mx["nu"], s=Mx["s"], day_terms=Mx["day_terms"],
                         day_ratio={k: math.exp(v) for k, v in Mx["b_day"].items()}, residuals=studentised_resid(Mx))
                    if Mx is not None else
                    dict(per_design={d: dict(s=sp["own"][d]["s"], nu=sp["own"][d]["nu"]) for d in ROSES},
                         note="day-adjusted with the model's day coefficient; one-way per design, own sd"))
    sz = None
    if Mx is not None:
        sz = OrderedDict((r, supz({d: blocks[d]["m"] for d in ROSES}, Mx["s"], pair_mats(Mx, blocks, r), blocks, draws, r))
                         for r in REFS)
        for r in REFS:
            res[f"crax_womega_vs_{r}"]["supZ"] = sz[r]
    if primary:
        for r in REFS:
            cb = contrast(gh[WOMEGA], gh[r], full=False, ratio=False, ci=True, bb=True, bb_ratio=False, bb_gamma=0.002)
            res[f"crax_womega_vs_{r}"]["berger_boos_gamma_0p002"] = dict(p_one_sided=cb["p_one_sided_berger_boos"],
                                                                delta_ci95=cb["delta_ci95_berger_boos"], set=cb["berger_boos"])
        PRIMARY[q] = dict(M=Mx, blocks=blocks, draws=draws, res=res, gh=gh)
    ANALYSES.setdefault(q, OrderedDict())[tag] = res
    log(q, tag, " | ".join(f"{d} D {res[d]['D']:.3f} {res[d]['ci95']} p_iso {res[d]['p_isotropy']:.3g}" for d in ROSES),
        " | ".join(f"{r} p_cb {res['crax_womega_vs_' + r]['p_one_sided']:.3g} p_supZ {sz[r]['p_supZ']:.3g}" if sz else
                   f"{r} p_cb {res['crax_womega_vs_' + r]['p_one_sided']:.3g}" for r in REFS))
    return res


# strength and work: the model specifications in the order of the original analysis (one random stream), then extras
for q in ("spec_sigma", "spec_W"):
    sel, cons = QUANT[q]["sel"], QUANT[q]["cons"]
    M_day = fit(q, sel)
    specs = OrderedDict([("primary_day_adjusted", dict(M=M_day)), ("raw_no_day", dict(M=fit(q, sel, day=None))),
                         ("roses_only_model", dict(M=fit(q, sel, designs=ROSES))),
                         ("own_sd_per_design", dict(own=own_sd_model(q, sel, M_day["b_day"]["D2"]))),
                         ("day_effect_by_design", dict(M=fit(q, sel, day="by_design"))),
                         ("session_effect_instead_of_day", dict(M=fit(q, sel, day="session"))),
                         ("without_corrected_specimen_id", dict(M=fit(q, cons)))])
    for tag, sp in specs.items():
        do(q, tag, sp, full=(tag == "primary_day_adjusted"), primary=(tag == "primary_day_adjusted"))

# stiffness: own selection (use_peak), primary = roses-only day-adjusted model
q = "spec_k"
M_all = fit(q, "use_peak"); sr_all = studentised_resid(M_all)
max_resid_out = [t["test"] for t in M_all["ts"] if t["specimen_id"] == sr_all["max_record"]]
M_roses = fit(q, "use_peak", designs=ROSES)
specs_k = OrderedDict([
    ("primary_roses_day_adjusted", dict(M=M_roses)),
    ("all_lattice_day_adjusted", dict(M=M_all)),
    ("all_lattice_max_resid_dropped", dict(M=fit(q, "use_peak", drop=tuple(max_resid_out)))),
    ("reload_excluded_all_lattice", dict(M=fit(q, "use_work"))),
    ("reload_excluded_roses", dict(M=fit(q, "use_work", designs=ROSES))),
    ("raw_no_day_roses", dict(M=fit(q, "use_peak", designs=ROSES, day=None))),
    ("own_sd_per_design", dict(own=own_sd_model(q, "use_peak", M_roses["b_day"]["D2"]))),
    ("day_effect_by_design_roses", dict(M=fit(q, "use_peak", designs=ROSES, day="by_design"))),
    ("day2_only_roses", dict(M=fit(q, "use_peak", designs=ROSES, day=None, only_day="D2"))),
    ("without_corrected_specimen_id_roses", dict(M=fit(q, "sens_peak", designs=ROSES))),
])
try:
    specs_k["session_effect_roses"] = dict(M=fit(q, "use_peak", designs=ROSES, day="session"))
except AssertionError:
    pass
for tag, sp in specs_k.items():
    do(q, tag, sp, full=(tag == "primary_roses_day_adjusted"), primary=(tag == "primary_roses_day_adjusted"))
do("k_20_60", "roses_day_adjusted_no_phi", dict(M=fit("k_20_60", "use_peak", designs=ROSES)), full=False)
OUTJ["stiffness_max_residual_record_dropped"] = dict(record=sr_all["max_record"], design=sr_all["max_design"],
                                                    studentised=sr_all["max_abs"], shapiro_p_all_lattice=sr_all["shapiro_p"])
# extra strength / work sensitivity: day-2 tests only (no day term)
for q in ("spec_sigma", "spec_W"):
    do(q, "day2_only", dict(M=fit(q, QUANT[q]["sel"], day=None, only_day="D2")), full=False)
OUTJ["analyses"] = ANALYSES

# multiplicity: Holm over the 6 primary contrasts (the printed dataset), and within each quantity
keys = [(q, r) for q in ("spec_sigma", "spec_W", "spec_k") for r in REFS]
P = {"supZ": [PRIMARY[q]["res"][f"crax_womega_vs_{r}"]["supZ"]["p_supZ"] for q, r in keys],
     "constrained_bootstrap": [max(PRIMARY[q]["res"][f"crax_womega_vs_{r}"]["p_one_sided"], 1.0 / (B + 1)) for q, r in keys],
     "berger_boos_gamma_0p01": [PRIMARY[q]["res"][f"crax_womega_vs_{r}"]["p_one_sided_berger_boos"] for q, r in keys],
     "berger_boos_gamma_0p002": [PRIMARY[q]["res"][f"crax_womega_vs_{r}"]["berger_boos_gamma_0p002"]["p_one_sided"] for q, r in keys]}
HOLM = OrderedDict(keys=[f"{q}|{r}" for q, r in keys])
for k, v in P.items():
    HOLM[k] = dict(p=v, holm_over_6=holm(v),
                   holm_within_quantity=sum((holm(v[2 * i:2 * i + 2]) for i in range(3)), []))
OUTJ["multiplicity"] = HOLM
log("holm supZ", [round(x, 4) for x in HOLM["supZ"]["holm_over_6"]], "BB0.002", [round(x, 4) for x in HOLM["berger_boos_gamma_0p002"]["holm_over_6"]])

# primary summary (compact)
OUTJ["primary_summary"] = OrderedDict((q, summarize(PRIMARY[q]["res"])) for q in ("spec_sigma", "spec_W", "spec_k"))

# stiffness diagnostics: day split, hex control vs day adjustment, WΩ-only day model, leave-one-out
st = PRIMARY["spec_k"]; Mk = st["M"]
dsplit = {d: {a: [sum(1 for t in Mk["ts"] if t["design"] == d and t["angle"] == a and t["day"] == dd) for dd in ("D1", "D2")]
              for a in ROSE[d]} for d in ROSES}
raw_k = ANALYSES["spec_k"]["raw_no_day_roses"]
M_womega = fit("spec_k", "use_peak", designs=[WOMEGA])
bw_ = block(M_womega["cells"], M_womega["b"], M_womega["C"], WOMEGA); D2_womega_only = est(bw_["m"], bw_, M_womega["s"])[0]
rng_loo = np.random.default_rng(SS.spawn(5)[4])
loo_k = []
for t in [t for t in Mk["ts"] if t["design"] == WOMEGA]:
    Mi = fit("spec_k", "use_peak", designs=ROSES, drop=(t["test"],))
    bl = model_blocks(Mi); bl["_C"] = Mi["C"]
    dr = make_draws([(ROSES, Mi["nu"])], bl, rng_loo, 20000)
    D2i, _, ui = est(bl[WOMEGA]["m"], bl[WOMEGA], Mi["s"])
    inv = invert_single(pack(D2i, ui, Mi["s"], bl[WOMEGA], dr[WOMEGA]))
    loo_k.append(dict(dropped=t["specimen_id"], day=t["day"], D=math.sqrt(max(D2i, 0)), p_isotropy=inv["p_isotropy"], ci95=inv["ci95"]))
loo_k.sort(key=lambda x: x["D"])
OUTJ["stiffness_diagnostics"] = OrderedDict(
    day_split_D1_D2=dsplit,
    regular_hexagon_control_note="regular-hexagon labels each have 2 day-1 and 1 day-2 tests: the day term cannot "
                                 "change the regular-hexagon label spread (V_obs identical raw vs adjusted), so the "
                                 "control does not test the day adjustment",
    regular_hexagon_D_uncorrected_raw=raw_k[HEX]["D_uncorrected"],
    regular_hexagon_D_uncorrected_adjusted=st["res"][HEX]["D_uncorrected"],
    crax_womega_only_day_model=dict(day_ratio=math.exp(M_womega["b_day"]["D2"]), s=M_womega["s"], nu=M_womega["nu"], D=math.sqrt(max(D2_womega_only, 0)), D2u=D2_womega_only),
    crax_womega_leave_one_out=dict(min=loo_k[0], max=loo_k[-1], range_D=[loo_k[0]["D"], loo_k[-1]["D"]],
                          range_p_isotropy=[min(x["p_isotropy"] for x in loo_k), max(x["p_isotropy"] for x in loo_k)], all=loo_k),
    simulated_elastic_reference="directional Young's modulus of the homogenized cells (SI Table S38): D_E = CRAX-WΩ 0.075, squashed honeycomb 0.150, regular hexagon 0.0035")
log("stiffness LOO D range", OUTJ["stiffness_diagnostics"]["crax_womega_leave_one_out"]["range_D"], "p_iso range",
    OUTJ["stiffness_diagnostics"]["crax_womega_leave_one_out"]["range_p_isotropy"], "CRAX-WΩ only", OUTJ["stiffness_diagnostics"]["crax_womega_only_day_model"])

# leave-one-test-out on the strength and work contrasts (primary model)
LOO = OrderedDict()
for q in ("spec_sigma", "spec_W"):
    sel = QUANT[q]["sel"]; base = PRIMARY[q]["M"]
    LOO[q] = OrderedDict()
    for r in REFS:
        rows_ = []
        for t in [t for t in base["ts"] if t["design"] in (WOMEGA, r)]:
            Mi = fit(q, sel, drop=(t["test"],))
            bl = model_blocks(Mi); bl["_C"] = Mi["C"]
            dr = make_draws([(ROSES, Mi["nu"])], bl, rng_loo, 4000)
            o = supz({d: bl[d]["m"] for d in ROSES}, Mi["s"], pair_mats(Mi, bl, r), bl, dr, r, cgrid=CGRID_COARSE, fieller=False)
            rows_.append(dict(dropped=t["specimen_id"], delta=o["delta"], Z=o["Z"], p_t_limit=o["p_t_limit"], p_supZ=o["p_supZ"]))
        rows_.sort(key=lambda x: -x["p_supZ"])
        LOO[q][r] = dict(worst=rows_[0], max_p_supZ=rows_[0]["p_supZ"], min_Z=min(x["Z"] for x in rows_), n=len(rows_), all=rows_)
        log("LOO", q, r, "worst", rows_[0])
OUTJ["leave_one_out_contrasts"] = LOO

# sensitivity of the WΩ upper bound: its distribution under true isotropy
rng_ub = np.random.default_rng(SS.spawn(6)[5])
UBN = OrderedDict()
for q in ("spec_sigma", "spec_W", "spec_k"):
    st = PRIMARY[q]
    UBN[q] = ub_null(st["M"], st["blocks"], st["draws"], rng_ub, st["res"][WOMEGA]["ub95_one_sided"])
    log("UB under isotropy", q, UBN[q])
OUTJ["crax_womega_ub95_under_true_isotropy"] = UBN

# size of the sup-Z test (and power at the estimated configuration)
rng_cz = np.random.default_rng(SS.spawn(7)[6])
N_CZ = int(os.environ.get("N_CZ", 500))
CZ = OrderedDict()
for q in ("spec_sigma", "spec_W", "spec_k"):
    st = PRIMARY[q]; res = st["res"]; u = {d: st["gh"][d]["u"] for d in ROSES}; Dh = {d: res[d]["D"] for d in ROSES}
    cfgs = OrderedDict([("isotropic_all", {d: 0.0 for d in ROSES}),
                        ("H0_crax_womega_eq_honeycomb_at_D_honeycomb", dict(Dh, **{WOMEGA: Dh[HC]})),
                        ("H0_crax_womega_eq_hexagon_at_D_hexagon", dict(Dh, **{WOMEGA: Dh[HEX]})),
                        ("H0_all_at_crax_womega_ub95", {d: res[WOMEGA]["ub95_one_sided"] for d in ROSES}),
                        ("estimated_configuration", dict(Dh))])
    CZ[q] = OrderedDict()
    for name, cD in cfgs.items():
        CZ[q][name] = calib_supz(st["M"], st["blocks"], cD, u, rng_cz, N_CZ)
        log("supZ calibration", q, name, CZ[q][name]["rejection_supZ_at_0p05"], CZ[q][name]["H0_true"])
OUTJ["calibration_supZ"] = CZ

# full calibration and power for the stiffness primary
rng_cal = np.random.default_rng(SS.spawn(3)[2])
st = PRIMARY["spec_k"]; M, blocks, draws, res, gh = st["M"], st["blocks"], st["draws"], st["res"], st["gh"]
u = {d: gh[d]["u"] for d in ROSES}; Dhat = {d: res[d]["D"] for d in ROSES}
cfgs = OrderedDict([("isotropic_all", ({d: 0.0 for d in ROSES}, False)),
                    ("H0_boundary_crax_womega_eq_honeycomb", (dict(Dhat, **{WOMEGA: Dhat[HC]}), False)),
                    ("H0_boundary_crax_womega_eq_hexagon", (dict(Dhat, **{WOMEGA: Dhat[HEX]}), False)),
                    ("H0_boundary_all_at_crax_womega_ub95", ({d: res[WOMEGA]["ub95_one_sided"] for d in ROSES}, False)),
                    ("estimated_configuration", (dict(Dhat), True))])
CAL = OrderedDict()
for name, (cD, rat) in cfgs.items():
    CAL[name] = calibrate(M, blocks, draws, cD, u, rng_cal, N_CAL, ratio=rat)
    log("cal spec_k", name, {k: v for k, v in CAL[name].items() if k.startswith("crax_womega_vs")}, {d: CAL[name][d]["coverage_ci95"] for d in ROSES})
OUTJ["calibration_spec_k_primary"] = CAL

rng_pow = np.random.default_rng(SS.spawn(4)[3])
D_ISO = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]
D_REF = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
e = OrderedDict()
phis = np.radians([phi_print(WOMEGA, a) for a in ROSE[WOMEGA]]); c2 = np.cos(2 * phis)
dev = c2 - blocks[WOMEGA]["w"] @ c2; u_c2 = dev / math.sqrt(float(blocks[WOMEGA]["w"] @ dev ** 2))
e["crax_womega_isotropy_test_power"] = OrderedDict()
for sh, uu in (("observed_shape", u[WOMEGA]), ("cos2phi", u_c2)):
    pw = power_iso(M, blocks, draws, uu, D_ISO, rng_pow, N_POW)
    e["crax_womega_isotropy_test_power"][sh] = dict(D=D_ISO, power=pw, D_at_80pct=interp_cross(D_ISO, pw))
pw = power_iso(M, blocks, draws, u[HEX], D_ISO, rng_pow, N_POW, d=HEX)
e["regular_hexagon_isotropy_test_power_observed_shape"] = dict(D=D_ISO, power=pw, D_at_80pct=interp_cross(D_ISO, pw))
for r in REFS:
    pw = power_contrast(M, blocks, draws, r, u, Dhat, D_REF, rng_pow, N_POW)
    e[f"contrast_power_crax_womega_at_0_vs_{r}"] = dict(D_ref=D_REF, power=pw, D_ref_at_80pct=interp_cross(D_REF, pw))
OUTJ["detectability_spec_k_primary"] = e
log("power spec_k", {k: (v.get("D_at_80pct") or v.get("D_ref_at_80pct")) for k, v in e.items() if isinstance(v, dict) and ("D_ref_at_80pct" in v or "D_at_80pct" in v)},
    {sh: v["D_at_80pct"] for sh, v in e["crax_womega_isotropy_test_power"].items()})


# detectability of the strength and work tests (power of the isotropy test, e.g. 80 % power for specific work only at
# D = 0.18, SI Table S38 note a): same engine and primary models; this block reproduces the stream of the original
# analysis of these two quantities, the tenth child of SeedSequence(SEED), consumed for specific peak stress first
rng_pow_sw = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(9,)))
DET_SW = OrderedDict()
for q in ("spec_sigma", "spec_W"):
    st = PRIMARY[q]; M, blocks, draws, res, gh = st["M"], st["blocks"], st["draws"], st["res"], st["gh"]
    u = {d: gh[d]["u"] for d in ROSES}
    phis = np.radians([phi_print(WOMEGA, a) for a in ROSE[WOMEGA]]); c2 = np.cos(2 * phis)
    dev = c2 - blocks[WOMEGA]["w"] @ c2; u_c2 = dev / math.sqrt(float(blocks[WOMEGA]["w"] @ dev ** 2))
    e = OrderedDict()
    e["crax_womega_isotropy_test_power"] = OrderedDict()
    for sh, uu in (("observed_shape", u[WOMEGA]), ("cos2phi", u_c2)):
        pw = power_iso(M, blocks, draws, uu, D_ISO, rng_pow_sw, N_POW)
        e["crax_womega_isotropy_test_power"][sh] = dict(D=D_ISO, power=pw, D_at_80pct=interp_cross(D_ISO, pw))
    Dhat = {d: res[d]["D"] for d in ROSES}
    for r in REFS:
        pw = power_contrast(M, blocks, draws, r, u, Dhat, D_REF, rng_pow_sw, N_POW)
        e[f"contrast_power_crax_womega_at_0_vs_{r}"] = dict(D_ref=D_REF, power=pw, D_ref_at_80pct=interp_cross(D_REF, pw))
    DET_SW[q] = e
    log("power", q, {sh: v["D_at_80pct"] for sh, v in e["crax_womega_isotropy_test_power"].items()},
        {k: v["D_ref_at_80pct"] for k, v in e.items() if isinstance(v, dict) and "D_ref_at_80pct" in v})
OUTJ["detectability_strength_work"] = DET_SW
write_json(RESULTS / "direction_dependence.json", OUTJ)

# ------------------------------------------------------------------ digest
for q in ANALYSES:
    for tag, R in ANALYSES[q].items():
        line = " | ".join(f"{d} D {R[d]['D']:.3f} [{R[d]['ci95'][0]:.3f},{R[d]['ci95'][1]:.3f}] ub {R[d]['ub95_one_sided']:.3f} piso {R[d]['p_isotropy']:.3g}"
                          if R[d]["ci95"] else f"{d} D {R[d]['D']:.3f} (empty CI)" for d in ROSES)
        print(f"{q:10s} {tag:40s} {line}")
        for r in REFS:
            c = R[f"crax_womega_vs_{r}"]; sz = c.get("supZ", {})
            print(f"{'':51s} WΩ vs {r}: Δ {c['delta_hat']:.4f} {c['delta_ci95']} ratio {c.get('ratio_hat')} {c.get('ratio_ci95')} "
                  f"p_cb {c['p_one_sided']:.3g} p_supZ {sz.get('p_supZ')} Z {sz.get('Z')} pBB {c.get('p_one_sided_berger_boos')}")
print(f"wrote {RESULTS / 'direction_dependence.json'}")
log("done")
