"""Step 12: direction dependence D over the four printed directions of CRAX-MWΩ (SI Section S18.5 "Four printed
directions", Table S39).

CRAX-MWΩ was printed at phi = 0, 30, 90 and 150 deg only, which give no rose. Here D is computed for every design with
a direction effect over those four directions, equal weights, so that it can be compared with CRAX-MWΩ, and checked
against the full-rose D of step 9 and against the simulated 12-direction roses.

Printed:   the estimator, test-day model and interval inversion of step 9 (09_direction_dependence.py: log y on
           design-direction cells + a common day-2 term over all lattice tests; D2u = m'Am - s^2 tr(A C_dd); 95 %
           interval by inverting the studentised parametric simulation of the refit, 20 000 draws), with the full-rose
           weights replaced by 1/4 on each of the four directions. The honeycomb and the hexagon take an unprinted
           direction from its symmetry-equivalent printed one (honeycomb 30 from 150 by the mirror; hexagon 90 and 150
           from 30), so their weights fall on fewer cells (honeycomb raster 60: 1/2; hexagon raster 0: 3/4). Gauge
           modulus: step 9's primary model fits the three rose designs only; CRAX-MWΩ is added to it here. The full-rose
           D of the three rose designs is recomputed with the same code and checked against step 9.
Simulated: the 12-direction roses of data/directional/rose_rows.csv (l_ch/L = 1.64, 16 paired realizations), D of
           crax.statistics.direction_dependence on all 12 directions and on the four (same bootstrap stream per call).

Input : results/values.csv (step 7), results/direction_dependence.json (step 9, check), data/directional/rose_rows.csv
Output: results/matched_four_directions.json
Runtime a few seconds:
    python 12_matched_four_directions.py
"""
import importlib.util
import json
import math
from collections import OrderedDict

import numpy as np

from common import LATTICES, REPO, RESULTS, fnum, read_csv, truthy, write_json

SEED = 20261027
B = 20000
WOMEGA, MWOMEGA, HC, HEX = "crax_womega", "crax_mwomega", "squashed_honeycomb", "regular_hexagon"
DESIGNS = (WOMEGA, HC, HEX, MWOMEGA)
PHI4 = (0, 30, 90, 150)                      # the printed directions of CRAX-MWΩ
# full-rose weights of step 9, keyed by raster angle
FULL = OrderedDict([(WOMEGA, {a: 1.0 for a in range(0, 180, 15)}), (HC, {0: 1.0, 30: 2.0, 60: 2.0, 90: 1.0}),
                    (HEX, {0: 1.0, 15: 2.0, 30: 1.0})])
QUANT = OrderedDict([("spec_k", "use_peak"), ("spec_sigma", "use_peak"), ("spec_W", "use_work")])
GRID = np.linspace(0.0, 2.0, 8001)

# crax.statistics without importing the crax package (which loads JAX)
_spec = importlib.util.spec_from_file_location("crax_statistics", REPO / "crax" / "statistics.py")
cstats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cstats)


def raster_angle(design, phi):
    """printed raster angle L whose cell carries load direction phi, through the cell's symmetry"""
    if design == HC:
        printed = {90: 0, 120: 30, 150: 60, 0: 90}        # phi = (L - 90) mod 180 of the printed raster angles
        return printed[phi] if phi in printed else printed[180 - phi]
    if design == HEX:
        r = min(phi % 60, 60 - phi % 60)                  # six-fold symmetry and mirror
        return {30: 0, 15: 15, 0: 30}[r]                  # phi = (L - 90) mod 60, reduced
    return (phi + 90) % 180


MATCHED = OrderedDict()
for d in DESIGNS:
    w = {}
    for p in PHI4:
        a = raster_angle(d, p)
        w[a] = w.get(a, 0.0) + 0.25
    MATCHED[d] = w

T = []
for r in read_csv(RESULTS / "values.csv"):
    if r["design"] not in LATTICES:
        continue
    k, rho_bar = fnum(r["k_20_60"]), float(r["phi_solid"])
    T.append(dict(design=r["design"], angle=int(r["raster_angle"]), day=r["day"], use_peak=truthy(r["use_peak"]),
                  use_work=truthy(r["use_work"]), spec_sigma=float(r["spec_sigma"]), spec_W=float(r["spec_W"]),
                  spec_k=(k / rho_bar if k else None)))


def fit(q, sel, designs):
    """OLS of log y on design-direction cells plus a common day-2 term (step 9, day='common')"""
    ts = [t for t in T if t[sel] and t[q] is not None and t["design"] in designs]
    cells = sorted({(t["design"], t["angle"]) for t in ts}, key=lambda c: (LATTICES.index(c[0]), c[1]))
    y = np.log([t[q] for t in ts])
    X = np.column_stack([[(t["design"], t["angle"]) == c for t in ts] for c in cells]
                        + [[t["day"] == "D2" for t in ts]]).astype(float)
    C = np.linalg.inv(X.T @ X)
    b = C @ (X.T @ y)
    e = y - X @ b
    nu = len(y) - X.shape[1]
    return dict(ts=ts, cells=cells, b=b, C=C, nu=nu, s=math.sqrt(float(e @ e) / nu))


def d_with_interval(M, design, weights, rng):
    """D and its 95 % interval (step 9's invert_single for one design, draws from N(0, C_dd) and chi2_nu / nu)"""
    angles = list(weights)
    idx = [M["cells"].index((design, a)) for a in angles]
    w = np.array([weights[a] for a in angles], float)
    w /= w.sum()
    A = np.diag(w) - np.outer(w, w)
    Cdd = M["C"][np.ix_(idx, idx)]
    t = float(np.trace(A @ Cdd))
    m = M["b"][idx]
    dev = m - w @ m
    V = float(w @ dev ** 2)
    s = M["s"]
    D2u = V - s * s * t
    u = dev / math.sqrt(V) if V > 0 else np.zeros_like(dev)
    E = rng.standard_normal((B, len(idx))) @ np.linalg.cholesky(Cdd).T
    G = E @ A
    q0 = np.einsum("ij,ij->i", G, E)
    chi = rng.chisquare(M["nu"], B) / M["nu"]
    g, q, ft = s * (G @ u), s * s * q0, s * s * t
    c = q - chi * (D2u + ft)
    disc = g * g - c
    ok = disc >= 0
    sq = np.sqrt(disc[ok])
    r1, r2 = np.sort(-g[ok] - sq), np.sort(-g[ok] + sq)
    F = (np.searchsorted(r1, GRID, side="right") - np.searchsorted(r2, GRID, side="left")) / B
    acc = (F >= 0.025) & (F <= 0.975)
    return OrderedDict(D=math.sqrt(max(D2u, 0.0)), D2u=D2u,
                       ci95=[float(GRID[acc].min()), float(GRID[acc].max())] if acc.any() else None,
                       raster_angle_weights={str(a): round(weights[a], 4) for a in angles},
                       n_per_raster_angle={str(a): sum(1 for tt in M["ts"] if tt["design"] == design and tt["angle"] == a)
                                           for a in angles})


published = json.load(open(RESULTS / "direction_dependence.json"))["primary_summary"]
rng = np.random.default_rng(SEED)
printed = OrderedDict()
for q, sel in QUANT.items():
    full_designs = list(FULL) if q == "spec_k" else LATTICES
    matched_designs = list(FULL) + [MWOMEGA] if q == "spec_k" else LATTICES
    Mf, Mm = fit(q, sel, full_designs), fit(q, sel, matched_designs)
    rows = OrderedDict()
    for d in DESIGNS:
        row = OrderedDict()
        if d in FULL:
            row["full_rose"] = d_with_interval(Mf, d, FULL[d], rng)
            assert abs(row["full_rose"]["D"] - published[q][d]["D"]) < 1e-5, (q, d)   # = step 9
        row["four_directions"] = d_with_interval(Mm, d, MATCHED[d], rng)
        rows[d] = row
    printed[q] = rows

rose_rows = read_csv(REPO / "data" / "directional" / "rose_rows.csv")
simulated = OrderedDict()
for col in ("peak_load", "work"):
    rows = OrderedDict()
    for d in DESIGNS:
        Y = np.zeros((12, 16))
        for r in rose_rows:
            if r["design"] == d:                       # realization = 4 x (seed - 424242) + sample
                Y[int(r["angle_deg"]) // 15, 4 * (int(r["seed"]) - 424242) + int(r["sample"])] = float(r[col])
        assert (Y > 0).all(), d
        sel = [p // 15 for p in PHI4]
        r12 = cstats.direction_dependence(Y, rng=np.random.default_rng(20261012))
        r4 = cstats.direction_dependence(Y[sel], rng=np.random.default_rng(20261012))
        rows[d] = OrderedDict(D_12=r12["D"], D_12_ci95=r12["D_ci95"], D_4=r4["D"], D_4_ci95=r4["D_ci95"])
    simulated[col] = rows

out = OrderedDict(
    provenance=dict(script="12_matched_four_directions.py", seed=SEED, draws=B,
                    inputs=["results/values.csv", "results/direction_dependence.json (check)",
                            "data/directional/rose_rows.csv"]),
    directions_phi_deg=list(PHI4),
    weights_raster_angle={d: {str(a): v for a, v in w.items()} for d, w in MATCHED.items()},
    models=dict(spec_sigma="all-lattice day-adjusted (step 9 primary)", spec_W="all-lattice day-adjusted (step 9 primary)",
                spec_k="day-adjusted, the three rose designs plus CRAX-MWΩ (step 9 primary: rose designs only)"),
    printed=printed, simulated_l_ch_1p64=simulated)
write_json(RESULTS / "matched_four_directions.json", out)

for q, rows in printed.items():
    print(q)
    for d, row in rows.items():
        f, m4 = row.get("full_rose"), row["four_directions"]
        print(f"  {d:20s} four {m4['D']:.3f} {m4['ci95']}" + (f"   full {f['D']:.3f} {f['ci95']}" if f else ""))
for col, rows in simulated.items():
    print("simulated", col)
    for d, r in rows.items():
        print(f"  {d:20s} D4 {r['D_4']:.3f} {r['D_4_ci95']}   D12 {r['D_12']:.3f} {r['D_12_ci95']}")
