#!/usr/bin/env python3
"""Crack paths of the virtual compact-tension specimens: main-text Fig. 5g, SI Fig. S11c and SI Section S10.3
(Fig. S9d).

Produces, per simulation, the main crack traced on the last stored damage frame (and the crack extension at the frame
of peak load), and per design and regime: the mean absolute deflection |theta| of the crack from the notch plane, its
dependence on the load direction (one-way ANOVA and Kruskal-Wallis over the six directions, 4 realizations each), the
tortuosity, branching, the strut-fabric anisotropy A and axis alpha of the lattice in the ligament, the fit
theta = k alpha, and the Spearman correlation between mean |theta| and A across designs.

Method (as in the original analysis): element damage = max (connectivity) and mean of its four nodal values; broken
material = solid (rho > 0.5) with element damage above 0.9 inside the lattice region; the crack network is the
8-connected component of pores + broken material + seeded crack that contains the seed, extended by broken clusters
reachable across at most 8 effective intact pixels (cost 1 - d per pixel); the main crack is the penalized geodesic
(cost 1 in the open set, 1 + 30 (1 - d) through intact solid; ``skimage.graph.MCP_Geometric``) from the seed to the
back face if the specimen separated, else to the farthest broken point, simplified by Douglas-Peucker (2 px); theta =
total-least-squares direction of the path; tortuosity tau_x = path length / x-extent; branches = broken network
material more than 0.5 cell from the main path reaching 1 cell; fabric = structure tensor of the smoothed solid field
in the ligament window x 8.9-14.4, y 3.0-11.0 cells.

Inputs: ``--fields`` = the ``fields/`` folder of ``compact_tension.py`` (damage frames every 4th load step), or, for the
statistics only, ``--rows`` = per-simulation metrics (default ``data/cracked_specimens/compact_tension_crack_paths.csv``,
traced from the paper's runs; the raw damage frames are in the Zenodo bundle ``compact_tension_fields``). Outputs
(``reproduce/results/crack_paths/``): ``crack_paths.csv``, ``crack_paths.npz`` (main paths in cells), ``summary.json``,
``tables.md``. Cost: about 10 s per simulation on a CPU (312 simulations: about an hour); statistics: seconds.
Needs scikit-image (``pip install -e .[experiments]``) for the tracing.

Examples::

    python reproduce/crack_paths.py                                              # statistics of the paper's traces
    python reproduce/crack_paths.py --fields reproduce/results/compact_tension/fields
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy import stats as ss

import common
import crax  # noqa: E402  (importable once common has set the path)

LABELS = (0, 30, 60, 90, 120, 150)
ORDER = ("crax_womega", "crax_mwomega", "crax_wu", "crax_wu_lv", "squashed_honeycomb", "regular_hexagon",
         "running_bond")
THR, BRIDGE, PEN, GROUP_PX = 0.9, 8.0, 30.0, 3
BAND, BRANCH_MIN, BRANCH_CORE, SEC_MIN_PX, INIT_R = 0.25, 1.0, 0.5, 30, 2.0
LIGAMENT_WINDOW = (8.9, 14.4, 3.0, 11.0)
#: Regime labels: production (l_ch/L = 1.64) and printed (l_ch/L = 0.103). The recorded runs used micro / macro
#: (folders finite_ct_micro / finite_ct_macro of the Zenodo bundle compact_tension_fields); they are read as well.
REGIME = {"production": "production", "printed": "printed", "micro": "production", "macro": "printed",
          "finite_ct_micro": "production", "finite_ct_macro": "printed"}


def phi_of(label):
    return (label + 90) % 180


def wrap90(a):
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


def fabric(rho, h, win=LIGAMENT_WINDOW):
    """Strut-fabric axis alpha (deg from the notch plane) and anisotropy A of the solid field in the ligament."""
    x0, x1, y0, y1 = win
    R = rho[int(round(y0 / h)):int(round(y1 / h)), int(round(x0 / h)):int(round(x1 / h))].astype(np.float32)
    gy, gx = np.gradient(ndi.gaussian_filter(R, 1.5))
    J = np.array([[np.mean(gx * gx), np.mean(gx * gy)], [np.mean(gx * gy), np.mean(gy * gy)]])
    w, v = np.linalg.eigh(J)
    n = v[:, 1]
    return round(wrap90(math.degrees(math.atan2(n[1], n[0])) + 90.0), 1), round(float((w[1] - w[0]) / (w[1] + w[0])), 3)


class Geometry:
    def __init__(self, g: dict, crack_x_from: float, crack_x_to: float, crack_y: float, h: float):
        self.h = h
        self.L, self.H = g["length"], g["height"]
        self.frame, self.notch_tip, self.yc = g["frame_to_x"], g["notch_tip_x"], g["crack_plane_y"]
        self.hole_x, self.hole_y, self.hole_r = g["hole_x"], g["hole_y"], g["hole_radius"]
        self.cx0, self.cx1, self.cy = crack_x_from, crack_x_to, crack_y
        self.notch_w = g["notch_width"]
        self.P0 = (self.cx1, self.cy)

    def masks(self, nelx, nely):
        h = self.h
        X, Y = np.meshgrid((np.arange(nelx) + 0.5) * h, (np.arange(nely) + 0.5) * h)
        hw = self.notch_w / 2
        Lv = hw / math.tan(math.radians(30))
        notch = (((X <= self.notch_tip - Lv) & (np.abs(Y - self.yc) <= hw))
                 | ((X > self.notch_tip - Lv) & (X <= self.notch_tip)
                    & (np.abs(Y - self.yc) <= (self.notch_tip - X) * math.tan(math.radians(30)))))
        holes = np.zeros_like(notch)
        for hy in self.hole_y:
            holes |= (X - self.hole_x) ** 2 + (Y - hy) ** 2 <= self.hole_r ** 2
        inside = (X < self.L) & (Y < self.H)
        region = inside & (X >= self.frame) & ~notch & ~holes
        jn = int(round(self.cy / h))
        i0, i1 = int(round(self.cx0 / h)), int(round(self.cx1 / h))
        seed = np.zeros_like(notch)
        seed[jn - 1:jn + 1, max(i0 - 1, 0):i1 + 1] = True
        back = inside & (X >= self.L - 2.5 * h)
        side = inside & ((Y <= 2.5 * h) | (Y >= self.H - 2.5 * h)) & (X >= self.frame)
        return X, Y, region, seed, back, side, inside


def node_to_elem(Dn, nelx, nely):
    D = Dn.astype(np.float32).reshape(nelx + 1, nely + 1).T
    q = (D[:-1, :-1], D[1:, :-1], D[:-1, 1:], D[1:, 1:])
    return np.maximum(np.maximum(q[0], q[1]), np.maximum(q[2], q[3])), 0.25 * (q[0] + q[1] + q[2] + q[3])


def tls_angle(pts, p0=None):
    if len(pts) < 3:
        return float("nan"), float("nan")
    c = pts.mean(axis=0) if p0 is None else np.asarray(p0, float)
    d = pts - c
    w, v = np.linalg.eigh(d.T @ d)
    e = v[:, -1]
    if e[0] < 0:
        e = -e
    return math.degrees(math.atan2(e[1], e[0])), c


def resample(poly, ds):
    seg = np.hypot(*np.diff(poly, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return poly[:1]
    t = np.arange(0, s[-1] + 1e-9, ds)
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)


def analyse(Dmax, Dmean, solid, G, M, full=True):
    """Crack metrics of one damage frame."""
    from skimage.graph import MCP_Geometric
    from skimage.measure import approximate_polygon
    X, Y, region, seed, back, side, inside = M
    h = G.h
    cols = np.nonzero(region.any(axis=0))[0]
    c0, c1 = cols.min(), cols.max() + 1
    sl = (slice(None), slice(c0, c1))
    reg, sd, bk, sdf = region[sl], seed[sl], back[sl], side[sl]
    sol, dmx, dmn = solid[sl], Dmax[sl], Dmean[sl]
    Xc = X[sl]
    broken = sol & (dmx > THR) & reg
    openm = (~sol & reg) | broken | sd
    s8 = np.ones((3, 3), bool)
    olab, _ = ndi.label(openm, structure=s8)
    ids = np.unique(olab[sd])
    ids = ids[ids > 0]
    strict = np.isin(olab, ids)
    blab, nbl = ndi.label(broken, structure=s8)
    cint = np.where(openm, 1e-3, np.where(sol & reg, np.maximum(1.0 - dmx, 0.05), np.inf))
    net = strict.copy()
    if nbl:
        bl_ids = np.arange(1, nbl + 1)
        for _ in range(1, 40):
            in_net = np.asarray(ndi.maximum(net, blab, index=bl_ids)) > 0
            if in_net.all():
                break
            mcp = MCP_Geometric(cint, fully_connected=True)
            nr, nc = np.nonzero(net)
            cum, _ = mcp.find_costs(list(zip(nr, nc)))
            gap = np.asarray(ndi.minimum(np.where(np.isfinite(cum), cum, 1e9), blab, index=bl_ids))
            add = bl_ids[(~in_net) & (gap <= BRIDGE)]
            if add.size == 0:
                break
            oid = np.unique(olab[np.isin(blab, add)])
            net |= np.isin(olab, oid[oid > 0])
    sep = "back" if (net & bk).any() else ("side" if (net & sdf).any() else "none")
    cmain = np.where(openm, 1.0, np.where(sol & reg, 1.0 + PEN * np.maximum(1.0 - dmx, 0.0), np.inf))
    mcp = MCP_Geometric(cmain, fully_connected=True)
    sr, sc = np.nonzero(sd)
    cum, _ = mcp.find_costs(list(zip(sr, sc)))
    P0 = np.array(G.P0)
    if sep != "none":
        cand = net & (bk if sep == "back" else sdf)
        cc = np.where(cand & np.isfinite(cum), cum, np.nan)
        k = np.nanargmin(cc) if np.isfinite(cc).any() else None
    else:
        cand = net & broken & ~sd & (Xc > P0[0])
        dd = np.where(cand, np.hypot(Xc - P0[0], (np.arange(cand.shape[0])[:, None] + 0.5) * h - P0[1]), np.nan)
        k = np.nanargmax(dd) if np.isfinite(dd).any() else None
    if k is None:
        path = np.array([[int(round(G.cy / h)) - 1, int(round(G.cx1 / h)) - c0]], float)
    else:
        path = np.array(mcp.traceback(np.unravel_index(k, cum.shape)), float)
    pr, pcl = path[:, 0].astype(int), path[:, 1].astype(int)
    pc = pcl + c0
    pxy = np.stack([(pc + 0.5) * h, (pr + 0.5) * h], 1)
    poly = approximate_polygon(np.stack([pc, pr], 1).astype(float), tolerance=2.0)
    poly = np.stack([(poly[:, 0] + 0.5) * h, (poly[:, 1] + 0.5) * h], 1)
    Lp = float(np.hypot(*np.diff(poly, axis=0).T).sum()) if len(poly) > 1 else 0.0
    tip, start = pxy[-1], pxy[0]
    chord = float(np.hypot(*(tip - P0)))
    dx = float(tip[0] - start[0])
    out = dict(separated=sep, tip_x=round(float(tip[0]), 3), tip_y=round(float(tip[1]), 3), da=round(chord, 3),
               da_x=round(float(tip[0] - P0[0]), 3), path_len=round(Lp, 3))
    if not full:
        return out, poly
    pts = resample(poly, 0.02)
    out["theta_fit"] = round(tls_angle(pts)[0], 2) if chord > 0.3 else float("nan")
    out["tau_x"] = round(Lp / dx, 4) if dx > 0.3 else float("nan")
    out["tau_chord"] = round(Lp / float(np.hypot(*(tip - start))), 4) if chord > 0.3 else float("nan")
    pm = np.zeros_like(reg)
    pm[pr, pcl] = True
    dist = ndi.distance_transform_edt(~pm) * h
    nb_px = net & broken
    far = nb_px & (dist > BRANCH_CORE)
    glab, ng = ndi.label(ndi.binary_dilation(far, structure=s8, iterations=GROUP_PX) & (dist > BRANCH_CORE - GROUP_PX * h),
                         structure=s8)
    if ng:
        gmax = np.asarray(ndi.maximum(np.where(far, dist, 0.0), glab, index=np.arange(1, ng + 1)))
        out["n_branches"] = int((gmax >= BRANCH_MIN).sum())
    else:
        out["n_branches"] = 0
    lig = sol & reg
    dmg = lig & (dmn > 0.5)
    out["diffuse_area_frac"] = round(float((dmg & (dist > BAND)).sum()) / max(int(dmg.sum()), 1), 4)
    return out, poly


def trace(fields: Path, out: Path) -> list:
    rows, paths = [], {}
    files = sorted(fields.glob("*/*_L*/*_history.npz"))
    common.log(f"{len(files)} damage histories in {fields}")
    masks = {}
    for f in files:
        regime = REGIME[f.parent.parent.name]
        key, lab = re.match(r"(.+)_L(\d+)$", f.parent.name).groups()
        seed, i = (int(v) for v in re.match(r".+__(\d+)__(\d+)_history\.npz$", f.name).groups())
        z = np.load(f)
        nelx, nely, ev = int(z["nelx"]), int(z["nely"]), int(z["every"])
        G = Geometry(json.loads(str(z["geometry"])), float(z["crack_x_from"]), float(z["crack_x_to"]),
                     float(z["crack_y"]), float(z["h"]))
        if (nelx, nely) not in masks:
            masks[(nelx, nely)] = G.masks(nelx, nely)
        M = masks[(nelx, nely)]
        Dh, R = z["damage_history"], z["reactions"]
        rho = z["rho"].astype(np.float32)
        solid = rho > 0.5
        kpk = int(np.argmax(R))
        fpk = min(kpk // ev, Dh.shape[0] - 1)
        met, poly = analyse(*node_to_elem(Dh[-1], nelx, nely), solid, G, M)
        metp, _ = analyse(*node_to_elem(Dh[fpk], nelx, nely), solid, G, M, full=False)
        alpha, A = fabric(rho, G.h)
        row = dict(regime=regime, key=key, label=int(lab), phi=phi_of(int(lab)), seed=seed, sample=i,
                   step_peak=kpk, **met, peak_da=metp["da"], peak_da_x=metp["da_x"], alpha_fabric=alpha, A_fabric=A)
        rows.append(row)
        paths[f"{regime}/{key}/{int(lab):03d}/{i}"] = poly.astype(np.float32)
        common.log(f"{regime} {key} L {lab} #{i}: separated {met['separated']}, theta {met['theta_fit']:+.1f}, "
                   f"tau_x {met['tau_x']:.3f}, branches {met['n_branches']}, peak da {metp['da']:.2f}")
    if rows:
        with open(out / "crack_paths.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(out / "crack_paths.npz", **paths)
    return rows


def read_rows(path: Path) -> list:
    rows = []
    for r in common.read_rows(path):
        d = dict(r)
        d["regime"] = REGIME[r["regime"]]
        d["key"] = r.get("key") or r["design"]
        for k in ("label", "seed", "sample", "n_branches"):
            d[k] = int(float(r[k]))
        for k in ("theta_fit", "tau_x", "peak_da", "alpha_fabric", "A_fabric", "diffuse_area_frac"):
            d[k] = float(r[k]) if r.get(k, "") not in ("", "nan") else float("nan")
        rows.append(d)
    return rows


def statistics(rows: list) -> dict:
    out = {"per_design": {}, "phi_dependence": {}, "fabric_fit": {}, "anisotropy_vs_deflection": {}}
    for reg in ("production", "printed"):
        for key in ORDER:
            rr = [r for r in rows if r["regime"] == reg and r["key"] == key]
            if not rr:
                continue
            th = np.array([r["theta_fit"] for r in rr])
            out["per_design"][f"{reg}/{key}"] = dict(
                name=common.paper_name(key), n=len(rr), mean_abs_theta_fit=round(float(np.nanmean(np.abs(th))), 2),
                mean_tau_x=round(float(np.nanmean([r["tau_x"] for r in rr])), 4),
                runs_with_branch=int(sum(r["n_branches"] > 0 for r in rr)),
                median_peak_extension=round(float(np.nanmedian([r["peak_da"] for r in rr])), 3))
            res = {}
            for col in ("theta_fit", "abs_theta_fit", "tau_x"):
                g = [[(abs(r["theta_fit"]) if col == "abs_theta_fit" else r[col]) for r in rr if r["label"] == lab]
                     for lab in LABELS]
                g = [[x for x in gg if x == x] for gg in g if gg]
                if len(g) < 2:
                    continue
                F, p = ss.f_oneway(*g)
                res[col] = dict(F=round(float(F), 2), p_anova=float(f"{p:.3g}"),
                                p_kruskal=float(f"{ss.kruskal(*g).pvalue:.3g}"))
            out["phi_dependence"][f"{reg}/{key}"] = res
            al = np.array([r["alpha_fabric"] for r in rr])
            m = (np.abs(al) <= 65) & np.isfinite(th)
            if m.sum() >= 3:
                out["fabric_fit"][f"{reg}/{key}"] = dict(
                    A_fabric=round(float(np.mean([r["A_fabric"] for r in rr])), 3),
                    k=round(float((al[m] @ th[m]) / (al[m] @ al[m])), 3), r=round(float(np.corrcoef(al[m], th[m])[0, 1]), 3),
                    n=int(m.sum()))
        keys = [k for k in ORDER if any(r["regime"] == reg and r["key"] == k for r in rows)]
        if len(keys) >= 3:
            A = [np.mean([r["A_fabric"] for r in rows if r["regime"] == reg and r["key"] == k]) for k in keys]
            T = [np.nanmean([abs(r["theta_fit"]) for r in rows if r["regime"] == reg and r["key"] == k]) for k in keys]
            rs = crax.spearman_exact(A, T)                # exact permutation p (six or seven designs)
            out["anisotropy_vs_deflection"][reg] = dict(designs=keys, A_fabric=[round(float(x), 3) for x in A],
                                                        mean_abs_theta_fit=[round(float(x), 2) for x in T],
                                                        spearman_rho=round(rs["rho"], 3),
                                                        p=float(f"{rs['p']:.3g}"), p_method=rs["method"])
    return out


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--fields", type=Path, default=None, help="fields/ folder of compact_tension.py")
    ap.add_argument("--rows", type=Path, default=None, help="per-simulation crack metrics (statistics only)")
    args = ap.parse_args()
    out = args.out or common.output_dir("crack_paths", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    if args.fields is not None:
        rows = trace(args.fields, out)
    else:
        rows = read_rows(args.rows or common.DATA / "cracked_specimens" / "compact_tension_crack_paths.csv")
    st = statistics(rows)
    common.write_json(out / "summary.json", st)
    lines = ["Regime | design | mean abs theta (deg) | p (theta vs phi, ANOVA) | tau_x | runs with a branch | "
             "median extension at peak (cells) | k (theta = k alpha) | A", "---|---|---|---|---|---|---|---|---"]
    for name, d in st["per_design"].items():
        reg, key = name.split("/")
        p = st["phi_dependence"].get(name, {}).get("theta_fit", {}).get("p_anova", float("nan"))
        ff = st["fabric_fit"].get(name, {})
        lines.append(f"{reg} | {d['name']} | {d['mean_abs_theta_fit']:.1f} | {p:.3g} | {d['mean_tau_x']:.3f} | "
                     f"{d['runs_with_branch']}/{d['n']} | {d['median_peak_extension']:.2f} | {ff.get('k', float('nan'))} | "
                     f"{ff.get('A_fabric', float('nan'))}")
    for reg, a in st["anisotropy_vs_deflection"].items():
        lines.append(f"\n{reg}: Spearman rho(mean |theta|, A) = {a['spearman_rho']} (p = {a['p']})")
    text = "\n".join(lines) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    common.log(f"wrote {out}")


if __name__ == "__main__":
    main()
