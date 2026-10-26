"""Readers and drawing helpers of the printed-test SI figures (S18-S21).

Inputs: experiments/printed/results/ (values.csv, statistics.json, gauge_strain_curves.npz: outputs of the printed
pipeline), data/printed/tests.csv (replicate numbers), data/printed/simulated_dogbones.csv and
data/printed/predictions/simulated_dogbone_curves.npz (finite-dogbone simulations in the printed-resin regime).
Designs are handled by their design keys; the two solid references are solid_vertical and solid_flat.
"""
import csv
import json

import numpy as np

import style as st

L_GRIP, A0, RHO = 115.0, 41.6, 1.195          # free length (mm), gross gauge section (mm2), resin density
INK, MUTE, SOFT = st.INK, st.MUTE, st.SOFT
LATTICES = ("crax_womega", "crax_wu", "squashed_honeycomb", "regular_hexagon", "running_bond", "crax_mwomega")
PCOL = {d: st.color(d) for d in LATTICES}
PCOL["solid_vertical"] = st.color("solid_vertical")
PCOL["solid_flat"] = st.mix(st.color("solid_vertical"), "#000000", 0.5)    # printing variant of the solid reference
PNAME = {d: st.label(d) for d in LATTICES}
PNAME.update(solid_vertical="solid, vertical", solid_flat="solid, flat")
SI_RC = {"lines.solid_capstyle": "butt", "legend.frameon": False}


def _read(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


STATS = json.loads((st.PRINTED / "statistics.json").read_text())
P = STATS["primary"]
CURVES = np.load(st.PRINTED / "gauge_strain_curves.npz")


def read_tests():
    rep = {r["test"]: int(r["replicate"]) for r in _read(st.DATA / "printed" / "tests.csv")}
    out = []
    for r in _read(st.PRINTED / "values.csv"):
        for k in ("peak_N", "sigma_MPa", "spec_sigma", "spec_W", "k_20_60", "k_50_300", "W_fail_mJ", "eps_fail_pct",
                  "phi_solid", "d_start", "E_app_MPa"):
            r[k] = float(r[k]) if r.get(k) not in ("", None) else None
        r["angle"] = int(r["raster_angle"]) if r["raster_angle"] not in ("", None) else None
        lattice = r["design"] not in ("solid_vertical", "solid_flat")
        r["phi"] = (r["angle"] - 90) % 180 if lattice and r["angle"] is not None else None
        for k in ("use_peak", "use_work"):
            r[k] = r[k] == "True"
        r["two_load"] = r["reloaded_after_slip"] == "True"
        r["rep"] = rep.get(r["test"], 0)
        out.append(r)
    return out


TESTS = read_tests()


def ptxt(p):
    if p < 1e-6:
        return "p < 10$^{-6}$"
    if p < 0.001:
        m, e = f"{p:.0e}".split("e")
        return f"p {m}×10$^{{{int(e)}}}$"
    return f"p {p:.3f}" if p < 0.01 else f"p {p:.2f}"


def phi_red(d, phi):
    if d == "squashed_honeycomb":
        return min(phi, 180 - phi)
    if d == "regular_hexagon":
        return min(phi % 60, 60 - phi % 60)
    return phi


def phi_lab(d, phi):
    r = phi_red(d, phi)
    return f"{phi}°" if r == phi else f"{phi}° $\\!\\equiv\\!$ {r}°"


def curve(test):
    a = CURVES[test]
    return a[:, 1] - a[0, 1], a[:, 2]


def trim(u, F):
    """cut the record one sample after the failure point (first sample after the last post-peak F >= 0.10 P)"""
    P_ = F.max()
    ip = int(np.argmax(F))
    below = F < 0.10 * P_
    tail_ok = np.flip(np.cumprod(np.flip(below[ip:]).astype(int))).astype(bool)
    idx = np.flatnonzero(tail_ok)
    end = ip + int(idx[0]) + 1 if idx.size else len(F)
    return u[:min(end + 1, len(u))], F[:min(end + 1, len(F))]


def profile(m, d):
    """direction profile of design code d: raw, day-adjusted, direction effect given the test day"""
    return P["profiles"][m][d]


def sim_curves(d, L):
    """finite-dogbone simulations of design code d at raster angle L (2 seeds x 2 realizations): (u, |R|, peak,
    displacement at peak)"""
    rows = {(r["design"], int(r["raster_angle"]), int(r["seed"]), int(r["sample"])): r
            for r in _read(st.DATA / "printed" / "simulated_dogbones.csv")}
    z = np.load(st.DATA / "printed" / "predictions" / "simulated_dogbone_curves.npz")
    name = d
    out = []
    for s in (424242, 424243):
        keys = sorted(k for k in z.files if k.startswith(f"{name}__label{L:03d}_s{s}__"))
        for k in keys:
            smp = int(k.split("__")[-1])
            r = rows[(d, L, s, smp)]
            c = z[k]
            out.append((c[0], np.abs(c[1]), float(r["peak_load"]), float(r["displacement_at_peak"])))
    return out


def peak_marker(ax, x, y, col, t, ms=2.8, z=6):
    if t is not None and t["two_load"]:
        ax.plot(x, y, "o", ms=ms + 0.9, mfc="white", mec=col, mew=0.9, zorder=z)
    else:
        ax.plot(x, y, "o", ms=ms, mfc=col, mec="white", mew=0.3, zorder=z)


def rep_scatter(ax, x, y, col, t, s=11, z=4, alpha=1.0, marker="o", notused=False, clip=True):
    kw = dict(marker=marker, clip_on=clip)
    if notused:
        ax.scatter(x, y, s=s * 0.95, facecolor="white", edgecolor=MUTE, lw=0.6, zorder=z - 1 if z < 7 else z, **kw)
    elif t["two_load"]:
        ax.scatter(x, y, s=s * 1.1, facecolor="white", edgecolor=col, lw=0.8, zorder=z, **kw)
    else:
        ax.scatter(x, y, s=s, color=col, edgecolor="white", lw=0.3, zorder=z, alpha=alpha, **kw)
