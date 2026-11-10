#!/usr/bin/env python3
"""SI Fig. S4, gradient check at five design states: the slope of the batch work along each probe direction computed
with the exact adjoint (navy) and with the optimization (straight-through) gradient (grey), against the slope from
central finite differences (median over the three steps); shape = design state of SI Table S10, filled = along one of
the two gradients, open = a random direction, cross = wrong sign; grey line = equality. (Until 2026-11-09 this was
the inset of Fig. 1d.)

Data: data/gradient_checks/exact_adjoint/S1.json ... S5.json ("fd" rows: probe direction, step, finite-difference
slope, and the two gradients projected on the direction).
Output: out/si_fig04_gradient_check.pdf / .png.
"""
import json

import numpy as np
from matplotlib.lines import Line2D

import style as st

NAME = "si_fig04_gradient_check"
RC = {"xtick.major.pad": 2.0, "ytick.major.pad": 2.0}
TXT, NAVY, GREY_M = st.TEXT, st.NAVY, st.GREY_M
B8 = st.BODY

# design states of the gradient check (SI Table S10) -> marker and key label
STATE_MARK = {"S1": ("o", "S1, CRAX-WU-LV, x"), "S2": ("s", "S2, CRAX-WΩ, x"), "S3": ("D", "S3, CRAX-WΩ, y"),
              "S4": ("^", "S4, non-binary stand-in"), "S5": ("v", "S5, early stand-in")}


def slope_rows():
    """(state, probe direction, finite-difference slope, exact-adjoint slope, straight-through slope) per state and
    probe direction: the median central difference over the three steps and the two gradients projected on the
    direction"""
    out = []
    for s in STATE_MARK:
        by = {}
        for r in json.loads((st.DATA / "gradient_checks" / "exact_adjoint" / f"{s}.json").read_text())["fd"]:
            by.setdefault(r["direction"], []).append(r)
        for direction, rows in by.items():
            v = sorted(r["fd_exact_forward"] for r in rows)
            out.append((s, direction, v[len(v) // 2], rows[0]["pred_exact_grad"],
                        rows[0]["pred_straight_through_grad"]))
    return out


def mark(fig, x, y, marker, **kw):
    """one legend marker at (x, y) inches of the figure"""
    W, H = fig.get_size_inches()
    fig.add_artist(Line2D([x / W], [y / H], marker=marker, ls="none", **kw))


def draw():
    FW, FH = 4.6, 2.35
    fig = st.new_fig(FW, FH)
    iw = 1.95
    ix, iy = 0.42, 0.33
    a = st.ax_in(fig, ix, iy, iw, iw)
    lo, hi = 1e-7, 4e-3
    a.plot([lo, hi], [lo, hi], color="#bbbbbb", lw=0.7, zorder=1)
    rows = slope_rows()
    for state, direction, fd, p_ex, p_st in rows:
        mk = STATE_MARK[state][0]
        for p, col in ((p_ex, NAVY), (p_st, GREY_M)):
            x_, y_ = abs(fd), float(np.clip(abs(p), lo * 1.1, hi))
            if direction == "random":
                a.plot(x_, y_, mk, ms=4.5, mfc="white", mec=col, mew=0.9, zorder=3)
            else:
                a.plot(x_, y_, mk, ms=4.5, color=col, mec="white", mew=0.4, zorder=3)
            if np.sign(p) != np.sign(fd):
                a.plot(x_, y_, "x", ms=8, mew=0.7, color=TXT, zorder=2)      # behind: arms stick out of the marker
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_xticks([1e-6, 1e-5, 1e-4, 1e-3])
    a.set_yticks([1e-6, 1e-5, 1e-4, 1e-3])
    a.minorticks_off()
    a.tick_params(labelsize=B8, length=2.5, pad=1.5)
    a.set_xlabel("slope from central finite differences", fontsize=B8, labelpad=2)
    a.set_ylabel("computed slope", fontsize=B8, labelpad=2)
    kx = ix + iw + 0.28
    st.text_in(fig, kx, FH - 0.05, "gradient", fontsize=B8, va="top", fontweight="bold")
    for k, (kw, lab) in enumerate(((dict(marker="o", color=NAVY, mec="white", mew=0.4), "exact adjoint"),
                                   (dict(marker="o", color=GREY_M, mec="white", mew=0.4),
                                    "optimization (straight-through)"),
                                   (dict(marker="o", mfc="white", mec=TXT, mew=0.9), "open: random direction"),
                                   (dict(marker="x", color=TXT, mew=0.7, ms=7), "wrong sign"))):
        y = FH - 0.30 - 0.16 * k
        mark(fig, kx + 0.05, y, **{"ms": 4.5, **kw})
        st.text_in(fig, kx + 0.15, y, lab, fontsize=B8, va="center")
    st.text_in(fig, kx, FH - 1.05, "design state (Table S10)", fontsize=B8, va="top", fontweight="bold")
    for k, (mk, lab) in enumerate(STATE_MARK.values()):
        y = FH - 1.30 - 0.16 * k
        mark(fig, kx + 0.05, y, marker=mk, ms=4.5, color=TXT, mew=0)
        st.text_in(fig, kx + 0.15, y, lab, fontsize=B8, va="center")
    st.check_bounds(fig, NAME)
    wrong = [(s, d, g) for s, d, fd, pe, ps in rows for g, p in (("exact", pe), ("straight_through", ps))
             if np.sign(p) != np.sign(fd)]
    st.write_numbers(NAME, {"n_probes": len(rows), "wrong_sign": [list(w) for w in wrong]})
    return fig


def main():
    st.apply(RC)
    st.save_figure(draw(), NAME)


if __name__ == "__main__":
    main()
