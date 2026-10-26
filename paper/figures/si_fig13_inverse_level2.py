#!/usr/bin/env python3
"""SI Fig. S13, inverse identification, level 2 (strength f_t and its CoV with unknown disorder fields): optimizer
paths in the (f_t, CoV) plane for the solid cell (a, over the scan of the pool objective) and for CRAX-WΩ (b, with the
softest direction of the final Hessian), and (c) the fit at the estimate in the (peak stress, work) plane.

Data: data/inverse_identification/level2/ (observations, identifications, solid-cell scan); see
inverse_identification.py.
Output: out/si_fig13_inverse_level2.pdf / .png (natural size).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter

import inverse_identification as II
import style as st

NAME = "si_fig13_inverse_level2"
KEY = II.K                                         # role-only legend keys: black


def draw():
    C_W = II.L2RUN["W"][3]
    Wf, Hf = 7.0, 3.15
    fig = plt.figure(figsize=(Wf, Hf))
    ft, cv, J = II.scan_level2()
    yb, hp, wp = 0.40, 1.85, 1.80
    xa = 0.55
    a = II.axin(fig, xa, yb, wp, hp)
    cax = II.axin(fig, xa + wp + 0.06, yb + 0.25, 0.07, hp - 0.5)
    II.plane(a, "S", scan=(ft, cv, J), cax=cax)
    a.set_ylabel("coefficient of variation", labelpad=1)
    xb = xa + wp + 0.72
    b = II.axin(fig, xb, yb, wp, hp)
    ib = II.plane(b, "W")
    b.yaxis.set_major_formatter(FixedFormatter([""] * 6))
    v = ib["v_soft"]
    R = II.jload(II.DI / II.L2RUN["W"][0] / "result.json")
    zE = np.log([R["estimate"]["params"]["ft"], R["estimate"]["params"]["cov"]])
    pt = np.exp(zE + 0.05 * v)
    b.annotate(f"softest direction of the\nfinal FD Hessian (eigenvalue {ib['lam'][0]:.1f})", xy=tuple(pt),
               xytext=(0.258, 0.395), fontsize=II.SMALL, color=C_W, va="center",
               arrowprops=dict(arrowstyle="-", color=C_W, lw=0.5, shrinkA=1, shrinkB=2))
    hd = [Line2D([], [], ls="none", marker="s", ms=4.2, mfc="white", mec=KEY, mew=0.9, label="start"),
          Line2D([], [], color=KEY, lw=0.8, label="Adam"),
          Line2D([], [], ls="none", marker="o", ms=5.0, mfc="white", mec=KEY, mew=1.0, label="Polyak mean"),
          Line2D([], [], color=KEY, lw=1.1, marker="o", ms=2.6, mew=0, label="Newton polish"),
          Line2D([], [], ls="none", marker="*", ms=8, color=KEY, label="estimate"),
          Line2D([], [], ls="none", marker="P", ms=5.5, color=II.K, label="truth")]
    fig.legend(handles=hd, loc="lower left", bbox_to_anchor=(0.40 / Wf, (yb + hp + 0.24) / Hf), ncol=3,
               frameon=False, fontsize=II.BODY, handlelength=1.4, columnspacing=0.8, handletextpad=0.3,
               borderaxespad=0)
    II.plabel(fig, 0.0, Hf - 0.02, "a")
    II.plabel(fig, xb - 0.30, Hf - 0.02, "b")
    xc = xb + wp + 0.62
    wc = Wf - xc - 0.06
    hc = (hp - 0.36) / 2
    c1 = II.axin(fig, xc, yb + hc + 0.36, wc, hc)
    c2 = II.axin(fig, xc, yb, wc, hc)
    II.fitscatter2(c1, "S")
    II.fitscatter2(c2, "W")
    II.logticks(c1, "x", [0.22, 0.26, 0.30, 0.34])
    II.logticks(c1, "y", [5e-4, 7e-4, 1e-3], ["0.5", "0.7", "1"])
    II.logticks(c2, "x", [0.03, 0.04, 0.05, 0.06])
    II.logticks(c2, "y", [1e-4, 2e-4, 4e-4], ["0.1", "0.2", "0.4"])
    c2.set_xlabel(r"peak stress $\sigma_p$", labelpad=1)
    fig.text((xc - 0.40) / Wf, (yb + hp / 2) / Hf, "work $W$ (10$^{-3}$)", rotation=90, ha="center", va="center",
             fontsize=II.BODY, color=II.K)
    hc_ = [Line2D([], [], ls="none", marker="o", ms=3.4, mfc="none", mec=II.C_OBS, mew=0.6, label="observed"),
           Line2D([], [], ls="none", marker="o", ms=3.2, color=KEY, mew=0, label=r"fresh at $\hat{\theta}$"),
           Line2D([], [], ls="none", marker="x", ms=3.4, color=II.C_START, mew=0.8,
                  label=r"start (P $\leq$ 10$^{-4}$)")]
    fig.legend(handles=hc_, loc="lower left", bbox_to_anchor=((xc - 0.42) / Wf, (yb + hp + 0.20) / Hf), ncol=1,
               frameon=False, fontsize=II.BODY, handletextpad=0.1, borderaxespad=0, labelspacing=0.2)
    II.plabel(fig, xc - 0.62, Hf - 0.02, "c")
    return fig


def main():
    st.render(draw, NAME, None, 1.0, tight=False, extra=II.RC)


if __name__ == "__main__":
    main()
