"""Readers, the pool objective and drawing helpers of the inverse-identification figures (SI Figs. S13 and S14).

Data: data/inverse_identification/level2/ (observations, identifications and the solid-cell scan of level 2) and
data/inverse_identification/blind/ (observations, the two blind six-parameter runs, identifiability).

The pool objective J = ED_V + OS_WR (energy distance between the standardized model-pool and observed log-features,
V-statistic, plus the squared bias of the expected order statistics of with-replacement samples of size 4) is the one
the identifications minimized; it is re-implemented here (numpy only) to evaluate the stored scan of level 2.
"""
import csv
import json
from functools import lru_cache

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

import style as st

DI = st.DATA / "inverse_identification" / "level2"
DB = st.DATA / "inverse_identification" / "blind"
PN = ["E", "Gc", "ft", "cov", "ell", "rho"]
TRUTH = {"E": 210.0, "Gc": 8e-4, "ft": 0.32, "cov": 0.25, "ell": 0.15, "rho": 0.75}
RUNS3 = {"SSW": ("identification_with_supercell", ["S1", "S2", "W1"]),
         "SW": ("identification_without_supercell", ["S1", "W1"])}
COMBOS = [("S1",), ("S2",), ("W1",), ("S1", "S2"), ("S1", "W1"), ("S1", "S2", "W1")]
BODY, SMALL, TITLE, LETTER, K = st.BODY, st.SMALL, st.TITLE, st.LETTER, st.TEXT
RULE, NAVY, PAPER, MUTE = st.RULE, st.NAVY, st.PAPER, st.MUTE
C_OBS, C_VAL, C_START = K, NAVY, "#b9b4ab"
BAND = "#e9e5de"
PLAB = {"E": "$E$", "Gc": "$G_c$", "ft": "$f_t$", "cov": "CoV", "ell": r"$\ell_c$", "rho": r"$\rho$"}
SNAME = {"S1": "solid", "S2": "solid 2×2", "W1": "CRAX-W$\\Omega$"}
TILES = {"S1": 1, "S2": 2, "W1": 1}
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#c9d3df", NAVY])
RC = {"axes.edgecolor": MUTE, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
      "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.major.pad": 1.8, "ytick.major.pad": 1.8,
      "legend.handletextpad": 0.35, "legend.borderaxespad": 0, "lines.solid_capstyle": "butt",
      "legend.frameon": False}


# ------------------------------------------------------------------ pool objective
EPS_D = 1e-24


@lru_cache(maxsize=128)
def os_weights(n, h):
    """(h, n) weights: E[X_(i:h)] of a size-h with-replacement sample from an n-point empirical distribution equals
    os_weights(n, h)[i-1] @ sort(x)"""
    from scipy.special import betainc
    q = np.arange(int(n) + 1) / int(n)
    return np.stack([np.diff(betainc(i, int(h) - i + 1, q)) for i in range(1, int(h) + 1)])


def _dist(X, Y):
    return np.sqrt(np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1) + EPS_D)


def _within_sum(X):
    M = X.shape[0]
    D2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    eye = np.eye(M, dtype=bool)
    return np.sum(np.where(eye, 0.0, np.sqrt(np.where(eye, 1.0, D2) + EPS_D)))


class PoolObjective:
    """observation constants of one specimen (features standardized by the observed mean / s.d.) and the pool
    objective J = ED_V + OS_WR of a model pool"""

    def __init__(self, G_raw, half=4):
        G_raw = np.asarray(G_raw, dtype=np.float64)
        self.mu, self.sd = G_raw.mean(axis=0), G_raw.std(axis=0, ddof=1)
        self.G = (G_raw - self.mu) / self.sd
        self.cGG = float(_within_sum(self.G)) / len(self.G) ** 2
        x = np.sort(self.G, axis=0)
        self.T = np.stack([os_weights(len(self.G), half) @ x[:, f] for f in range(self.G.shape[1])])

    def __call__(self, F):
        X = (np.asarray(F) - self.mu) / self.sd
        P, N = X.shape[0], self.G.shape[0]
        ed = 2.0 * np.sum(_dist(X, self.G)) / (P * N) - _within_sum(X) / P ** 2 - self.cGG
        mu = os_weights(X.shape[0], self.T.shape[1]) @ np.sort(X, axis=0)
        return float(ed + np.mean((mu - self.T.T) ** 2))


# ------------------------------------------------------------------ readers
def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def jload(p):
    return json.loads(open(p).read())


def history3(run):
    """blind history: Adam iterates and accepted polish iterates (relative errors in %)"""
    rows = read_csv(DB / RUNS3[run][0] / "history.csv")
    out = {}
    for kind in ("adam", "polish"):
        rr = [r for r in rows if r["status"] == kind]
        out[kind] = {"iter": np.array([int(r["iter"]) for r in rr]), "eval": np.array([int(r["eval"]) for r in rr]),
                     "loss": np.array([float(r["loss"]) for r in rr]),
                     **{k: 100 * np.array([float(r[k + "_rel"]) for r in rr]) for k in PN},
                     "rho_abs": np.array([float(r["rho"]) for r in rr])}
    return out


def obs3(s):
    return np.load(DB / "observations" / s / "curves" / "obs.npz")


def pool3(run, s, which):
    return np.load(DB / RUNS3[run][0] / s / "curves" / f"blind_final_{which}.npz")["features"]


def hgn(s):
    return np.array(jload(DB / "identifiability" / s / "ident_set.json")["H_gn"])


def eig_combo(sets):
    H = sum(hgn(s) for s in sets)
    H = 0.5 * (H + H.T)
    w, V = np.linalg.eigh(H)
    return H, w, V


def scan_level2():
    """pool objective of the solid (features log peak, log work) on the stored (f_t, CoV) scan grid"""
    G = np.load(DI / "observations_solid" / "curves" / "obs.npz")["features"]
    loss = PoolObjective(G[:, [0, 1]])
    pts = []
    for f in sorted(DI.glob("scan_solid/shard*/curves/pt_*.npz")):
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        pts.append((m["dlogft"], m["cov"], float(z["theta"][2]), loss(z["features"][:, [0, 1]])))
    a = np.array(sorted(pts))
    dl, cv = np.unique(a[:, 0]), np.unique(a[:, 1])
    J = np.full((len(cv), len(dl)), np.nan)
    ft = np.zeros(len(dl))
    for d_, c_, f_, j_ in a:
        J[np.searchsorted(cv, c_), np.searchsorted(dl, d_)] = j_
        ft[np.searchsorted(dl, d_)] = f_
    return ft, cv, J


# ------------------------------------------------------------------ drawing helpers
def axin(fig, x, y, w, h, **kw):
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def plabel(fig, x, y, s):
    W, H = fig.get_size_inches()
    fig.text(x / W, y / H, s, fontsize=LETTER, fontweight="bold", color=K, va="top", ha="left")


def arrow(ax, p0, p1, color=NAVY, lw=1.0, ms=9, style="-|>,head_length=0.45,head_width=0.22", **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, shrinkA=0,
                                 shrinkB=0, zorder=4, capstyle="butt", joinstyle="miter", **kw))


def rbox(ax, x, y, w, h, fc="white", ec=RULE, lw=0.8, r=0.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=2))


def strip_axes(a):
    a.set_xticks([])
    a.set_yticks([])
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a.spines[sp].set_color(MUTE)
        a.spines[sp].set_linewidth(0.6)


def logticks(a, axis, ticks, labels=None):
    ax_ = a.xaxis if axis == "x" else a.yaxis
    ax_.set_major_locator(FixedLocator(ticks))
    ax_.set_major_formatter(FixedFormatter(labels if labels is not None else [("%g" % t) for t in ticks]))
    ax_.set_minor_locator(NullLocator())


def ptext(a, pv, ps_, col):
    """validation-vs-observation P right of the panel title; the start pools' P (all at the 1/(B+1) floor) is
    given in the legend, checked here"""
    assert ps_ <= 1e-4 + 1e-12, ps_
    a.text(1.0, 1.0, f"P = {pv:.2f}", transform=a.transAxes, fontsize=BODY, color=col, va="bottom", ha="right")


def schematic(fig, y0, h, accent, shade):
    """method schematic of the blind identification (full figure width); accent: colour of the peak marker and the
    estimate text; shade: work shading of the example history"""
    W = fig.get_size_inches()[0]
    bg = axin(fig, 0, y0, W, h)
    bg.set_xlim(0, W)
    bg.set_ylim(y0, y0 + h)
    bg.axis("off")
    top = y0 + h
    head = dict(fontsize=TITLE, color=NAVY, fontweight="bold", va="bottom")
    ya = top - 0.76
    xA, tw, xB, wB = 0.30, 0.44, 0.98, 1.08
    bg.text(0.22, top - 0.20, "Specimens", **head)
    bg.text(xB, top - 0.20, "48 observed histories", **head)
    rho_w = np.load(st.DESIGNS / "crax_womega" / "design.npy").astype(float)
    rh = (h - 0.36) / 3
    xlim = {"S1": 0.016, "S2": 0.016, "W1": 0.045}
    for k, s in enumerate(["S1", "S2", "W1"]):
        yc = top - 0.36 - rh * (k + 0.5) + 0.07
        a = axin(fig, xA, yc - tw / 2 + 0.06, tw, tw)
        if s == "W1":
            a.imshow(rho_w, cmap=st.DESIGN, origin="lower", interpolation="bilinear", vmin=0, vmax=1)
            a.set_xlim(-0.5, rho_w.shape[1] - 0.5)
            a.set_ylim(-0.5, rho_w.shape[0] - 0.5)
        else:
            T_ = TILES[s]
            a.add_patch(Rectangle((0, 0), 1, 1, fc=NAVY, ec="none"))
            for t in range(1, T_):
                a.plot([t / T_, t / T_], [0, 1], color="white", lw=0.8, ls=(0, (2, 1.5)))
                a.plot([0, 1], [t / T_, t / T_], color="white", lw=0.8, ls=(0, (2, 1.5)))
            a.set_xlim(0, 1)
            a.set_ylim(0, 1)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color(RULE)
            sp.set_linewidth(0.8)
        bg.text(xA + tw / 2, yc - tw / 2 + 0.02, SNAME[s], ha="center", va="top", fontsize=SMALL, color=K)
        o = obs3(s)                                        # stress = reaction / tiles^2
        u = np.concatenate([[0.0], o["u"]]) * 100
        A = np.concatenate([np.zeros((len(o["A"]), 1)), o["A"]], axis=1) / TILES[s] ** 2
        b = axin(fig, xB, yc - 0.20, wB, 0.48)
        for r_ in A:
            b.plot(u, r_, color=MUTE, lw=0.35, alpha=0.55)
        b.plot(u, np.median(A, axis=0), color=K, lw=0.9)
        b.set_xlim(0, xlim[s] * 100)
        b.set_ylim(0, A.max() * 1.08)
        strip_axes(b)
        b.text(1.0, 1.0, f"to {xlim[s] * 100:.1f} % strain", transform=b.transAxes, ha="right", va="top",
               fontsize=SMALL, color=K)
        arrow(bg, (xA + tw + 0.05, yc + 0.06), (xB - 0.06, yc + 0.06), lw=0.9, ms=7)
    bg.text(xB, y0 + 0.01, "stress vs strain;\nblack line: median", fontsize=SMALL, color=K, va="bottom",
            linespacing=1.15)
    xC, wC = 2.36, 1.30
    bg.text(xC, top - 0.20, "Five log-features", **head)
    o = obs3("W1")
    j = int(np.argsort(o["features"][:, 1])[len(o["A"]) // 2])
    u = np.concatenate([[0.0], o["u"]]) * 100
    A = np.concatenate([[0.0], o["A"][j]])
    Wk = np.concatenate([[0.0], o["W"][j]])
    c = axin(fig, xC, top - 1.12, wC, 0.80)
    c.fill_between(u, 0, A, color=shade, alpha=0.35, lw=0)
    c.plot(u, A, color=NAVY, lw=1.0)
    ip = int(np.argmax(A))
    c.plot(u[ip], A[ip], "o", ms=3.2, color=accent, zorder=5)
    k50 = int(np.argmax(Wk >= 0.5 * Wk[-1]))
    u50 = np.interp(0.5 * Wk[-1], Wk[k50 - 1:k50 + 1], u[k50 - 1:k50 + 1])
    c.plot([u50, u50], [0, np.interp(u50, u, A)], color=K, lw=0.7, ls=(0, (2, 1.5)))
    c.plot([u[ip], u[ip]], [0, A[ip]], color=accent, lw=0.6, ls=(0, (1, 1.2)))
    c.set_xlim(0, 4.0)
    c.set_ylim(0, A.max() * 1.32)
    strip_axes(c)
    c.text(u[ip] + 0.10, A[ip] * 1.05, r"$\sigma_p$ at $\varepsilon_p$", fontsize=SMALL, color=accent, va="bottom")
    c.text(u50 + 0.07, A.max() * 0.05, r"$\varepsilon_{W/2}$", fontsize=SMALL, color=K)
    c.text(2.0, A.max() * 0.13, "$W$", fontsize=BODY, color=NAVY, fontweight="bold")
    c.text(1.0, 0.03, "strain", transform=c.transAxes, ha="right", va="bottom", fontsize=SMALL, color=K)
    feats = [r"peak stress $\sigma_p$", r"work $W$", r"strain at half the work $\varepsilon_{W/2}$",
             r"mean damage $\bar{d}$", r"strain at peak $\varepsilon_p$"]
    for i, t in enumerate(feats):
        bg.text(xC, top - 1.22 - 0.142 * i, f"{i + 1}  {t}", fontsize=SMALL, color=K, va="top")
    arrow(bg, (xB + wB + 0.05, ya), (xC - 0.08, ya), lw=1.0)
    xD, wD = 3.98, 1.38
    bg.text(xD, top - 0.20, "Objective", **head)
    rbox(bg, xD, top - 1.12, wD, 0.86, fc=PAPER, ec=RULE)
    bg.text(xD + wD / 2, top - 0.33, r"$J(\theta)=\Sigma_s\,[\,\mathrm{ED}_s+\mathrm{OS}_s\,]$", ha="center",
            va="top", fontsize=BODY, color=K)
    bg.text(xD + 0.07, top - 0.60, "ED: energy distance\nOS: order-statistic bias\nmodel pool vs observations",
            fontsize=SMALL, color=K, va="top", linespacing=1.2)
    bg.text(xD, top - 1.21, "model pool: 32 histories\nper specimen at $\\theta$ on\ncommon random numbers",
            fontsize=SMALL, color=K, va="top", linespacing=1.2)
    arrow(bg, (xC + wC + 0.06, ya), (xD - 0.07, ya), lw=1.0)
    xE, wE = 5.56, 1.40
    bg.text(xE, top - 0.20, "Optimizer", **head)
    steps = [("Adam, 150 iterations", "mini-batches of 8\nhistories per specimen"),
             ("Polyak mean", "of the last 50 iterates"),
             ("Newton polish", "finite-difference Hessian,\n20 full-pool evaluations")]
    yb, hb = top - 0.28, [0.39, 0.28, 0.39]
    for i, (t1, t2) in enumerate(steps):
        rbox(bg, xE, yb - hb[i], wE, hb[i], fc="white", ec=NAVY if i != 1 else RULE, lw=0.7)
        bg.text(xE + 0.06, yb - 0.035, t1, fontsize=SMALL, color=K, va="top", fontweight="bold")
        bg.text(xE + 0.06, yb - 0.155, t2, fontsize=SMALL, color=K, va="top", linespacing=1.15)
        if i < 2:
            arrow(bg, (xE + wE / 2, yb - hb[i] - 0.005), (xE + wE / 2, yb - hb[i] - 0.055), lw=0.9, ms=7)
        yb -= hb[i] + 0.06
    bg.text(xE, yb + 0.03, "estimate\n" + r"$\hat{\theta}=(E,G_c,f_t,\mathrm{CoV},\ell_c,\rho)$", fontsize=SMALL,
            color=accent, va="top", linespacing=1.2)
    arrow(bg, (xD + wD + 0.05, ya), (xE - 0.06, ya), lw=1.0)
    xL, yL, dy = 3.98, y0 + 0.42, 0.125
    cx = [xL + 0.50 + 0.25 * i for i in range(6)]
    bg.text(xL, yL + 0.12, "level", fontsize=SMALL, color=K, va="bottom")
    for i, k in enumerate(PN):
        bg.text(cx[i], yL + 0.12, PLAB[k], fontsize=SMALL, color=K, va="bottom", ha="center")
    bg.text(cx[-1] + 0.20, yL + 0.12, "fields", fontsize=SMALL, color=K, va="bottom")
    LV = [("1", {"E", "Gc", "ft"}, "known"), ("2", {"ft", "cov"}, "unknown"), ("3", set(PN), "unknown")]
    for r_, (lv, ident, fld) in enumerate(LV):
        yy = yL - dy * r_
        bg.text(xL + 0.1, yy, lv, fontsize=SMALL, color=K, va="center")
        for i, k in enumerate(PN):
            bg.plot(cx[i], yy, "o", ms=3.6, mfc=NAVY if k in ident else "white", mec=NAVY if k in ident else MUTE,
                    mew=0.7)
        bg.text(cx[-1] + 0.20, yy, fld, fontsize=SMALL, color=K if fld == "known" else accent, va="center")
    bg.text(xL, yL - dy * 3 + 0.02, "filled: identified; open: fixed at the true value", fontsize=SMALL, color=K,
            va="center")


XK = 3.0                                   # polish evaluations drawn XK times wider than Adam iterations
N_ADAM = 150


def _fwd(x):
    x = np.asarray(x, float)
    return np.where(x <= N_ADAM, x, N_ADAM + XK * (x - N_ADAM))


def _inv(y):
    y = np.asarray(y, float)
    return np.where(y <= N_ADAM, y, N_ADAM + (y - N_ADAM) / XK)


XT = {"S1": [0.22, 0.26, 0.30], "S2": [0.23, 0.26, 0.29], "W1": [0.035, 0.045, 0.055]}
YT = {"S1": [1e-3, 2e-3, 3e-3], "S2": [6e-4, 1e-3, 1.5e-3], "W1": [2e-4, 4e-4, 8e-4]}


def fitscatter(a, s, R, run="SSW", left=False):
    """blind run: observed, fresh-at-estimate and start pools in the (peak stress, work) plane"""
    T2 = TILES[s] ** 2
    G = obs3(s)["features"]
    V, S_ = pool3(run, s, "validation"), pool3(run, s, "start")
    pk = lambda F: np.exp(F[:, 0]) / T2
    wk = lambda F: np.exp(F[:, 1]) / T2
    a.scatter(pk(S_), wk(S_), s=7, marker="x", color=C_START, lw=0.7, zorder=2)
    a.scatter(pk(G), wk(G), s=9, facecolor="none", edgecolor=C_OBS, lw=0.55, zorder=3)
    a.scatter(pk(V), wk(V), s=8, color=C_VAL, lw=0, alpha=0.85, zorder=4)
    a.set_xscale("log")
    a.set_yscale("log")
    a.margins(x=0.06, y=0.09)
    a.set_title(SNAME[s], fontsize=TITLE, color=K, pad=3, loc="left")
    ptext(a, R["per_set"][s]["perm_validation_vs_obs"][0], R["per_set"][s]["perm_start_vs_obs"][0], C_VAL)
    logticks(a, "x", XT[s])
    logticks(a, "y", YT[s], ["%g" % (t * 1e3) for t in YT[s]])
    a.set_xlabel(r"peak stress $\sigma_p$", labelpad=1)
    if left:
        a.set_ylabel("work $W$ (10$^{-3}$)", labelpad=1)


CLAB = {("S1",): "solid", ("S2",): "2×2", ("W1",): "WΩ", ("S1", "S2"): "solid\n+2×2", ("S1", "W1"): "solid\n+WΩ",
        ("S1", "S2", "W1"): "all\nthree"}


def ident_panels(ae, ah, ccol):
    """eigenvalues of the summed Gauss-Newton curvature of every specimen combination (ae) and the squared components
    of its weakest direction (ah); ccol: colour of the two run combinations"""
    X = np.arange(len(COMBOS))
    vsq = np.zeros((6, len(COMBOS)))
    for i, c in enumerate(COMBOS):
        _, w, V = eig_combo(c)
        col = ccol.get(c, "#6b7280")
        for k, lam in enumerate(w):
            neg = lam < 0
            ae.plot(i, abs(lam), "o", ms=3.2 if k else 5.0, mfc="white" if neg else col, mec=col,
                    mew=0.9 if neg else 0, zorder=3 + (k == 0))
        vsq[:, i] = V[:, 0] ** 2
    ae.set_yscale("log")
    ae.set_ylim(4e-4, 6e3)
    logticks(ae, "y", [1e-3, 1e-1, 1e1, 1e3], ["10$^{-3}$", "10$^{-1}$", "10$^{1}$", "10$^{3}$"])
    ae.set_xlim(-0.5, len(COMBOS) - 0.5)
    ae.set_xticks(X)
    ae.set_xticklabels([])
    ae.set_ylabel("|eigenvalue|", labelpad=3)
    ah.imshow(vsq, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for r_ in range(6):
        for i in range(len(COMBOS)):
            v = vsq[r_, i]
            ah.text(i, r_, f"{v:.2f}".lstrip("0") if v >= 0.005 else "0", ha="center", va="center", fontsize=SMALL,
                    color="white" if v > 0.55 else K)
    ah.set_yticks(range(6))
    ah.set_yticklabels([PLAB[k] for k in PN])
    ah.set_xticks(X)
    ah.set_xticklabels([CLAB[c] for c in COMBOS], linespacing=1.0)
    for t, c in zip(ah.get_xticklabels(), COMBOS):
        t.set_color(ccol.get(c, K))
        if c in ccol:
            t.set_fontweight("bold")
    ah.tick_params(length=0, pad=2)
    for sp in ah.spines.values():
        sp.set_visible(False)
    ah.text(-0.5, -0.62, "weakest direction, squared components", fontsize=SMALL, color=K, ha="left", va="bottom")


# ------------------------------------------------------------------ level 2
SANDMAP = LinearSegmentedColormap.from_list("sand", ["#e3b47c", "#f3e2c8", "#ffffff"])
L2RUN = {"S": ("identification_solid", "observations_solid", "solid", st.color("solid")),
         "W": ("identification_crax_womega", "observations_crax_womega", "CRAX-W$\\Omega$", st.color("crax_womega"))}


def history2(k):
    rows = read_csv(DI / L2RUN[k][0] / "history.csv")
    out = {}
    for kind in ("adam", "polish"):
        rr = [r for r in rows if r["status"] == kind]
        out[kind] = {"ft": np.array([float(r["ft"]) for r in rr]), "cov": np.array([float(r["cov"]) for r in rr]),
                     "eval": np.array([int(r["eval"]) for r in rr])}
    return out


def _edges_log(c):
    lc = np.log(c)
    m = 0.5 * (lc[1:] + lc[:-1])
    return np.exp(np.concatenate([[2 * lc[0] - m[0]], m, [2 * lc[-1] - m[-1]]]))


def plane(a, k, scan=None, cax=None):
    """level 2: optimizer path in the (f_t, CoV) plane, with the pool-objective scan of the solid"""
    rdir, _, name, col = L2RUN[k]
    R = jload(DI / rdir / "result.json")
    h = history2(k)
    if scan is not None:
        ft, cv, J = scan
        im = a.pcolormesh(_edges_log(ft), _edges_log(cv), np.log10(J), cmap=SANDMAP, vmin=-1.1, vmax=1.1,
                          shading="flat", lw=0, rasterized=True, zorder=0)
        FT, CV = np.meshgrid(ft, cv)
        a.plot(FT.ravel(), CV.ravel(), ".", ms=1.2, color="#b39a7a", zorder=1)
        if cax is not None:
            cb = plt.colorbar(im, cax=cax, orientation="vertical")
            cb.set_ticks([-1, 0, 1])
            cb.set_ticklabels(["0.1", "1", "10"])
            cb.ax.tick_params(labelsize=BODY, length=2, pad=1)
            cb.outline.set_linewidth(0.4)
            cb.set_label("pool objective $J$ (scan)", fontsize=BODY, labelpad=2)
    ad, po = h["adam"], h["polish"]
    a.plot(ad["ft"], ad["cov"], "-", color=col, lw=0.8, alpha=0.9, zorder=3)
    a.plot(ad["ft"][0], ad["cov"][0], "s", ms=4.2, mfc="white", mec=col, mew=0.9, zorder=5)
    a.plot([ad["ft"][-1], po["ft"][0]], [ad["cov"][-1], po["cov"][0]], ":", color=col, lw=0.7, zorder=3)
    a.plot(po["ft"], po["cov"], "-o", color=col, lw=1.1, ms=2.6, mew=0, zorder=4)
    a.plot(po["ft"][0], po["cov"][0], "o", ms=5.0, mfc="white", mec=col, mew=1.0, zorder=5)
    a.plot(po["ft"][-1], po["cov"][-1], "*", ms=9, color=col, mec="white", mew=0.5, zorder=6)
    a.plot(TRUTH["ft"], TRUTH["cov"], "P", ms=6.0, color=K, mec="white", mew=0.5, zorder=7)
    Hh = np.array(R["polish"]["convergence"]["hessian"])       # softest direction of the final FD Hessian
    w, V = np.linalg.eigh(Hh)
    v = V[:, 0] * np.sign(V[0, 0])
    t = np.linspace(-0.22, 0.22, 2)
    z0 = np.log([po["ft"][-1], po["cov"][-1]])
    a.plot(np.exp(z0[0] + t * v[0]), np.exp(z0[1] + t * v[1]), color=col, lw=0.7, ls=(0, (3, 2)), zorder=2)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(0.252, 0.405)
    a.set_ylim(0.083, 0.44)
    logticks(a, "x", [0.26, 0.30, 0.34, 0.38])
    logticks(a, "y", [0.1, 0.15, 0.2, 0.25, 0.3, 0.4])
    a.set_xlabel("strength $f_t$", labelpad=1)
    a.set_title(name, fontsize=TITLE, color=K, pad=3, loc="left")
    pj = R["polish"]["J2_pool_path"]
    e = R["estimate"]["rel_err"]
    a.text(0.97, 0.03, f"$J$ {pj[0]:.3f} → {pj[-1]:.3f} in the polish\n"
           f"error: $f_t$ {100 * e['ft']:+.1f} %, CoV {100 * e['cov']:+.1f} %", transform=a.transAxes,
           fontsize=SMALL, color=col, va="bottom", ha="right", linespacing=1.25,
           bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0), zorder=8)
    return {"J_polyak": pj[0], "J_est": pj[-1], "ft_err": 100 * e["ft"], "cov_err": 100 * e["cov"], "lam": w,
            "v_soft": v}


def fitscatter2(a, k):
    rdir, odir, name, col = L2RUN[k]
    R = jload(DI / rdir / "result.json")
    G = np.load(DI / odir / "curves" / "obs.npz")["features"]
    F = {q: np.load(DI / rdir / "curves" / f"l2_final_{q}.npz")["features"] for q in ("validation", "start")}
    a.scatter(np.exp(F["start"][:, 0]), np.exp(F["start"][:, 1]), s=7, marker="x", color=C_START, lw=0.7, zorder=2)
    a.scatter(np.exp(G[:, 0]), np.exp(G[:, 1]), s=9, facecolor="none", edgecolor=C_OBS, lw=0.55, zorder=3)
    a.scatter(np.exp(F["validation"][:, 0]), np.exp(F["validation"][:, 1]), s=8, color=col, lw=0, alpha=0.85,
              zorder=4)
    a.set_xscale("log")
    a.set_yscale("log")
    ptext(a, R["perm_tests"]["validation_vs_obs"]["p"], R["perm_tests"]["start_vs_obs"]["p"], col)
    a.set_title(name, fontsize=TITLE, color=K, pad=3, loc="left")
