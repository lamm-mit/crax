"""Shared style of every figure of the paper (main Figs. 1-6 and the SI figures).

One place for what sets the look:

* **Typography.** GNU FreeSans (a Helvetica-style TrueType font), sizes at final printed size: body 8 pt, never below
  7 pt, panel titles 8.5 pt, panel letters 11 pt bold, every sub- and superscript at least 6.5 pt. Every text element
  that is not deliberately coloured by a design is black. Fonts are embedded as TrueType (Type 42).
* **Design palette.** One colour and one full name per design, identical in every figure; identity is carried by
  colour alone (circle markers by default; marker shape encodes other variables).
* **Neutrals and colour maps** for cells (white -> navy), damage (transparent -> coral -> dark red) and lines.
* **Layout helpers.** Panels are drawn at their printed size in inches and composed 1:1 into the full figure
  (`compose`), so the text sizes above are the printed sizes.
* **Output.** `out/` next to this file (not versioned): every figure as a vector PDF and a 300-dpi PNG.

Font lookup: the directory in the environment variable ``CRAX_FONT_DIR``, then ``paper/figures/fonts/``, then the
fonts matplotlib finds on the system (Debian/Ubuntu: ``apt install fonts-freefont-ttf``). Without FreeSans the figures
are drawn in matplotlib's default sans-serif font and a warning is printed; text positions then shift slightly.
"""
from __future__ import annotations

import json
import logging
import math
import os
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb, to_rgba  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
logging.getLogger("pypdf").setLevel(logging.ERROR)
logging.getLogger("fontTools").setLevel(logging.ERROR)    # font subsetting notes

# ------------------------------------------------------------------ paths (repository layout)
HERE = Path(__file__).resolve().parent                 # paper/figures
REPO = HERE.parents[1]
DATA = REPO / "data"
DESIGNS = REPO / "designs"
CONFIGS = REPO / "configs"
PRINTED = REPO / "experiments" / "printed" / "results"  # outputs of the printed-specimen pipeline
MORPH = REPO / "analysis" / "morphology" / "results"    # outputs of the morphology study
MORPH_PROVENANCE = REPO / "analysis" / "morphology" / "provenance"
OUT = HERE / "out"                                       # rendered figures (not versioned)
PANELS = OUT / "panels"                                  # panel PDFs / PNGs of the composed figures

CM = 1 / 2.54
FULL_W = 17.8 * CM                                       # PNAS full page width (in)
SI_TEXTWIDTH = 6.5                                       # SI text width (in)

# ------------------------------------------------------------------ typography
FONT = "FreeSans"
BODY = 8.0          # axis labels, tick labels, legend text, in-panel labels
SMALL = 7.0         # smallest body text (dense annotations only)
TITLE = 8.5         # panel titles, column headers
LETTER = 11.0       # panel letters, bold
SCRIPT_MIN = 6.5    # every sub- and superscript (mathtext scripts at SMALL size are shrunk to this)
TEXT = "black"      # all text that is not deliberately design-coloured


def _font_dirs():
    env = os.environ.get("CRAX_FONT_DIR")
    dirs = [Path(env)] if env else []
    dirs.append(HERE / "fonts")
    return [d for d in dirs if d.is_dir()]


def _register_fonts():
    for d in _font_dirs():
        for f in sorted(d.glob(f"{FONT}*.ttf")):
            font_manager.fontManager.addfont(str(f))
    names = {f.name for f in font_manager.fontManager.ttflist}
    if FONT not in names:
        warnings.warn(f"{FONT} not found (set CRAX_FONT_DIR or install fonts-freefont-ttf); using the default "
                      "sans-serif font", stacklevel=2)
        return False
    return True


HAVE_FONT = _register_fonts()


def font_file(bold=False):
    """path of the FreeSans TrueType file (regular or bold), for text drawn outside matplotlib (photo labels)"""
    want = f"{FONT}Bold.ttf" if bold else f"{FONT}.ttf"
    for f in font_manager.fontManager.ttflist:
        if Path(f.fname).name == want:
            return Path(f.fname)
    return None


class _Sizes:
    """drawn font sizes for the current figure scale (SI figures are scaled to their include width):
    drawn = printed / scale"""
    s = 1.0
    B, S, TI, L = BODY, SMALL, TITLE, LETTER


Z = _Sizes()

# ------------------------------------------------------------------ design palette (public design keys)
# Colours from cmcrameri colour maps, chosen to maximize the worst pairwise OKLab distance under normal and simulated
# colour-vision deficiency (all >= 3:1 contrast on white).
PALETTE = {
    "crax_womega": ("CRAX-WΩ", "#d0554c"),
    "crax_mwomega": ("CRAX-MWΩ", "#5d1014"),
    "crax_wu": ("CRAX-WU", "#893940"),
    "crax_wu_lv": ("CRAX-WU-LV", "#1a33b3"),
    "simp_ku": ("SIMP-KU", "#070d15"),
    "simp_ku_lv": ("SIMP-KU-LV", "#27635f"),
    "simp_komega": ("SIMP-KΩ", "#8f648e"),
    "running_bond": ("running bond", "#b78e33"),
    "squashed_honeycomb": ("squashed honeycomb", "#453867"),
    "regular_hexagon": ("regular hexagon", "#2a81bb"),
    "voronoi_foam": ("Voronoi foam", "#637a0a"),
    "solid": ("solid", "#6b6b6b"),                        # printed reference, not a design
}
DEFAULT_MARKER = "o"
_SHORT = {"solid_vertical": "solid"}                 # the printed vertical solid takes the solid grey
_BY_NAME = {v[0]: k for k, v in PALETTE.items()}
_LABELS = None


def design_labels():
    """data/design_labels.json: recorded run label -> design key, state and paper name"""
    global _LABELS
    if _LABELS is None:
        _LABELS = json.loads((DATA / "design_labels.json").read_text())
    return _LABELS


def key(name):
    """design key of the palette from a design key, a recorded run label or a printed-specimen code
    (data/design_labels.json) or a paper name (CRAX-WΩ)"""
    if name in PALETTE:
        return name
    k = _SHORT.get(name) or _BY_NAME.get(name)
    if k is None:
        rec = design_labels()["labels"].get(name)
        k = rec.get("design") if rec else None
        if k is None and name.lower() in design_labels()["printed_specimen_codes"]:
            k = design_labels()["printed_specimen_codes"][name.lower()]
            k = _SHORT.get(k, k)
    if k not in PALETTE:
        raise KeyError(f"no palette colour for {name!r}")
    return k


def color(name):
    return PALETTE[key(name)][1]


def label(name):
    return PALETTE[key(name)][0]


def mix(c1, c2, t):
    """colour (1 - t) c1 + t c2"""
    return to_hex((1 - t) * np.array(to_rgb(c1)) + t * np.array(to_rgb(c2)))


# ------------------------------------------------------------------ neutrals and colour maps (not design colours)
INK = TEXT
SOFT, MUTE, RULE = "#4c5566", "#8b8f98", "#e3ded6"       # lines, axes, rules (never text)
NAVY = "#183e61"                                         # cell material (white -> navy rasters), Fig. 1 headings
CORAL, SAND, PAPER = "#d86e5e", "#e7c398", "#f6f3ee"     # damage map, row bands
GREY_D, GREY_M, GREY_L = "#2b2b2b", "#8c8c8c", "#c4c4c4"  # neutral dark / mid / light
TIE = "#a3a7af"                                          # unresolved comparisons
CRACK = "#ff4d2e"                                        # crack faces on the grey video frames
DESIGN = LinearSegmentedColormap.from_list("design", ["#ffffff", NAVY])
DAMAGE = LinearSegmentedColormap.from_list("damage", [(0, 0, 0, 0), to_rgba(CORAL, 0.85), to_rgba("#7a1f1a", 1.0)])
WALLS = LinearSegmentedColormap.from_list("walls", ["#ffffff", "#aeb8c6"])
GREYD = WALLS                                            # design as a light underlay

BASE_RC = {
    "axes.edgecolor": MUTE, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
}


def apply(extra=None, scale=1.0):
    """board look (axes, ticks), then the typography; font sizes divided by `scale` (SI figures drawn larger or
    smaller than printed). Call at the start of every figure."""
    import matplotlib._mathtext as _mt
    Z.s = float(scale)
    Z.B, Z.S, Z.TI, Z.L = BODY / Z.s, SMALL / Z.s, TITLE / Z.s, LETTER / Z.s
    matplotlib.rcdefaults()                               # (keeps the backend)
    plt.rcParams.update(BASE_RC)
    if extra:
        plt.rcParams.update(extra)
    plt.rcParams.update({
        "font.family": FONT if HAVE_FONT else "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"],
        "font.size": Z.B, "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.sf": FONT,
        "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "xtick.color": TEXT, "ytick.color": TEXT, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
        "legend.labelcolor": TEXT, "axes.labelsize": Z.B, "axes.titlesize": Z.TI, "xtick.labelsize": Z.B,
        "ytick.labelsize": Z.B, "legend.fontsize": Z.B, "legend.title_fontsize": Z.B})
    _mt.SHRINK_FACTOR = SCRIPT_MIN / SMALL                # mathtext scripts: 0.7 x 7 pt = 4.9 pt otherwise


# ------------------------------------------------------------------ layout helpers (inches, origin lower left)
def new_fig(w, h):
    return plt.figure(figsize=(w, h))


def ax_in(fig, x, y, w, h, **kw):
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def text_in(fig, x, y, s, **kw):
    W, H = fig.get_size_inches()
    kw.setdefault("color", TEXT)
    return fig.text(x / W, y / H, s, **kw)


LETTER_W = 0.20                                          # in: indent of a panel's first text line


def letter(fig, ch, x=0.0, ytop=None):
    """bold panel letter at the top-left corner of a panel figure"""
    W, H = fig.get_size_inches()
    ytop = H if ytop is None else ytop
    return fig.text(x / W, ytop / H, ch, fontsize=LETTER, fontweight="bold", color=TEXT, va="top", ha="left")


def ax_letter(ax, s, dx=-0.16, dy=1.04):
    """panel letter in axes coordinates (SI figures)"""
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=Z.L, fontweight="bold", color=INK, va="bottom")


class Box:
    """inch-based placement inside a figure (origin lower left), optionally offset by (ox, oy)"""

    def __init__(self, fig, ox=0.0, oy=0.0):
        self.fig, self.ox, self.oy = fig, ox, oy
        self.W, self.H = fig.get_size_inches()

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([(self.ox + x) / self.W, (self.oy + y) / self.H, w / self.W, h / self.H], **kw)

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", BODY)
        return self.fig.text((self.ox + x) / self.W, (self.oy + y) / self.H, s, **kw)

    def marker(self, x, y, **kw):
        from matplotlib.lines import Line2D
        self.fig.lines.append(Line2D([(self.ox + x) / self.W], [(self.oy + y) / self.H],
                                     transform=self.fig.transFigure, ls="none", **kw))

    def hline(self, x0, x1, y, **kw):
        from matplotlib.lines import Line2D
        self.fig.lines.append(Line2D([(self.ox + x0) / self.W, (self.ox + x1) / self.W],
                                     [(self.oy + y) / self.H] * 2, transform=self.fig.transFigure, **kw))

    def vline(self, x, y0, y1, **kw):
        from matplotlib.lines import Line2D
        self.fig.lines.append(Line2D([(self.ox + x) / self.W] * 2, [(self.oy + y0) / self.H, (self.oy + y1) / self.H],
                                     transform=self.fig.transFigure, **kw))

    def letter(self, ch, x=0.0, ytop=None):
        ytop = self.H if ytop is None else ytop
        return self.text(x, ytop, ch, fontsize=LETTER, fontweight="bold", color=TEXT, va="top", ha="left")


def tile_axes(ax, color=RULE, lw=0.8):
    """cell image frame: no ticks, thin light spines"""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(color)
        s.set_linewidth(lw)


# ------------------------------------------------------------------ cell images at their native pixel grid
MIN_DPI = 1200
MAX_PX = 8000


def _factor(ax, shape, frac=1.0, min_dpi=MIN_DPI):
    fig = ax.figure
    pos = ax.get_position()
    w_in = pos.width * fig.get_figwidth() * frac
    h_in = pos.height * fig.get_figheight() * frac
    ny, nx = shape[:2]
    k = max(1, math.ceil(min_dpi * max(w_in / nx, h_in / ny)))
    return max(1, min(k, MAX_PX // max(nx, ny)))


def hi(ax, A, origin="lower", extent=None, frac=1.0, min_dpi=MIN_DPI):
    """imshow keywords that embed a cell image unsampled at >= MIN_DPI: every native pixel becomes a k x k block
    (nearest neighbour, nothing interpolated), drawn with the ORIGINAL extent so overlays and limits are unchanged.
    frac > 1 when the image extent is larger than the visible axes window.

        ax.imshow(**hi(ax, A, origin="lower"), cmap=..., vmin=..., vmax=...)
    """
    A = np.asarray(A) if not np.ma.isMaskedArray(A) else A
    ny, nx = A.shape[:2]
    if extent is None:
        extent = (-0.5, nx - 0.5, -0.5, ny - 0.5) if origin == "lower" else (-0.5, nx - 0.5, ny - 0.5, -0.5)
    k = _factor(ax, A.shape, frac, min_dpi)
    blk = np.ones((k, k) + (1,) * (A.ndim - 2), dtype=A.dtype if A.dtype != bool else float)
    R = np.kron(A.astype(float) if A.dtype == bool else A, blk)
    if np.ma.isMaskedArray(A):
        R = np.ma.masked_invalid(R)
    return dict(X=R, extent=extent, interpolation="none", resample=False)


def imshow_hi(ax, A, origin="upper", extent=None, **kw):
    kw.pop("interpolation", None)
    return ax.imshow(**hi(ax, A, origin=origin, extent=extent), origin=origin, **kw)


# ------------------------------------------------------------------ saving
def save_panel(fig, fig_name, panel, pdf_dpi=None, png_dpi=300):
    """a panel at its exact size (no tight bbox, so `compose` can place it 1:1) -> out/panels/<fig_name>/<panel>.*"""
    d = PANELS / fig_name
    d.mkdir(parents=True, exist_ok=True)
    kw = dict(facecolor="white")
    fig.savefig(d / f"{panel}.pdf", **({"dpi": pdf_dpi} if pdf_dpi else {}), **kw)
    fig.savefig(d / f"{panel}.png", dpi=png_dpi, **kw)
    plt.close(fig)
    return d / f"{panel}.pdf"


def save_figure(fig, name, tight=False, pad=0.04, pdf_dpi=600, png_dpi=300):
    """a whole figure -> out/<name>.pdf (vector; rasterized artists at pdf_dpi) and out/<name>.png"""
    OUT.mkdir(parents=True, exist_ok=True)
    kw = dict(facecolor="white")
    if tight:
        kw.update(bbox_inches="tight", pad_inches=pad)
    fig.savefig(OUT / f"{name}.pdf", dpi=pdf_dpi, **kw)
    fig.savefig(OUT / f"{name}.png", dpi=png_dpi, **kw)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(REPO), flush=True)
    return OUT / f"{name}.pdf"


def pdf_size_in(pdf):
    from pypdf import PdfReader
    box = PdfReader(str(pdf)).pages[0].mediabox
    return float(box.width) / 72, float(box.height) / 72


def render(draw, name, include_w, s0, tight=True, tol=0.004, extra=None):
    """SI figures: draw() -> fig at the current drawn sizes Z; repeat until the printed scale include_w / pdf width is
    stable, so the text prints at its nominal size. include_w None = natural size (scale 1)."""
    s = s0 if include_w else 1.0
    for _ in range(5):
        apply(extra, scale=s)
        pdf = save_figure(draw(), name, tight=tight)
        w, h = pdf_size_in(pdf)
        s_new = include_w / w if include_w else 1.0
        if abs(s_new - s) <= tol * s:
            break
        s = s_new
    return pdf


def compose(name, items, size_in, letters=(), png_dpi=300):
    """place panel PDFs 1:1 on one page (vector) and their PNGs on one 300-dpi image.

    items: [(panel_pdf, x_in, y_in)] with (x, y) the TOP-LEFT corner of the panel measured from the top-left of the
    page; letters: [(text, x_in, y_in)] panel letters drawn on top (11 pt bold, top-left anchored)."""
    from pypdf import PdfReader, PdfWriter, PageObject, Transformation
    W, H = size_in
    page = PageObject.create_blank_page(width=W * 72, height=H * 72)
    for pdf, x, y in items:
        src = PdfReader(str(pdf)).pages[0]
        h = float(src.mediabox.height)
        page.merge_transformed_page(src, Transformation().translate(x * 72, (H - y) * 72 - h))
    canvas = np.ones((int(round(H * png_dpi)), int(round(W * png_dpi)), 3))
    for pdf, x, y in items:
        im = plt.imread(str(Path(pdf).with_suffix(".png")))[..., :3]
        r0, c0 = int(round(y * png_dpi)), int(round(x * png_dpi))
        hh, ww = min(im.shape[0], canvas.shape[0] - r0), min(im.shape[1], canvas.shape[1] - c0)
        canvas[r0:r0 + hh, c0:c0 + ww] = im[:hh, :ww]
    if letters:
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        fp = FontProperties(family=plt.rcParams["font.family"], weight="bold", size=LETTER)
        fig = plt.figure(figsize=(W, H))
        fig.patch.set_alpha(0)
        for ch, x, y in letters:
            # the glyph top at y (as a TeX box anchored north west): baseline = y + glyph height
            top = TextPath((0, 0), ch, size=LETTER, prop=fp).get_extents().y1 / 72
            fig.text(x / W, 1 - (y + top) / H, ch, fontsize=LETTER, fontweight="bold", color=TEXT, va="baseline",
                     ha="left")
        tmp = PANELS / name
        tmp.mkdir(parents=True, exist_ok=True)
        fig.savefig(tmp / "letters.pdf", transparent=True)
        fig.savefig(tmp / "letters.png", dpi=png_dpi, transparent=True)
        plt.close(fig)
        page.merge_page(PdfReader(str(tmp / "letters.pdf")).pages[0])
        ov = plt.imread(str(tmp / "letters.png"))
        hh, ww = min(ov.shape[0], canvas.shape[0]), min(ov.shape[1], canvas.shape[1])
        a = ov[:hh, :ww, 3:4]
        canvas[:hh, :ww] = canvas[:hh, :ww] * (1 - a) + ov[:hh, :ww, :3] * a
    OUT.mkdir(parents=True, exist_ok=True)
    w = PdfWriter()
    w.add_page(page)
    w.compress_identical_objects()
    with open(OUT / f"{name}.pdf", "wb") as fh:
        w.write(fh)
    plt.imsave(OUT / f"{name}.png", np.clip(canvas, 0, 1), dpi=png_dpi)
    print("wrote", (OUT / name).relative_to(REPO), f"({W / CM:.2f} x {H / CM:.2f} cm)", flush=True)
    return OUT / f"{name}.pdf"


def stack(name, rows, gaps, width=FULL_W, letters=()):
    """compose rows of panels left to right, rows top to bottom; gaps[i] = vertical gap after row i (in);
    each row is [(panel_pdf, horizontal gap before it)]. Returns the page height."""
    items, y = [], 0.0
    for r, row in enumerate(rows):
        x, hmax = 0.0, 0.0
        for pdf, gx in row:
            x += gx
            w, h = pdf_size_in(pdf)
            items.append((pdf, x, y))
            x += w
            hmax = max(hmax, h)
        assert x <= width + 1e-3, (name, r, x)
        y += hmax + (gaps[r] if r < len(rows) - 1 else 0.0)
    compose(name, items, (width, y), letters)
    return y


def check_bounds(fig, name, tol=0.5):
    """warn about visible text outside the figure (would be clipped in the composite)"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    skip = set()                                         # tick labels that are not drawn
    for ax in fig.axes:
        for i, (axis, lim) in enumerate(((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim()))):
            lo, hi_ = sorted(lim)
            for t in axis.get_ticklabels(which="both"):
                if not ax.axison or not axis.get_visible() or not lo <= t.get_position()[i] <= hi_:
                    skip.add(id(t))
    bad = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in skip:
            continue
        bb = t.get_window_extent(r)
        if bb.x0 < -tol or bb.y0 < -tol or bb.x1 > W + tol or bb.y1 > H + tol:
            bad.append((t.get_text()[:30], [round(float(v), 1) for v in (bb.x0, bb.y0, bb.x1 - W, bb.y1 - H)]))
    if bad:
        print(f"  [{name}] text outside the figure (px at 100 dpi):", bad, flush=True)
    return bad


# ------------------------------------------------------------------ data helpers shared by several figures
def design_metadata(k):
    return json.loads((DESIGNS / k / "metadata.json").read_text())


def design_cell(k):
    """binary cell image of a paper design as evaluated: support-rule designs design.npy > 0.5; half-density
    designs (CRAX-MWΩ and the printed-resin runs) the 0.5 level set of the unbinarized physical density"""
    meta = design_metadata(k)
    rule = meta.get("binarization", {}).get("rule", "support")
    if rule == "half_density":
        return (np.load(DESIGNS / k / "unbinarized_physical_density.npy") > 0.5).astype(float)
    return (np.load(DESIGNS / k / "design.npy") > 0.5).astype(float)


def specific_divisor(k):
    return float(design_metadata(k)["specific_value_divisor"])


def write_numbers(name, numbers):
    """every number a figure prints -> out/<name>_numbers.json (compare with data/reference_numbers/)"""
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}_numbers.json", "w") as fh:
        json.dump(numbers, fh, indent=1, default=float, ensure_ascii=False)
