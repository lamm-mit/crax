"""Geometry of the printed specimens (SI Section S18.1, Table S30): ASTM D638-14 Type I dogbones whose gauge and tapers
are filled with a periodic cell, the bottom-up print simulation of the vertical build, meshing, supports and rafts.

This is the geometry code used to make the printed specimens, reduced to what the two build plates of the paper used
(the vertical plate of lattice and solid dogbones, and the flat plate of solid dogbones); numerics are unchanged.

* Working mask: 30 um pixels (PITCH), rows along the specimen length (= load axis = build direction on the vertical
  plate), columns across the width. The cell is 13/3 mm, three cells across the 13 mm gauge.
* Lattice: the binary cell is resampled to the mask pitch (linear interpolation), tiled periodically, rotated by the
  raster angle L inside the fixed outline (grid-wrap), and cut at 0.5; cells at the boundary are cut as a printed
  rotated coupon would cut them. The clamp zones (25 mm per end) are solid. Floating islands created by the cut are
  removed (they would be loose debris in the vat).
* Tab relief slots: three slots per tab along the load axis on the lattice dogbones (not on the solids).
* Print simulation (vertical build): a solid run in mask row z is printable if it overlaps, within +-1 px (45 deg),
  material kept in row z - 1; unsupported runs are removed and support nothing above. The plate end (row 0 or the last
  row at the build plate) with fewer removed pixels is kept.
* Meshing: 0.5-level contours, nested into polygons with holes, simplified by 0.45 px and extruded to 3.2 mm.
* Labels: the specimen ID is engraved 0.3 mm deep on both faces of both tabs (vertical plate) or on the top face (flat
  plate), with strokes thickened by 2 px. The engraved codes are the physical labels on the specimens (ENGRAVED_CODE).

Requires numpy, scipy, scikit-image, Pillow; meshing also needs shapely, trimesh and manifold3d. The ID text is drawn
with Pillow's default font, which also sizes the tab slots, so the slot length can differ by a pixel row or two
between Pillow versions (the specimens were made with Pillow 12).
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy import ndimage as ndi

from common import REPO

# ---------------------------------------------------------------- physical configuration (mm)
PITCH = 0.03            # mm per pixel of the working mask (printer pixels: 0.019 x 0.024 mm)
THICK = 3.2             # specimen thickness
CELL = 13.0 / 3.0       # cell size: exactly three cells across the 13 mm gauge
D638 = dict(LO=165.0, WO=19.0, W=13.0, L=57.0, R=76.0, D=115.0)   # ASTM D638-14 Type I
GRIP_LEN = (D638["LO"] - D638["D"]) / 2.0                          # 25 mm clamp zone per end
PLATE_X, PLATE_Y = 218.88, 122.88                                  # Elegoo Saturn 4 Ultra build area

# Engraved design code of each printed design (the physical label on the specimens, e.g. "WQ 150 D1").
ENGRAVED_CODE = {"crax_womega": "WQ", "crax_wu": "WU", "crax_mwomega": "M3W", "squashed_honeycomb": "hc",
                 "regular_hexagon": "hex", "running_bond": "rb", "solid_vertical": "solid"}

# ---------------------------------------------------------------- tab relief slots and ID text
TEXT_Y = 1.0                    # mm from the outer tab end to the ID text ink
TEXT_H = 2.2                    # mm nominal glyph height
TAB_SLOT_TEXT_CLEAR = 0.5       # mm between the text ink and a slot end
TAB_SLOT_EDGE = 2.5             # mm ligament between a slot and the tab's lateral edge
TAB_SLOT_LIG = 2.5              # mm ligament between slots
TAB_SLOT_X_IN = 6.0             # mm from the clamp boundary to the inner slot end
SLOT_SIZING_LABEL = "WULV 000 D2"   # the widest label of the specimen campaign; its ink extent sizes the slots
ENGRAVE_DEPTH, ENGRAVE_DILATE = 0.3, 2   # label depth per face (mm), stroke thickening (px)

# ---------------------------------------------------------------- supports and rafts (vertical plate)
RAFT_T, RAFT_CHAMFER, RAFT_MARGIN = 1.2, 1.2, 5.0       # raft thickness, 45-deg lead-in on its bottom edge, XY margin
RAFT_CORNER_R = 4.0                                     # plan-view corner radius of every raft
PIL_D, PIL_H, TIP_D, CONE_H = 1.5, 3.0, 0.9, 1.0        # pillar diameter/height, tip contact diameter, cone height
PIL_ROWS_X, PIL_COLS_Y, TIP_OVL = 2, 6, 0.10            # pillars per part: rows across the thickness x columns across
TOL = 1                                                 # print simulation: px lateral tolerance per row (45 deg)


def load_cell(design: str) -> np.ndarray | None:
    """Binary cell of a printed design from designs/<key>/, as printed (None for the solid)."""
    if design.startswith("solid"):
        return None
    folder = REPO / "designs" / design
    meta = json.load(open(folder / "metadata.json"))
    if meta["binarization"]["rule"] == "half_density":      # CRAX-MWΩ: 0.5 level set of the final physical density
        return (np.load(folder / "unbinarized_physical_density.npy") > 0.5).astype(np.float64)
    return np.load(folder / "design.npy").astype(np.float64)


def mm2px(v: float) -> int:
    return int(round(v / PITCH))


# ---------------------------------------------------------------- lattice and outline
def lattice_field(raster: np.ndarray, theta_deg: float, shape_px: tuple[int, int]) -> np.ndarray:
    """Rotated periodic tiling covering shape_px, cut like a printed coupon. The specimen load axis is the mask row
    axis, so the cell's x axis lies across the load at theta = 0 and along it at theta = 90 (phi = (L - 90) mod 180)."""
    zoom = CELL / PITCH / raster.shape[1]          # square pixels; rectangular cells keep their aspect
    cell = ndi.zoom(raster, zoom, order=1)
    cy, cx = cell.shape
    Hpx, Wpx = shape_px
    diag = int(np.ceil(math.hypot(Wpx, Hpx)))
    ty, tx = diag // cy + 3, diag // cx + 3
    big = np.tile(cell, (ty, tx))
    if abs(theta_deg) > 1e-9:
        big = ndi.rotate(big, float(theta_deg), reshape=False, order=1, mode="grid-wrap")
    y0 = big.shape[0] // 2 - Hpx // 2
    x0 = big.shape[1] // 2 - Wpx // 2
    return np.clip(big[y0:y0 + Hpx, x0:x0 + Wpx], 0.0, 1.0)


def dogbone_masks():
    """outline mask and solid clamp-zone mask (rows = length)"""
    LO, WO, W, L, R = (D638[k] for k in ("LO", "WO", "W", "L", "R"))
    H, Wp = mm2px(LO), mm2px(WO)
    y = (np.arange(H) + 0.5) * PITCH
    x = (np.arange(Wp) + 0.5) * PITCH - WO / 2.0
    taper = math.sqrt((WO - W) * (2 * R - (WO - W) / 2) / 2)    # per-side taper run
    y_c = LO / 2.0
    half = np.full(H, WO / 2.0)
    for i, yy in enumerate(y):
        d = abs(yy - y_c)
        if d <= L / 2.0:
            half[i] = W / 2.0
        elif d <= L / 2.0 + taper:
            t = d - L / 2.0
            half[i] = W / 2.0 + (R - math.sqrt(max(R * R - t * t, 0.0)))   # fillet arc tangent to the narrow section
    outline = np.abs(x)[None, :] <= half[:, None]
    solid = np.zeros_like(outline)
    g = mm2px(GRIP_LEN)
    solid[:g] = outline[:g]
    solid[-g:] = outline[-g:]
    return outline, solid


def text_mask(shape_px, text: str, y_mm: float, height_mm: float = TEXT_H):
    """ID text raster (rows = length), ink starting y_mm from row 0"""
    from PIL import Image, ImageDraw, ImageFont
    H, Wp = shape_px
    hpx = mm2px(height_mm)
    try:
        font = ImageFont.load_default(size=hpx)
    except TypeError:                                  # older Pillow: fixed-size bitmap font
        font = ImageFont.load_default()
    img = Image.new("L", (Wp, int(hpx * 1.6)), 0)
    d = ImageDraw.Draw(img)
    try:
        bbox = d.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        d.text(((Wp - tw) // 2 - bbox[0], -bbox[1]), text, fill=255, font=font)
    except Exception:
        d.text((2, 0), text, fill=255)
    arr = (np.array(img) > 96)[::-1]        # PIL rasters top-down; mesh y runs up
    ink = np.flatnonzero(arr.any(axis=1))
    if ink.size:
        arr = arr[ink.min():ink.max() + 1]
    out = np.zeros(shape_px, dtype=bool)
    y0 = mm2px(y_mm)
    out[y0:y0 + arr.shape[0], :] = arr[: max(0, min(arr.shape[0], H - y0)), :]
    return out


def text_ink_extent() -> float:
    """mm from the outer tab end to the far edge of the ID text ink (font-dependent; measured)"""
    txt = text_mask((mm2px(12.0), mm2px(D638["WO"])), SLOT_SIZING_LABEL, y_mm=TEXT_Y)
    rows = np.flatnonzero(txt.any(axis=1))
    return float((rows.max() + 1) * PITCH) if rows.size else TEXT_Y + TEXT_H


def tab_slot_layout():
    """[(x_start, x_end, y_centre, width)] in mm; x from the clamp boundary into the tab, y from the centreline; each
    entry is a stadium slot along the load axis"""
    tab_len, tab_w = GRIP_LEN, D638["WO"]
    n = 3
    w = (tab_w - 2 * TAB_SLOT_EDGE - (n - 1) * TAB_SLOT_LIG) / n
    w = math.floor(w * 10) / 10.0                      # round down to 0.1 mm (ligaments only grow)
    lig = (tab_w - 2 * TAB_SLOT_EDGE - n * w) / (n - 1)
    ys = [-(n - 1) / 2 * (w + lig) + i * (w + lig) for i in range(n)]
    x0 = TAB_SLOT_X_IN
    x1 = tab_len - text_ink_extent() - TAB_SLOT_TEXT_CLEAR
    assert x1 - x0 >= w + 2.0, f"slot length {x1 - x0:.1f} mm"
    return [(x0, x1, y, w) for y in ys]


def cut_tab_slots(mask: np.ndarray) -> np.ndarray:
    """punch the slot layout through both clamp zones"""
    tab_len, tab_w = GRIP_LEN, D638["WO"]
    H, Wp = mask.shape
    g = mm2px(tab_len)
    xs = (np.arange(Wp) + 0.5) * PITCH - tab_w / 2.0
    out = mask.copy()
    for rows, origin, sign in ((slice(0, g), g, -1), (slice(H - g, H), H - g, +1)):
        r = np.arange(rows.start, rows.stop)
        d_in = sign * ((r + 0.5) - origin) * PITCH               # mm into the tab from the clamp boundary
        for x0, x1, yc, w in tab_slot_layout():
            rad = w / 2.0
            ax, bx = x0 + rad, x1 - rad
            dx = np.clip(d_in[:, None], ax, bx)
            slot = (d_in[:, None] - dx) ** 2 + (xs[None, :] - yc) ** 2 <= rad * rad
            out[rows] &= ~slot
    return out


def dogbone(raster, theta: float):
    """specimen mask, outline mask and the number of floating-island pixels removed. raster None = solid dogbone."""
    outline, solid = dogbone_masks()
    lat_zone = outline & ~solid
    if raster is None:
        mask = outline.copy()
    else:
        field = lattice_field(raster, theta, outline.shape) > 0.5
        mask = solid | (lat_zone & field)
        mask = cut_tab_slots(mask)                    # lattice dogbones only
    lab, n = ndi.label(mask, structure=np.ones((3, 3), dtype=int))
    keep = np.unique(np.concatenate([np.unique(lab[solid & mask]), [0]]))   # components touching a clamp zone
    dropped_px = int(mask.sum() - np.isin(lab, keep[keep > 0]).sum())
    mask = np.isin(lab, keep[keep > 0])
    return mask, outline, dropped_px


# ---------------------------------------------------------------- vertical build: print simulation
def print_sim(mask, tol=TOL):
    """bottom-up print simulation (row 0 on the build plate): kept mask, removed mask, unsupported spans, ceiling px"""
    H, W = mask.shape
    kept = np.zeros_like(mask); kept[0] = mask[0]
    struct = np.ones(2 * tol + 1, bool)
    spans, ceiling_px = [], 0
    for z in range(1, H):
        row = mask[z]
        if not row.any():
            continue
        sup = ndi.binary_dilation(kept[z - 1], struct)
        lab, n = ndi.label(row)
        has = np.bincount(lab[row & sup], minlength=n + 1) > 0; has[0] = False
        kr = has[lab]; kept[z] = kr
        uns = kr & ~sup
        if uns.any():
            ceiling_px += int(uns.sum())
            l2, n2 = ndi.label(uns)
            spans.extend(np.bincount(l2.ravel())[1:].tolist())
    return kept, mask & ~kept, spans, ceiling_px


def orient(mask, outline):
    """try both plate ends; return the one with fewer removed pixels, and the statistics of both"""
    g = mm2px(GRIP_LEN)
    out = {}
    for name, m, o in (("row0_at_foot", mask, outline), ("rowH_at_foot", mask[::-1], outline[::-1])):
        kept, removed, spans, ceil = print_sim(m)
        H = m.shape[0]
        tabzone = np.zeros_like(m); tabzone[:g] = True; tabzone[H - g:] = True
        ob = o & ~ndi.binary_erosion(o, iterations=1)
        edge = ndi.binary_dilation(ob, iterations=3)
        lab, n = ndi.label(removed, np.ones((3, 3)))
        interior = text = stubs = 0; ncomp_stub = 0
        for k in range(1, n + 1):
            c = lab == k; px = int(c.sum())
            if (c & tabzone).any():
                text += px
            elif (c & edge).any():
                stubs += px; ncomp_stub += 1
            else:
                interior += px
        solid = int(m.sum())
        out[name] = dict(mask=m, outline=o, kept=kept, removed=removed, removed_px=int(removed.sum()), stub_px=stubs,
                         stub_components=ncomp_stub, interior_px=interior, textcounter_px=text,
                         removed_pct=100 * removed.sum() / solid, max_span_mm=max(spans) * PITCH if spans else 0.0,
                         ceiling_mm=ceil * PITCH)
    best = min(out, key=lambda k: (out[k]["interior_px"], out[k]["removed_px"]))
    return best, out


def coupon_mask():
    """z-overcure gauge coupon (print-accuracy check printed on the vertical plate; not a tensile specimen):
    20 x 31 mm plate with horizontal through-slots 2.0-0.2 mm, round holes 2.0-0.3 mm, vertical slots 0.15-0.8 mm,
    2, 4 and 14 mm bridges and a chamfered corner"""
    W, H = 20.0, 31.0
    m = np.ones((mm2px(H), mm2px(W)), bool)

    def cut(x0, x1, z0, z1):
        m[mm2px(z0):mm2px(z1), mm2px(x0):mm2px(x1)] = False
    z = 2.5
    for h in (2.0, 1.2, 0.8, 0.5, 0.3, 0.2):
        cut(2.0, 8.0, z, z + h); z += h + 1.5
    for d, zc in ((2.0, 18.0), (1.0, 21.0), (0.5, 23.5), (0.3, 25.3)):
        yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
        m &= ~(((xx + 0.5) * PITCH - 5.0) ** 2 + ((yy + 0.5) * PITCH - zc) ** 2 <= (d / 2) ** 2)
    x = 11.0
    for w in (0.15, 0.2, 0.3, 0.5, 0.8):
        cut(x, x + w, 3.0, 11.0); x += w + 0.8
    cut(11.0, 13.0, 13.0, 14.0); cut(11.0, 15.0, 15.5, 16.5)
    cut(3.0, 17.0, 27.5, 28.5)
    tri = np.tri(mm2px(2.0), mm2px(2.0), dtype=bool)
    m[-mm2px(2.0):, :mm2px(2.0)] &= ~tri[::-1]
    return m


# ---------------------------------------------------------------- meshing
def mask_to_mesh(mask: np.ndarray, thickness: float = THICK):
    """contours -> nested polygons -> extrusion (x = width, y = length, z = thickness)"""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient as _orient
    from skimage import measure
    import trimesh

    padded = np.pad(mask.astype(np.float32), 1)
    contours = measure.find_contours(padded, 0.5)
    polys = []
    for c in contours:
        if len(c) < 4:
            continue
        p = Polygon((c[:, ::-1] - 1.0) * PITCH)
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty or p.area < (4 * PITCH) ** 2:
            continue
        polys.append(p.simplify(PITCH * 0.45, preserve_topology=True))
    polys.sort(key=lambda p: p.area, reverse=True)
    # even-odd nesting: even depth = exterior, odd = hole of its smallest container
    bounds = [p.bounds for p in polys]
    parents = []
    for i, p in enumerate(polys):
        depth, parent = 0, None
        rp = p.representative_point()
        rx, ry = rp.x, rp.y
        for j in range(i):
            bx0, by0, bx1, by1 = bounds[j]
            if bx0 <= rx <= bx1 and by0 <= ry <= by1 and polys[j].contains(rp):
                depth += 1
                parent = j
        parents.append((depth, parent))
    exteriors = {}
    for i, (depth, parent) in enumerate(parents):
        if depth % 2 == 0:
            exteriors.setdefault(i, [])
        else:
            exteriors.setdefault(parent, []).append(i)
    meshes = []
    for i, holes in exteriors.items():
        shell = Polygon(polys[i].exterior.coords, [polys[h].exterior.coords for h in holes])
        if not shell.is_valid:
            shell = shell.buffer(0)
        if shell.is_empty:
            continue
        for g in getattr(shell, "geoms", [shell]):
            g = _orient(g, sign=1.0)                  # CCW exterior / CW holes
            m = trimesh.creation.extrude_polygon(g, height=thickness)
            if m.volume < 0:
                m.invert()
            meshes.append(m)
    return trimesh.util.concatenate(meshes)


def engrave_labels(mesh, mask, label, both_faces=True):
    """Engrave the ID ENGRAVE_DEPTH deep at both tab ends (far copy rotated 180 deg), on the z = THICK face and, if
    both_faces, mirrored on the z = 0 face; only where there is material."""
    import trimesh
    T0 = text_mask(mask.shape, label, y_mm=TEXT_Y)
    if ENGRAVE_DILATE:
        T0 = ndi.binary_dilation(T0, iterations=ENGRAVE_DILATE)
    top = (T0 | T0[::-1, ::-1]) & mask
    eps = 0.05
    m_top = mask_to_mesh(top, thickness=ENGRAVE_DEPTH + eps)
    m_top.apply_translation((0, 0, THICK - ENGRAVE_DEPTH))
    cutters = [m_top]
    if both_faces:
        bot = (T0[:, ::-1] | T0[::-1, :]) & mask
        m_bot = mask_to_mesh(bot, thickness=ENGRAVE_DEPTH + eps)
        m_bot.apply_translation((0, 0, -eps))
        cutters.append(m_bot)
    out = trimesh.boolean.difference([mesh] + cutters, engine="manifold")
    assert out.is_watertight and out.volume < mesh.volume, "label engraving failed"
    return out


def _frustum(r0, z0, r1, z1, cx, cy, n=32):
    """convex hull of two circles (a truncated cone)"""
    import trimesh
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.vstack([np.c_[cx + r0 * np.cos(t), cy + r0 * np.sin(t), np.full(n, z0)],
                     np.c_[cx + r1 * np.cos(t), cy + r1 * np.sin(t), np.full(n, z1)]])
    return trimesh.convex.convex_hull(pts)


def build_item_supported(mask, x_mm, y_mm, label=None):
    """part standing on PIL_ROWS_X x PIL_COLS_Y pillars (cylinder + truncated cone tip) above the raft (added by the
    caller); mask rows = build direction. Returns the body, the specimen volume, the support volume and the z of the
    part's bottom face."""
    import trimesh
    mesh = mask_to_mesh(mask)
    if label:
        mesh = engrave_labels(mesh, mask, label)
    M = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)   # X = thickness, Y = width, Z = length
    mesh.apply_transform(M)
    cols = np.flatnonzero(mask[0]); y0, y1 = cols.min() * PITCH, (cols.max() + 1) * PITCH
    z_part = RAFT_T + PIL_H + CONE_H
    parts = [mesh.copy()]; parts[0].apply_translation((0, 0, z_part))
    xs = ([THICK / 2 + (i - (PIL_ROWS_X - 1) / 2) * (THICK - PIL_D) / max(PIL_ROWS_X - 1, 1) for i in range(PIL_ROWS_X)]
          if PIL_ROWS_X > 1 else [THICK / 2])
    ys = [y0 + (y1 - y0) * (j + 0.5) / PIL_COLS_Y for j in range(PIL_COLS_Y)]
    sup_vol = 0.0
    for cx in xs:
        for cy in ys:
            pil = trimesh.creation.cylinder(radius=PIL_D / 2, height=PIL_H + TIP_OVL, sections=32)
            pil.apply_translation((cx, cy, RAFT_T - TIP_OVL + (PIL_H + TIP_OVL) / 2))
            cone = _frustum(PIL_D / 2, RAFT_T + PIL_H - 0.05, TIP_D / 2, z_part + TIP_OVL, cx, cy)
            parts += [pil, cone]; sup_vol += pil.volume + cone.volume
    body = trimesh.boolean.union(parts, engine="manifold")
    assert body.is_watertight, "support union failed"
    body.apply_translation((x_mm, y_mm, 0.0))
    return body, float(mesh.volume), float(sup_vol), z_part


def build_raft(xlo, xhi, ylo, yhi):
    """raft slab with rounded plan-view corners and a 45-degree lead-in around its bottom edge, top face at z = RAFT_T"""
    import trimesh
    from shapely.geometry import box
    c, r = RAFT_CHAMFER, RAFT_CORNER_R

    def rounded(x0, y0, x1, y1, rad):
        rad = min(rad, (x1 - x0) / 2 - 0.01, (y1 - y0) / 2 - 0.01)
        return (box(x0, y0, x1, y1).buffer(-rad, join_style=1).buffer(rad, join_style=1, resolution=12)
                if rad > 0.05 else box(x0, y0, x1, y1))
    top_poly = rounded(xlo, ylo, xhi, yhi, r)
    bot_poly = rounded(xlo + c, ylo + c, xhi - c, yhi - c, max(r - c, 0.3))
    pts = [(x, y, 0.0) for x, y in bot_poly.exterior.coords] + [(x, y, c) for x, y in top_poly.exterior.coords]
    raft = trimesh.convex.convex_hull(np.array(pts))
    if RAFT_T > c:
        slab = trimesh.creation.extrude_polygon(top_poly, RAFT_T - c + 0.05)
        slab.apply_translation((0, 0, c - 0.05))
        raft = trimesh.boolean.union([raft, slab], engine="manifold")
    return raft


# ---------------------------------------------------------------- flat build: supports under the whole bottom face
def flat_support_points(outline, grid, edge):
    """tip centres (x across the width, y along the length, mm, mask frame): rows every <= grid mm along the length,
    in each row columns evenly spaced across the local width, all >= edge mm inside the outline"""
    inner = ndi.binary_erosion(outline, iterations=max(1, mm2px(edge)))
    L = outline.shape[0] * PITCH
    n_rows = int(math.ceil((L - 2 * edge) / grid)) + 1
    pts = []
    for y in np.linspace(edge, L - edge, n_rows):
        r = min(int(y / PITCH), outline.shape[0] - 1)
        cols = np.flatnonzero(inner[r])
        if cols.size == 0:
            continue
        x0, x1 = cols.min() * PITCH, (cols.max() + 1) * PITCH
        n_c = int(math.ceil((x1 - x0) / grid)) + 1
        for x in np.linspace(x0, x1, n_c):
            pts.append((float(x), float(y)))
    return pts
