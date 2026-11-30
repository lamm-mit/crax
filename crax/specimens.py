"""Specimens: boundary conditions, fixed solid/void regions and the specimen builders of the paper.

Finite specimens are open grids loaded by prescribed displacements (``Loading.amplitude`` is the displacement of the
loaded boundary in cell widths). Cracks are seeded as node rows held at ``d = 1``. Names (``specimen`` field of
:class:`~crax.config.Problem`):

``periodic_cell``
    the unit cell (or an ``n x m`` supercell) on a torus under macroscopic strain.
``sent``
    single-edge-notched tension of an ``8 x 9``-cell lattice block: bottom edge on rollers with one pinned node, top
    edge pulled, crack of ``a/W = crack_fraction`` (0.45) at mid-height from the left edge, solid grip strips of
    ``grip_elements`` rows (SI Section S9).
``tension``
    tension of a lattice coupon or dogbone mask: bottom edge clamped, top edge pulled in y with u_x held, solid grip
    strips; no seeded flaw.
``ct``
    compact tension from a mask and geometry (pin-loaded bearing arcs, crack seed from the notch tip), see
    :func:`configure_compact_tension`.
``notched_bending``, ``vnotched_bending``, ``unnotched_bending``
    three-point bending on a pin and a roller (two elements wide each) under a central load patch, slot or V notch
    of depth ``0.2 H`` cut out of the design domain (twins, SI Section S7.2; Wu and Nguyen 2018).
``cantilever_top``, ``cantilever_mid``, ``cantilever_bottom``, ``cantilever_precracked``
    2:1 cantilever anchored by two corner patches of height ``0.1 H``, loaded downward at the top corner, mid-height
    or bottom corner of the free edge; the pre-cracked variant has an edge crack of depth ``0.2 H`` at mid-span.
``sent_shear``, ``sent_mixed``
    single-edge-notched plates with a fixed bottom edge and the top edge displaced in x (shear) or along
    ``(1, 1)/sqrt 2`` (mixed), crack ``a/W = 0.45`` from the free left edge.
``l_bracket``
    Winkler's L-panel: lower-right quadrant removed, bottom of the vertical leg clamped, load upward near the free
    end of the horizontal leg.
``wu_sent_tension``, ``wu_sent_shear``
    the single-edge-notched plates of Wu and Nguyen (2018): ``a/W = 0.5``, a three-node-row (open) notch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .config import Disorder, Loading, Problem
from .homogenization import PeriodicCellSolver
from .mesh import DTYPE
from .solver import FractureSolver

FINITE_SPECIMENS = (
    "sent", "tension", "ct",
    "notched_bending", "vnotched_bending", "unnotched_bending",
    "cantilever_top", "cantilever_mid", "cantilever_bottom", "cantilever_precracked",
    "sent_shear", "sent_mixed", "l_bracket",
    "wu_sent_tension", "wu_sent_shear",
)
SPECIMENS = ("periodic_cell",) + FINITE_SPECIMENS

CRACK_FRACTION = 0.45            # a/W of the seeded crack of the SENT specimens
SINGLE_ROW_CRACK = 0.51          # crack node band half-thickness in elements: one node row
OPEN_NOTCH = 1.01                # three node rows = two fully degraded element rows (an open notch)
WINKLER_LOAD_X = 0.94            # Winkler (2001): load 30 mm from the free end of a 500 mm panel
CANTILEVER_CORNER_FRACTION = 0.10
NOTCH_HALF_WIDTH = 0.0125        # bending slot half-width as a fraction of the span (Wu: 0.1 / 8 mm)
CT_ARC_DEG = 15.0                # half-angle of the pin bearing arcs of every compact-tension specimen of the paper

#: Load programs of the paper's specimens (``Loading.amplitude`` = displacement of a finite specimen in cell widths,
#: macroscopic strain of a supercell), used by :func:`make_specimen` when no ``loading`` is given: SENT
#: ``configs/evaluation/sent.json`` (the 8 x 5 regular-hexagon block used 0.087), supercells ``supercell.json``,
#: compact tension ``compact_tension.json`` (production material; the printed regime used 0.09 in 90 x 6).
PAPER_SPECIMEN_LOADING = {
    "sent": Loading(amplitude=0.09, steps=68, sweeps=6),
    "supercell": Loading(amplitude=0.02, steps=68, sweeps=6),
    "ct": Loading(amplitude=0.24, steps=96, sweeps=6),
}


def make_solver(problem: Problem, loading: Loading, crack_fraction: float = CRACK_FRACTION,
                crack_band: float = SINGLE_ROW_CRACK):
    """Solver for ``problem.specimen`` with its boundary conditions applied (``ct`` needs
    :func:`configure_compact_tension` afterwards)."""
    if problem.specimen == "periodic_cell":
        return PeriodicCellSolver(problem, loading)
    if problem.specimen not in FINITE_SPECIMENS:
        raise ValueError(f"unknown specimen {problem.specimen!r}; expected one of {SPECIMENS}")
    solver = FractureSolver(problem, loading)
    if problem.specimen != "ct":
        apply_boundary_conditions(solver, problem.specimen, crack_fraction=crack_fraction, crack_band=crack_band)
    return solver


def apply_boundary_conditions(solver, specimen: str, crack_fraction: float = CRACK_FRACTION,
                              crack_band: float = SINGLE_ROW_CRACK):
    """Supports, loaded dofs and seeded cracks of a finite specimen."""
    c = solver.coords
    x, y = c[:, 0], c[:, 1]
    w, hgt, h = solver.width, solver.height, solver.h
    tol = 0.51 * h
    solver.set_fixed_damage_nodes(jnp.array([], dtype=jnp.int32))

    bottom = jnp.where(jnp.abs(y) <= tol)[0]
    top = jnp.where(jnp.abs(y - hgt) <= tol)[0]

    if specimen == "tension":
        support = jnp.concatenate([2 * bottom, 2 * bottom + 1, 2 * top])
        solver.set_displacement_bcs(support, 2 * top + 1, jnp.ones(top.shape, dtype=DTYPE))
        return solver

    if specimen in ("notched_bending", "vnotched_bending", "unnotched_bending"):
        # pin (u_x = u_y = 0) and roller (u_y = 0) on 2-element patches, central 4-element load patch
        pad = 2.0 * h
        pin = jnp.where((jnp.abs(y) <= tol) & (x <= pad + tol))[0]
        roller = jnp.where((jnp.abs(y) <= tol) & (x >= w - pad - tol))[0]
        load_nodes = jnp.where((jnp.abs(y - hgt) <= tol) & (jnp.abs(x - 0.5 * w) <= pad + tol))[0]
        support = jnp.concatenate([2 * pin, 2 * pin + 1, 2 * roller + 1])
        solver.set_displacement_bcs(support, 2 * load_nodes + 1, -jnp.ones(load_nodes.shape, dtype=DTYPE))
        if specimen != "unnotched_bending":
            crack_nodes = jnp.where((jnp.abs(x - 0.5 * w) <= tol) & (y <= 0.20 * hgt + tol))[0]
            solver.set_fixed_damage_nodes(crack_nodes)
        return solver

    if specimen == "l_bracket":
        clamp = jnp.where((jnp.abs(y) <= tol) & (x <= 0.50 * w + tol))[0]
        support = jnp.concatenate([2 * clamp, 2 * clamp + 1])
        load_half_width = max(2.0 * h, 0.020 * w)
        load_nodes = jnp.where(
            (jnp.abs(y - 0.50 * hgt) <= tol)
            & (jnp.abs(x - WINKLER_LOAD_X * w) <= load_half_width + tol)
        )[0]
        solver.set_displacement_bcs(support, 2 * load_nodes + 1, jnp.ones(load_nodes.shape, dtype=DTYPE))
        return solver

    if specimen.startswith("cantilever"):
        corner = CANTILEVER_CORNER_FRACTION * hgt
        anchor = jnp.where((jnp.abs(x) <= tol) & ((y <= corner + tol) | (y >= hgt - corner - tol)))[0]
        support = jnp.concatenate([2 * anchor, 2 * anchor + 1])
        load_width = max(4.0 * h, 0.060 * w)
        if specimen == "cantilever_mid":
            load_nodes = jnp.where((jnp.abs(x - w) <= tol) & (jnp.abs(y - 0.5 * hgt) <= 0.5 * load_width + tol))[0]
        elif specimen == "cantilever_bottom":
            load_nodes = jnp.where((jnp.abs(x - w) <= tol) & (y <= load_width + tol))[0]
        else:
            load_nodes = jnp.where((jnp.abs(y - hgt) <= tol) & (x >= w - load_width - tol))[0]
        solver.set_displacement_bcs(support, 2 * load_nodes + 1, -jnp.ones(load_nodes.shape, dtype=DTYPE))
        if specimen == "cantilever_precracked":
            crack_nodes = jnp.where((jnp.abs(x - 0.5 * w) <= tol) & (y >= 0.80 * hgt - tol))[0]
            solver.set_fixed_damage_nodes(crack_nodes)
        return solver

    if specimen in ("wu_sent_tension", "wu_sent_shear", "sent_shear", "sent_mixed"):
        support = jnp.concatenate([2 * bottom, 2 * bottom + 1])
        if specimen == "wu_sent_tension":
            support = jnp.concatenate([support, 2 * top])
            solver.set_displacement_bcs(support, 2 * top + 1, jnp.ones(top.shape, dtype=DTYPE))
        elif specimen in ("wu_sent_shear", "sent_shear"):
            support = jnp.concatenate([support, 2 * top + 1])
            solver.set_displacement_bcs(support, 2 * top, jnp.ones(top.shape, dtype=DTYPE))
        else:
            mixed_dofs = jnp.concatenate([2 * top, 2 * top + 1])
            solver.set_displacement_bcs(support, mixed_dofs,
                                        (1.0 / math.sqrt(2.0)) * jnp.ones(mixed_dofs.shape, dtype=DTYPE))
        wu = specimen.startswith("wu_")
        a_over_w = 0.5 if wu else crack_fraction
        ctol = (OPEN_NOTCH if wu else crack_band) * h
        crack_nodes = jnp.where((jnp.abs(y - 0.5 * hgt) <= ctol) & (x <= a_over_w * w + tol))[0]
        solver.set_fixed_damage_nodes(crack_nodes)
        return solver

    if specimen == "sent":
        ctol = crack_band * h
        crack_nodes = jnp.where((jnp.abs(y - 0.5 * hgt) <= ctol) & (x <= crack_fraction * w + tol))[0]
        anchor = bottom[jnp.argmin(jnp.abs(x[bottom] - 0.5 * w))]
        support = jnp.concatenate([2 * bottom + 1, jnp.asarray([2 * anchor], dtype=jnp.int32)])
        solver.set_displacement_bcs(support, 2 * top + 1, jnp.ones(top.shape, dtype=DTYPE))
        solver.set_fixed_damage_nodes(crack_nodes)
        return solver

    raise ValueError(f"no boundary conditions for specimen {specimen!r}")


def design_masks(solver, specimen: str, grip_elements: int = 2):
    """Element masks ``(solid, void)`` of regions the design may not change (pads, grips, notches)."""
    empty = jnp.zeros((solver.nely, solver.nelx), dtype=bool)
    if specimen == "periodic_cell":
        return empty, empty
    centers = solver.element_centers_grid()
    x = centers[..., 0]
    y = centers[..., 1]
    w, hgt, h = solver.width, solver.height, solver.h
    solid_mask = empty
    void_mask = empty
    if specimen == "tension":
        solid_mask = (y <= grip_elements * solver.h) | (y >= solver.height - grip_elements * solver.h)
    elif specimen in ("notched_bending", "vnotched_bending", "unnotched_bending"):
        pad = 2.0 * h
        support_pads = (y <= 2.0 * h) & ((x <= pad) | (x >= w - pad))
        load_pad = (y >= hgt - 2.0 * h) & (jnp.abs(x - 0.5 * w) <= pad)
        solid_mask = support_pads | load_pad
        if specimen == "notched_bending":
            # the notch is a slot cut out of the bottom middle, so the crack must start at its tip
            void_mask = (jnp.abs(x - 0.5 * w) <= NOTCH_HALF_WIDTH * w + 0.01 * h) & (y <= 0.20 * hgt)
        elif specimen == "vnotched_bending":
            # Wu and Nguyen 2018 Fig. 14: triangular notch 2.5 % of the span wide at the face, 0.2 H deep
            depth = 0.20 * hgt
            void_mask = (jnp.abs(x - 0.5 * w) <= NOTCH_HALF_WIDTH * w * (1.0 - y / depth) + 0.01 * h) & (y <= depth)
    elif specimen == "l_bracket":
        support_width = max(float(grip_elements), 1.0) * h
        load_half_width = max(2.0 * h, 0.020 * w)
        void_mask = (x >= 0.50 * w) & (y <= 0.50 * hgt)
        support_pad = (y <= support_width) & (x <= 0.50 * w)
        load_pad = ((y >= 0.50 * hgt) & (y <= 0.50 * hgt + support_width)
                    & (jnp.abs(x - WINKLER_LOAD_X * w) <= load_half_width))
        solid_mask = support_pad | load_pad
    elif specimen.startswith("cantilever"):
        strip = max(float(grip_elements), 1.0) * h
        corner = CANTILEVER_CORNER_FRACTION * hgt
        anchor_pad = (x <= strip) & ((y <= corner) | (y >= hgt - corner))
        load_width = max(4.0 * h, 0.060 * w)
        if specimen == "cantilever_mid":
            load_pad = (x >= w - strip) & (jnp.abs(y - 0.5 * hgt) <= 0.5 * load_width)
        elif specimen == "cantilever_bottom":
            load_pad = (x >= w - strip) & (y <= load_width)
        else:
            load_pad = (y >= hgt - strip) & (x >= w - load_width)
        solid_mask = anchor_pad | load_pad
    elif specimen in ("sent", "wu_sent_tension", "wu_sent_shear", "sent_shear", "sent_mixed"):
        strip_width = max(float(grip_elements), 1.0) * h
        solid_mask = (y <= strip_width) | (y >= hgt - strip_width)
    elif specimen == "ct":
        return empty, empty
    else:
        raise ValueError(f"no design masks for specimen {specimen!r}")
    return solid_mask, void_mask & (~solid_mask)


# ---------------------------------------------------------------------------------------------------------------
# Compact tension
# ---------------------------------------------------------------------------------------------------------------
def e399_factor(alpha: float) -> float:
    """ASTM E399 compact-tension geometry factor ``f(a/W)``, ``K = P f / (B sqrt W)``; ``f(0.5) = 9.66``."""
    a = float(alpha)
    return (2 + a) * (0.886 + 4.64 * a - 13.32 * a ** 2 + 14.72 * a ** 3 - 5.6 * a ** 4) / (1 - a) ** 1.5


def configure_compact_tension(solver, mask: np.ndarray, geometry: dict, a_over_w: float = 0.50,
                              arc_deg: float = CT_ARC_DEG, crack_rows: int = 1, bearing_delta: float = 0.3) -> dict:
    """Pin-loaded CT boundary conditions and crack seed on a mask-built CT grid (SI Section S9).

    ``mask`` ``(nely, nelx)`` bool is the specimen (True = material); ``geometry`` gives, in cell widths,
    ``hole_radius``, ``hole_x``, ``hole_y`` (lower, upper), ``W``, ``crack_plane_y`` and ``notch_tip_x``. The bearing
    arc (``+-arc_deg`` about the vertical; 15 degrees in every CT specimen of the paper) of each hole boundary moves
    rigidly in y (upper pin ``+u``, lower pin 0), with ``u_x`` held only at each arc apex. A crack of ``crack_rows``
    node rows runs on the crack plane from the notch tip to ``a = a_over_w W`` from the load line. The solid ring of width ``bearing_delta`` around each hole is
    recorded in ``solver.ct_bearing_elements``; :class:`Specimen` multiplies its strength and toughness by
    ``bearing_factor`` so that the idealized rigid pin contact does not damage the frame.
    """
    h = float(solver.h)
    nelx, nely = int(solver.nelx), int(solver.nely)
    assert mask.shape == (nely, nelx), (mask.shape, nely, nelx)
    r, hx = float(geometry["hole_radius"]), float(geometry["hole_x"])
    hy_lo, hy_up = (float(v) for v in geometry["hole_y"])
    W = float(geometry["W"])
    xe = (np.arange(nelx) + 0.5) * h
    ye = (np.arange(nely) + 0.5) * h
    XE, YE = np.meshgrid(xe, ye)
    hole_e = ((XE - hx) ** 2 + (YE - hy_lo) ** 2 <= r * r) | ((XE - hx) ** 2 + (YE - hy_up) ** 2 <= r * r)
    solid_e = mask & ~hole_e

    def touches(e):  # node grid (nely+1, nelx+1): any of the 4 adjacent elements
        p = np.pad(e, 1)
        return p[:-1, :-1] | p[1:, :-1] | p[:-1, 1:] | p[1:, 1:]

    boundary = touches(hole_e) & touches(solid_e)
    XN, YN = np.meshgrid(np.arange(nelx + 1) * h, np.arange(nely + 1) * h)
    cos_a = math.cos(math.radians(arc_deg))
    near_up = (XN - hx) ** 2 + (YN - hy_up) ** 2 <= (r + 2 * h) ** 2
    near_lo = (XN - hx) ** 2 + (YN - hy_lo) ** 2 <= (r + 2 * h) ** 2
    arc_up = boundary & near_up & (YN - hy_up >= r * cos_a)
    arc_lo = boundary & near_lo & (YN - hy_lo <= -r * cos_a)
    nid = lambda jj, ii: (nely + 1) * ii + jj      # node numbering (nely+1) ix + iy
    ju, iu = np.nonzero(arc_up)
    jl, il = np.nonzero(arc_lo)
    assert ju.size >= 5 and jl.size >= 5, f"pin arcs too small: {ju.size}, {jl.size}"
    up_nodes, lo_nodes = nid(ju, iu), nid(jl, il)
    k_up = int(np.argmin(np.abs(XN[ju, iu] - hx) - 1e-6 * YN[ju, iu]))   # apex: top of the upper hole
    k_lo = int(np.argmin(np.abs(XN[jl, il] - hx) + 1e-6 * YN[jl, il]))   # bottom of the lower hole
    up_apex, lo_apex = int(up_nodes[k_up]), int(lo_nodes[k_lo])
    support = np.concatenate([2 * lo_nodes + 1, [2 * lo_apex, 2 * up_apex]])
    solver.set_displacement_bcs(jnp.asarray(support, dtype=jnp.int32), jnp.asarray(2 * up_nodes + 1, dtype=jnp.int32),
                                jnp.ones(up_nodes.shape, dtype=DTYPE))
    rows = max(1, int(crack_rows))
    yc = float(geometry["crack_plane_y"])
    jc = int(round(yc / h))
    js = [jc + d for d in range(-(rows // 2), rows - rows // 2)]
    x_tip_notch = float(geometry["notch_tip_x"])
    x_crack = hx + float(a_over_w) * W
    ii = np.nonzero((np.arange(nelx + 1) * h >= x_tip_notch - 2 * h) & (np.arange(nelx + 1) * h <= x_crack + 0.51 * h))[0]
    crack = np.array([nid(j, i) for j in js for i in ii], dtype=np.int64)
    solver.set_fixed_damage_nodes(jnp.asarray(crack, dtype=jnp.int32))
    ring = solid_e & (((XE - hx) ** 2 + (YE - hy_lo) ** 2 <= (r + bearing_delta) ** 2)
                      | ((XE - hx) ** 2 + (YE - hy_up) ** 2 <= (r + bearing_delta) ** 2))
    solver.ct_bearing_elements = ring.T.ravel()
    return {"pin_arc_deg": arc_deg, "upper_arc_nodes": int(up_nodes.size), "lower_arc_nodes": int(lo_nodes.size),
            "bearing_ring_cells": bearing_delta, "bearing_ring_elements": int(ring.sum()),
            "crack_rows": rows, "crack_y": float(jc * h), "crack_x_from": float(ii[0] * h),
            "crack_x_to": float(ii[-1] * h), "a_over_W": float(a_over_w), "a_cells": float(a_over_w) * W,
            "W_cells": W, "e399_f": e399_factor(a_over_w)}


# ---------------------------------------------------------------------------------------------------------------
# Specimen builder
# ---------------------------------------------------------------------------------------------------------------
def rotated_tiling(x_cell: np.ndarray, nx: int, ny: int, theta_deg: float) -> np.ndarray:
    """Tile a cell raster ``nx x ny`` times and rotate the pattern by ``theta_deg`` (counterclockwise) inside the
    fixed specimen window, as a rotated lattice printed into the same coupon (cells at the edges are cut).

    Pixels are square in physical units, so a pixel rotation is a physical rotation; grey interpolated values are
    re-sharpened by the filter and projection. Angle convention of finite specimens: the load is along the raster
    rows (solver y), so the cell x axis lies across the load at ``theta = 0`` and along it at 90 degrees; the
    periodic-cell direction is ``phi = (theta - 90) mod 180``.
    """
    if abs(theta_deg) < 1e-12:
        return np.tile(x_cell, (ny, nx))
    from scipy import ndimage as ndi
    cy_px, cx_px = x_cell.shape
    Wpx, Hpx = nx * cx_px, ny * cy_px
    diag = int(np.ceil(np.hypot(Wpx, Hpx)))
    tx = int(np.ceil(diag / cx_px)) + 2
    ty = int(np.ceil(diag / cy_px)) + 2
    big = np.tile(x_cell, (ty, tx))
    rot = ndi.rotate(big, float(theta_deg), reshape=False, order=1, mode="grid-wrap")
    cy, cx = rot.shape[0] // 2, rot.shape[1] // 2
    out = rot[cy - Hpx // 2: cy - Hpx // 2 + Hpx, cx - Wpx // 2: cx - Wpx // 2 + Wpx]
    assert out.shape == (Hpx, Wpx)
    return np.clip(out, 0.0, 1.0)


@dataclass
class Specimen:
    """A design placed in a specimen, ready to simulate.

    ``solver`` is the configured solver, ``x`` the design variables on the specimen grid (pads and grips solid),
    ``beta`` the projection sharpness, ``disorder`` the disorder model of fresh realizations on this grid (mode cap
    scaled with the specimen area, as in the paper), ``info`` geometry and protocol facts.
    """

    kind: str
    solver: Any
    x: Any
    beta: float
    disorder: Disorder
    info: dict = field(default_factory=dict)
    bearing_factor: float = 100.0

    def realizations(self, seed: int, n_samples: int) -> dict:
        """``n_samples`` fresh realizations of seed ``seed`` on the specimen grid."""
        from .disorder import sample
        return sample(self.solver, int(n_samples), jax.random.PRNGKey(int(seed)), self.disorder)

    def simulate(self, strength_multiplier=None, toughness_multiplier=None, history: bool = False):
        """Load history on one realization (multipliers in element order; None = deterministic).

        Returns the response dict of ``forward_sample`` (or of :func:`crax.grid_solver.forward_compact_tension` for
        ``ct``).
        """
        ne = self.solver.ne
        s = jnp.ones(ne, dtype=DTYPE) if strength_multiplier is None else jnp.asarray(strength_multiplier, dtype=DTYPE)
        t = jnp.ones(ne, dtype=DTYPE) if toughness_multiplier is None else jnp.asarray(toughness_multiplier,
                                                                                      dtype=DTYPE)
        beta_v = jnp.asarray(self.beta, dtype=DTYPE)
        eta_v = jnp.asarray(self.solver.eta_intermediate, dtype=DTYPE)
        if self.kind == "ct":
            from .grid_solver import forward_compact_tension
            ring = getattr(self.solver, "ct_bearing_elements", None)
            if ring is not None and self.bearing_factor != 1.0:
                ring = jnp.asarray(ring)
                s = jnp.where(ring, self.bearing_factor, 1.0) * s
                t = jnp.where(ring, self.bearing_factor, 1.0) * t
            return forward_compact_tension(self.solver, self.x, s, t, beta_v, eta_v, progress=bool(history))
        fwd = self.solver.forward_sample_with_u_history if history else self.solver.forward_sample
        return fwd(self.x, s, t, beta=beta_v, eta=eta_v)


def make_specimen(kind: str, design_x, beta: float = 1024.0, problem: Optional[Problem] = None,
                  loading: Optional[Loading] = None, tiling=(1, 1), angle: float = 0.0, mask=None,
                  ct_geometry: Optional[dict] = None, crack_fraction: float = CRACK_FRACTION,
                  crack_band: float = SINGLE_ROW_CRACK, disorder: Optional[Disorder] = None,
                  grip_elements: int = 50, ct_options: Optional[dict] = None) -> Specimen:
    """Place a cell design (design variables, ``(nely, nelx)``) in a specimen.

    * ``"supercell"``: periodic ``tiling = (nx, ny)`` supercell (design tiled, element size and ``l`` unchanged,
      fresh periodic realizations with ``max(256, 256 nx ny)`` modes).
    * ``"sent"`` / ``"tension"``: the cell tiled ``nx x ny`` (rotated by ``angle``) in a finite block, grips solid; or
      a precomputed specimen ``mask`` (a dogbone raster, one element per pixel at the cell resolution), used directly
      as design field. Fresh periodic realizations with ``max(256, 256 ceil(area))`` modes.
    * ``"ct"``: compact tension from ``mask`` and ``ct_geometry`` (:func:`configure_compact_tension`).

    ``problem`` supplies material, ``l``, floors and filter (its grid fields are replaced); ``loading`` the load
    program (``amplitude`` = displacement for finite specimens). Without ``loading``, ``sent``, ``supercell`` and
    ``ct`` get the paper's load program (:data:`PAPER_SPECIMEN_LOADING`: SENT 0.09 in 68 x 6, supercell 2 % in
    68 x 6, compact tension 0.24 in 96 x 6); ``tension`` needs an explicit ``loading`` (the printed-regime dogbone of
    the paper: 2.0 in 160 x 6, ``configs/evaluation/printed_regime_dogbone.json``). ``grip_elements`` is the depth of
    the solid grip strips of tiled ``sent``/``tension`` blocks (paper: 50 elements = half a cell). SENT specimens of
    the paper: tiling ``(8, 9)``, 12 angles. ``ct_options`` are keyword arguments of
    :func:`configure_compact_tension` (defaults: ``a_over_w = 0.5``, bearing arcs ``arc_deg = 15``, one crack row,
    bearing ring 0.3 cell) plus ``bearing_factor`` (100).
    """
    if kind not in ("supercell", "sent", "tension", "ct"):
        raise ValueError("make_specimen builds 'supercell', 'sent', 'tension' and 'ct'; use make_solver for the "
                         "standard problems")
    problem = Problem() if problem is None else problem
    if loading is None:
        if kind not in PAPER_SPECIMEN_LOADING:
            raise ValueError(f"make_specimen({kind!r}) needs an explicit loading (no paper default for this kind)")
        loading = PAPER_SPECIMEN_LOADING[kind]
    disorder = Disorder() if disorder is None else disorder
    x_cell = np.asarray(design_x, dtype=np.float64)
    base_nely, base_nelx = x_cell.shape
    nx, ny = (int(v) for v in tiling)
    if kind == "supercell":
        prob = replace(problem, specimen="periodic_cell", nelx=nx * base_nelx, nely=ny * base_nely,
                       width=float(nx) * problem.width)
        solver = PeriodicCellSolver(prob, loading)
        x = jnp.asarray(np.tile(x_cell, (ny, nx)), dtype=DTYPE)
        dis = replace(disorder, max_modes=int(max(256, 256 * nx * ny)))
        return Specimen(kind, solver, x, float(beta), dis, {"tiling": (nx, ny), "cells": nx * ny})
    if mask is not None:
        mask = np.asarray(mask)
        nelx_tot, nely_tot = int(mask.shape[1]), int(mask.shape[0])
        width = float(nelx_tot) / float(base_nelx)
        area = width * (nely_tot / base_nelx)
    else:
        nelx_tot, nely_tot = nx * base_nelx, ny * base_nely
        width = float(nx)
        area = float(nx) * (float(ny) * base_nely / base_nelx)
    if kind == "ct" and (mask is None or ct_geometry is None):
        raise ValueError("a compact-tension specimen needs mask and ct_geometry")
    prob = replace(problem, specimen=kind, nelx=nelx_tot, nely=nely_tot, width=width * problem.width)
    if kind == "ct":
        prob = replace(prob, cg_maxiter=max(int(prob.cg_maxiter), 60000))
    solver = make_solver(prob, loading, crack_fraction=crack_fraction, crack_band=crack_band)
    info = {"tiling": (nx, ny), "width": solver.width, "height": solver.height, "h": solver.h, "area_cells": area}
    bearing_factor = 100.0
    if kind == "ct":
        opts = dict(ct_options or {})
        bearing_factor = float(opts.pop("bearing_factor", 100.0))
        info.update(configure_compact_tension(solver, mask.astype(bool), ct_geometry, **opts))
        x = jnp.asarray(mask, dtype=DTYPE)
    elif mask is not None:
        x = jnp.asarray(mask, dtype=DTYPE)
    else:
        solid, _ = design_masks(solver, kind, int(grip_elements))
        x = jnp.asarray(np.where(np.asarray(solid), 1.0, rotated_tiling(x_cell, nx, ny, angle)), dtype=DTYPE)
    dis = replace(disorder, max_modes=int(max(256, 256 * math.ceil(area))))
    return Specimen(kind, solver, x, float(beta), dis, info, bearing_factor=bearing_factor)
