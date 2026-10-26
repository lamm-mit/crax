"""Morphometric descriptors of a binary periodic cell (solid = True), as used for cellular tissues, foams and trabecular
bone (SI "Morphometric descriptors", Table "The 21 size-free morphometric descriptors").

All statistics are computed on the torus: the cell is tiled 3 x 3 and read from the central copy.
  pores     4-connected void components that avoid the border of the tiling and have their centroid in the central copy:
            number per cell, equivalent-diameter mean, polydispersity (CV of the equivalent diameter), bimodality (Sarle's
            coefficient of log area), area-weighted elongation and circularity, nematic alignment of the pore axes,
            percolating-void share (void outside closed pores; 0 for a closed-cell structure)
  topology  neighbors per pore n (pores whose owned solid regions, by nearest-pore assignment, share >= 3 element edges):
            <n>, topological disorder mu2 = var(n) (0 for a regular lattice, about 1.8 for Poisson-Voronoi), Lewis-law
            correlation of area and n; skeleton (Zhang-Suen) junction degree <z>, shares of 3- and >= 4-fold junctions,
            dangling ends
  struts    local thickness (2 x distance to the void, on the skeleton): mean, between-strut CV of each strut's median
            thickness, junction-to-strut thickness ratio, strut length and slenderness
  texture   two-point autocovariance C(r) on the torus (FFT): 1/e correlation length xi, depth of the first
            anticorrelation dip, anisotropy of the central lobe (C > 0.3); interface fabric: structure-tensor anisotropy of
            the gradient of the image smoothed over one element, and the 2-, 4- and 6-fold orientational order q2, q4, q6
            of the interface normals
Lengths are in elements of the 100-element cell; per-cell counts use the square-cell area (10^4 elements).
"""
import math

import numpy as np
from scipy import ndimage
from skimage.measure import label as sklabel
from skimage.measure import regionprops
from skimage.morphology import skeletonize

K8 = np.ones((3, 3), int)


def tiles(a, k=3):
    return np.tile(a, (k, k))


def central(a, ny, nx):
    return a[ny:2 * ny, nx:2 * nx]


def pores(solid):
    """Pore statistics and pore-neighbor topology."""
    ny, nx = solid.shape; cell_area = ny * nx
    T = tiles(~solid); lab = sklabel(T, connectivity=1)
    props = regionprops(lab)
    H, W = T.shape
    keep = []
    for p in props:
        r0, c0, r1, c1 = p.bbox; cy, cx = p.centroid
        touches = r0 == 0 or c0 == 0 or r1 == H or c1 == W
        if touches:
            continue
        if ny <= cy < 2 * ny and nx <= cx < 2 * nx:
            keep.append(p)
    void_area = float((~solid).sum())
    fin_area = float(sum(p.area for p in keep))
    perc_area = max(void_area - fin_area, 0.0)                       # void not in finite pores = percolating channels
    out = dict(void_percolating_frac=perc_area / max(void_area, 1.0), n_pores=len(keep) * 1e4 / cell_area)
    if len(keep) >= 1:
        A = np.array([p.area for p in keep], float); d = 2 * np.sqrt(A / np.pi)
        el = np.array([math.sqrt(p.inertia_tensor_eigvals[0] / max(p.inertia_tensor_eigvals[1], 1e-9)) for p in keep])
        circ = np.array([4 * math.pi * p.area / max(p.perimeter_crofton, 1e-9) ** 2 for p in keep])
        th = np.array([p.orientation for p in keep])
        out.update(pore_d_mean=float(d.mean()), pore_d_cv=float(d.std() / d.mean()) if len(d) > 1 else 0.0,
                   pore_elong=float(np.average(el, weights=A)), pore_circ=float(np.average(np.clip(circ, 0, 1.2), weights=A)),
                   pore_align=float(abs(np.sum(A * np.exp(2j * th))) / A.sum()) if len(A) > 1 else 1.0)
        la = np.log(A)
        if len(la) >= 4 and la.std() > 0:
            g = float(((la - la.mean()) ** 3).mean() / la.std() ** 3); k = float(((la - la.mean()) ** 4).mean() / la.std() ** 4 - 3)
            n = len(la); out["pore_bimodality"] = (g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
        else:
            out["pore_bimodality"] = np.nan
        # neighbors: nearest-pore ownership of every solid element (Euclidean), adjacency across ownership boundaries
        _, ind = ndimage.distance_transform_edt(lab == 0, return_indices=True)
        own = lab[ind[0], ind[1]]
        pairs = {}
        for sh in ((0, 1), (1, 0)):
            a = own[: H - sh[0], : W - sh[1]]; b = own[sh[0]:, sh[1]:]
            m = (a != b) & (a > 0) & (b > 0)
            for u, v in zip(a[m], b[m]):
                key = (min(u, v), max(u, v)); pairs[key] = pairs.get(key, 0) + 1
        nb = {p.label: set() for p in keep}
        for (u, v), c in pairs.items():
            if c < 3:
                continue
            if u in nb: nb[u].add(v)
            if v in nb: nb[v].add(u)
        nn = np.array([len(nb[p.label]) for p in keep], float)
        out.update(n_mean=float(nn.mean()), mu2=float(nn.var()),
                   lewis_r=float(np.corrcoef(A, nn)[0, 1]) if len(A) > 2 and nn.std() > 0 and A.std() > 0 else np.nan)
    return out


def skeleton(solid):
    """Skeleton junctions, dangling ends and strut thickness statistics."""
    ny, nx = solid.shape
    Ts = tiles(solid); sk = skeletonize(Ts); dist = ndimage.distance_transform_edt(Ts)
    nbh = ndimage.convolve(sk.astype(int), K8, mode="constant") - sk
    J = sk & (nbh >= 3); E = sk & (nbh == 1)
    jl, nj = ndimage.label(J, structure=K8)
    rest = sk & ~ndimage.binary_dilation(J, structure=K8)
    bl, nbr = ndimage.label(rest, structure=K8)
    # junction degree: number of skeleton branches touching each junction cluster in the central copy
    deg = []
    cen = ndimage.center_of_mass(J, jl, range(1, nj + 1)) if nj else []
    for k, (cy, cx) in enumerate(cen, start=1):
        if not (ny <= cy < 2 * ny and nx <= cx < 2 * nx):
            continue
        sl = ndimage.find_objects((jl == k).astype(int))[0]
        y0, y1 = max(sl[0].start - 3, 0), sl[0].stop + 3; x0, x1 = max(sl[1].start - 3, 0), sl[1].stop + 3
        sub = jl[y0:y1, x0:x1] == k
        ring = ndimage.binary_dilation(sub, structure=K8, iterations=2) & ~sub
        touching = np.unique(bl[y0:y1, x0:x1][ring & (bl[y0:y1, x0:x1] > 0)])
        deg.append(len(touching))
    deg = np.array(deg, float)
    # struts (skeleton branches) with their centroid in the central copy
    th_str, len_str = [], []
    objs = ndimage.find_objects(bl)
    for k, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        m = bl[sl] == k; ys, xs = np.nonzero(m); cy, cx = ys.mean() + sl[0].start, xs.mean() + sl[1].start
        if not (ny <= cy < 2 * ny and nx <= cx < 2 * nx):
            continue
        t = 2 * dist[sl][m]; th_str.append(np.median(t)); len_str.append(m.sum() * 1.12)
    th_str, len_str = np.array(th_str), np.array(len_str)
    jt = 2 * dist[J & np.pad(np.ones((ny, nx), bool), ((ny, ny), (nx, nx)))]
    cell = ny * nx / 1e4
    out = dict(junctions_per_cell=float((deg.size) / cell), dangling_per_cell=float(central(E, ny, nx).sum() / cell),
               z_mean=float(deg.mean()) if deg.size else np.nan, z3_frac=float((deg == 3).mean()) if deg.size else np.nan,
               z4p_frac=float((deg >= 4).mean()) if deg.size else np.nan)
    if th_str.size:
        out.update(strut_t_mean=float(th_str.mean()), strut_t_cv=float(th_str.std() / th_str.mean()) if th_str.size > 1 else 0.0,
                   strut_len_mean=float(len_str.mean()), slenderness=float(len_str.mean() / th_str.mean()),
                   junction_strut_t_ratio=float(np.median(jt) / np.median(th_str)) if jt.size else np.nan)
    return out


def texture(solid):
    """Two-point autocovariance and interface fabric."""
    ny, nx = solid.shape; phi = solid.mean()
    f = np.fft.fft2(solid - phi); C = np.fft.ifft2(np.abs(f) ** 2).real / solid.size
    C = np.fft.fftshift(C) / (phi * (1 - phi))
    yy, xx = np.mgrid[0:ny, 0:nx]; ry, rx = yy - ny // 2, xx - nx // 2; r = np.hypot(ry, rx)
    rb = np.arange(0, min(ny, nx) // 2); prof = np.array([C[(r >= a - 0.5) & (r < a + 0.5)].mean() for a in rb])
    below = np.nonzero(prof < 1 / math.e)[0]; xi = float(below[0]) if below.size else np.nan
    if below.size and below[0] > 0:
        i = below[0]; xi = float(i - 1 + (prof[i - 1] - 1 / math.e) / (prof[i - 1] - prof[i]))
    dip = float(prof[int(math.ceil(xi)):].min()) if below.size else np.nan
    lobe = (C > 0.3) & (r < min(ny, nx) / 3)
    lab, _ = ndimage.label(lobe); lobe = lab == lab[ny // 2, nx // 2]
    w = C[lobe]; M = np.array([[np.sum(w * rx[lobe] ** 2), np.sum(w * rx[lobe] * ry[lobe])], [np.sum(w * rx[lobe] * ry[lobe]), np.sum(w * ry[lobe] ** 2)]])
    ev = np.sort(np.linalg.eigvalsh(M))
    # interface fabric from the gradient of a lightly smoothed (periodic) image
    g = ndimage.gaussian_filter(solid.astype(float), 1.0, mode="wrap")
    gy, gx = np.gradient(np.pad(g, 1, mode="wrap")); gy, gx = gy[1:-1, 1:-1], gx[1:-1, 1:-1]
    wgt = np.hypot(gx, gy); th = np.arctan2(gy, gx)
    T = np.array([[np.sum(gx * gx), np.sum(gx * gy)], [np.sum(gx * gy), np.sum(gy * gy)]]); tv = np.sort(np.linalg.eigvalsh(T))
    q = {f"q{n}": float(abs(np.sum(wgt * np.exp(1j * n * th))) / wgt.sum()) for n in (2, 4, 6)}
    perim = 0.0
    for sh, step in (((0, 1), 1.0), ((1, 0), 1.0), ((1, 1), math.sqrt(2)), ((1, -1), math.sqrt(2))):
        perim += (solid != np.roll(np.roll(solid, sh[0], 0), sh[1], 1)).sum() / step
    L_A = (math.pi / 2) * perim / 4 / solid.size                       # Crofton: boundary length per unit area (1/element)
    return dict(xi=xi, s2_dip=dip, s2_aniso=float(math.sqrt(ev[1] / max(ev[0], 1e-9))), fabric_DA=float(tv[1] / max(tv[0], 1e-9)),
                interface_density=L_A * 100, **q)


def describe(img):
    """All descriptors of one binary periodic cell (solid = True), as a dict."""
    s = np.asarray(img, bool); out = dict(phi=float(s.mean()))
    out.update(pores(s)); out.update(skeleton(s)); out.update(texture(s))
    return out
