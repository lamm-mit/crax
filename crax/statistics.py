"""Statistics of paired design comparisons and of direction dependence (SI Sections S4 and S6).

* :func:`paired_comparison` -- relative difference ``a / b - 1`` of the mean and of ``CVaR_0.5`` (mean of the worse
  half) of per-realization values, paired bootstrap 95 % interval and two-sided sign-flip randomization p-value
  (10 000 resamples each), and realizations won.
* :func:`unpaired_comparison` -- the same with an unpaired bootstrap and a label-permutation test (the regular
  hexagon, whose rectangular cell has its own realizations).
* :func:`holm` -- Holm step-down adjustment.
* :func:`spearman_exact` -- Spearman rank correlation with an exact permutation p-value up to nine points (the
  correlations over designs of main-text Fig. 5e-g and SI Sections S10.1 and S10.3).
* :func:`direction_dependence` -- ``D``, the noise-corrected standard deviation of the log direction means over a
  rose, with a bias-centred bootstrap interval.

Rose statistics (SI Section S9; main-text Fig. 3, SI Figs. S7 and S8), used by ``reproduce/analyze_roses.py`` for the
paper's tables and by the ``crax certify`` / ``crax evaluate`` commands, so that both give the same numbers:

* :func:`rose_profile` -- direction means, worst direction, swing, noise-corrected coefficient of variation over
  directions with a bootstrap interval, ``CVaR_0.5`` over all simulations (SI Tables S14, S16).
* :func:`omnidirectional_comparison` -- design ``a`` against design ``b`` over a rose: omnidirectional mean,
  worst-direction mean and ``CVaR_0.5`` over all simulations, whole realizations resampled and sign-flipped jointly
  across directions (SI Table S15, SI Fig. S7).
* :func:`direction_dependence_contrasts` -- ``D`` of several designs on one shared bootstrap and the contrasts of one
  design against references: ``D^2_ref - D^2_design`` with a one-sided p, the ratio ``D_design / D_ref`` with a
  Fieller-type interval, Holm across quantities and references (SI Table S38, Fig. 3).

All resampling takes an explicit ``numpy.random.Generator``; the paper's tables used ``default_rng(20261009)`` shared
across the references in table order (certification and rose comparisons) and ``default_rng(20261012)`` for ``D``.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def cvar50(values, axis=-1):
    """Mean of the worse (lower) half of the values: ``CVaR_0.5`` of a quantity to maximize."""
    x = np.sort(np.asarray(values, dtype=float), axis=axis)
    k = x.shape[axis] // 2
    return np.take(x, range(k), axis=axis).mean(axis=axis)


_STATS = (("mean", lambda x, ax=-1: x.mean(axis=ax)), ("cvar50", cvar50))


def paired_comparison(a, b, n_resamples: int = 10000, rng: Optional[np.random.Generator] = None) -> dict:
    """Paired comparison of design ``a`` against reference ``b`` (aligned per realization, e.g. specific work)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(20261009) if rng is None else rng
    n = len(a)
    idx = rng.integers(0, n, size=(n_resamples, n))
    out = {"n": n, "won": int(np.sum(a > b))}
    for name, f in _STATS:
        est = f(a) / f(b) - 1
        boot = f(a[idx], 1) / f(b[idx], 1) - 1
        flips = rng.integers(0, 2, size=(n_resamples, n)).astype(bool)
        A = np.where(flips, b, a)
        B = np.where(flips, a, b)
        null = f(A, 1) - f(B, 1)
        obs = f(a) - f(b)
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_resamples + 1)
        out[name] = {"rel": float(est), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "p": float(p)}
    return out


def unpaired_comparison(a, b, n_resamples: int = 10000, rng: Optional[np.random.Generator] = None) -> dict:
    """Unpaired comparison (independent realizations): bootstrap interval and label-permutation p-value."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(20261009) if rng is None else rng
    ia = rng.integers(0, len(a), size=(n_resamples, len(a)))
    ib = rng.integers(0, len(b), size=(n_resamples, len(b)))
    out = {"n": [len(a), len(b)], "unpaired": True}
    for name, f in _STATS:
        est = f(a) / f(b) - 1
        boot = f(a[ia], 1) / f(b[ib], 1) - 1
        pooled = np.concatenate([a, b])
        obs = f(a) - f(b)
        count = 0
        for _ in range(n_resamples):
            q = rng.permutation(pooled)
            count += abs(f(q[:len(a)]) - f(q[len(a):])) >= abs(obs)
        out[name] = {"rel": float(est), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "p": float((1 + count) / (n_resamples + 1))}
    return out


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    ps = np.asarray(p_values, dtype=float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def spearman_exact(x, y, max_exact: int = 9) -> dict:
    """Spearman rank correlation with a two-sided p-value that is exact for small samples.

    Up to ``max_exact`` points, ``p`` is the share of all ``n!`` pairings of the two rankings whose ``|rho|`` is at
    least the observed one (ties get average ranks). The t approximation understates it for so few points: five points
    with ``rho = 0.9`` give 0.037 against the exact 1/12 = 0.083. Above ``max_exact`` points, ``p`` is that t
    approximation (``scipy.stats.spearmanr``). Returns ``dict(rho, p, n, method)``, ``method`` "exact" or "t"."""
    import itertools

    from scipy.stats import rankdata, spearmanr

    rx, ry = rankdata(x), rankdata(y)
    n = len(rx)
    cx, cy = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float(cx @ cx) * float(cy @ cy))
    if den == 0.0:
        return dict(rho=float("nan"), p=float("nan"), n=n, method="exact" if n <= max_exact else "t")
    rho = float(cx @ cy) / den
    if n > max_exact:
        return dict(rho=rho, p=float(spearmanr(x, y).pvalue), n=n, method="t")
    perms = np.array(list(itertools.permutations(range(n))))
    r = (cy[perms] @ cx) / den
    return dict(rho=rho, p=float(np.mean(np.abs(r) >= abs(rho) - 1e-12)), n=n, method="exact")


def _d2_estimate(Y):
    """Y (..., n_dir, n) positive values -> (D2_hat, V_obs, noise) with equal direction weights."""
    X = np.log(Y)
    n_dir, n = X.shape[-2], X.shape[-1]
    W = np.full(n_dir, 1.0 / n_dir)
    m = X.mean(-1)
    mc = m - (m * W).sum(-1, keepdims=True)
    V = (W * mc ** 2).sum(-1)
    R = X - m[..., None]
    Rc = R - (W[:, None] * R).sum(-2, keepdims=True)
    noise = (W[:, None] * Rc ** 2).sum((-2, -1)) / (n * (n - 1))
    return V - noise, V, noise


def direction_dependence(Y, n_resamples: int = 20000, rng: Optional[np.random.Generator] = None) -> dict:
    """Direction dependence ``D`` of a rose.

    ``Y`` is ``(n_directions, n_realizations)`` positive values (work or peak stress; realizations shared across
    directions). ``D^2`` is the weighted variance of the mean-log direction means minus its exact paired noise term,
    ``D = sqrt(max(D2, 0))``; the 95 % interval is bias-centred over a bootstrap of realizations, inflated by
    ``t_{0.975, n-1} / z_{0.975}``. Also returns the swing (max/min of the direction means) and worst direction index.
    """
    from scipy import stats as sst

    Y = np.asarray(Y, dtype=float)
    rng = np.random.default_rng(20261012) if rng is None else rng
    n = Y.shape[1]
    d2, V, noise = (float(v) for v in _d2_estimate(Y))
    idx = rng.integers(0, n, size=(n_resamples, n))
    e = _d2_estimate(np.moveaxis(Y[:, idx], 0, 1))[0] - V
    fac = float(sst.t.ppf(0.975, n - 1) / sst.norm.ppf(0.975))
    q = np.percentile(fac * e, [2.5, 97.5, 95.0])
    sq = lambda v: float(math.sqrt(max(float(v), 0.0)))
    means = Y.mean(1)
    return {"D": sq(d2), "D2": d2, "D2_ci95": [d2 + q[0], d2 + q[1]], "D_ci95": [sq(d2 + q[0]), sq(d2 + q[1])],
            "D_ub95_one_sided": sq(d2 + q[2]), "noise_floor_D": sq(noise), "swing": float(means.max() / means.min()),
            "worst_direction_index": int(means.argmin()), "direction_means": means.tolist()}


# ---------------------------------------------------------------------------------------------------------------
# rose statistics (the estimators of the paper's analysis, reproduce/analyze_roses.py)
# ---------------------------------------------------------------------------------------------------------------
#: Load directions of the paper's roses (degrees from the cell x axis).
ROSE_ANGLES_DEG = tuple(range(0, 180, 15))


def d2_estimate(Y):
    """``(D2_hat, V_obs, noise)`` of positive values ``Y`` ``(..., n_directions, n)``: the estimator of
    :func:`direction_dependence` (equal direction weights; batched over leading axes)."""
    return _d2_estimate(Y)


def noise_corrected_cv(X) -> float:
    """Noise-corrected coefficient of variation of the direction means of ``X`` ``(n_directions, n)`` (one-way
    ANOVA moments, linear scale): ``sqrt(max(0, (MSB - MSW) / n)) / grand mean``."""
    k, n = X.shape
    m = X.mean(axis=1)
    g = X.mean()
    msb = n * np.sum((m - g) ** 2) / (k - 1)
    msw = np.sum((X - m[:, None]) ** 2) / (k * (n - 1))
    return float(np.sqrt(max(0.0, (msb - msw) / n)) / g)


def _cvar_all(X) -> float:
    return float(cvar50(np.ravel(X)))


def rose_profile(W, P, rng: np.random.Generator, n_resamples: int = 2000, angles=ROSE_ANGLES_DEG) -> dict:
    """Directional profile of one design (SI Tables S14, S16).

    ``W`` and ``P`` are ``(n_directions, n)`` specific work and peak stress (realizations shared across directions).
    Returns the mean of the direction means of ``W``, the worst direction mean and its angle, the swing (max / min of
    the direction means; None when the minimum is below 1e-3 of the maximum), the noise-corrected cv over directions
    with a 95 % percentile interval over ``n_resamples`` bootstrap resamples of whole realizations, ``CVaR_0.5`` over
    all simulations, the same swing and cv for ``P``, and the direction means. Draws one index matrix from ``rng``.
    """
    W = np.asarray(W, dtype=float)
    P = np.asarray(P, dtype=float)
    m = W.mean(axis=1)
    idx = rng.integers(0, W.shape[1], size=(n_resamples, W.shape[1]))
    cvs = np.array([noise_corrected_cv(W[:, i]) for i in idx])
    pcvs = np.array([noise_corrected_cv(P[:, i]) for i in idx])
    pm = P.mean(axis=1)

    def sw(v):
        return float(v.max() / v.min()) if v.min() > 1e-3 * v.max() else None

    return dict(mean=float(m.mean()), worst=float(m.min()), worst_deg=angles[int(m.argmin())], swing=sw(m),
                cv=noise_corrected_cv(W), cv_ci=[float(np.percentile(cvs, 2.5)), float(np.percentile(cvs, 97.5))],
                cvar50_all=_cvar_all(W), peak_swing=sw(pm), peak_cv=noise_corrected_cv(P),
                peak_cv_ci=[float(np.percentile(pcvs, 2.5)), float(np.percentile(pcvs, 97.5))],
                angle_means=[float(v) for v in m])


#: Omnidirectional statistics of a rose ``(n_directions, n)``, in the order the paper's analysis drew them.
OMNIDIRECTIONAL_STATISTICS = (
    ("omni_mean", lambda X: X.mean()),
    ("worst", lambda X: X.mean(axis=1).min()),
    ("cvar50_all", _cvar_all),
)


def omnidirectional_comparison(Wa, Wb, paired: bool = True, n_resamples: int = 10000,
                               rng: Optional[np.random.Generator] = None) -> dict:
    """Design ``a`` against design ``b`` over a rose (SI Table S15, SI Fig. S7).

    ``Wa``, ``Wb`` are ``(n_directions, n)`` values. For each statistic of :data:`OMNIDIRECTIONAL_STATISTICS`
    (omnidirectional mean ``omni_mean``, worst-direction mean ``worst``, ``CVaR_0.5`` over all simulations
    ``cvar50_all``): ``rel = f(a) / f(b) - 1``, a 95 % percentile bootstrap interval and a two-sided randomization p,
    with whole realizations resampled and sign-flipped jointly across directions (``paired``), or an unpaired
    bootstrap and label permutation of whole realizations (a cell with its own realizations, the regular hexagon).
    A reference whose statistic is below 1e-3 of the design's gets ``rel = None``.
    """
    Wa = np.asarray(Wa, dtype=float)
    Wb = np.asarray(Wb, dtype=float)
    rng = np.random.default_rng(20261009) if rng is None else rng
    B = int(n_resamples)
    n = Wa.shape[1]
    out = {}
    for m, f in OMNIDIRECTIONAL_STATISTICS:
        if f(Wb) <= 1e-3 * f(Wa):
            out[m] = dict(rel=None, ci=None, p=None, note="reference ~0")
            continue
        est = f(Wa) / f(Wb) - 1
        if paired:
            idx = rng.integers(0, n, size=(B, n))
            boot = np.array([f(Wa[:, i]) / f(Wb[:, i]) - 1 for i in idx])
            flips = rng.integers(0, 2, size=(B, n)).astype(bool)
            null = np.array([f(np.where(fl, Wb, Wa)) - f(np.where(fl, Wa, Wb)) for fl in flips])
        else:
            ia = rng.integers(0, n, size=(B, n))
            ib = rng.integers(0, Wb.shape[1], size=(B, Wb.shape[1]))
            boot = np.array([f(Wa[:, i]) / f(Wb[:, j]) - 1 for i, j in zip(ia, ib)])
            pooled = np.concatenate([Wa, Wb], axis=1)
            null = []
            for _ in range(B):
                q = rng.permutation(pooled.shape[1])
                null.append(f(pooled[:, q[:n]]) - f(pooled[:, q[n:]]))
            null = np.array(null)
        obs = f(Wa) - f(Wb)
        out[m] = dict(rel=float(est), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                      p=float((1 + np.sum(np.abs(null) >= abs(obs))) / (B + 1)), paired=paired)
    return out


def _sq(x) -> float:
    return float(math.sqrt(max(float(x), 0.0)))


def ratio_fieller(da: float, ea, db: float, eb, fac: float):
    """``D_a / D_b`` with a Fieller-type interval: the ratios ``r`` (grid 0-4, step 0.001) for which the
    bias-centred interval of ``D2_a - r^2 D2_b`` contains 0. ``ea``, ``eb`` are the bootstrap deviations
    ``D2* - V_obs`` of both designs on the same resamples. Returns ``(ratio, ci95, one-sided upper bound)``; an
    upper end at the grid edge is None (unbounded)."""
    if db <= 0:
        return None, None, None
    grid = np.arange(0.0, 4.0 + 0.0005, 0.001)
    acc2, acc1 = [], []
    for k in range(0, grid.size, 500):
        r = grid[k:k + 500]
        eT = ea[None, :] - (r ** 2)[:, None] * eb[None, :]
        lo, hi, q95 = np.percentile(fac * eT, [2.5, 97.5, 95.0], axis=1)
        T = da - r ** 2 * db
        acc2 += list(r[(T + lo <= 0) & (0 <= T + hi)])
        acc1 += list(r[T + q95 >= 0])
    edge = grid[-1] - 1e-9

    def up(v):
        return None if v >= edge else float(v)

    ci = [float(min(acc2)), up(max(acc2))] if acc2 else None
    return _sq(da) / _sq(db), ci, (up(max(acc1)) if acc1 else 0.0)


def direction_dependence_contrasts(Y: dict, design: str, references, unpaired=(), n_resamples: int = 20000,
                                   rng: Optional[np.random.Generator] = None, angles=ROSE_ANGLES_DEG) -> dict:
    """``D`` of several designs and the contrasts of ``design`` against ``references`` (SI Table S38, Fig. 3).

    ``Y`` maps a design name to a pair ``(work, peak)`` of ``(n_directions, n)`` positive values (per unit cell area;
    ``D`` is scale-free). Two bootstrap index matrices are drawn from ``rng`` first: one shared by every paired design
    (square cells on the same realizations) and one for the designs in ``unpaired`` (the regular hexagon, on its own
    realizations); intervals are bias-centred percentiles inflated by ``t_{0.975, n-1} / z_{0.975}``, as in
    :func:`direction_dependence`. For each reference: ``delta = D2_ref - D2_design`` with its interval and one-sided
    p for ``D_design < D_ref`` (and the reverse), and ``D_design / D_ref`` with :func:`ratio_fieller`. ``multiplicity``
    holds the Holm adjustment of the one-sided p over quantities x references.

    Returns ``{"designs": {q: {name: {...}}}, "contrasts": {q: {ref: {...}}}, "multiplicity": {...}}`` with
    ``q`` in ``("work", "peak")``.
    """
    from scipy import stats as sst

    rng = np.random.default_rng(20261012) if rng is None else rng
    B = int(n_resamples)
    unpaired = set(unpaired)
    n = np.asarray(Y[design][0]).shape[1]
    n_unpaired = {np.asarray(Y[k][0]).shape[1] for k in Y if k in unpaired} or {n}
    if len(n_unpaired) != 1:
        raise ValueError("unpaired designs must have the same number of realizations")
    n_u = n_unpaired.pop()
    fac = float(sst.t.ppf(0.975, n - 1) / sst.norm.ppf(0.975))
    idx_paired = rng.integers(0, n, (B, n))
    idx_unpaired = rng.integers(0, n_u, (B, n_u))
    res = {"designs": {}, "contrasts": {}}
    errors = {}
    for qi, q in enumerate(("work", "peak")):
        res["designs"][q], res["contrasts"][q] = {}, {}
        for key, Yk in Y.items():
            Yq = np.asarray(Yk[qi], dtype=float)
            idx = idx_unpaired if key in unpaired else idx_paired
            d2, V, nz = (float(v) for v in _d2_estimate(Yq))
            e = _d2_estimate(np.moveaxis(Yq[:, idx], 0, 1))[0] - V
            qq = np.percentile(fac * e, [2.5, 97.5, 95.0])
            m = Yq.mean(1)
            res["designs"][q][key] = dict(D=_sq(d2), D2=d2, V_obs=V, noise=nz, noise_floor_D=_sq(nz),
                                          D2_ci95=[d2 + qq[0], d2 + qq[1]], D_ci95=[_sq(d2 + qq[0]), _sq(d2 + qq[1])],
                                          D_ub95_one_sided=_sq(d2 + qq[2]), swing_arith=float(m.max() / m.min()),
                                          worst_deg=angles[int(m.argmin())])
            errors[(key, q)] = e
        da = res["designs"][q][design]["D2"]
        for r in references:
            if r not in Y or r == design:
                continue
            db = res["designs"][q][r]["D2"]
            dl = db - da
            eD = errors[(r, q)] - errors[(design, q)]
            qq = np.percentile(fac * eD, [2.5, 97.5])
            ratio, rci, rub = ratio_fieller(da, errors[(design, q)], db, errors[(r, q)], fac)
            res["contrasts"][q][r] = dict(D_design=_sq(da), D_ref=_sq(db), delta=dl,
                                          delta_ci95=[dl + qq[0], dl + qq[1]],
                                          p_one_sided=float((1 + np.sum(fac * eD <= -dl)) / (eD.size + 1)),
                                          p_reverse=float((1 + np.sum(fac * eD >= -dl)) / (eD.size + 1)),
                                          ratio=ratio, ratio_ci95=rci, ratio_ub95_one_sided=rub,
                                          paired=r not in unpaired and design not in unpaired)
    keys = [(q, r) for q in ("work", "peak") for r in res["contrasts"][q]]
    ps = [res["contrasts"][q][r]["p_one_sided"] for q, r in keys]
    res["multiplicity"] = {"keys": [f"{q}|{r}" for q, r in keys], "p": ps, "holm": [float(v) for v in holm(ps)]}
    return res

