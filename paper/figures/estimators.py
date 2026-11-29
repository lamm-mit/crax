"""Estimators of the certification statistics, as used for the paper's tables and figures.

Relative differences a / b - 1 with 95 % bootstrap intervals (10,000 resamples) and two-sided randomization P values
(10,000 sign flips for paired designs, permutations for unpaired ones), Holm adjustment across a family of references.
The random stream is passed explicitly (`rng`), so a figure reproduces the published intervals by drawing in the same
order from the same seed.
"""
import numpy as np

B = 10000


def cvar(x, axis=-1):
    """CVaR_0.5 of a sample: mean of its lower half (along `axis`)"""
    x = np.sort(x, axis=axis)
    k = x.shape[axis] // 2
    return np.take(x, range(k), axis=axis).mean(axis=axis)


def _mean(x, ax=-1):
    return x.mean(axis=ax)


def paired(a, b, rng):
    """a, b aligned per realization: mean and CVaR_0.5 ratios a/b - 1, paired-bootstrap CI, sign-flip P"""
    n = len(a)
    idx = rng.integers(0, n, size=(B, n))
    out = {}
    for m, f in (("mean", _mean), ("cvar50", cvar)):
        est = f(a) / f(b) - 1
        boot = f(a[idx], 1) / f(b[idx], 1) - 1
        flips = rng.integers(0, 2, size=(B, n)).astype(bool)
        A = np.where(flips, b, a)
        Bb = np.where(flips, a, b)
        null = f(A, 1) - f(Bb, 1)
        obs = f(a) - f(b)
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (B + 1)
        out[m] = dict(rel=float(est), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                      p=float(p))
    return out


def unpaired(a, b, rng):
    """independent samples: mean and CVaR_0.5 ratios, independent bootstrap CI, permutation P"""
    ia = rng.integers(0, len(a), size=(B, len(a)))
    ib = rng.integers(0, len(b), size=(B, len(b)))
    out = {}
    for m, f in (("mean", _mean), ("cvar50", cvar)):
        est = f(a) / f(b) - 1
        boot = f(a[ia], 1) / f(b[ib], 1) - 1
        pooled = np.concatenate([a, b])
        obs = f(a) - f(b)
        cnt = 0
        for _ in range(B):
            q = rng.permutation(pooled)
            cnt += abs(f(q[:len(a)]) - f(q[len(a):])) >= abs(obs)
        out[m] = dict(rel=float(est), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                      p=float((1 + cnt) / (B + 1)), unpaired=True)
    return out


def holm(ps):
    """Holm-adjusted P values"""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def spearman_exact(x, y, max_exact=9):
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
    den = float(np.sqrt(float(cx @ cx) * float(cy @ cy)))
    if den == 0.0:
        return dict(rho=float("nan"), p=float("nan"), n=n, method="exact" if n <= max_exact else "t")
    rho = float(cx @ cy) / den
    if n > max_exact:
        return dict(rho=rho, p=float(spearmanr(x, y).pvalue), n=n, method="t")
    perms = np.array(list(itertools.permutations(range(n))))
    r = (cy[perms] @ cx) / den
    return dict(rho=rho, p=float(np.mean(np.abs(r) >= abs(rho) - 1e-12)), n=n, method="exact")


def cv_noise_corrected(X):
    """coefficient of variation across rows (directions) corrected for the within-row (realization) noise:
    sqrt(max(0, (MSB - MSW) / n)) / grand mean"""
    k, n = X.shape
    m = X.mean(axis=1)
    g = X.mean()
    msb = n * np.sum((m - g) ** 2) / (k - 1)
    msw = np.sum((X - m[:, None]) ** 2) / (k * (n - 1))
    return float(np.sqrt(max(0.0, (msb - msw) / n)) / g)
