"""Correlated lognormal disorder fields of strength and fracture energy (SI Section S1, *Disorder fields*).

A realization is a pair of element-wise multipliers ``(m_f, m_G)`` of the solid strength and fracture energy:
unit-mean lognormal fields with coefficients of variation 0.25, same-point correlation 0.75 (0.756 between the
underlying Gaussian fields) and a Gaussian autocorrelation ``exp(-pi/4 (r / l_c)^2)`` of length ``l_c = 0.15`` cell
widths, expanded in Karhunen-Loeve modes truncated at 99 % of the field energy (55 modes on the 100 x 100 cell).

* :func:`sample_periodic` -- on a periodic domain the covariance operator is circulant, so the K-L modes are the
  Fourier harmonics and a realization is spectrally filtered white noise ``z = Re IFFT2(sqrt(lambda) FFT2(w))``.
  Used for optimization, supercells and finite specimens (fresh fields on each grid).
* :func:`certification_fields` -- the held-out certification realizations: coloured Fourier coefficients defined
  once on a reference grid (400 columns per cell width) and spectrally truncated to the evaluation grid, so every
  design and resolution sees the same continuum field.
* :func:`sample_open` -- the separable K-L expansion on an open rectangle (non-periodic specimens).

Random streams depend on ``(seed, number of samples, grid)``: draw ``n`` samples with one seed and pick by index.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .config import Disorder
from .mesh import DTYPE, grid_to_element_order

DEFAULT_DISORDER = Disorder()


def lognormal_sigma(cov: float) -> float:
    """Standard deviation of ``log m`` for a unit-mean lognormal multiplier with coefficient of variation ``cov``."""
    cov = max(float(cov), 0.0)
    return math.sqrt(math.log1p(cov * cov))


def gaussian_correlation(correlation: float, cov_a: float, cov_b: float) -> float:
    """Correlation of the underlying Gaussian fields that gives lognormal correlation ``correlation``."""
    sigma_a = lognormal_sigma(cov_a)
    sigma_b = lognormal_sigma(cov_b)
    if sigma_a <= 0.0 or sigma_b <= 0.0:
        return 0.0
    numerator = math.log1p(float(correlation) * float(cov_a) * float(cov_b))
    return float(np.clip(numerator / (sigma_a * sigma_b), -0.999, 0.999))


def _periodic_gaussian_kernel_1d(n, h, ell, wraps=3):
    """One axis of the periodized Gaussian autocorrelation on element centers."""
    length = n * h
    offsets = np.arange(n) * h
    total = np.zeros(n)
    for image in range(-wraps, wraps + 1):
        total += np.exp(-0.25 * np.pi * ((offsets + image * length) / ell) ** 2)
    return total


def periodic_basis(nelx: int, nely: int, h: float, correlation_length: float,
                   energy_fraction: float = 0.99, max_modes: int = 256) -> dict[str, Any]:
    """Spectral K-L basis of the Gaussian autocorrelation on an ``nelx x nely`` periodic grid of spacing ``h``.

    The eigenvalues are the DFT of the periodized kernel (nonnegative by Poisson summation). Truncation keeps the
    largest eigenvalues (``energy_fraction``, at most ``max_modes``; ``max_modes <= 0`` means no cap) and the kept
    spectrum is rescaled so the marginal variance stays exactly one.
    """
    ell = float(correlation_length)
    if ell <= 0.0:
        raise ValueError("KL correlation length must be positive")
    kernel = np.outer(
        _periodic_gaussian_kernel_1d(int(nely), float(h), ell),
        _periodic_gaussian_kernel_1d(int(nelx), float(h), ell),
    )
    kernel = kernel / kernel[0, 0]  # unit marginal variance
    eigenvalues = np.maximum(np.fft.fft2(kernel).real, 0.0)
    total_energy = float(np.sum(eigenvalues))
    if total_energy <= 0.0:
        raise ValueError("periodic KL kernel has zero energy")
    sorted_desc = np.sort(eigenvalues.ravel())[::-1]
    requested = int(np.searchsorted(np.cumsum(sorted_desc), float(energy_fraction) * total_energy) + 1)
    mode_cap = int(max_modes) if int(max_modes) > 0 else eigenvalues.size
    mode_count = max(1, min(requested, mode_cap, eigenvalues.size))
    threshold = sorted_desc[mode_count - 1]
    kept = np.where(eigenvalues >= threshold, eigenvalues, 0.0)
    captured = float(np.sum(kept) / total_energy)
    spectral_filter = np.sqrt(kept / max(captured, 1e-12))
    return {
        "spectral_filter": jnp.asarray(spectral_filter, dtype=DTYPE),
        "correlation_length": ell,
        "energy_fraction_requested": float(energy_fraction),
        "energy_fraction_captured": captured,
        "mode_count": int(np.count_nonzero(kept)),
        "periodic": True,
    }


def _lognormal_pair(z_strength, z_independent, disorder: Disorder):
    rho_g = jnp.asarray(gaussian_correlation(float(disorder.cross_correlation), float(disorder.strength_cov),
                                             float(disorder.toughness_cov)), dtype=DTYPE)
    z_toughness = rho_g * z_strength + jnp.sqrt(jnp.maximum(1.0 - rho_g * rho_g, 0.0)) * z_independent
    sigma_strength = jnp.asarray(lognormal_sigma(float(disorder.strength_cov)), dtype=DTYPE)
    sigma_toughness = jnp.asarray(lognormal_sigma(float(disorder.toughness_cov)), dtype=DTYPE)
    strength_grid = jnp.exp(-0.5 * sigma_strength**2 + sigma_strength * z_strength)
    toughness_grid = jnp.exp(-0.5 * sigma_toughness**2 + sigma_toughness * z_toughness)
    return {
        "strength_grid": strength_grid,
        "toughness_grid": toughness_grid,
        "strength_multiplier": grid_to_element_order(strength_grid),
        "toughness_multiplier": grid_to_element_order(toughness_grid),
    }


def sample_periodic(nelx: int, nely: int, h: float, n_samples: int, key, disorder: Disorder = DEFAULT_DISORDER,
                    basis: Optional[dict] = None) -> dict[str, Any]:
    """``n_samples`` periodic realizations on an ``nelx x nely`` grid of spacing ``h``.

    Returns a dict with ``strength_grid`` / ``toughness_grid`` ``(n, nely, nelx)`` and the element-order
    ``strength_multiplier`` / ``toughness_multiplier`` ``(n, ne)``.
    """
    if basis is None or not basis.get("periodic", False):
        basis = periodic_basis(nelx, nely, h, disorder.correlation_length, disorder.energy_fraction, disorder.max_modes)
    spectral_filter = basis["spectral_filter"]
    key_a, key_b = jax.random.split(key)
    shape = (int(n_samples), int(nely), int(nelx))

    def coloured_noise(noise_key):
        white = jax.random.normal(noise_key, shape, dtype=DTYPE)
        return jnp.fft.ifft2(jnp.fft.fft2(white) * spectral_filter[None, :, :]).real

    return _lognormal_pair(coloured_noise(key_a), coloured_noise(key_b), disorder)


def open_basis(centers_grid, nelx: int, correlation_length: float, energy_fraction: float = 0.99,
               max_modes: int = 256) -> dict[str, Any]:
    """Separable K-L basis of the Gaussian autocorrelation on the element centers of an open grid."""
    ell = float(correlation_length)
    if ell <= 0.0:
        raise ValueError("KL correlation length must be positive")
    centers = np.asarray(jax.device_get(centers_grid))
    x = centers[0, :, 0]
    y = centers[:, 0, 1]

    def one_dim_basis(points):
        dist = points[:, None] - points[None, :]
        corr = np.exp(-0.25 * np.pi * (dist / ell) ** 2)
        vals, vecs = np.linalg.eigh(corr)
        order = np.argsort(vals)[::-1]
        vals = np.maximum(vals[order], 0.0)
        vecs = vecs[:, order]
        return vals, vecs

    eig_x, vec_x = one_dim_basis(x)
    eig_y, vec_y = one_dim_basis(y)
    eig_2d = (eig_y[:, None] * eig_x[None, :]).reshape(-1)
    order = np.argsort(eig_2d)[::-1]
    total_energy = float(np.sum(eig_2d))
    if total_energy <= 0.0:
        raise ValueError("KL correlation matrix has zero energy")
    requested = int(np.searchsorted(np.cumsum(eig_2d[order]), float(energy_fraction) * total_energy) + 1)
    mode_count = max(1, min(requested, int(max_modes), eig_2d.size))
    selected = order[:mode_count]
    iy = selected // int(nelx)
    ix = selected % int(nelx)
    eig_selected = eig_2d[selected]
    modes = np.asarray([np.outer(vec_y[:, int(row)], vec_x[:, int(col)]) for row, col in zip(iy, ix)])
    point_variance = np.sum(eig_selected[:, None, None] * modes * modes, axis=0)
    return {
        "modes": jnp.asarray(modes, dtype=DTYPE),
        "sqrt_eigs": jnp.asarray(np.sqrt(np.maximum(eig_selected, 0.0)), dtype=DTYPE),
        "point_std": jnp.asarray(np.sqrt(np.maximum(point_variance, 1e-12)), dtype=DTYPE),
        "correlation_length": ell,
        "energy_fraction_requested": float(energy_fraction),
        "energy_fraction_captured": float(np.sum(eig_selected) / total_energy),
        "mode_count": int(mode_count),
        "periodic": False,
    }


def sample_open(centers_grid, nelx: int, n_samples: int, key, disorder: Disorder = DEFAULT_DISORDER,
                basis: Optional[dict] = None) -> dict[str, Any]:
    """``n_samples`` realizations of the separable (non-periodic) K-L expansion, renormalized to unit variance."""
    if basis is None or basis.get("periodic", False):
        basis = open_basis(centers_grid, nelx, disorder.correlation_length, disorder.energy_fraction,
                           disorder.max_modes)
    modes, sqrt_eigs, point_std = basis["modes"], basis["sqrt_eigs"], basis["point_std"]
    mode_count = int(sqrt_eigs.shape[0])
    key_a, key_b = jax.random.split(key)
    coeff_a = jax.random.normal(key_a, (int(n_samples), mode_count), dtype=DTYPE)
    coeff_b = jax.random.normal(key_b, (int(n_samples), mode_count), dtype=DTYPE)

    def expand(coeff):
        z = jnp.einsum("sm,m,mij->sij", coeff, sqrt_eigs, modes)
        return z / jnp.maximum(point_std[None, :, :], 1e-12)

    return _lognormal_pair(expand(coeff_a), expand(coeff_b), disorder)


def basis_for(solver, disorder: Disorder) -> dict:
    """K-L basis matching ``disorder.periodic`` on the grid of ``solver``."""
    if disorder.periodic:
        return periodic_basis(solver.nelx, solver.nely, solver.h, disorder.correlation_length,
                              disorder.energy_fraction, disorder.max_modes)
    return open_basis(solver.element_centers_grid(), solver.nelx, disorder.correlation_length,
                      disorder.energy_fraction, disorder.max_modes)


def sample(solver, n_samples: int, key, disorder: Disorder = DEFAULT_DISORDER, basis: Optional[dict] = None):
    """``n_samples`` realizations on the grid of ``solver`` (periodic or open according to ``disorder``)."""
    if disorder.periodic:
        return sample_periodic(solver.nelx, solver.nely, solver.h, n_samples, key, disorder, basis)
    return sample_open(solver.element_centers_grid(), solver.nelx, n_samples, key, disorder, basis)


def nominal(nelx: int, nely: int, n_samples: int = 1) -> dict[str, Any]:
    """Deterministic realizations (all multipliers one)."""
    grid = jnp.ones((int(n_samples), int(nely), int(nelx)), dtype=DTYPE)
    return {"strength_grid": grid, "toughness_grid": grid,
            "strength_multiplier": grid_to_element_order(grid), "toughness_multiplier": grid_to_element_order(grid)}


def take(samples: dict, index: int) -> dict:
    """One realization of a sample dict."""
    return {k: v[index] for k, v in samples.items()
            if k in ("strength_grid", "toughness_grid", "strength_multiplier", "toughness_multiplier")}


def take_first(samples: dict, count: int) -> dict:
    """The first ``count`` realizations (all when ``count <= 0``)."""
    n_total = int(samples["strength_multiplier"].shape[0])
    if count is None or int(count) <= 0 or int(count) >= n_total:
        return samples
    n_keep = max(int(count), 1)
    return {k: (v[:n_keep] if hasattr(v, "shape") and len(v.shape) > 0 and int(v.shape[0]) == n_total else v)
            for k, v in samples.items()}


# ---------------------------------------------------------------------------------------------------------------
# Certification realizations: defined on a reference grid, evaluated anywhere coarser
# ---------------------------------------------------------------------------------------------------------------
def reference_spectrum(seed: int, n_samples: int, ref_nx: int, ref_ny: int,
                       disorder: Disorder = DEFAULT_DISORDER):
    """Coloured Fourier coefficients ``(2, n, ref_ny, ref_nx)`` of the Gaussian fields on the reference grid.

    Index 0 drives strength, index 1 is the independent component of the toughness cross-correlation. The spectral
    filter is the one used in optimization, built on the reference grid (spacing ``1 / ref_nx``).
    """
    basis = periodic_basis(int(ref_nx), int(ref_ny), 1.0 / int(ref_nx), disorder.correlation_length,
                           disorder.energy_fraction, disorder.max_modes)
    filt = basis["spectral_filter"]
    key_a, key_b = jax.random.split(jax.random.PRNGKey(int(seed)))
    shape = (int(n_samples), int(ref_ny), int(ref_nx))
    coeffs = []
    for k in (key_a, key_b):
        white = jax.random.normal(k, shape, dtype=DTYPE)
        coeffs.append(jnp.fft.fft2(white) * filt[None, :, :])
    return jnp.stack(coeffs)


def truncate_to_grid(coeffs_ref, nx: int, ny: int):
    """Band-limit the reference realization onto an ``(ny, nx)`` grid (ideal spectral restriction).

    Keeps the centred low-frequency block of the reference spectrum and renormalizes for the FFT size change, so the
    field variance is preserved.
    """
    ref_ny, ref_nx = int(coeffs_ref.shape[-2]), int(coeffs_ref.shape[-1])
    if nx == ref_nx and ny == ref_ny:
        return np.asarray(jnp.fft.ifft2(coeffs_ref).real)
    assert nx <= ref_nx and ny <= ref_ny, "evaluation grid must fit inside the reference grid"
    c = np.fft.fftshift(np.asarray(coeffs_ref), axes=(-2, -1))
    loy, lox = ref_ny // 2 - ny // 2, ref_nx // 2 - nx // 2
    block = c[..., loy:loy + ny, lox:lox + nx]
    block = np.fft.ifftshift(block, axes=(-2, -1))
    return np.fft.ifft2(block).real * (nx * ny) / (ref_nx * ref_ny)


def fields_at_resolution(coeffs_ref, nx: int, ny: int, disorder: Disorder = DEFAULT_DISORDER):
    """Strength and toughness grids ``(n, ny, nx)`` of the reference realizations on an ``(ny, nx)`` grid."""
    z_s = truncate_to_grid(coeffs_ref[0], nx, ny)
    z_i = truncate_to_grid(coeffs_ref[1], nx, ny)
    rho_g = gaussian_correlation(float(disorder.cross_correlation), float(disorder.strength_cov),
                                 float(disorder.toughness_cov))
    z_t = rho_g * z_s + np.sqrt(max(1.0 - rho_g * rho_g, 0.0)) * z_i
    sig_s = lognormal_sigma(float(disorder.strength_cov))
    sig_t = lognormal_sigma(float(disorder.toughness_cov))
    strength = np.exp(-0.5 * sig_s ** 2 + sig_s * z_s)
    toughness = np.exp(-0.5 * sig_t ** 2 + sig_t * z_t)
    return strength, toughness


def grid_to_elements(grid):
    """Element-order JAX vector of one ``(nely, nelx)`` grid."""
    return jnp.asarray(np.asarray(grid).T.ravel(), dtype=DTYPE)


def certification_fields(seed: int, n_samples: int, nx: int, ny: Optional[int] = None,
                         reference_grid: int = 400, aspect: Optional[float] = None,
                         disorder: Disorder = DEFAULT_DISORDER):
    """Held-out realizations ``seed x n_samples`` on an ``(ny, nx)`` evaluation grid.

    The reference grid has ``reference_grid`` columns per cell width and ``round(reference_grid * aspect)`` rows,
    ``aspect = ny / nx`` of the native cell by default (the regular-hexagon cell is ``100 x 173``). Returns
    ``(strength_grids, toughness_grids)``, each ``(n_samples, ny, nx)``.
    """
    ny = int(nx if ny is None else ny)
    aspect = float(ny) / float(nx) if aspect is None else float(aspect)
    ref_nx = int(reference_grid)
    ref_ny = int(round(ref_nx * aspect))
    coeffs = reference_spectrum(seed, n_samples, ref_nx, ref_ny, disorder)
    return fields_at_resolution(coeffs, int(nx), ny, disorder)
