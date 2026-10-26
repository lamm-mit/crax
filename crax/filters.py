"""Density filter, Heaviside projection and volume projections of the design variables.

Design variables ``x`` live on the element grid ``(nely, nelx)`` in ``[xmin, 1]`` with ``xmin = 1e-3``. The physical
density is ``rho_hat = P_beta,eta(F x)``: ``F`` is a linear-hat (cone) filter of radius ``r_min`` elements, with
zero-padded, renormalized borders on open domains and wrap-around padding on periodic cells (so a designed cell tiles
without seams), and ``P`` the smooth Heaviside projection of Wang, Lazarov and Sigmund (2011).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .mesh import DTYPE

XMIN = 1e-3


def cone_kernel(radius):
    """Linear-hat filter weights ``max(0, r - |offset|)`` on a ``(2 floor(r) + 1)^2`` stencil."""
    rf = int(jnp.floor(jnp.asarray(radius)))
    yy, xx = jnp.meshgrid(jnp.arange(-rf, rf + 1), jnp.arange(-rf, rf + 1), indexing='ij')
    return jnp.maximum(0.0, radius - jnp.sqrt(xx**2 + yy**2)).astype(DTYPE)


def disk_kernel(radius):
    """Uniform disk weights (local volume-fraction averages, Wu, Aage, Westermann and Sigmund 2018)."""
    lvr = max(int(np.floor(radius)), 1)
    lvy, lvx = jnp.meshgrid(jnp.arange(-lvr, lvr + 1), jnp.arange(-lvr, lvr + 1), indexing='ij')
    return (jnp.sqrt(lvx**2 + lvy**2) <= radius).astype(DTYPE)


def open_average(field, kernel):
    """Kernel-weighted average with zero padding, renormalized by the in-domain kernel weight."""
    def conv(a):
        out = jax.lax.conv_general_dilated(
            a[None, None], kernel[None, None], (1, 1), 'SAME',
            dimension_numbers=('NCHW', 'OIHW', 'NCHW'),
        )
        return out[0, 0]

    return conv(field) / jnp.maximum(conv(jnp.ones_like(field)), 1e-12)


def periodic_average(field, kernel):
    """Kernel-weighted average with wrap-around padding (periodic cell)."""
    pad_y = kernel.shape[0] // 2
    pad_x = kernel.shape[1] // 2
    padded = jnp.pad(field, ((pad_y, pad_y), (pad_x, pad_x)), mode="wrap")
    out = jax.lax.conv_general_dilated(
        padded[None, None], kernel[None, None], (1, 1), "VALID",
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
    )[0, 0]
    return out / jnp.maximum(jnp.sum(kernel), 1e-12)


def heaviside_projection(rho, beta=1.0, eta=0.5):
    """Smooth Heaviside projection ``[tanh(b eta) + tanh(b (rho - eta))] / [tanh(b eta) + tanh(b (1 - eta))]``."""
    beta = jnp.asarray(beta, dtype=rho.dtype)
    eta = jnp.asarray(eta, dtype=rho.dtype)
    numerator = jnp.tanh(beta * eta) + jnp.tanh(beta * (rho - eta))
    denominator = jnp.tanh(beta * eta) + jnp.tanh(beta * (1.0 - eta))
    return numerator / jnp.maximum(denominator, 1e-12)


def gray_fraction(rho, low=0.05, high=0.95):
    """Fraction of elements with ``low < rho < high``."""
    return jnp.mean(((rho > low) & (rho < high)).astype(DTYPE))


def projection_slope_stats(rho_bar, beta, eta):
    """Statistics of the projection slope ``d rho_hat / d rho_bar`` (the slope cap of the continuation)."""
    rho_bar = jnp.asarray(rho_bar, dtype=DTYPE)
    beta_v = jnp.asarray(beta, dtype=DTYPE)
    eta_v = jnp.asarray(eta, dtype=DTYPE)
    denom = jnp.tanh(beta_v * eta_v) + jnp.tanh(beta_v * (1.0 - eta_v))
    slope = beta_v * (1.0 - jnp.tanh(beta_v * (rho_bar - eta_v)) ** 2) / jnp.maximum(denom, 1e-12)
    return {
        "projection_slope_mean": float(jnp.mean(slope)),
        "projection_slope_tiny_frac": float(jnp.mean((slope < 1e-8).astype(DTYPE))),
    }


def binarize_support(physical_density, threshold: float = 0.01) -> np.ndarray:
    """Binary design by the paper's support rule: solid wherever the physical density exceeds ``threshold``.

    The CRAX designs at ``l_ch/L = 1.64`` and the SIMP designs use ``0.01`` at their final beta; the designs optimized
    at ``l_ch/L = 0.10`` (CRAX-MWOmega) use ``0.5`` (SI Section S3).
    """
    rho = np.asarray(physical_density, dtype=np.float64)
    return (rho > float(threshold)).astype(np.float64)


def upsample_block(rho: np.ndarray, factor: int) -> np.ndarray:
    """Exact integer block replication: every element becomes a ``factor x factor`` block of the same value."""
    return np.kron(rho, np.ones((factor, factor)))
