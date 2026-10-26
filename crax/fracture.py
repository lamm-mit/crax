"""Phase-field cohesive-zone fracture model (PF-CZM) and plane-strain elasticity.

The model is the PF-CZM of Wu (2017) in the form of Wu and Nguyen (2018) with linear softening:

    Pi = sum_{e,q} w_q J_q [ (omega(d_q) + k_res) E_e psi_1(eps_q) + G_e / c_alpha (alpha(d_q) / l + l |grad d|_q^2) ]

with ``alpha(d) = 2 d - d^2``, ``c_alpha = pi`` and the rational degradation

    omega(d) = (1 - d)^p / ((1 - d)^p + a1 d (1 + a2 d + a3 d^2)),   a1 = 4 l_ch / (pi l),  l_ch = E_e G_e / f_e^2,

``p = 2``, ``a2 = -1/2``, ``a3 = 0``. The characteristic length ``l_ch`` is evaluated per element, so disorder in
strength and toughness enters ``omega``. The full elastic energy is degraded (no tension/compression split) and
damage is driven by the Rankine measure ``Y = <sigma_1>_+^2 / (2 E_e)`` of the undamaged material.
All functions here act on single Gauss points or elements and are vmapped by the solver.
"""

from __future__ import annotations

import jax.numpy as jnp

from .differentiation import positive_part, primitive_max
from .mesh import DTYPE

PFCZM_P = 2.0           # exponent of (1 - d) in the degradation
PFCZM_A2 = -0.5         # linear softening
PFCZM_A3 = 0.0


def sym2x2_eigvals(mat, tiny=1e-30):
    """Ascending eigenvalues of a symmetric 2x2 matrix in closed form.

    ``jnp.linalg.eigvalsh`` has NaN/Inf cotangents at repeated eigenvalues (the eigh VJP divides by eigenvalue gaps),
    which hydrostatic or zero states hit. The safeguarded radius keeps the VJP bounded by 1 everywhere (zero
    subgradient at exact degeneracy) while perturbing the eigenvalues by at most ``sqrt(tiny)``.
    """
    a = mat[0, 0]
    c = mat[1, 1]
    b = 0.5 * (mat[0, 1] + mat[1, 0])
    mean = 0.5 * (a + c)
    half_diff = 0.5 * (a - c)
    radius = jnp.sqrt(half_diff * half_diff + b * b + jnp.asarray(tiny, dtype=mat.dtype))
    return jnp.stack([mean - radius, mean + radius])


def make_unit_elastic_energy(nu):
    """Plane-strain elastic energy density ``psi_1(grad u)`` at unit Young's modulus."""
    E = 1.0
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    def psi_full(grad_u):
        eps = 0.5 * (grad_u + grad_u.T)
        tr = eps[0, 0] + eps[1, 1]
        return 0.5 * lam * tr**2 + mu * jnp.sum(eps * eps)

    return psi_full


def effective_stress_unit(grad_u, nu):
    """Undamaged plane-strain stress at unit Young's modulus."""
    eps = 0.5 * (grad_u + grad_u.T)
    tr = eps[0, 0] + eps[1, 1]
    mu_unit = 1.0 / (2.0 * (1.0 + nu))
    lam_unit = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return lam_unit * tr * jnp.eye(2, dtype=DTYPE) + 2.0 * mu_unit * eps


def crack_density(d):
    """Geometric crack function ``alpha(d) = 2 d - d^2`` on ``d`` clipped to [0, 1]."""
    d = jnp.clip(d, 0.0, 1.0)
    return 2.0 * d - d * d


def degradation(d, E_e, Gc_e, strength_e, length):
    """PF-CZM degradation ``omega(d)`` on ``d`` clipped to [0, 1] (Wu, Yao and Le 2023, Eqs. 2.1-2.6)."""
    d = jnp.clip(d, 0.0, 1.0)
    one_minus = jnp.maximum(1.0 - d, 0.0)
    numerator = one_minus ** jnp.asarray(PFCZM_P, dtype=DTYPE)
    l_ch = E_e * Gc_e / jnp.maximum(strength_e * strength_e, 1e-18)
    a1 = 4.0 * l_ch / (jnp.pi * jnp.asarray(length, dtype=DTYPE))
    polynomial = 1.0 + PFCZM_A2 * d + PFCZM_A3 * d * d
    denominator = numerator + a1 * d * polynomial
    return numerator / jnp.maximum(denominator, 1e-18)


def rankine_drive(grad_u, E_e, nu, tau, mode):
    """Crack driving force ``<sigma_1>_+^2 / (2 E_e)`` of the undamaged material at strain ``grad u``."""
    sigma_eff = E_e * effective_stress_unit(grad_u, nu)
    major_principal = primitive_max(sym2x2_eigvals(sigma_eff), temperature=tau, mode=mode)
    tensile_stress = positive_part(major_principal, tau, mode)
    return 0.5 * tensile_stress ** 2 / jnp.maximum(E_e, 1e-18)
