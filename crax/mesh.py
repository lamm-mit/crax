"""Structured bilinear-quadrilateral (Q4) meshes and element quadrature.

Two node numberings are used:

* the open rectangular grid of a finite specimen, node ``(ix, iy) -> (nely + 1) * ix + iy`` with
  ``(nelx + 1) * (nely + 1)`` nodes, and
* the periodic grid of a unit cell (a torus), node ``(ix, iy) -> nely * (ix mod nelx) + (iy mod nely)`` with
  ``nelx * nely`` nodes, so that opposite faces share nodes and every nodal field is periodic by construction.

In both cases element ``(ex, ey)`` has index ``nely * ex + ey`` (x-major) and nodes
``[(ex, ey), (ex + 1, ey), (ex + 1, ey + 1), (ex, ey + 1)]``. Element-wise fields stored as 2D grids have shape
``(nely, nelx)`` (row = y), and ``grid.T.ravel()`` gives the element order.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

DTYPE = jnp.float64


def shape_functions(xi):
    """Bilinear shape functions at the reference point ``xi = (x, eta)`` in [-1, 1]^2."""
    x, eta = xi[0], xi[1]
    return 0.25 * jnp.array([
        (1.0 - x) * (1.0 - eta),
        (1.0 + x) * (1.0 - eta),
        (1.0 + x) * (1.0 + eta),
        (1.0 - x) * (1.0 + eta),
    ], dtype=DTYPE)


shape_function_derivatives = jax.jacobian(shape_functions)
_g = 1.0 / jnp.sqrt(jnp.asarray(3.0, dtype=DTYPE))
GAUSS_POINTS = jnp.array([[-_g, -_g], [_g, -_g], [_g, _g], [-_g, _g]], dtype=DTYPE)
GAUSS_WEIGHTS = jnp.ones(4, dtype=DTYPE)
N_AT_GP = jax.vmap(shape_functions)(GAUSS_POINTS)
DN_AT_GP = jax.vmap(shape_function_derivatives)(GAUSS_POINTS)


def element_quadrature(element_coords):
    """Jacobian determinants and physical shape-function gradients at the four Gauss points of one element."""
    def per_qp(dN):
        jacobian = element_coords.T @ dN
        det_j = jnp.linalg.det(jacobian)
        grad_n = dN @ jnp.linalg.inv(jacobian)
        return det_j, grad_n
    return jax.vmap(per_qp)(DN_AT_GP)


def gauss_value(q, nodal_values):
    """Value of a bilinear nodal field (4 element-node values) at Gauss point ``q``."""
    return N_AT_GP[q] @ nodal_values


def _element_dofs(conn: np.ndarray) -> jnp.ndarray:
    edof = np.zeros((conn.shape[0], 8), dtype=np.int32)
    edof[:, 0::2] = 2 * conn
    edof[:, 1::2] = 2 * conn + 1
    return jnp.asarray(edof)


def build_mesh(nelx: int, nely: int, h: float = 1.0):
    """Open rectangular grid of ``nelx x nely`` square elements of size ``h``.

    Returns ``(coords, conn, edof)``: node coordinates ``((nelx+1)(nely+1), 2)``, element connectivity ``(ne, 4)``
    and element degrees of freedom ``(ne, 8)``.
    """
    nelx, nely = int(nelx), int(nely)
    ix = np.repeat(np.arange(nelx + 1), nely + 1)
    iy = np.tile(np.arange(nely + 1), nelx + 1)
    coords = jnp.asarray(np.stack([ix, iy], axis=1), dtype=DTYPE) * h
    elx, ely = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
    elx, ely = elx.ravel(), ely.ravel()
    a = (nely + 1) * elx + ely
    b = (nely + 1) * (elx + 1) + ely
    conn = np.stack([a, b, b + 1, a + 1], axis=1).astype(np.int32)
    return coords, jnp.asarray(conn), _element_dofs(conn)


def build_periodic_mesh(nelx: int, nely: int):
    """Q4 connectivity on a torus: opposite faces of the cell share nodes.

    Returns ``(conn, edof)``. Element order matches :func:`build_mesh`, so element-grid utilities (filters, masks,
    disorder samplers) are unchanged.
    """
    nelx, nely = int(nelx), int(nely)
    elx, ely = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
    elx, ely = elx.ravel(), ely.ravel()
    a = nely * elx + ely
    b = nely * ((elx + 1) % nelx) + ely
    c = nely * ((elx + 1) % nelx) + (ely + 1) % nely
    d = nely * elx + (ely + 1) % nely
    conn = np.stack([a, b, c, d], axis=1).astype(np.int32)
    return jnp.asarray(conn), _element_dofs(conn)


def grid_to_element_order(grids):
    """Element-order vectors ``(n, ne)`` from element grids ``(n, nely, nelx)``."""
    return grids.transpose(0, 2, 1).reshape(grids.shape[0], -1)


def nodal_grid(values, nelx: int, nely: int):
    """Open-grid nodal vector ``((nelx+1)(nely+1),)`` as a ``(nely+1, nelx+1)`` image (row = y)."""
    return np.asarray(jax.device_get(values)).reshape(nelx + 1, nely + 1).T


def element_grid(values, nelx: int, nely: int):
    """Element-order vector ``(ne,)`` as a ``(nely, nelx)`` image (row = y)."""
    return np.asarray(jax.device_get(values)).reshape(nelx, nely).T
