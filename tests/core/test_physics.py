"""Physical and interface checks of the package that need no reference outputs."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import crax
from crax import disorder as D
from crax.homogenization import PeriodicCellSolver


def plane_strain_c11(E=210.0, nu=0.3):
    return E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))


def plane_strain_c12(E=210.0, nu=0.3):
    return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


def cell(n=10, direction="uniaxial_x", steps=1, amplitude=1e-5, kres=1e-12):
    problem = crax.Problem(nelx=n, nely=n - 2, residual_stiffness=kres, phase_field_length=0.25)
    return PeriodicCellSolver(problem, crax.Loading(amplitude=amplitude, steps=steps, sweeps=1, direction=direction))


def test_torus_mesh():
    p = cell()
    assert p.nnode == p.nelx * p.nely and p.ndof == 2 * p.nnode
    assert all(len(set(row)) == 4 for row in np.asarray(p.conn))
    assert p.std_node_map.shape == ((p.nelx + 1) * (p.nely + 1),)


@pytest.mark.parametrize("direction,component,expected", [
    ("uniaxial_x", 0, plane_strain_c11()), ("uniaxial_x", 1, plane_strain_c12()),
    ("shear", 2, 210.0 / (2.0 * 1.3)),
])
def test_homogeneous_cell_matches_plane_strain_moduli(direction, component, expected):
    """A solid cell deforms affinely (zero fluctuation) and sigma_bar = C : eps_bar."""
    p = cell(direction=direction)
    x = jnp.ones((p.nely, p.nelx))
    _, Ee, Gce, ft = p.material_fields(x)
    e = jnp.asarray(1e-5)
    d0 = jnp.zeros(p.nnode)
    u = p.u_solve_cell(d0, Ee, Gce, ft, e)
    assert float(jnp.max(jnp.abs(u))) < 1e-14
    sigma = p.macro_stress_voigt(u, d0, Ee, Gce, ft, e) / float(e)
    np.testing.assert_allclose(float(sigma[component]), expected, rtol=5e-7)


def test_hill_mandel_energy_conjugacy():
    """Linear heterogeneous cell: Psi = e R / 2, and the modulus lies below the solid bound."""
    p = cell()
    x = jax.random.uniform(jax.random.PRNGKey(3), (p.nely, p.nelx), minval=0.3, maxval=1.0)
    _, Ee, Gce, ft = p.material_fields(x)
    e = jnp.asarray(2e-5)
    d0 = jnp.zeros(p.nnode)
    u = p.u_solve_cell(d0, Ee, Gce, ft, e)
    assert float(jnp.max(jnp.abs(u))) > 1e-12
    energy = p.cell_strain_energy(u, d0, Ee, Gce, ft, e * p.macro_strain_voigt)
    reaction = p.macro_reaction(u, d0, Ee, Gce, ft, e)
    np.testing.assert_allclose(float(energy), 0.5 * float(e * reaction), rtol=1e-7)
    assert float(reaction) < plane_strain_c11() * float(e) * p.width * p.height


def test_periodic_filter_commutes_with_translation():
    p = cell()
    x = jax.random.uniform(jax.random.PRNGKey(5), (p.nely, p.nelx), minval=p.xmin, maxval=1.0)
    np.testing.assert_allclose(np.asarray(p.density_filter(jnp.roll(x, (3, 5), axis=(0, 1)))),
                               np.asarray(jnp.roll(p.density_filter(x), (3, 5), axis=(0, 1))), atol=1e-13)


def test_forward_damages_and_output_is_periodic():
    p = PeriodicCellSolver(crax.Problem(nelx=12, phase_field_length=2.5 / 12), crax.Loading(steps=3, sweeps=1))
    x0 = p.initial_design(0.35)
    s = D.sample(p, 1, jax.random.PRNGKey(3), crax.Disorder())
    r = p.forward_sample(x0, s["strength_multiplier"][0], s["toughness_multiplier"][0])
    grid = np.asarray(r["final_damage"]).reshape(p.nelx + 1, p.nely + 1)
    assert float(np.max(grid)) > 0.05 and float(r["absorbed_work"]) > 0.0
    np.testing.assert_allclose(grid[0, :], grid[-1, :], atol=1e-14)
    np.testing.assert_allclose(grid[:, 0], grid[:, -1], atol=1e-14)


def test_periodic_disorder_statistics():
    """Periodic fields: unit mean, CoV 0.25, seamless across the cell boundary, target cross-correlation."""
    samples = D.sample_periodic(32, 32, 1.0 / 32, 400, jax.random.PRNGKey(11), crax.Disorder(max_modes=0))
    grid = np.asarray(samples["strength_grid"])
    np.testing.assert_allclose(grid.mean(), 1.0, atol=0.02)
    np.testing.assert_allclose(grid.std(axis=0).mean(), 0.25, atol=0.03)
    seam = np.corrcoef(grid[:, :, 0].ravel(), grid[:, :, -1].ravel())[0, 1]
    interior = np.corrcoef(grid[:, :, 15].ravel(), grid[:, :, 16].ravel())[0, 1]
    assert abs(seam - interior) < 0.04
    s = np.log(grid).ravel()
    t = np.log(np.asarray(samples["toughness_grid"])).ravel()
    assert abs(np.corrcoef(s, t)[0, 1] - D.gaussian_correlation(0.75, 0.25, 0.25)) < 0.03


def test_paper_disorder_mode_count():
    basis = D.periodic_basis(100, 100, 0.01, 0.15, 0.99, 256)
    assert basis["mode_count"] == 55
    assert abs(basis["energy_fraction_captured"] - 0.992) < 1e-3


def test_certification_fields_restrict_consistently():
    """A coarser evaluation grid sees the band-limited version of the same reference realization."""
    s200, _ = crax.certification_fields(424242, 2, nx=40, reference_grid=80)
    s400, _ = crax.certification_fields(424242, 2, nx=80, reference_grid=80)
    assert s200.shape == (2, 40, 40) and s400.shape == (2, 80, 80)
    coarse = s400.reshape(2, 40, 2, 40, 2).mean(axis=(2, 4))
    assert np.corrcoef(coarse.ravel(), s200.ravel())[0, 1] > 0.95


def test_load_direction():
    assert crax.load_direction("uniaxial_x") == (1.0, 0.0, 0.0)
    v = crax.load_direction(30.0, decimals=6)
    assert v == (0.75, 0.25, 0.866025)
    c2, s2, g = crax.load_direction(37.0)
    assert abs(c2 + s2 - 1.0) < 1e-15 and abs(g * g - 4 * c2 * s2) < 1e-14
    with pytest.raises(ValueError):
        crax.load_direction("0,0,0")


def test_config_json_round_trip(tmp_path):
    recipe = crax.Recipe(problem=crax.Problem(material=crax.Material(Gc=5.0176e-5), remat_load_steps=True),
                         load_mode="random_angle", loading=crax.Loading(amplitude=0.006, steps=40, sweeps=12))
    crax.save_json(recipe, tmp_path / "recipe.json")
    back = crax.load_json(crax.Recipe, tmp_path / "recipe.json")
    assert back == recipe
    assert crax.from_dict(crax.Recipe, {"objective": "stiffness"}).objective == "stiffness"
    with pytest.raises(TypeError):
        crax.from_dict(crax.Recipe, {"move": 0.03})


def test_defaults_are_the_paper_values():
    p, r, c = crax.Problem(), crax.Recipe(), crax.CertificationProtocol()
    assert p.phase_field_length == 0.025 and p.filter_radius == 2.5 and p.residual_stiffness == 1e-9
    assert abs(p.material.characteristic_length - 1.640625) < 1e-12
    assert (r.move_limit, r.volume_fraction, r.batch_size, r.cvar_fraction, r.max_iterations) == (0.012, 0.35, 4, 0.5,
                                                                                                    1000)
    assert (r.loading.steps, r.loading.sweeps, r.loading.amplitude) == (20, 2, 0.02)
    assert (c.loading.steps, c.loading.sweeps, c.refinement, c.beta, c.samples) == (136, 6, 2, 1024.0, 16)
    assert c.seeds == (424242, 424243, 424244)
    with pytest.raises(ValueError):
        crax.Problem(phase_field_length=0.0)


def test_design_round_trip(tmp_path):
    design = crax.Design(np.eye(6), beta=512.0, name="eye", metadata={"source": "test"})
    folder = crax.save_design(design, tmp_path / "eye")
    back = crax.load_design(folder)
    assert back.name == "eye" and back.beta == 512.0 and np.array_equal(back.x, design.x)
    assert json.loads((folder / "metadata.json").read_text())["source"] == "test"
    assert crax.load_design(folder, beta=64.0).beta == 64.0


def test_simulate_and_density_paths_agree_for_a_binary_design():
    """Projecting a binary design at beta 1024 and solving its density equals solving inside the projection."""
    x = np.zeros((12, 12))
    x[3:7, :] = 1.0
    problem = crax.Problem(nelx=12, phase_field_length=2.5 / 12)
    loading = crax.Loading(amplitude=0.02, steps=4, sweeps=1)
    a = crax.simulate(crax.Design(x, 1024.0), problem, loading)
    b = crax.simulate_density(crax.physical_density(crax.Design(x, 1024.0), problem), problem, loading)
    assert a.work > 0 and abs(a.work - b.work) <= 1e-6 * a.work


def test_optimizer_checkpoint_resume_is_exact(tmp_path):
    recipe = crax.Recipe(problem=crax.Problem(nelx=10, phase_field_length=0.25),
                         loading=crax.Loading(amplitude=0.02, steps=3, sweeps=1), batch_size=2, monitor_samples=2,
                         validation_every=2, max_iterations=4)
    full = crax.optimize(recipe)
    crax.optimize(recipe, output_dir=tmp_path, max_iterations=2)
    resumed = crax.optimize(recipe, output_dir=tmp_path)
    assert resumed.iterations == 4
    np.testing.assert_array_equal(full.x, resumed.x)


def test_paired_statistics():
    rng = np.random.default_rng(0)
    b = 1.0 + 0.1 * rng.standard_normal(48)
    a = 1.1 * b
    out = crax.paired_comparison(a, b, n_resamples=2000)
    assert abs(out["mean"]["rel"] - 0.1) < 1e-12 and out["won"] == 48 and out["mean"]["p"] < 0.01
    adj = crax.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])
    Y = np.exp(0.2 * np.cos(np.radians(np.arange(0, 180, 15)))[:, None] + 0.01 * rng.standard_normal((12, 16)))
    dd = crax.direction_dependence(Y, n_resamples=500)
    assert 0.1 < dd["D"] < 0.2
