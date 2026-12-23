"""Tests for the geometry helpers behind the unified lattice sums."""

import jax
import numpy as np
import jax.numpy as jnp
from ezwald import geometry as geo


def test_reduce_basis_sheared():
    red, U = geo.reduce_basis(jnp.array([[1.0, 0.0], [5.0, 1.0]]))
    assert np.allclose(sorted(np.linalg.norm(red, axis=1)), [1.0, 1.0])
    assert np.allclose(U @ np.array([[1.0, 0.0], [5.0, 1.0]]), red)


def test_rwsc_basis_invariant():
    assert np.isclose(geo.calc_rwsc(jnp.array([[1.0, 0.0], [5.0, 1.0]])), 0.5)


def test_rwsc_both_rows_long():
    # unimodular basis of the unit square whose +-3 combinations miss length 1
    assert np.isclose(geo.calc_rwsc(jnp.array([[13.0, 5.0], [8.0, 3.0]])), 0.5)


def test_min_height():
    hexa = jnp.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    assert np.isclose(geo.min_height(hexa), np.sqrt(3) / 2)
    assert np.isclose(geo.min_height(jnp.array([[1.0, 0.0], [5.0, 1.0]])), 1.0)


def test_shear_stretch_values():
    assert np.isclose(geo.shear_stretch(30.0), 1.3295, atol=1e-3)
    assert np.isclose(geo.shear_stretch(60.0), 2.1889, atol=1e-3)
    assert np.isclose(geo.stretch_rotation(geo.shear_stretch(45.0)), 45.0)


def test_cell_stretch_rotation_is_unit():
    c0 = jnp.array([[1.0, 0.0], [0.3, 1.2]]); t = 0.7
    R = jnp.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    assert np.allclose(geo.cell_stretch(c0, c0 @ R), (1.0, 1.0))


def test_cell_stretch_jit_vmap():
    scales = jnp.array([[2.0, 0.5], [1.0, 3.0]])
    cells = jax.vmap(jnp.diag)(scales)
    stretch = jax.jit(jax.vmap(geo.cell_stretch, (None, 0)))
    smin, smax = stretch(np.eye(2), cells)
    assert np.allclose(smin, [0.5, 1.0])
    assert np.allclose(smax, [2.0, 3.0])
