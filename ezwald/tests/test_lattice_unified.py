"""Tests for the geometry helpers behind the unified lattice sums."""

import jax
import numpy as np
import jax.numpy as jnp
import pytest
from ezwald import ewald, lattice
from ezwald import geometry as geo

SQ = jnp.eye(2) * np.sqrt(2.0)


def _as_set(kvecs):
    return {tuple(k) for k in np.round(np.asarray(kvecs), 8).tolist()}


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


def test_make_lattice_fixed_cell_matches_ksphere():
    rc, kc, _ = ewald.cutoffs(SQ)
    lat = lattice.make_lattice(SQ, rc, kc)
    kv = lat.kvecs(SQ)
    ref = geo.get_ksphere(geo.calc_recvec(SQ), kc, positive=True)
    assert _as_set(kv) == _as_set(ref[jnp.linalg.norm(ref, axis=1) > 0])


def test_make_lattice_rejects_rc_beyond_rotation_budget():
    rc, kc, _ = ewald.cutoffs(SQ)
    with pytest.raises(ValueError, match="max_rotation"):
        lattice.make_lattice(SQ, rc, kc, 30.0)
    rc, kc, _ = ewald.cutoffs(SQ, max_rotation=30.0)
    lattice.make_lattice(SQ, rc, kc, 30.0)


def test_covers_within_and_beyond_budget():
    rc, kc, _ = ewald.cutoffs(SQ, max_rotation=30.0)
    lat = lattice.make_lattice(SQ, rc, kc, max_rotation=30.0)
    shear = lambda g: SQ @ jnp.array([[1.0, 0.0], [g, 1.0]])
    assert lat.covers(shear(np.tan(np.radians(25))))
    assert not lat.covers(shear(np.tan(np.radians(70))))


def test_covers_rigid_rotation():
    rc, kc, _ = ewald.cutoffs(SQ, max_rotation=30.0)
    lat = lattice.make_lattice(SQ, rc, kc, max_rotation=30.0)
    R = jnp.array([[0.0, 1.0], [-1.0, 0.0]])
    assert lat.covers(SQ @ R)


def test_covers_zero_padding():
    rc, kc, _ = ewald.cutoffs(SQ)
    lat = lattice.make_lattice(SQ, rc, kc)
    t = 0.7; R = jnp.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    assert lat.covers(SQ) and lat.covers(SQ @ R)
    assert not lat.covers(SQ @ jnp.array([[1.0, 0.0], [0.1, 1.0]]))


def test_stack_lattices_pads_with_mask():
    c2 = jnp.diag(jnp.array([np.sqrt(6.0), np.sqrt(2 / 3)]))
    l1 = lattice.make_lattice(SQ, *ewald.cutoffs(SQ)[:2]); l2 = lattice.make_lattice(c2, *ewald.cutoffs(c2)[:2])
    st = lattice.stack_lattices([l1, l2])
    assert st.gidx.shape[0] == 2 and st.gmask[0].sum() == l1.gidx.shape[0] and st.gmask[1].sum() == l2.gidx.shape[0]
    assert np.array_equal(st.gidx[0][st.gmask[0]], l1.gidx) and np.array_equal(st.gidx[1][st.gmask[1]], l2.gidx)


def test_stack_lattices_with_empty_gidx():
    empty = lattice.make_lattice(SQ, 0.5, 1.0); full = lattice.make_lattice(SQ, 0.5, 10.0)
    assert len(empty.gidx) == 0 and len(full.gidx) > 0
    pos, q = jnp.array([[0.0, 0.0], [0.3, 0.4]]), jnp.ones(2)
    energy = jax.value_and_grad(lambda c, lat: ewald.energy(c, pos, q, lat, 3.0))
    e, g = jax.vmap(energy, in_axes=(None, 0))(SQ, lattice.stack_lattices([empty, full]))
    for i, lat in enumerate([empty, full]):
        e1, g1 = energy(SQ, lat)
        np.testing.assert_allclose(e[i], e1, rtol=1e-12)
        np.testing.assert_allclose(g[i], g1, atol=1e-12)


def test_covered_cell_keeps_every_g():
    cell0 = jnp.array([[1.0, 0.0], [5.0, 1.0]])             # skewed basis of a square lattice
    rc, kc, _ = ewald.cutoffs(cell0, max_rotation=30.0)
    lat = lattice.make_lattice(cell0, rc, kc, max_rotation=30.0)
    cell = cell0 @ jnp.array([[1.0, 0.0], [np.tan(np.radians(30.0)), 1.0]])
    assert lat.covers(cell)
    need = geo.get_ksphere(geo.calc_recvec(cell), kc)
    need = need[jnp.linalg.norm(need, axis=1) > 0]
    have = lat.kvecs(cell)
    assert _as_set(need) <= _as_set(jnp.concatenate([have, -have]) + 0.0)


def test_covers_vmap_stacked():
    c2 = jnp.diag(jnp.array([np.sqrt(6.0), np.sqrt(2 / 3)]))
    lats = [lattice.make_lattice(c, *ewald.cutoffs(c)[:2]) for c in (SQ, c2)]
    cells = jnp.stack([SQ, c2 @ jnp.array([[1.0, 0.0], [0.1, 1.0]])])
    covered = jax.jit(jax.vmap(lattice.Lattice.covers))(lattice.stack_lattices(lats), cells)
    assert covered.tolist() == [True, False]
