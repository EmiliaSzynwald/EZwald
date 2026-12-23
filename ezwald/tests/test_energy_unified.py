"""Tests for the pure-function energies on a frozen Lattice."""

import jax
import numpy as np
import jax.numpy as jnp
import pytest

from ezwald import bilayer_sum, ewald, lattice
from ezwald import geometry as geo
from ezwald.tests.test_gpoints import (
    PARITY_CASES, SKEWED_CASES, _phase_iii, _tight_legacy_energy, _two_particle)

SQ = jnp.eye(2) * np.sqrt(2.0)
HEX = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]]) * 1.52


def _case(name):
    if name == "phase_iii_L4_vacancy":
        cell, pos, n_up, _ = _phase_iii(4, vacancy=True)
        return cell, pos, n_up, 0.85
    cell, hz = {**PARITY_CASES, **SKEWED_CASES}[name]
    cell, pos, n_up, _ = _two_particle(cell)
    return cell, pos, n_up, hz


def _displaced(pos, scale=0.07):
    return jnp.asarray(pos + scale * np.random.default_rng(3).normal(size=np.shape(pos)))


def _bilayer(cell, pos, n_up, hz, max_rotation=0.0):
    """Energy with cutoffs and lattice built for cell."""
    rc, kc, a = bilayer_sum.cutoffs(cell, hz=hz, max_rotation=max_rotation)
    lat = lattice.make_lattice(cell, rc, kc, max_rotation)
    return jax.jit(bilayer_sum.energy, static_argnums=6)(
        jnp.asarray(cell), pos, -jnp.ones(len(pos)), lat, a, hz, n_up)


def _monolayer(cell, pos):
    rc, kc, a = ewald.cutoffs(cell)
    lat = lattice.make_lattice(cell, rc, kc)
    return jax.jit(ewald.energy)(jnp.asarray(cell), pos, -jnp.ones(len(pos)), lat, a)


@pytest.mark.parametrize("name", list(PARITY_CASES) + list(SKEWED_CASES) + ["phase_iii_L4_vacancy"])
def test_bilayer_energy_matches_tight_legacy(name):
    cell, pos, n_up, hz = _case(name)
    e = _bilayer(cell, jnp.asarray(pos), n_up, hz)
    ref = _tight_legacy_energy(cell, pos, n_up, hz)
    assert abs(e - ref) <= 1e-10 * abs(ref)


def test_monolayer_energy_matches_bonsall_maradudin_square():
    cell = jnp.eye(2) * 2
    pos = geo.gen_lattice(jnp.eye(2), (2, 2), kspace=False)
    assert np.isclose(_monolayer(cell, pos) / 4, -3.900265 / 2, atol=1e-5)


@pytest.mark.parametrize("name", ["square", "oblique_70deg", "hexagonal", "skewed_30deg", "skewed_160deg"])
def test_gradients_match_tight_legacy(name):
    cell, pos, n_up, hz = _case(name)
    pos = _displaced(pos)
    grad = jax.grad(lambda p: _bilayer(cell, p, n_up, hz))(pos)
    ref = jax.grad(lambda p: _tight_legacy_energy(cell, p, n_up, hz))(pos)
    assert jnp.abs(grad - ref).max() <= 1e-10 * jnp.abs(ref).max()


@pytest.mark.parametrize("case", ["sheared_2_1", "coincident", "zero_hz"])
def test_gradients_finite(case):
    cell, pos, n_up, hz = _case("sheared_2_1")  # the original sums give NaN here
    if case == "coincident":
        pos = np.zeros((2, 2))
    if case == "zero_hz":
        hz = 0.0
    q = -jnp.ones(2)
    rc, kc, a = bilayer_sum.cutoffs(cell, hz=hz)
    lat = lattice.make_lattice(cell, rc, kc)
    grads = jax.grad(bilayer_sum.energy, argnums=(0, 1, 5))(
        jnp.asarray(cell), jnp.asarray(pos), q, lat, a, hz, n_up)
    assert all(jnp.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("L", [1, 4])
@pytest.mark.parametrize("prim", [np.eye(2) * np.sqrt(2.0), HEX], ids=["square", "hexagonal"])
def test_energy_padding_independent(prim, L):
    cell, hz = L * prim, 0.85
    sites = np.asarray(geo.gen_lattice(prim, (L, L), kspace=False))
    pos = _displaced(np.concatenate([sites, sites + prim.sum(0) / 2]))
    n_up, q = L * L, -jnp.ones(2 * L * L)
    rc, kc, a = bilayer_sum.cutoffs(cell, hz=hz, max_rotation=30.0)
    lat = lattice.make_lattice(cell, rc, kc, 30.0)
    s = 0.999 * float(lat.s)
    energy = jax.jit(bilayer_sum.energy, static_argnums=6)
    deformations = [np.eye(2)]
    for t in np.arange(5) * np.pi / 5:
        rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        deformations.append(rot.T @ np.diag([s, 1 / s]) @ rot)
    for F in deformations:
        assert lat.covers(cell @ F)
        e = energy(jnp.asarray(cell @ F), pos @ F, q, lat, a, hz, n_up)
        ref = _bilayer(cell @ F, pos @ F, n_up, hz)
        assert abs(e - ref) <= 1e-10 * abs(ref)


def test_energy_unwrapped_positions():
    cell, pos, n_up, hz = _case("oblique_70deg")
    pos = _displaced(pos)
    moved = pos.at[0].add(3 * cell[0] - 2 * cell[1])
    for energy in (_monolayer, lambda c, p: _bilayer(c, p, n_up, hz)):
        ref = energy(cell, pos)
        assert abs(energy(cell, moved) - ref) <= 1e-12 * abs(ref)


def test_energy_rigid_rotation():
    cell, pos, n_up, hz = _case("oblique_70deg")
    pos = _displaced(pos)
    c, s = np.cos(0.7), np.sin(0.7)
    rot = np.array([[c, s], [-s, c]])
    for energy in (_monolayer, lambda c, p: _bilayer(c, p, n_up, hz)):
        ref = energy(cell, pos)
        assert abs(energy(cell @ rot, pos @ rot) - ref) <= 1e-12 * abs(ref)


def test_bilayer_large_hz_finite():
    cell, pos, n_up, _ = _case("square")
    q = -jnp.ones(2)
    rc, kc, a = bilayer_sum.cutoffs(cell, hz=20.0)
    lat = lattice.make_lattice(cell, rc, kc)
    e, grad = jax.value_and_grad(bilayer_sum.energy)(
        jnp.asarray(cell), jnp.asarray(pos), q, lat, a, 20.0, n_up)
    assert jnp.isfinite(e) and jnp.isfinite(grad).all()


def test_energy_sheared_basis():
    cell = np.eye(2) * np.sqrt(2.0)
    sheared = np.array([[1.0, 0.0], [5.0, 1.0]]) * np.sqrt(2.0)
    pos = _displaced(_two_particle(cell)[1])
    for energy in (_monolayer, lambda c, p: _bilayer(c, p, 1, 0.85)):
        ref = energy(cell, pos)
        assert abs(energy(sheared, pos) - ref) <= 1e-12 * abs(ref)


def test_energy_jit_grad_vmap():
    cell = jnp.eye(2) * np.sqrt(2.0)
    pos = _displaced(_two_particle(cell)[1])
    q = -jnp.ones(2)
    rc, kc, a = ewald.cutoffs(cell, max_rotation=30.0)
    lat = lattice.make_lattice(cell, rc, kc, 30.0)
    grad = jax.jit(jax.grad(ewald.energy))(cell, pos, q, lat, a)
    d = jnp.array([[0.3, -0.5], [0.8, 0.2]]) * 1e-4
    fd = (ewald.energy(cell + d, pos, q, lat, a) - ewald.energy(cell - d, pos, q, lat, a)) / 2
    assert np.isclose(jnp.sum(grad * d), fd, rtol=1e-6)
    # each cell has its own lattice, so the stacked index sets are masked
    cells = jnp.stack([cell @ jnp.array([[1.0, g], [0.0, 1.0]]) for g in (0.0, 0.1, 0.2)])
    cuts = [ewald.cutoffs(c) for c in cells]
    lats = [lattice.make_lattice(c, rc, kc) for c, (rc, kc, _) in zip(cells, cuts)]
    alphas = jnp.array([a for _, _, a in cuts])
    batched = jax.jit(jax.vmap(ewald.energy, (0, None, None, 0, 0)))(
        cells, pos, q, lattice.stack_lattices(lats), alphas)
    single = jnp.array([ewald.energy(c, pos, q, l, a) for c, l, a in zip(cells, lats, alphas)])
    assert np.allclose(batched, single, rtol=1e-12)


def test_energy_mixed_charges_independent_of_cutoffs():
    cell = jnp.array([[2.0, 0.0], [0.7, 1.8]])
    pos = jnp.array(np.random.default_rng(5).uniform(size=(5, 2))) @ cell
    q = jnp.array([1.0, -2.0, 0.5, -1.0, 1.7])             # mixed signs, charged layers, n_up = 2
    mono, bi = [], []
    for kw in (dict(vg_threshold=1e-12), dict(rckc=60.0), dict(max_rotation=45.0)):
        rc, kc, a = ewald.cutoffs(cell, **kw)
        lat = lattice.make_lattice(cell, rc, kc, kw.get("max_rotation", 0.0))
        mono.append(float(ewald.energy(cell, pos, q, lat, a)))
        bi.append(float(bilayer_sum.energy(cell, pos, q, lat, a, 0.6, 2)))
    assert np.ptp(mono) < 1e-9 and np.ptp(bi) < 1e-9


def test_batched_restarts_match_single():
    cells = jnp.stack([SQ, SQ @ jnp.diag(jnp.array([np.sqrt(3.0), 1 / np.sqrt(3.0)]))])  # square, 3:1
    hz, q = 0.85, -jnp.ones(2)
    pos = jnp.stack([_displaced(_two_particle(c)[1]) for c in cells])
    cuts = [bilayer_sum.cutoffs(c, hz=hz) for c in cells]
    lats = [lattice.make_lattice(c, rc, kc) for c, (rc, kc, _) in zip(cells, cuts)]
    assert len(lats[0].gidx) != len(lats[1].gidx)          # the stack is padded
    alphas = jnp.array([a for _, _, a in cuts])
    batched = jax.jit(
        jax.vmap(bilayer_sum.energy, (0, 0, None, 0, 0, None, None)), static_argnums=6
    )(cells, pos, q, lattice.stack_lattices(lats), alphas, hz, 1)
    single = jnp.array([bilayer_sum.energy(c, p, q, l, a, hz, 1)
                        for c, p, l, a in zip(cells, pos, lats, alphas)])
    assert np.allclose(batched, single, rtol=1e-12, atol=0)


# ----- make_ewald and EwaldSumSlab as wrappers -----
def test_make_ewald_skewed_cell_matches_energy():
    cell = SKEWED_CASES["skewed_160deg"][0]
    pos = jnp.array([[0.05, 0.05], [0.95, 0.95]]) @ cell   # in the cell, but far apart
    ew, rvecs, kvecs = ewald.make_ewald(cell, rckc=60.0)
    ref = _monolayer(cell, pos)
    assert abs(ew.sum(pos, -jnp.ones(2), rvecs, kvecs) - ref) <= 1e-10 * abs(ref)


def test_ewaldsumslab_deprecations():
    with pytest.warns(DeprecationWarning):
        bilayer_sum.EwaldSumSlab(SQ, 0.85, n_lat=2)
    with pytest.warns(DeprecationWarning):
        bilayer_sum.EwaldSumSlab(SQ, 0.85, g_threshold=1e-12)


@pytest.mark.parametrize("kw", [dict(alpha=3.0), dict(gpoints=jnp.ones((1, 2)))])
def test_ewaldsumslab_removed_inputs(kw):
    with pytest.raises(TypeError, match="relax"):
        bilayer_sum.EwaldSumSlab(SQ, 0.85, **kw)


def test_ewaldsumslab_unknown_keyword():
    with pytest.raises(TypeError, match="unexpected keyword argument 'foo'"):
        bilayer_sum.EwaldSumSlab(SQ, 0.85, foo=1)


def test_ewaldsumslab_traced_cell_raises():
    with pytest.raises(TypeError, match="relax"):
        jax.jit(lambda c: bilayer_sum.EwaldSumSlab(c, 0.85).alpha)(SQ)


def test_ewaldsumslab_default_threshold():
    _, _, a = bilayer_sum.cutoffs(SQ, vg_threshold=1e-12, hz=0.85)
    assert bilayer_sum.EwaldSumSlab(SQ, 0.85).alpha == a


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("kw", [
    dict(rckc=30.0, vg_threshold=1e-12),
    dict(rckc=30.0, g_threshold=1e-12),
    dict(vg_threshold=1e-12, g_threshold=1e-12),
])
def test_ewaldsumslab_conflicting_knobs_raise(kw):
    with pytest.raises(ValueError):
        bilayer_sum.EwaldSumSlab(SQ, 0.85, **kw)
