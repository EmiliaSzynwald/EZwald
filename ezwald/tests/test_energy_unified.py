"""Tests for the pure-function energies on a frozen Lattice."""

import jax
import numpy as np
import jax.numpy as jnp
import pytest
from jax.scipy.special import erfc

from ezwald import bilayer_sum, ewald, lattice
from ezwald import geometry as geo
from ezwald.tests.test_gpoints import (
    PARITY_CASES, SKEWED_CASES, _phase_iii, _two_particle)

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


def _tight_legacy_energy(cell, pos, n_up, hz, g_box=300, g_threshold=1e-14):
    """Copy of the original EwaldSumSlab sums (3x3 images, box of G), all charges -1."""
    cell, pos = jnp.asarray(cell), jnp.asarray(pos)
    recvec = geo.calc_recvec(cell)
    area = geo.calc_volume(cell)
    alpha = 5.0 / jnp.min(2 * jnp.pi / jnp.linalg.norm(recvec, axis=1))
    disp_fn = geo.gen_pbc_disp_fn(cell)
    images = geo.gen_lattice(cell, (3, 3))
    top, bot = pos[:n_up], pos[n_up:]
    nt, nb = len(top), len(bot)
    # constant part
    e = -alpha / jnp.sqrt(jnp.pi) * (nt + nb)
    e -= jnp.sqrt(jnp.pi) / (area * alpha) * (nt**2 + nb**2)
    e -= (2 * jnp.exp(-(alpha * hz)**2) * jnp.sqrt(jnp.pi) / (area * alpha)
          - 2 * jnp.pi * hz * erfc(alpha * hz) / area) * nt * nb
    # real space
    rimg = jnp.linalg.norm(images[1:], axis=-1)
    e += 0.5 * (nt + nb) * jnp.sum(erfc(alpha * rimg) / rimg)  # self image
    for layer in (top, bot):
        disp = geo.displace_matrix(layer, layer, disp_fn=disp_fn)
        r = jnp.linalg.norm(disp + images[:, None, None] + jnp.eye(len(layer))[..., None], axis=-1)
        e += jnp.sum(jnp.triu(erfc(alpha * r) / r, k=1))
    disp = geo.displace_matrix(top, bot, disp_fn=disp_fn)
    r = jnp.sqrt(jnp.sum((disp + images[:, None, None])**2, axis=-1) + hz**2)
    e += jnp.sum(erfc(alpha * r) / r)
    # reciprocal space
    g = geo.gen_lattice(recvec, (2 * g_box + 1,) * 2, positive=True)
    g = g[jnp.any(g != 0, axis=-1)]
    gnorm = jnp.linalg.norm(g, axis=-1)
    wintra = 2 * jnp.pi / (area * gnorm) * erfc(gnorm / (2 * alpha))
    winter = jnp.pi / (area * gnorm) * (
        jnp.exp(gnorm * hz) * erfc(gnorm / (2 * alpha) + alpha * hz)
        + jnp.exp(-gnorm * hz) * erfc(gnorm / (2 * alpha) - alpha * hz))
    winter = jnp.where(jnp.isfinite(winter), winter, 0.0)  # exp overflow: drop G
    keep = (wintra > g_threshold) | (winter > g_threshold)
    g, wintra, winter = g[keep], wintra[keep], winter[keep]
    rho_t = jnp.exp(1j * (g @ top.T)).sum(axis=1)
    rho_b = jnp.exp(1j * (g @ bot.T)).sum(axis=1)
    e += wintra @ (jnp.abs(rho_t)**2 + jnp.abs(rho_b)**2)
    e += 2 * winter @ (rho_t * rho_b.conj()).real
    return e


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
