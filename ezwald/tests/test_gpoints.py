"""Tests for the reciprocal-space G-point set used by the bilayer (slab) Ewald sum.

The bilayer G-points are every half-space G != 0 with |G| < kc, with kc from
bilayer_sum.cutoffs (set by vg_threshold, or by rckc if given).
"""

import numpy as np
import jax.numpy as jnp
import pytest
from jax.scipy.special import erfc

from ezwald import geometry as geo

OBLIQUE = [np.array([[1.0, 0.0], [np.cos(t), np.sin(t)]]) * 1.3
           for t in np.radians([60.0, 70.0, 90.0, 110.0])]


def _as_set(v):
    return {tuple(np.round(np.asarray(x), 9)) for x in v}


@pytest.mark.parametrize("latvec", OBLIQUE)
def test_get_ksphere_positive_oblique(latvec):
    raxes = geo.calc_recvec(jnp.asarray(latvec))
    kc = 25.0
    full = _as_set(geo.get_ksphere(raxes, kc)) - {(0.0, 0.0)}
    half = _as_set(geo.get_ksphere(raxes, kc, positive=True)) - {(0.0, 0.0)}
    neg = {tuple(np.round(-np.array(k), 9)) for k in half}
    assert half | neg == full          # every +-G pair is represented
    assert half & neg == set()         # and only once


def test_get_ksphere_positive_3d():
    full = _as_set(geo.get_ksphere(jnp.eye(3), 3.0)) - {(0.0, 0.0, 0.0)}
    half = _as_set(geo.get_ksphere(jnp.eye(3), 3.0, positive=True)) - {(0.0, 0.0, 0.0)}
    neg = {tuple(np.round(-np.array(k), 9)) for k in half}
    assert half | neg == full and half & neg == set()


def test_get_ksphere_default_unchanged():
    raxes = geo.calc_recvec(jnp.asarray(OBLIQUE[1]))
    assert geo.get_ksphere(raxes, 25.0).shape == geo.get_ksphere(raxes, 25.0, positive=False).shape


# ----- Bilayer G-points built with bilayer_sum.cutoffs -----
from ezwald import bilayer_sum, lattice


def _tight_legacy_energy(cell, pos, n_up, hz, g_box=300, min_gweight=1e-14):
    """Copy of the original EwaldSumSlab sums (3x3 images, box of G), all charges -1."""
    cell, pos = jnp.asarray(cell), jnp.asarray(pos)
    recvec = geo.calc_recvec(cell)
    area = geo.calc_volume(cell)
    alpha = 5.0 / jnp.min(2 * jnp.pi / jnp.linalg.norm(recvec, axis=1))
    images = geo.gen_lattice(cell, (3, 3))

    def nearest_image(xa, xb):
        """xa[i] - xb[j] as its shortest image: wrap both into the cell, then
        pick the closest of the 3x3 neighbor shifts (the old "general" mode)."""
        inv = jnp.linalg.inv(cell)
        wa, wb = ((xa @ inv) % 1) @ cell, ((xb @ inv) % 1) @ cell
        d = (wa[:, None] - wb[None, :])[..., None, :] + images  # (na, nb, 9, 2)
        idx = jnp.argmin(jnp.linalg.norm(d, axis=-1), axis=-1)
        return jnp.take_along_axis(d, idx[..., None, None], axis=-2)[..., 0, :]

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
        disp = nearest_image(layer, layer)
        r = jnp.linalg.norm(disp + images[:, None, None] + jnp.eye(len(layer))[..., None], axis=-1)
        e += jnp.sum(jnp.triu(erfc(alpha * r) / r, k=1))
    disp = nearest_image(top, bot)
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
    keep = (wintra > min_gweight) | (winter > min_gweight)
    g, wintra, winter = g[keep], wintra[keep], winter[keep]
    rho_t = jnp.exp(1j * (g @ top.T)).sum(axis=1)
    rho_b = jnp.exp(1j * (g @ bot.T)).sum(axis=1)
    e += wintra @ (jnp.abs(rho_t)**2 + jnp.abs(rho_b)**2)
    e += 2 * winter @ (rho_t * rho_b.conj()).real
    return e


def _two_particle(cell):
    """One electron per layer, the second at the cell center (staggered)."""
    cell = np.asarray(cell, float)
    return cell, np.array([[0.0, 0.0], 0.5 * cell.sum(0)]), 1, 1


def _phase_iii(L, vacancy=False):
    a = np.sqrt(2.0)
    cell = L * np.diag([a, a])
    ij = np.stack(np.meshgrid(np.arange(L), np.arange(L)), -1).reshape(-1, 2) * a
    A, B = ij, ij + a / 2
    if vacancy:
        A = A[1:]
    return cell, np.concatenate([A, B]), len(A), len(B)


PARITY_CASES = {
    "square":        (np.eye(2) * 1.4142, 0.85),
    "rect_4to1":     (np.diag([4.0, 1.0]), 0.5),
    "oblique_70deg": (np.array([[1.5, 0.0], [1.5 * np.cos(1.22), 1.5 * np.sin(1.22)]]), 0.6),
    "hexagonal":     (np.array([[1.52, 0.0], [0.76, 1.316]]), 1.2),
    "large_hz":      (np.eye(2) * 1.4142, 5.0),
}


@pytest.mark.parametrize("name", list(PARITY_CASES) + ["phase_iii_L4_vacancy"])
def test_energy_matches_legacy_gpoints(name):
    if name == "phase_iii_L4_vacancy":
        cell, pos, n_up, n_down = _phase_iii(4, vacancy=True)
        hz = 0.85
    else:
        cell, hz = PARITY_CASES[name]
        cell, pos, n_up, n_down = _two_particle(cell)
    charge = -jnp.ones(n_up + n_down)
    new = bilayer_sum.EwaldSumSlab(cell, hz)
    e_new = float(new.energy(charge, jnp.asarray(pos), np=n_up))
    e_old = float(_tight_legacy_energy(cell, pos, n_up, hz))
    assert abs(e_new - e_old) <= 1e-10 * abs(e_old)


def test_gpoints_inside_cutoff_and_few():
    cell = np.eye(2) * 1.4142
    bew = bilayer_sum.EwaldSumSlab(cell, 0.85, rckc=30.0)
    _, kc = lattice.compute_cutoffs(jnp.asarray(cell), 30.0)
    g = np.linalg.norm(np.asarray(bew.gpoints), axis=-1)
    assert np.all((g > 0) & (g < kc))
    assert len(g) < 2000


# ----- Skewed / long cells: the G-sphere must be complete -----
def _skewed(theta_deg, aspect=4.0, scale=1.3):
    t = np.radians(theta_deg)
    return np.array([[1.0, 0.0], [aspect * np.cos(t), aspect * np.sin(t)]]) * scale


@pytest.mark.parametrize("theta", [30.0, 45.0, 160.0])
def test_get_ksphere_complete_for_skewed_cells(theta):
    raxes = geo.calc_recvec(jnp.asarray(_skewed(theta)))
    kc = 25.0
    brute = geo.gen_lattice(raxes, (201, 201), kspace=True)
    brute = brute[jnp.linalg.norm(brute, axis=-1) < kc]
    assert _as_set(geo.get_ksphere(raxes, kc)) == _as_set(brute)


SKEWED_CASES = {
    "skewed_160deg": (_skewed(160.0), 0.7),
    "skewed_30deg":  (_skewed(30.0), 0.7),
    "sheared_5_1":   (np.array([[1.0, 0.0], [5.0, 1.0]]), 0.5),
    "sheared_2_1":   (np.array([[1.0, 0.0], [2.0, 1.0]]), 0.5),
}


@pytest.mark.parametrize("name", list(SKEWED_CASES))
def test_energy_matches_legacy_gpoints_skewed(name):
    cell, hz = SKEWED_CASES[name]
    cell, pos, n_up, n_down = _two_particle(cell)
    charge = -jnp.ones(n_up + n_down)
    new = bilayer_sum.EwaldSumSlab(cell, hz)
    e_new = float(new.energy(charge, jnp.asarray(pos), np=n_up))
    e_old = float(_tight_legacy_energy(cell, pos, n_up, hz))
    assert abs(e_new - e_old) <= 1e-10 * abs(e_old)
