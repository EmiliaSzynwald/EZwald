"""Tests for the reciprocal-space G-point set used by the bilayer (slab) Ewald sum.

The bilayer G-points are built with the same cutoff rule as ewald.make_ewald:
every half-space G != 0 with |G| < kc, kc = rckc / r_WS.
"""

import numpy as np
import jax.numpy as jnp
import pytest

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


def test_get_ksphere_default_unchanged():
    raxes = geo.calc_recvec(jnp.asarray(OBLIQUE[1]))
    assert geo.get_ksphere(raxes, 25.0).shape == geo.get_ksphere(raxes, 25.0, positive=False).shape


# ----- Bilayer G-points built with the make_ewald cutoff rule -----
from ezwald import bilayer_sum, lattice


def _legacy_gpoints(latvec, hz, g_box=40, g_threshold=1e-12):
    """The old G-point set: a half-space box of indices |n| <= g_box (far larger than needed),
    then the same weight filter as _prepare_gpoints (which also drops G whose interlayer
    weight overflows to NaN at large |G| * hz)."""
    recvec = geo.calc_recvec(jnp.asarray(latvec))
    g = geo.gen_lattice(recvec, (2 * g_box + 1,) * 2, kspace=True, positive=True)
    g = g[jnp.linalg.norm(g, axis=-1) > 0]
    b = bilayer_sum.EwaldSumSlab(latvec, hz, gpoints=g)
    keep = (b.gweight > g_threshold) | (b.gweight_interlayer > g_threshold)
    return g[keep]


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
    old = bilayer_sum.EwaldSumSlab(cell, hz, gpoints=_legacy_gpoints(cell, hz))
    e_new = float(new.energy(charge, jnp.asarray(pos), np=n_up, nd=n_down))
    e_old = float(old.energy(charge, jnp.asarray(pos), np=n_up, nd=n_down))
    assert abs(e_new - e_old) <= 1e-10 * abs(e_old)


def test_gpoints_inside_cutoff_and_few():
    cell = np.eye(2) * 1.4142
    bew = bilayer_sum.EwaldSumSlab(cell, 0.85, rckc=30.0)
    _, kc = lattice.compute_cutoffs(jnp.asarray(cell), 30.0)
    g = np.linalg.norm(np.asarray(bew.gpoints), axis=-1)
    assert np.all((g > 0) & (g < kc))
    assert len(g) < 2000


def test_warns_when_cutoff_too_small():
    cell = np.eye(2) * 1.4142
    with pytest.warns(UserWarning, match="rckc"):
        bilayer_sum.EwaldSumSlab(cell, 0.85, alpha=50.0)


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
    old = bilayer_sum.EwaldSumSlab(cell, hz, gpoints=_legacy_gpoints(cell, hz, g_box=300))
    e_new = float(new.energy(charge, jnp.asarray(pos), np=n_up, nd=n_down))
    e_old = float(old.energy(charge, jnp.asarray(pos), np=n_up, nd=n_down))
    assert abs(e_new - e_old) <= 1e-10 * abs(e_old)
