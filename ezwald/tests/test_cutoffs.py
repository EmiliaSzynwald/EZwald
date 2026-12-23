import math

import jax.numpy as jnp
import numpy as np
import pytest

from ezwald import bilayer_sum, ewald, lattice
from ezwald import geometry as geo

SQ = jnp.eye(2) * np.sqrt(2.0)


def test_cutoffs_defaults_square():
    rc, kc, a = ewald.cutoffs(SQ)
    assert np.isclose(rc, np.sqrt(2) / 2) and np.isclose(a, 7.18, atol=0.01) and np.isclose(kc, 68.0, atol=0.2)


def test_cutoffs_rckc_matches_legacy():
    rc, kc, a = ewald.cutoffs(SQ, rckc=30.0)
    rc0, kc0 = lattice.compute_cutoffs(SQ, 30.0)
    assert np.allclose([rc, kc, a], [rc0, kc0, ewald.alpha(rc0, kc0)])


def test_cutoffs_basis_invariant():
    assert np.allclose(ewald.cutoffs(SQ), ewald.cutoffs(jnp.array([[1.0, 0.0], [5.0, 1.0]]) * np.sqrt(2)))


def test_cutoffs_padding_shrinks_rc():
    rc30, kc30, _ = ewald.cutoffs(SQ, max_rotation=30.0)
    rc0, kc0, _ = ewald.cutoffs(SQ)
    assert np.isclose(rc30, rc0 / geo.shear_stretch(30.0)) and kc30 > kc0


def test_cutoffs_hexagonal_uses_height():
    rc, _, _ = ewald.cutoffs(jnp.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]]))
    assert np.isclose(rc, np.sqrt(3) / 4)                  # below r_WS = 0.5


def test_cutoffs_conflicting_knobs_raise():
    with pytest.raises(ValueError):
        ewald.cutoffs(SQ, rckc=30.0, vg_threshold=1e-10)


def test_bilayer_cutoffs_delegates_and_checks_hz():
    out = bilayer_sum.cutoffs(SQ, max_rotation=30.0, hz=0.5)
    assert out == ewald.cutoffs(SQ, max_rotation=30.0)
    assert all(type(x) is float for x in out)
    for hz in (None, -0.1):
        with pytest.raises(ValueError):
            bilayer_sum.cutoffs(SQ, hz=hz)


@pytest.mark.parametrize("a, hz", [(0.3, 0.01), (7.0, 1.0), (25.0, 20.0)])
def test_interlayer_weight_bounded_monotone_finite(a, hz):
    g = jnp.linspace(1e-3, 40 * a, 4000)[:, None] * jnp.array([1.0, 0.0])
    wi = bilayer_sum.calc_gweight(g, 2.0, a); we = bilayer_sum.calc_gweight_interlayer(g, 2.0, a, hz)
    assert jnp.all(jnp.isfinite(we)) and jnp.all(we <= wi * (1 + 1e-10)) and jnp.all(jnp.diff(we) <= 1e-300)


def test_cutoffs_meet_threshold():
    rc, kc, a = ewald.cutoffs(SQ, vg_threshold=1e-8)
    assert np.isclose(math.erfc(a * rc) / rc, 1e-8, rtol=1e-6)
    assert np.isclose(ewald.gweight_2d(kc, 2.0, a), 1e-8, rtol=1e-6)


@pytest.mark.parametrize("vg", [0.0, -1e-12, 10.0])
def test_cutoffs_impossible_threshold_raises(vg):
    with pytest.raises(ValueError, match="vg_threshold"):
        ewald.cutoffs(SQ, vg_threshold=vg)


def test_interlayer_weight_equals_intralayer_at_zero_hz():
    g = jnp.linspace(0.1, 60.0, 200)[:, None] * jnp.array([1.0, 0.0])
    wi = bilayer_sum.calc_gweight(g, 2.0, 7.0)
    we = bilayer_sum.calc_gweight_interlayer(g, 2.0, 7.0, 0.0)
    assert np.allclose(we, wi, rtol=1e-12, atol=0)
