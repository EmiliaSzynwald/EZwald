import pathlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import ezwald
from ezwald import bilayer_sum, random_starts, relax


def bilayer_energy(cell, pos, charge, hz):
  return bilayer_sum.EwaldSumSlab(cell, hz).energy(charge, pos)


def test_relax_square_bilayer_stays_and_lowers_energy():
  cell = jnp.eye(2) * np.sqrt(2.0)
  pos = jnp.array([[0.0, 0.0], [0.6, 0.8]])
  q = -jnp.ones(2)
  res = relax(cell, pos, q, hz=0.85, nstep=400)
  assert res.status == ("completed",) and res.energy[0] < bilayer_energy(cell, pos, q, 0.85)
  assert np.isclose(abs(np.linalg.det(res.cell[0])), 2.0)          # fixed area


def test_relax_reports_coverage_lost():
  # a nearly square monolayer cell must shear toward hexagonal (stretch ~1.25), more than 5 degrees allows
  cell = jnp.array([[1.0, 0.0], [0.1, 1.0]])
  pos = jnp.array([[0.2, 0.3]])
  optimizer = optax.chain(optax.clip(1.0), optax.adam(optax.exponential_decay(0.1, 200, 0.5)))
  with pytest.warns(UserWarning, match="max_rotation"):
    res = relax(cell, pos, -jnp.ones(1), max_rotation=5.0, nstep=400, chunk=20, optimizer=optimizer)
  assert res.status == ("coverage_lost",) and res.suggested_max_rotation[0] == 30.0
  res2 = relax(res.cell, res.pos, -jnp.ones(1), max_rotation=float(res.suggested_max_rotation[0]), nstep=1500)
  assert res2.status == ("completed",)


@pytest.mark.filterwarnings("ignore:some restarts stopped")  # random cells may need more than 30 degrees
def test_relax_per_restart_cells():
  cells, pos = random_starts(jax.random.PRNGKey(0), 4, 2.0, 2)
  res = relax(cells, pos, -jnp.ones(2), hz=0.85, nstep=200)
  assert res.cell.shape == (4, 2, 2) and np.allclose(np.abs(np.linalg.det(res.cell)), 2.0)
  assert np.all(np.isfinite(res.energy))
  start = np.array([bilayer_energy(c, p, -jnp.ones(2), 0.85) for c, p in zip(cells, pos)])
  completed = np.array(res.status) == "completed"
  assert np.any(res.energy[completed] < start[completed])


def test_relax_hexagonal_monolayer_energy():
  # one particle per cell of area 1; start slightly off square (the square itself is a stationary point)
  res = relax(jnp.array([[1.0, 0.0], [0.1, 1.0]]), jnp.array([[0.2, 0.3]]), -jnp.ones(1), max_rotation=45.0, nstep=1500)
  assert np.isclose(res.energy[0], -3.921034 / 2, atol=1e-6)   # test_monolayer.py convention: -3.921034/(2*sqrt(ac))


def test_relax_stopped_restart_leaves_others_alone():
  # restart 0 shears out of its coverage, restart 1 starts near the hexagonal minimum
  a = np.sqrt(2/np.sqrt(3))
  cells = jnp.array([[[1.0, 0.0], [0.1, 1.0]], [[a, 0.0], [a/2 + 0.03, a*np.sqrt(3)/2]]])
  pos = jnp.array([[[0.2, 0.3]], [[0.1, 0.4]]])
  q = -jnp.ones(1)
  kwargs = dict(max_rotation=5.0, nstep=50, chunk=20, optimizer=optax.sgd(0.1))
  calls = []
  with pytest.warns(UserWarning, match="max_rotation"):
    res = relax(cells, pos, q, callback=lambda i, c, e: calls.append((i, c, e)), **kwargs)
  assert res.status == ("coverage_lost", "completed")
  assert res.nsteps[0] < 50 and res.nsteps[0] % 20 == 0 and res.nsteps[1] == 50
  assert np.isnan(res.suggested_max_rotation[1])
  assert [c[0] for c in calls] == [0, 1, 2]  # 20 + 20 + 10 steps
  np.testing.assert_array_equal(calls[-1][1], res.cell)
  # the returned energy belongs to the returned state
  for r in range(2):
    e = relax(res.cell[r], res.pos[r], q, nstep=0).energy[0]
    assert np.isclose(res.energy[r], e, atol=1e-10)
  # the kept state of restart 0 is the one a run of exactly nsteps reaches
  kept = relax(cells[0], pos[0], q, **{**kwargs, "nstep": int(res.nsteps[0])})
  np.testing.assert_allclose(res.cell[0], kept.cell[0], atol=1e-10)
  alone = relax(cells[1], pos[1], q, **kwargs)
  np.testing.assert_allclose(res.cell[1], alone.cell[0], atol=1e-10)
  np.testing.assert_allclose(res.pos[1], alone.pos[0], atol=1e-10)


def test_relax_stops_nonfinite_restart():
  # coincident particles in one layer have no finite energy
  cell = jnp.eye(2)
  pos = jnp.array([[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.4, 0.5]]])
  q = -jnp.ones(2)
  fixed_cell = optax.multi_transform(
      {"cell": optax.set_to_zero(), "pos": optax.sgd(0.01)}, ("cell", "pos"))
  for kwargs in [dict(nstep=0), dict(nstep=5), dict(nstep=5, optimizer=fixed_cell)]:
    with pytest.warns(UserWarning, match="not_finite: 0") as record:
      res = relax(cell, pos, q, max_rotation=60.0, **kwargs)
    assert len(record) == 1 and "max_rotation" not in str(record[0].message)
    assert res.status == ("not_finite", "completed")
    assert np.all(np.isnan(res.suggested_max_rotation))
    assert list(res.nsteps) == [0, kwargs["nstep"]]
    np.testing.assert_allclose(res.cell[0], cell)
    np.testing.assert_allclose(res.pos[0], pos[0])
    assert not np.isfinite(res.energy[0]) and np.isfinite(res.energy[1])
    alone = relax(cell, pos[1], q, max_rotation=60.0, **kwargs)
    np.testing.assert_allclose(res.energy[1], alone.energy[0], atol=1e-10)
    np.testing.assert_allclose(res.cell[1], alone.cell[0], atol=1e-10)
    np.testing.assert_allclose(res.pos[1], alone.pos[0], atol=1e-10)


def test_relax_nonfinite_during_run_keeps_last_good_state():
  # fixed cell; the position updates turn NaN after 5 steps
  optimizer = optax.multi_transform({
      "cell": optax.set_to_zero(),
      "pos": optax.scale_by_schedule(lambda i: jnp.where(i < 5, -0.01, jnp.nan)),
  }, ("cell", "pos"))
  args = jnp.eye(2), jnp.array([[0.0, 0.0], [0.3, 0.4]]), -jnp.ones(2)
  with pytest.warns(UserWarning, match="not_finite: 0"):
    res = relax(*args, optimizer=optimizer, nstep=20, chunk=5)
  good = relax(*args, optimizer=optimizer, nstep=5, chunk=5)
  assert res.status == ("not_finite",) and good.status == ("completed",)
  assert res.nsteps[0] == 5 and np.isfinite(res.energy[0])
  np.testing.assert_allclose(res.pos, good.pos)
  np.testing.assert_allclose(res.energy, good.energy)


def test_relax_warns_once_for_both_cases():
  # restart 0 is not finite, restart 1 shears out of its coverage
  cells = jnp.array([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.1, 1.0]]])
  pos = jnp.array([[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.4, 0.5]]])
  with pytest.warns(UserWarning) as record:
    res = relax(cells, pos, -jnp.ones(2), max_rotation=0.0, nstep=5)
  assert res.status == ("not_finite", "coverage_lost") and len(record) == 1
  message = str(record[0].message)
  assert "coverage_lost: 1 (suggested max_rotation=" in message and "not_finite: 0" in message


def test_relax_defaults_complete_near_known_structure():
  # 4 x 4 cells of the staggered square bilayer, positions jittered
  a = np.sqrt(2.0)
  ij = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(-1, 2)*a
  pos = np.concatenate([ij, ij + a/2])
  pos += 0.03*np.random.default_rng(0).normal(size=pos.shape)
  cell, q = 4*a*np.eye(2), -jnp.ones(32)
  res = relax(cell, pos, q, hz=0.85)
  assert res.status == ("completed",) and res.energy[0] < bilayer_energy(cell, pos, q, 0.85)


def test_relax_rejects_bad_input():
  q = -jnp.ones(1)
  with pytest.raises(ValueError, match="3 cells.*2 position sets"):
    relax(jnp.stack([jnp.eye(2)]*3), jnp.zeros((2, 1, 2)), q)
  with pytest.raises(ValueError, match="chunk"):
    relax(jnp.eye(2), jnp.zeros((1, 2)), q, chunk=0)
  with pytest.raises(ValueError, match="max_rotation"):
    relax(jnp.eye(2), jnp.zeros((1, 2)), q, max_rotation=80.0)


def test_import_without_optax():
  code = "import sys; sys.modules['optax'] = None; import ezwald, ezwald.ewald, ezwald.bilayer_sum"
  root = pathlib.Path(ezwald.__file__).parents[1]
  subprocess.run([sys.executable, "-c", code], cwd=root, check=True)


def test_random_starts():
  cells, pos = random_starts(jax.random.PRNGKey(1), 50, 3.0, 4)
  assert cells.shape == (50, 2, 2) and pos.shape == (50, 4, 2)
  np.testing.assert_allclose(jnp.linalg.det(cells), 3.0)
  a, b = np.linalg.norm(cells, axis=-1).T
  theta = np.degrees(np.arccos(np.sum(cells[:, 0]*cells[:, 1], axis=-1)/(a*b)))
  assert np.all((a >= 0.55*np.sqrt(3.0)) & (a <= 1.8*np.sqrt(3.0)))
  assert np.all((theta >= 40.0 - 1e-9) & (theta <= 140.0 + 1e-9))
  frac = pos @ jnp.linalg.inv(cells)
  assert np.all((frac > -1e-12) & (frac < 1 + 1e-12))
