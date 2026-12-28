"""Variable-cell relaxation of 2D Coulomb systems at fixed area.

Positions and cell shape of a batch of restarts are optimized together on
frozen lattices (see lattice.Lattice); a restart whose cell deforms beyond what
its lattice covers, or whose energy is no longer finite, is stopped and reported.
"""

import warnings
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from . import bilayer_sum, ewald
from . import geometry as geo
from .lattice import make_lattice, stack_lattices


class RelaxResult(NamedTuple):
  """Final state of each of the R restarts.

  Attributes:
    cell (array): Lattice vectors (rows), shape (R, 2, 2).
    pos (array): Cartesian positions, not wrapped, shape (R, npart, 2).
    energy (array): Total energy of the returned state; NaN if the starting
        energy is not finite, shape (R,).
    status (tuple): "completed", "coverage_lost" or "not_finite" (energy or cell
        became inf or NaN) per restart.
    suggested_max_rotation (array): Degrees to continue a coverage_lost restart
        with; NaN otherwise, shape (R,).
    nsteps (array): Steps that led to the returned state, shape (R,).
  """
  cell: jax.Array
  pos: jax.Array
  energy: jax.Array
  status: tuple
  suggested_max_rotation: np.ndarray
  nsteps: np.ndarray


def _deform(cell0, uv):
  """Area-preserving deformation cell0 @ expm([[u, v], [v, -u]])."""
  u, v = uv
  r2 = u**2 + v**2
  small = r2 < 1e-6  # series: finite and accurate gradients near r = 0
  r = jnp.sqrt(jnp.where(small, 1.0, r2))
  cosh = jnp.where(small, 1 + r2/2 + r2**2/24, jnp.cosh(r))
  sinhc = jnp.where(small, 1 + r2/6 + r2**2/120, jnp.sinh(r)/r)
  return cell0 @ (cosh*jnp.eye(2) + sinhc*jnp.array([[u, v], [v, -u]]))


def relax(cell, pos, charge, *, hz=None, n_up=None, max_rotation=30.0,
          vg_threshold=None, rckc=None, optimizer=None, nstep=2000, chunk=20,
          callback=None):
  """Relax positions and cell shape at fixed area. Not jit-safe.

  After "coverage_lost", call relax again from res.cell and res.pos, with the
  same or a larger max_rotation (larger if nsteps is 0).
  "not_finite" usually means coincident particles: change the start or optimizer.

  Args:
    cell (array): Lattice vectors (rows), shape (2, 2) or (R, 2, 2). A single
        cell is used for all position sets.
    pos (array): Cartesian positions, shape (npart, 2) or (R, npart, 2).
    charge (array): Particle charges, shape (npart,).
    hz (float): Interlayer separation. Default None, meaning a monolayer.
    n_up (int): Number of particles in the top layer (listed first) if hz is
        given. Default None, meaning npart // 2.
    max_rotation (float): Largest simple-shear rotation (degrees) away from the
        starting cell that the sums cover, from 0 to 75. Default 30. Values
        well below 30 can stop at once with the default step size, and 0 does
        not mean a fixed cell.
    vg_threshold (float): See ewald.cutoffs. Default None.
    rckc (float): See ewald.cutoffs. Default None.
    optimizer (optax.GradientTransformation): Default None, meaning clipped
        Adam with learning rate 0.01, halved every 200 steps. It sees
        params (uv, frac): two cell-shape parameters and the fractional
        positions.
    nstep (int): Number of optimizer steps. Default 2000.
    chunk (int): Steps between checks of coverage and finite energy. A restart
        that fails a check returns its state from before that chunk. Default 20.
    callback (callable): callback(chunk_index, cells, energies), called after
        each chunk. Default None.

  Returns:
    RelaxResult: final state and status of each restart.
  """
  import optax  # imported here so that `import ezwald` works without it
  pos = jnp.asarray(pos, dtype=float)
  pos = pos[None] if pos.ndim == 2 else pos
  cell = jnp.asarray(cell, dtype=float)
  cell = jnp.broadcast_to(cell, (len(pos), 2, 2)) if cell.ndim == 2 else cell
  charge = jnp.asarray(charge, dtype=float)
  if len(cell) != len(pos):
    raise ValueError(f"got {len(cell)} cells but {len(pos)} position sets")
  if chunk < 1:
    raise ValueError("chunk must be at least 1")
  if not 0 <= max_rotation <= 75:
    raise ValueError("max_rotation must be between 0 and 75 degrees")
  if optimizer is None:
    optimizer = optax.chain(
        optax.clip(1.0), optax.adam(optax.exponential_decay(0.01, 200, 0.5)))
  if hz is None:
    cutoffs, energy_fn = ewald.cutoffs, ewald.energy
  else:
    n_up = pos.shape[1] // 2 if n_up is None else n_up
    cutoffs = partial(bilayer_sum.cutoffs, hz=hz)
    energy_fn = partial(bilayer_sum.energy, hz=hz, n_up=n_up)

  lats, alphas = [], []
  for cell0 in cell:
    rc, kc, alpha = cutoffs(
        cell0, vg_threshold=vg_threshold, rckc=rckc, max_rotation=max_rotation)
    lats.append(make_lattice(cell0, rc, kc, max_rotation))
    alphas.append(alpha)
  lats, alphas = stack_lattices(lats), jnp.array(alphas)

  def unpack(params, cell0):
    uv, frac = params
    new_cell = _deform(cell0, uv)
    return new_cell, frac @ new_cell

  def loss(params, lat, alpha):
    new_cell, new_pos = unpack(params, lat.cell0)
    return energy_fn(new_cell, new_pos, charge, lat, alpha)

  @jax.jit
  @partial(jax.vmap, in_axes=(0, 0, 0, 0, 0, None))
  def advance(state, energy, active, lat, alpha, n):
    """Take n steps; keep the old state if inactive, not finite or not covered."""
    def step(_, state):
      params, opt_state = state
      grads = jax.grad(loss)(params, lat, alpha)
      updates, opt_state = optimizer.update(grads, opt_state, params)
      return optax.apply_updates(params, updates), opt_state

    new_state = jax.lax.fori_loop(0, n, step, state)
    new_cell = unpack(new_state[0], lat.cell0)[0]
    new_energy = loss(new_state[0], lat, alpha)
    finite = jnp.isfinite(new_energy) & jnp.all(jnp.isfinite(new_cell))
    keep = active & finite & lat.covers(new_cell)
    state = jax.tree_util.tree_map(
        lambda new, old: jnp.where(keep, new, old), new_state, state)
    energy = jnp.where(keep, new_energy, energy)
    return state, energy, keep, finite, geo.cell_stretch(lat.cell0, new_cell)[1]

  nrestart = len(pos)
  params = (jnp.zeros((nrestart, 2)), pos @ jnp.linalg.inv(cell))
  state = (params, jax.vmap(optimizer.init)(params))
  status = np.full(nrestart, "completed", dtype=object)
  nsteps = np.zeros(nrestart, dtype=int)
  suggested = np.full(nrestart, np.nan)
  # zero steps: energies of the starting states
  _, energy, _, finite, _ = advance(
      state, jnp.full(nrestart, jnp.nan), np.ones(nrestart, dtype=bool), lats, alphas, 0)
  active = np.asarray(finite)
  status[~active] = "not_finite"
  for ichunk, start in enumerate(range(0, nstep, chunk)):
    if not active.any():
      break
    n = min(chunk, nstep - start)
    state, energy, keep, finite, smax = advance(
        state, energy, active, lats, alphas, n)
    keep = np.asarray(keep)
    for r in np.flatnonzero(active & ~keep):
      status[r] = "coverage_lost" if finite[r] else "not_finite"
      if finite[r]:
        angle = geo.stretch_rotation(float(smax[r]))
        suggested[r] = min(np.ceil(angle/15)*15, 75.0)  # 90 would need infinite padding
    active = keep
    nsteps[active] += n
    if callback is not None:
      callback(ichunk, jax.vmap(unpack)(state[0], cell)[0], energy)

  if not active.all():
    message = "some restarts stopped early."
    lost = ", ".join(f"{r} (suggested max_rotation={suggested[r]:g})"
                     for r in np.flatnonzero(status == "coverage_lost"))
    if lost:
      message += (f" coverage_lost: {lost}; the cell deformed beyond max_rotation="
                  f"{max_rotation:g}, call relax again from the returned cell and pos.")
    bad = ", ".join(str(r) for r in np.flatnonzero(status == "not_finite"))
    if bad:
      message += f" not_finite: {bad}; the energy or cell became inf or NaN."
    warnings.warn(message, UserWarning, stacklevel=2)
  new_cell, new_pos = jax.vmap(unpack)(state[0], cell)
  return RelaxResult(new_cell, new_pos, energy, tuple(status), suggested, nsteps)


def random_starts(key, n_restarts, area, n_particles, theta_range=(40.0, 140.0),
                  length_range=(0.55, 1.8)):
  """Random cells of fixed area with uniformly distributed particles.

  Args:
    key (array): jax PRNG key.
    n_restarts (int): Number of starts R.
    area (float): Cell area.
    n_particles (int): Particles per cell.
    theta_range (tuple): Range of the cell angle in degrees.
    length_range (tuple): Range of the first side in units of sqrt(area).

  Returns:
    tuple: (cells, pos), shapes (R, 2, 2) and (R, n_particles, 2); pos is
        Cartesian.
  """
  key_a, key_theta, key_pos = jax.random.split(key, 3)
  a = jnp.sqrt(area)*jax.random.uniform(
      key_a, (n_restarts,), minval=length_range[0], maxval=length_range[1])
  theta = jnp.radians(jax.random.uniform(
      key_theta, (n_restarts,), minval=theta_range[0], maxval=theta_range[1]))
  b = area/(a*jnp.sin(theta))
  cells = jnp.stack([
      jnp.stack([a, jnp.zeros_like(a)], axis=-1),
      jnp.stack([b*jnp.cos(theta), b*jnp.sin(theta)], axis=-1)], axis=1)
  frac = jax.random.uniform(key_pos, (n_restarts, n_particles, 2))
  return cells, frac @ cells
