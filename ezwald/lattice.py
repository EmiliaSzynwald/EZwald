"""Lattice generation for Ewald summation.

This module builds real-space and reciprocal-space lattice vectors
from cell axes and cutoffs, used by the Ewald module to perform
the real- and reciprocal-space sums.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from ezwald import geometry as geo


class Lattice(NamedTuple):
  """Frozen reciprocal-space index set of a 2D cell; a jax pytree.

  Attributes:
    cell0 (array): Reference lattice vectors (rows), shape (2, 2).
    U (array): Integer basis reduction of cell0, shape (2, 2).
    gidx (array): Half-space Miller indices (excluding 0), shape (ng, 2).
    gmask (array): False on padding rows of gidx, shape (ng,).
    rc (float): Real-space cutoff.
    kc (float): Reciprocal-space cutoff magnitude.
    s (float): Largest stretch relative to cell0 that the sums cover.
  """
  cell0: jax.Array
  U: jax.Array
  gidx: jax.Array
  gmask: jax.Array
  rc: jax.Array
  kc: jax.Array
  s: jax.Array

  def kvecs(self, cell):
    """Reciprocal-space vectors of cell, shape (ng, 2)."""
    return self.gidx @ geo.calc_recvec(cell)

  def basis(self, cell):
    """Reduced basis U @ cell, used for wrapping."""
    return self.U @ cell

  def covers(self, cell):
    """Whether rc and gidx are still sufficient for cell (jax bool)."""
    smin, smax = geo.cell_stretch(self.cell0, cell)
    smax_allowed = self.s*(1 + 1e-9)  # round-off of rigid rotations
    return (smax <= smax_allowed) & (smin >= 1/smax_allowed)


def make_lattice(axes, rc, kc, max_rotation=0.0):
  """Freeze the reciprocal-space indices of a 2D cell. Not jit-safe.

  Args:
    axes (array): Lattice vectors in row-major form, shape (2, 2).
    rc (float): Real-space cutoff.
    kc (float): Reciprocal-space cutoff magnitude.
    max_rotation (float): Largest simple-shear rotation (degrees) the index set
        must cover. Default 0.

  Returns:
    Lattice: geometry data for the energy functions.

  Raises:
    ValueError: If rc exceeds min_height(axes)/(2*s), s = shear_stretch(max_rotation).
  """
  cell0 = jnp.asarray(axes, dtype=float)
  U = geo.reduce_basis(cell0)[1]
  s = geo.shear_stretch(max_rotation)
  rmax = geo.min_height(axes) / (2*s)
  if rc > rmax*(1 + 1e-12):
    raise ValueError(
        f"rc={rc:.6g} exceeds {rmax:.6g}, the largest cutoff for max_rotation="
        f"{max_rotation:g}; compute the cutoffs with the same max_rotation")
  raxes = geo.calc_recvec(cell0)
  kvecs = geo.get_ksphere(raxes, s*kc, positive=True)
  gidx = geo.get_nvecs(raxes, kvecs)
  gidx = gidx[jnp.any(gidx != 0, axis=1)]
  return Lattice(cell0, jnp.asarray(U), gidx, jnp.ones(len(gidx), dtype=bool),
                 jnp.asarray(rc), jnp.asarray(kc), jnp.asarray(s))


def stack_lattices(lats):
  """Stack lattices along a leading restart axis.

  Args:
    lats (Sequence[Lattice]): Lattices, possibly with different numbers of G.

  Returns:
    Lattice: gidx padded by repeating row 0, with gmask False on the padding.
  """
  ng = max(len(lat.gidx) for lat in lats)
  padded = []
  for lat in lats:
    npad = ng - len(lat.gidx)
    padded.append(lat._replace(
        gidx=jnp.concatenate([lat.gidx, jnp.repeat(lat.gidx[:1], npad, axis=0)]),
        gmask=jnp.concatenate([lat.gmask, jnp.zeros(npad, dtype=bool)])))
  return jax.tree_util.tree_map(lambda *x: jnp.stack(x), *padded)

def compute_cutoffs(axes, rckc):
  """Compute periodic image cutoffs from rckc and cell.

  Args:
    axes (array): Lattice vectors in row-major form, shape (ndim, ndim).
    rckc (float): Product rcut * kcut (controls Ewald convergence).

  Returns:
    tuple: (rc, kc). Real-space cutoff (inscribing radius of Wigner-Seitz cell);
        reciprocal-space cutoff magnitude.
  """
  rc = geo.calc_rwsc(axes)
  kc = rckc/rc
  return rc, kc

def lattice_indices(axes, rc, kc):
  """Initialize Miller indices.

  Args:
    axes (array): Lattice vectors in row-major form, shape (ndim, ndim).
    rc (float): Real-space cutoff.
    kc (float): Reciprocal-space cutoff magnitude.

  Returns:
    tuple: (lvecs, gvecs). Integer indices for real-space lattice points;
        integer indices for reciprocal-space lattice points (excluding 0).
  """
  # real-space Miller indices
  rmax = rc + 2*rc  # box size is ~ 2*rc
  rvecs = geo.get_ksphere(axes, rmax)
  lvecs = geo.get_nvecs(axes, rvecs)
  # reciprocal-space Miller indices
  raxes = geo.calc_recvec(axes)
  kvecs = geo.get_ksphere(raxes, kc)[1:]
  gvecs = geo.get_nvecs(raxes, kvecs)
  return lvecs, gvecs

def transform_lattice(latidx, axes):
  """Transform integer lattice indices to Cartesian coordinates.

  Args:
    latidx (tuple): (lvecs, gvecs). Integer Miller indices for real-space and
        reciprocal space.
    axes (array): Lattice vectors in row-major form, shape (ndim, ndim).

  Returns:
    tuple: (rvecs, kvecs). Direct-space lattice vectors in Cartesian coordinates;
        reciprocal-space vectors in Cartesian coordinates.
  """
  lvecs, gvecs = latidx
  raxes = geo.calc_recvec(axes)
  rvecs = jnp.dot(lvecs, axes)
  kvecs = jnp.dot(gvecs, raxes)
  return rvecs, kvecs
