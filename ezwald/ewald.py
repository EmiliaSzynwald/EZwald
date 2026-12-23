"""Ewald summation for periodic Coulomb interactions.

This module implements the standard Ewald decomposition of the Coulomb sum
into real-space (short-range), reciprocal-space (long-range), and constant
(self + background) terms. 
"""

import math

import jax.numpy as jnp
from jax.scipy.special import erfc
from ezwald import lattice, sofk, geometry as geo


def make_ewald(axes, rckc=30.0):
  """Build Ewald object and lattice vectors for a given cell.

  Args:
    axes (array): Lattice vectors in row-major form (each row is a lattice
        vector), shape (ndim, ndim).
    rckc (float): Product of real-space cutoff and reciprocal-space cutoff;
        controls Ewald convergence. Default 30.0.

  Returns:
    tuple: (ew, rvecs, kvecs). Ewald instance; real-space lattice displacement
        vectors; reciprocal-space vectors (excluding k=0). In 2D, rvecs assume
        positions inside the cell; energy() has no such limit.
  """
  if len(axes) == 2:
    rc, kc, a = cutoffs(axes, rckc=rckc)
    # Ewald.sum does not wrap: in-cell positions are up to one diagonal apart
    diag = max(jnp.linalg.norm(axes[0] + axes[1]), jnp.linalg.norm(axes[0] - axes[1]))
    rvecs = geo.get_ksphere(axes, rc + diag)
    kvecs = geo.get_ksphere(geo.calc_recvec(axes), kc)[1:]
    return Ewald(a, 2, geo.calc_volume(axes)), rvecs, kvecs
  rc, kc = lattice.compute_cutoffs(axes, rckc)
  latidx = lattice.lattice_indices(axes, rc, kc)
  rvecs, kvecs = lattice.transform_lattice(latidx, axes)
  a = alpha(rc, kc)
  ndim = len(axes)
  omega = geo.calc_volume(axes)
  ew = Ewald(a, ndim, omega)
  return ew, rvecs, kvecs


def alpha(rc, kc):
  """Ewald splitting parameter from real- and reciprocal-space cutoffs.

  Args:
    rc (float): Real-space cutoff distance.
    kc (float): Reciprocal-space cutoff magnitude.

  Returns:
    float: Splitting parameter alpha = sqrt(kc / (2*rc)).
  """
  return jnp.sqrt(kc/(2*rc))


def cutoffs(axes, *, vg_threshold=None, rckc=None, max_rotation=0.0):
  """Real- and reciprocal-space cutoffs and splitting parameter. Not jit-safe.

  Args:
    axes (array): Lattice vectors in row-major form, shape (2, 2).
    vg_threshold (float): Pair and G-point weights at the cutoffs. Default
        None, meaning 1e-12 if rckc is also None.
    rckc (float): Product rc * kc; excludes vg_threshold. Default None.
    max_rotation (float): Largest simple-shear rotation (degrees) the cutoffs
        must cover. Default 0.

  Returns:
    tuple: (rc, kc, alpha) as Python floats.
  """
  if rckc is not None and vg_threshold is not None:
    raise ValueError("give at most one of vg_threshold and rckc")
  # |d| < min_height/2 keeps the wrapped image the only one inside rc
  rc = geo.min_height(axes) / (2*geo.shear_stretch(max_rotation))
  if rckc is not None:
    kc = rckc/rc
    return rc, kc, float(alpha(rc, kc))
  vg = 1e-12 if vg_threshold is None else vg_threshold
  if not 0 < vg*rc < 1:  # otherwise erfc(alpha*rc)/rc = vg has no solution
    raise ValueError(f"vg_threshold must be between 0 and 1/rc = {1/rc:.3g}, got {vg}")
  area = float(abs(jnp.linalg.det(jnp.asarray(axes))))

  def solve(weight, lo, hi):  # weight decreases; bisect weight(x) = vg in log x
    for _ in range(100):
      mid = math.sqrt(lo*hi)
      lo, hi = (mid, hi) if weight(mid) > vg else (lo, mid)
    return math.sqrt(lo*hi)

  a = solve(lambda x: math.erfc(x*rc)/rc, 1e-12/rc, 1e3/rc)
  kc = solve(lambda g: 2*math.pi*math.erfc(g/(2*a))/(area*g), 1e-30*a, 1e3*a)
  return rc, kc, a


def gweight_2d(gnorm, area, alpha):
  """2D reciprocal-space weight per half-space G (both +-G counted).

  Args:
    gnorm (array): Reciprocal vector magnitudes (nonzero).
    area (float): Cell area.
    alpha (float): Ewald splitting parameter.

  Returns:
    array: 2*pi*erfc(gnorm/(2*alpha)) / (area*gnorm), same shape as gnorm.
  """
  return 2*jnp.pi*erfc(gnorm/(2*alpha))/(area*gnorm)


def real_space(cell, pos_a, q_a, pos_b, q_b, lat, alpha, hz=0.0, same=True):
  """Real-space sum with one image per pair. Jit-safe.

  Args:
    cell (array): Lattice vectors (rows), shape (2, 2).
    pos_a (array): First set of positions, shape (na, 2).
    q_a (array): First set of charges, shape (na,).
    pos_b (array): Second set of positions, shape (nb, 2).
    q_b (array): Second set of charges, shape (nb,).
    lat (Lattice): Frozen lattice that covers cell.
    alpha (float): Ewald splitting parameter.
    hz (float): Out-of-plane distance between the two sets. Default 0.
    same (bool): Whether both sets are the same particles; if so, skip i == j
        and count each pair once. Default True.

  Returns:
    float: Real-space energy.
  """
  basis = lat.basis(cell)
  inv_basis = jnp.linalg.inv(basis)
  frac = (pos_a @ inv_basis)[:, None] - (pos_b @ inv_basis)[None, :]
  disp = (frac - jnp.rint(frac)) @ basis
  d2 = jnp.sum(disp**2, axis=-1)
  mask = d2 < lat.rc**2
  if same:
    mask = mask & ~jnp.eye(len(pos_a), dtype=bool)
  r = jnp.sqrt(jnp.where(mask, d2 + hz**2, 1.0))  # 1.0 keeps masked gradients finite
  esr = q_a @ jnp.where(mask, erfc(alpha*r)/r, 0.0) @ q_b
  return 0.5*esr if same else esr


def energy(cell, pos, charge, lat, alpha):
  """Total Coulomb energy of a 2D cell. Jit-safe, differentiable in cell and pos.

  Args:
    cell (array): Lattice vectors (rows), shape (2, 2).
    pos (array): Particle positions, shape (npart, 2).
    charge (array): Particle charges, shape (npart,).
    lat (Lattice): Frozen lattice that covers cell.
    alpha (float): Ewald splitting parameter.

  Returns:
    float: Total Ewald Coulomb energy.
  """
  area = geo.calc_volume(cell)
  kvecs = lat.kvecs(cell)
  vk = lat.gmask * gweight_2d(jnp.linalg.norm(kvecs, axis=-1), area, alpha)
  elr = vk @ sofk.structure_factor(kvecs, pos, charge)
  esr = real_space(cell, pos, charge, pos, charge, lat, alpha)
  return Ewald(alpha, 2, area).constant(charge) + esr + elr


class Ewald:
  """Ewald summation for Coulomb energy in a periodic cell.

  Attributes:
    alpha (float): Ewald splitting parameter.
    ndim (int): Number of spatial dimensions (2 or 3).
    omega (float): Cell volume (or area in 2D).
  """

  def __init__(self, alpha, ndim, omega):
    """Initialize Ewald with splitting parameter, dimension, and cell volume.

    Args:
      alpha (float): Ewald splitting parameter (controls real vs reciprocal
          convergence).
      ndim (int): Number of spatial dimensions (2 or 3).
      omega (float): Cell volume (or area in 2D).
    """
    self.alpha = alpha
    self.ndim = ndim
    self.omega = omega

  def sum(self, pos, charge, rvecs, kvecs):
    """Total Coulomb energy: constant + real-space + reciprocal-space terms.

    Args:
      pos (array): Particle positions in Cartesian coordinates, shape (npart, ndim).
      charge (array): Particle charges, shape (npart,).
      rvecs (array): Real-space lattice displacement vectors.
      kvecs (array): Reciprocal-space vectors (excluding k=0).

    Returns:
      float: Total Ewald Coulomb energy.
    """
    vconst = self.constant(charge)
    vsr = self.sum_sr(pos, charge, rvecs)
    vlr = self.sum_lr(pos, charge, kvecs)
    return vconst + vsr + vlr

  def vsr_k0(self):
    """Reciprocal-space k=0 coefficient for the short-range (neutralizing) term.

    Returns:
      float: Coefficient for the charge-squared sum in the constant term.
    """
    dm1 = self.ndim-1
    denom = dm1*self.alpha**dm1*self.omega
    return 2*jnp.pi**(dm1/2.)/denom

  def vlr_r0(self):
    """Real-space r=0 coefficient for the long-range (self) term.

    Returns:
      float: Coefficient for the self-energy in the constant term.
    """
    return 2*self.alpha/jnp.pi**0.5

  def constant(self, charge):
    """Constant term: self-energy and neutralizing background.

    Args:
      charge (array): Particle charges, shape (npart,).

    Returns:
      float: Constant (k=0, r=0) contribution to the Ewald energy.
    """
    vsr_k0 = self.vsr_k0()
    vlr_r0 = self.vlr_r0()
    q2_sum = jnp.sum(charge**2)
    q_sum_sq = jnp.sum(charge)**2
    ebg = - 0.5 * q_sum_sq * vsr_k0
    vconst = -0.5 * q2_sum * vlr_r0 + ebg
    return vconst

  def fvsr_r(self, r):
    """Short-range (real-space) pair potential: erfc(alpha*r)/r.

    Args:
      r (array): Pair distances.

    Returns:
      array: Potential values, same shape as r.
    """
    return erfc(self.alpha*r)/r

  def sum_sr(self, pos, charge, rvecs):
    """Real-space (short-range) sum over all unique particle pairs and lattice shifts.

    Args:
      pos (array): Particle positions, shape (npart, ndim).
      charge (array): Particle charges, shape (npart,).
      rvecs (array): Real-space lattice displacement vectors.

    Returns:
      float: Real-space contribution to the Ewald energy.
    """
    esr = 0.0
    npart = len(pos)
    if npart == 1:
      return esr
    idx = jnp.triu_indices(npart, k=1)
    q_pairs = charge[idx[0]] * charge[idx[1]]
    shifts = rvecs
    esrl = []
    for shift in shifts:
      drij = (pos[:, None] - (pos+shift)[None, :])[idx]
      rij = jnp.linalg.norm(drij, axis=-1)
      esr1 = (self.fvsr_r(rij) * q_pairs).sum()
      esrl.append(esr1)
    esr = jnp.sum(jnp.array(esrl))
    return esr

  def fvlr_k2d(self, k):
    """Long-range (reciprocal-space) potential for 2D.

    Args:
      k (array): Reciprocal-space magnitudes.

    Returns:
      array: 2D reciprocal-space kernel, same shape as k.
    """
    dm1 = self.ndim-1
    ak = k/(2*self.alpha)
    vk = 2*dm1*jnp.pi/k**dm1/self.omega
    return vk*erfc(ak)

  def fvlr_k3d(self, k):
    """Long-range (reciprocal-space) potential for 3D.

    Args:
      k (array): Reciprocal-space magnitudes.

    Returns:
      array: 3D reciprocal-space kernel, same shape as k.
    """
    dm1 = self.ndim-1
    ak = k/(2*self.alpha)
    vk = 2*dm1*jnp.pi/k**dm1/self.omega
    return vk*jnp.exp(-ak**2)

  def sum_lr(self, pos, charge, kvecs):
    """Reciprocal-space (long-range) sum via structure factor.

    Args:
      pos (array): Particle positions, shape (npart, ndim).
      charge (array): Particle charges, shape (npart,).
      kvecs (array): Reciprocal-space vectors (excluding k=0).

    Returns:
      float: Reciprocal-space contribution to the Ewald energy.
    """
    kmags = jnp.linalg.norm(kvecs, axis=-1)
    vlr_k = self.fvlr_k2d(kmags) if self.ndim == 2 else self.fvlr_k3d(kmags)
    sk = sofk.structure_factor(kvecs, pos, charge)
    elr = 0.5*jnp.dot(sk, vlr_k)
    return elr
