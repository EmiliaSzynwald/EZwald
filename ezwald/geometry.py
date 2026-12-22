"""Geometry and lattice utilities for periodic systems.

This module provides functions for reciprocal vectors, cell volumes,
Bravais lattice generation, minimum-image convention (PBC displacement),
and k-space sampling. Used by the Ewald and lattice modules.
"""

from typing import Sequence
import jax
import jax.numpy as jnp


##### Basic Lattice Utilities #####
def calc_recvec(latvec):
    """Compute reciprocal lattice vectors from direct lattice vectors.

    Args:
        latvec (array): Direct lattice vectors (rows), shape (ndim, ndim).

    Returns:
        array: Reciprocal lattice vectors (rows), shape (ndim, ndim);
    """
    return 2*jnp.pi*jnp.linalg.inv(latvec).T


def calc_volume(latvec):
    """Compute cell volume (or area in 2D) from lattice vectors.

    Args:
        latvec (array): Lattice vectors (rows), shape (ndim, ndim).

    Returns:
        float: Absolute value of the determinant (cell volume).
    """
    return jnp.abs(jnp.linalg.det(latvec))


def gen_ticks(mesh: Sequence[int], kspace: bool = True):
    """Generate index ticks to discretize direct or reciprocal space.

    Args:
        mesh (Sequence[int]): Number of points along each dimension.
        kspace (bool): If True, use FFT-style (centered) ticks for k-space;
            if False, use 0..nx-1 for real space. Default True.

    Returns:
        list: One array per dimension; integer indices.
    """
    if kspace:
        ticks = [jnp.around(jnp.fft.fftfreq(nx)*nx).astype(int) for nx in mesh]
    else:
        ticks = [jnp.arange(nx) for nx in mesh]
    return ticks


def gen_indices(ticks, positive: bool = False):
    """Generate all Miller index combinations from ticks.

    Args:
        ticks (list): 1D arrays; index values per dimension.
        positive (bool): If True, restrict to half-space (e.g. k_z >= 0)
            to avoid double-counting. Default False.

    Returns:
        array: Integer Miller indices, shape (prod(mesh), ndim).
    """
    ndim = len(ticks)
    idx = jnp.stack(
        jnp.meshgrid(*ticks, indexing='ij'), axis=-1
    ).reshape(-1, ndim)
    if positive:
        sel = idx[:, 0] >= 0
        for l in range(1, ndim):
            sel = sel & ~((idx[:, l-1]==0) & (idx[:, l] < 0))
        idx = idx[sel]
    return idx


def gen_kvecs(recvec, mesh: Sequence[int]):
    """Generate reciprocal-space grid from reciprocal lattice vectors and mesh.

    Args:
        recvec (array): Reciprocal lattice vectors (rows), shape (ndim, ndim).
        mesh (Sequence[int]): Number of k-points per dimension.

    Returns:
        array: k-vectors in Cartesian coordinates, shape (prod(mesh), ndim).
    """
    ticks = gen_ticks(mesh)
    return gen_indices(ticks) @ recvec


def gen_lattice(latvec, mesh: Sequence[int], kspace: bool = True, positive: bool = False):
    """Generate Bravais lattice points from lattice vectors and mesh.

    Args:
        latvec (array): Lattice vectors (rows), shape (ndim, ndim).
        mesh (Sequence[int]): Number of points per dimension.
        kspace (bool): If True, use FFT-style ticks (for k-space); if False,
            use 0..n-1 (for real-space supercells). Default True.
        positive (bool): If True, restrict to half-space indices. Default False.

    Returns:
        array: Lattice point coordinates, shape (prod(mesh), ndim).
    """
    ticks = gen_ticks(mesh, kspace=kspace)
    return gen_indices(ticks, positive=positive) @ latvec


def calc_rwsc(latvec, nx: int = 3):
    """Calculate the inscribing radius of the Wigner-Seitz cell.

    Uses a (2*nx+1)^ndim grid of lattice points and returns half the
    minimum distance to a neighbor (inscribing radius).

    Args:
        latvec (array): Lattice vectors (rows), shape (ndim, ndim).
        nx (int): Half-width of the index range per dimension. Default 3.

    Returns:
        float: Inscribing radius (half of minimum image distance).
    """
    mesh = (2*nx+1,)*len(latvec)
    pos = gen_lattice(latvec, mesh)
    rmin = jnp.linalg.norm(pos, axis=-1)[1:].min()
    return rmin/2


def guess_kmesh(recvec, kcut: float) -> Sequence[int]:
    """Estimate a k-mesh that contains every k = n @ recvec with |k| < kcut.

    For |k| < kcut the Miller index along axis i obeys |n_i| <= kcut * |a_i| / (2 pi),
    where a_i are the real-space lattice vectors dual to recvec. This holds for any
    cell shape (skewed or elongated).

    Args:
        recvec (array): Reciprocal lattice vectors, shape (ndim, ndim).
        kcut (float): Desired reciprocal-space cutoff magnitude.

    Returns:
        tuple: Mesh (2*nmax_i + 2,) per dimension; with FFT-style ticks this
            spans indices -nmax_i-1 .. nmax_i.
    """
    latvec = 2 * jnp.pi * jnp.linalg.inv(recvec).T
    amags = jnp.linalg.norm(latvec, axis=-1)
    nmax = jnp.ceil(kcut * amags / (2 * jnp.pi)).astype(int)
    kmesh = tuple(int(2 * n + 2) for n in nmax)
    return kmesh


def tile(pos, mesht, cell):
    """Tile particle positions into a supercell via lattice translations.

    Args:
        pos (array): Positions in the unit cell, shape (npart, ndim).
        mesht (Sequence[int]): Supercell multiplicity per dimension.
        cell (array): Lattice vectors (rows), shape (ndim, ndim).

    Returns:
        array: All image positions, shape (npart * prod(mesht), ndim).
    """
    ndim = len(cell)
    rvecs = gen_lattice(cell, mesht, kspace=False)
    all_pos = rvecs[:, None] + pos[None, :]
    pos1 = all_pos.reshape(-1, ndim)
    return pos1


##### Minimum Image Convention #####
def determine_cell_type(latvec, ortho_tol=1e-10) -> str:
    """Classify cell as diagonal, orthogonal, or general for PBC dispatch.

    Args:
        latvec (array): Lattice vectors (rows), shape (ndim, ndim).
        ortho_tol (float): Tolerance for zero off-diagonal elements. Default 1e-10.

    Returns:
        str: One of "diagonal", "orthogonal", "general".
    """
    is_diagonal = jnp.all(jnp.abs(latvec - jnp.diag(jnp.diag(latvec))) < ortho_tol)
    if is_diagonal:
        return "diagonal"
    is_orthogonal = jnp.all(jnp.abs(jnp.triu(latvec @ latvec.T, k=1)) < ortho_tol)
    if is_orthogonal:
        return "orthogonal"
    return "general"


def gen_pbc_disp_fn(latvec, mode="auto"):
    """Build a minimum-image displacement function for the given cell.

    Args:
        latvec (array): Lattice vectors (rows), shape (ndim, ndim).
        mode (str): "auto" (detect from latvec), "diagonal", "orthogonal", or
            "general". Default "auto".

    Returns:
        callable: (xa, xb) -> disp. Minimum-image vector xa - xb (or equivalent
            for general cells). Inputs/outputs are (ndim,) arrays.

    Raises:
        ValueError: If mode is not recognized.
    """
    latvec = jnp.asarray(latvec)
    mode = mode.lower()
    if mode == "auto":
        ortho_tol = 1e-10
        mode = determine_cell_type(latvec, ortho_tol=ortho_tol)
    # diagonal cell
    if mode.startswith("diag"):
        latdiag = jnp.diagonal(latvec)
        def diagonal_disp(xa, xb):
            frac_disp = xa / latdiag - xb / latdiag
            shifted_frac_disp = frac_disp - jnp.rint(frac_disp)
            return shifted_frac_disp * latdiag
        return diagonal_disp
    # orthogonal cell
    if mode.startswith("orth"):
        invvec = jnp.linalg.inv(latvec)
        def orthogonal_disp(xa, xb):
            frac_disp = xa @ invvec - xb @ invvec
            shifted_frac_disp = frac_disp - jnp.rint(frac_disp)
            return shifted_frac_disp @ latvec
        return orthogonal_disp
    # general cell
    if mode.startswith("gen"):
        n_lat = 1
        mesh = (2*n_lat+1,)*len(latvec)
        images = gen_lattice(latvec, mesh)
        invvec = jnp.linalg.inv(latvec)
        def xpbc(x):  # wrap position into simulation cell
            f = x @ invvec
            return (f % 1) @ latvec
        def monoclinic_disp(xa, xb):
            disps = (xpbc(xa) - xpbc(xb))[None] + images
            dists = jnp.linalg.norm(disps, axis=-1)
            idx = jnp.argmin(dists)
            return disps[idx]
        return monoclinic_disp
    # fail to recognize mode
    raise ValueError(f"unknown mode for gen_pbc_disp_fn: {mode}")


def displace_matrix(xa, xb, disp_fn=None):
    """Pairwise displacement matrix with optional PBC minimum image.

    Args:
        xa (array): First set of positions, shape (na, ndim).
        xb (array): Second set of positions, shape (nb, ndim).
        disp_fn (callable, optional): (x1, x2) -> disp. If None, use plain
            difference xa - xb (no PBC).

    Returns:
        array: Displacement xa[i] - xb[j] (or minimum-image equivalent if
            disp_fn is set), shape (na, nb, ndim).
    """
    if disp_fn is None:
        return jnp.expand_dims(xa, -2) - jnp.expand_dims(xb, -3)
    else:
        return jax.vmap(jax.vmap(disp_fn, (None, 0)), (0, None))(xa, xb)


def get_nvecs(axes, pos, atol=1e-10):
    """Find integer vectors of lattice positions from unit cell.

    Computes n such that pos ≈ n @ axes (rounded to nearest integer).

    Args:
        axes (array): Lattice vectors (rows), shape (ndim, ndim).
        pos (array): Positions in Cartesian coordinates, shape (..., ndim).
        atol (float): Not used. Default 1e-10.

    Returns:
        array: Miller indices (integers), same shape as pos.
    """
    inv_axes = jnp.linalg.inv(axes)
    ncands = pos @ inv_axes
    nvecs = jnp.rint(ncands).astype(int)
    # Optional check omitted for JAX performance, relying on logic
    return nvecs


def pos_in_axes(axes, pos, ztol=1e-10):
    """Fold positions into the unit cell (fractional coords in [0,1), then back).

    Positions on the boundary (within ztol of 1) are mapped to 0.

    Args:
        axes (array): Lattice vectors (rows), shape (ndim, ndim).
        pos (array): Positions in Cartesian coordinates, shape (..., ndim).
        ztol (float): Tolerance for treating fractional coord 1 as 0. Default 1e-10.

    Returns:
        array: Positions folded into [0,1) @ axes, same shape as pos.
    """
    upos = pos @ jnp.linalg.inv(axes)
    u = upos % 1
    d = jnp.abs(u - 1)
    u = jnp.where(d < ztol, 0, u)
    pos0 = u @ axes
    return pos0


def get_ksphere(raxes, kc, margin=0.2, twist=None, positive: bool = False):
    """Generate a set of k-vectors within a sphere of radius kc (+ optional twist).

    Args:
        raxes (array): Reciprocal lattice vectors (rows), shape (ndim, ndim).
        kc (float): Cutoff magnitude; only k with |k| < kc are returned.
        margin (float): Internal mesh uses (1+margin)*kc to ensure coverage. Default 0.2.
        twist (array, optional): Twist vector in fractional reciprocal coordinates,
            shape (ndim,); added to all k. Default None (no twist).
        positive (bool): If True, keep only one of each +-k pair (the half-space
            selected by gen_indices), e.g. for sums whose terms are equal at k
            and -k. Default False (full sphere).

    Returns:
        array: k-vectors satisfying |k| < kc, shape (nvec, ndim).
    """
    ndim = raxes.shape[0]
    kmesh = guess_kmesh(raxes, (1+margin)*kc)
    qvec = jnp.zeros(ndim)
    if twist is not None:
        qvec = jnp.dot(twist, raxes)
    kvecs = gen_lattice(raxes, kmesh, kspace=True, positive=positive) + qvec
    kmags = jnp.linalg.norm(kvecs, axis=-1)
    ksel = kmags < kc
    return kvecs[ksel]
