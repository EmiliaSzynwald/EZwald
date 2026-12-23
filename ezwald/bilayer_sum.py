"""Quasi-2D Ewald summation for bilayer (slab) Coulomb interactions.

This module implements Ewald summation for two parallel layers with
periodic boundary conditions in-plane and open boundaries out-of-plane.
Used for bilayer materials (e.g. twisted bilayers) and slab geometries.
"""

import warnings

import jax
import jax.numpy as jnp
from jax.scipy.special import log_ndtr
from . import ewald
from . import geometry as geo
from . import lattice
from . import sofk


def cutoffs(axes, *, vg_threshold=None, rckc=None, max_rotation=0.0, hz=None):
    """Cutoffs for the slab sum: the intralayer rule of ewald.cutoffs.

    The interlayer weight never exceeds the intralayer one, so hz does not
    change the cutoffs.

    Args:
        axes (array): In-plane lattice vectors (rows), shape (2, 2).
        vg_threshold (float): See ewald.cutoffs. Default None.
        rckc (float): See ewald.cutoffs. Default None.
        max_rotation (float): See ewald.cutoffs. Default 0.
        hz (float): Interlayer separation (required, non-negative).

    Returns:
        tuple: (rc, kc, alpha) as Python floats.

    Raises:
        ValueError: If hz is None or negative.
    """
    if hz is None or hz < 0:
        raise ValueError("hz must be given and non-negative")
    return ewald.cutoffs(
        axes, vg_threshold=vg_threshold, rckc=rckc, max_rotation=max_rotation
    )


def calc_gweight(gpoints, cellvolume, alpha):
    """Reciprocal-space weight for intralayer (2D) Ewald kernel.

    Args:
        gpoints (array): Reciprocal G-vectors, shape (ng, ndim).
        cellvolume (float): In-plane cell area (2D) or volume (3D).
        alpha (float): Ewald splitting parameter.

    Returns:
        array: Weight for each G in the intralayer reciprocal sum, shape (ng,).
    """
    if gpoints.shape[-1] == 2:
        gnorm = jnp.linalg.norm(gpoints, axis=-1)
        gweight = 2 * jnp.pi / (cellvolume * gnorm) * jax.lax.erfc(gnorm / (2 * alpha))
    else:  # 3d case
        gsquared = (gpoints**2).sum(-1)
        gweight = (
            4 * jnp.pi / (cellvolume * gsquared) * jnp.exp(-gsquared / (4 * alpha**2))
        )
    return gweight


def calc_gweight_interlayer(gpoints, cellvolume, alpha, hz):
    """Reciprocal-space weight for interlayer Ewald kernel (slab).

    Args:
        gpoints (array): Reciprocal G-vectors, shape (ng, ndim).
        cellvolume (float): In-plane cell area.
        alpha (float): Ewald splitting parameter.
        hz (float): Interlayer separation (out-of-plane distance).

    Returns:
        array: Weight for each G in the interlayer reciprocal sum, shape (ng,).
    """
    if gpoints.shape[-1] == 2:
        gnorm = jnp.linalg.norm(gpoints, axis=-1)
        gweight = (
            2
            * jnp.pi
            / (cellvolume * gnorm)
            * (
                # exp(g*hz) * erfc(x1) in log space: stays finite at large g*hz
                jax.lax.exp(
                    gnorm * hz
                    + jnp.log(2.0)
                    + log_ndtr(-jnp.sqrt(2.0) * (gnorm / (2 * alpha) + hz * alpha))
                )
                + jax.lax.exp(-gnorm * hz)
                * jax.lax.erfc(gnorm / (2 * alpha) - hz * alpha)
            )
        ) / 2.0
    return gweight


def energy(cell, pos, charge, lat, alpha, hz, n_up):
    """Total Coulomb energy of a bilayer. Jit-safe, differentiable in cell and pos.

    Args:
        cell (array): In-plane lattice vectors (rows), shape (2, 2).
        pos (array): Positions (first n_up = top, rest = bottom), shape (npart, 2).
        charge (array): Charges in the same order, shape (npart,).
        lat (Lattice): Frozen lattice that covers cell.
        alpha (float): Ewald splitting parameter.
        hz (float): Interlayer separation (non-negative).
        n_up (int): Number of particles in the top layer (static).

    Returns:
        float: Total slab Ewald Coulomb energy.
    """
    area = geo.calc_volume(cell)
    q_t, q_b = charge[:n_up], charge[n_up:]
    pos_t, pos_b = pos[:n_up], pos[n_up:]
    # self and k=0 terms
    ew = ewald.Ewald(alpha, 2, area)
    e_const = ew.constant(q_t) + ew.constant(q_b)
    e_const -= (
        2 * jnp.exp(-((alpha * hz) ** 2)) * jnp.sqrt(jnp.pi) / (area * alpha)
        - 2 * jnp.pi * hz * jax.lax.erfc(alpha * hz) / area
    ) * (jnp.sum(q_t) * jnp.sum(q_b))
    # real space
    e_real = (
        ewald.real_space(cell, pos_t, q_t, pos_t, q_t, lat, alpha)
        + ewald.real_space(cell, pos_b, q_b, pos_b, q_b, lat, alpha)
        + ewald.real_space(cell, pos_t, q_t, pos_b, q_b, lat, alpha, hz=hz, same=False)
    )
    # reciprocal space; each layer's phases are evaluated once
    kvecs = lat.kvecs(cell)
    rhok_t = sofk.calc_eikr(kvecs, pos_t) @ q_t
    rhok_b = sofk.calc_eikr(kvecs, pos_b) @ q_b
    sk_intra = (rhok_t * rhok_t.conj() + rhok_b * rhok_b.conj()).real
    sk_inter = (rhok_t * rhok_b.conj()).real
    gweight = lat.gmask * calc_gweight(kvecs, area, alpha)
    gweight_interlayer = lat.gmask * calc_gweight_interlayer(kvecs, area, alpha, hz)
    # factor 2: no double counting for interlayer
    e_recip = gweight @ sk_intra + 2 * gweight_interlayer @ sk_inter
    return e_const + e_real + e_recip


class EwaldSumSlab:
    """Quasi-2D Ewald summation for bilayer (slab) Coulomb interaction. """
    def __init__(
        self,
        latvec,
        hz,
        n_up= None,
        n_down= None,
        attractive=False,
        n_lat=None,
        rckc=None,
        *,
        vg_threshold=None,
        disp_fn_mode='auto',
        g_threshold=None,
        **removed,
    ):
        """Initialize the slab Ewald class: cutoffs, frozen lattice, and reciprocal G-points.

        The cell is fixed. To vary it, see ezwald.relax and bilayer_sum.energy.
        alpha, gpoints and gweight* are for reading; changing them is not supported.

        Args:
            latvec (array): In-plane lattice vectors (rows), shape (2, 2).
            hz (float): Interlayer separation (non-negative).
            n_up (int, optional): Number of particles in top layer; used if charge/pos
                split differs from half-and-half. Default None (inferred in energy()).
            n_down (int, optional): Number of particles in bottom layer. Default None.
            attractive (bool): If True, interlayer interaction is attractive
                (opposite charges). Default False (repulsive).
            n_lat (int, optional): Deprecated and ignored.
            rckc (float, optional): See cutoffs; excludes vg_threshold. Default None.
            vg_threshold (float, optional): See cutoffs. Default None, meaning 1e-12
                if rckc is also None.
            disp_fn_mode (str): Ignored.
            g_threshold (float, optional): Deprecated alias of vg_threshold.

        Raises:
            ValueError: If hz < 0, or if more than one of rckc, vg_threshold and
                g_threshold is given.
            TypeError: If latvec is traced, or alpha or gpoints is given.
        """
        for name in removed:
            if name in ("alpha", "gpoints"):
                raise TypeError(
                    f"EwaldSumSlab no longer accepts {name}: it follows from the cutoffs. "
                    "To vary the cell, use ezwald.relax"
                )
            raise TypeError(
                f"EwaldSumSlab.__init__() got an unexpected keyword argument '{name}'"
            )
        if n_lat is not None:
            warnings.warn("n_lat is deprecated and ignored", DeprecationWarning, stacklevel=2)
        if g_threshold is not None:
            warnings.warn(
                "g_threshold is deprecated, use vg_threshold", DeprecationWarning, stacklevel=2
            )
            if vg_threshold is not None:
                raise ValueError("give at most one of vg_threshold and g_threshold")
            vg_threshold = g_threshold
        if isinstance(latvec, jax.core.Tracer):
            raise TypeError(
                "EwaldSumSlab needs a concrete cell, not a traced one. To vary the cell, "
                "use ezwald.relax or bilayer_sum.energy"
            )
        self.latvec = jnp.asarray(latvec)
        if hz < 0:
            raise ValueError("hz must be positive")
        self.hz = hz
        self.chargefactor = 1.0
        if attractive:
            self.chargefactor = -1.0

        self.recvec = geo.calc_recvec(latvec)
        self.cellvolume = geo.calc_volume(latvec)
        rc, kc, self.alpha = cutoffs(latvec, vg_threshold=vg_threshold, rckc=rckc, hz=hz)
        self.lat = lattice.make_lattice(latvec, rc, kc)
        # g points used in the reciprocal sum
        self.gpoints = self.lat.kvecs(self.latvec)
        self.gweight = calc_gweight(self.gpoints, self.cellvolume, self.alpha)
        self.gweight_interlayer = calc_gweight_interlayer(
            self.gpoints, self.cellvolume, self.alpha, self.hz
        )

    def energy(self, charge, posn, np=None, nd=None):
        """Total Coulomb energy for the bilayer (all terms).

        Args:
            charge (array): Charges (first n_up = top, rest = bottom), shape (npart,).
            posn (array): Positions (first n_up = top, rest = bottom), shape (npart, ndim).
            np (int, optional): Number of particles in top layer. Default None (npart // 2).
            nd (int, optional): Number of particles in bottom layer. Default None (npart - np).

        Returns:
            float: Total slab Ewald Coulomb energy.
        """
        if np is None:
             np = len(posn) // 2
        if nd is None:
            nd = len(posn) - np
        self.n_up = int(np)
        self.n_down = int(nd)

        return energy(
            self.latvec, posn, charge, self.lat, self.alpha, self.hz, self.n_up
        )

    def calc_pe(self, elems, r, x):
        """Wrapped interface: potential energy from nuclei (r) and electrons (x).

        Expects nuclei (charges from elems, positions r) and electrons (positions x)
        split into top/bottom layers; electron charges use chargefactor for interlayer
        sign (e.g. -1 for repulsive).

        Args:
            elems (array): Nuclear charges, shape (n_nuclei,).
            r (array): Nuclear positions, shape (n_nuclei, ndim).
            x (array): Electron positions (half per layer), shape (n_electrons, ndim).

        Returns:
            float: Total Coulomb energy (same as energy(charge, pos) with
            constructed charge and pos from elems, r, x).
        """
        assert elems.shape[0] == r.shape[0]
        assert elems.ndim == 1 and r.ndim == x.ndim == 2
        assert (x.shape[0] % 2) == 0
        charge = jnp.concatenate(
            [
                elems,
                self.chargefactor * jnp.ones(x.shape[0] // 2),
                jnp.ones(x.shape[0] // 2),
            ],
            axis=0,
        )
        pos = jnp.concatenate([r, x], axis=0)
        return self.energy(charge, pos)
