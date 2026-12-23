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
        n_lat=1,
        rckc=30.0,
        g_threshold=1e-12,
        alpha=None,
        disp_fn_mode='auto',
        gpoints=None,
    ):
        """Initialize the slab Ewald class: PBC displacement, lattice displacements, and reciporcal G-points.

        Args:
            latvec (array): In-plane lattice vectors (rows), shape (ndim, ndim).
            hz (float): Interlayer separation (must be positive).
            n_up (int, optional): Number of particles in top layer; used if charge/pos
                split differs from half-and-half. Default None (inferred in energy()).
            n_down (int, optional): Number of particles in bottom layer. Default None.
            attractive (bool): If True, interlayer interaction is attractive
                (opposite charges). Default False (repulsive).
            n_lat (int): Number of real-space lattice shells. Default 1.
            rckc (float): Product of real- and reciprocal-space cutoffs, as in
                ewald.make_ewald; the reciprocal sum uses all half-space G with
                |G| < rckc / r_WS (r_WS: inscribed radius of the Wigner-Seitz cell).
                Default 30.0.
            g_threshold (float): Drop G-points with weight below this. Default 1e-12.
            alpha (float, optional): Ewald parameter; if None, guessed from cell. Default None.
            disp_fn_mode (str): Passed to gen_pbc_disp_fn ("auto", "diagonal", etc.). Default "auto".
            gpoints (array, optional): Precomputed G-vectors; if None, built from rckc. Default None.

        Raises:
            ValueError: If hz < 0.
        """
        self.latvec = jnp.asarray(latvec)
        if hz < 0:
            raise ValueError("hz must be positive")
        self.hz = hz
        self.chargefactor = 1.0
        if attractive:
            self.chargefactor = -1.0

        self.recvec = geo.calc_recvec(latvec)
        self.cellvolume = geo.calc_volume(latvec)
        # determine alpha
        self.alpha = self._guess_alpha(n_lat) if alpha is None else alpha
        # minimal image displacement function
        self.disp_fn = geo.gen_pbc_disp_fn(latvec, mode=disp_fn_mode)
        # lattice displacement to be added to disp in real space sum
        self.lattice_displacements, self.simg_const = self._prepare_lattice(n_lat)
        # g points to be used in reciprocal sum
        if gpoints is None:
            self.gpoints, self.gweight, self.gweight_interlayer = self._prepare_gpoints(
                rckc, g_threshold
            )
        else:
            self.gpoints = gpoints
            self.gweight = calc_gweight(gpoints, self.cellvolume, self.alpha)
            self.gweight_interlayer = calc_gweight_interlayer(gpoints, self.cellvolume, self.alpha, self.hz)

    def _guess_alpha(self, n_lat):
        """Guess Ewald alpha from cell and n_lat (internal use)."""
        # The smallest height of the cell, from reciprocal vectors
        smallest_height = jnp.min(2 * jnp.pi / jnp.linalg.norm(self.recvec, axis=1))
        # rescale accrording to n_lat
        smallest_height *= (2 * n_lat + 1) / 3  # devide by 3 here to keep default
        return 5.0 / smallest_height

    def _prepare_lattice(self, n_lat):
        """Build real-space lattice displacements and self-image constant (internal use).

        Args:
            n_lat (int): Number of real-space lattice shells.

        Returns:
            tuple: (lattice_displacements, simg_const).
        """
        lattice_displacements = geo.gen_lattice(self.latvec, (2*n_lat+1,)*len(self.latvec))
        lat_norm = jnp.linalg.norm(lattice_displacements[1:], axis=-1)  # skip 0
        simg_const = jnp.sum(jax.lax.erfc(self.alpha * lat_norm) / lat_norm)
        return lattice_displacements, simg_const

    def _prepare_gpoints(self, rckc, g_threshold):
        """Build G-points and weights, filtering by g_threshold (internal use).

        Uses the same reciprocal-space cutoff as ewald.make_ewald: all G != 0 with
        |G| < kc, kc = rckc / r_WS, keeping one of each +-G pair (the weights below
        already count both).

        Args:
            rckc (float): Product of real- and reciprocal-space cutoffs.
            g_threshold (float): Drop G-points with weight below this.

        Returns:
            tuple: (gpoints, gweight, gweight_interlayer).
        """
        _, kc = lattice.compute_cutoffs(self.latvec, rckc)
        kc = self._grow_cutoff_if_too_small(kc, g_threshold)
        raw_gpoints = geo.get_ksphere(self.recvec, kc, positive=True)
        raw_gpoints = raw_gpoints[jnp.linalg.norm(raw_gpoints, axis=-1) > 0]  # drop G = 0
        raw_gweight = calc_gweight(raw_gpoints, self.cellvolume, self.alpha)
        raw_gweight_interlayer = calc_gweight_interlayer(
            raw_gpoints, self.cellvolume, self.alpha, self.hz
        )
        selected_gidx = jnp.logical_or(
            (raw_gweight > g_threshold), (raw_gweight_interlayer > g_threshold)
        )
        gpoints = raw_gpoints[selected_gidx]
        gweight = raw_gweight[selected_gidx]
        gweight_interlayer = raw_gweight_interlayer[selected_gidx]
        return gpoints, gweight, gweight_interlayer

    def _edge_weight(self, kc):
        """Largest G-weight (intra- or interlayer) at |G| = kc. Both depend only on |G|.

        A NaN interlayer weight (exp overflow at large |G| * hz) is treated as 0;
        the true value there is far below any threshold.
        """
        g_edge = (kc * self.recvec[0] / jnp.linalg.norm(self.recvec[0]))[None, :]
        w = jnp.array([calc_gweight(g_edge, self.cellvolume, self.alpha)[0],
                       calc_gweight_interlayer(g_edge, self.cellvolume, self.alpha, self.hz)[0]])
        return float(jnp.nanmax(jnp.nan_to_num(w, nan=0.0)))

    def _grow_cutoff_if_too_small(self, kc, g_threshold):
        """Enlarge kc until G-points at |G| = kc have weight <= g_threshold.

        kc from rckc / r_WS can be too small when alpha is large compared with kc
        (e.g. a sheared basis, whose shortest height makes the default alpha large,
        or a user-supplied alpha). Without enlarging, the reciprocal sum would be
        truncated. Warns when kc is enlarged.
        """
        kc0 = kc
        while self._edge_weight(kc) > g_threshold:
            kc = kc * 1.25
        if kc > kc0:
            warnings.warn(
                f"reciprocal cutoff enlarged from kc={float(kc0):.3g} to kc={float(kc):.3g} "
                f"so that G-points above g_threshold are kept (alpha={float(self.alpha):.3g}); "
                f"increase rckc or lower alpha to avoid this",
                UserWarning,
            )
        return kc

    def const_part(self, charge):
        """Constant (self + k=0) contribution for the slab Ewald sum.

        Args:
            charge (array): All particle charges (top then bottom), shape (npart,).

        Returns:
            tuple: (e_self, e_charged_k0). Self-energy and k=0 background terms.
        """
        dm1 = self.latvec.shape[-1] - 1
        q2_sum = jnp.sum(charge**2)
        charge_t, charge_b = jnp.split(charge, [self.n_up])
        e_self = -self.alpha / jnp.sqrt(jnp.pi) * q2_sum
        denom = dm1 * self.cellvolume * self.alpha**dm1
        e_charged_k0 = 0.0
        # double counting; self energy is just 1/2 canceled by self energy defined also comes with 1/2
        e_charged_k0 = (
            -(
                2
                * jnp.pi ** (dm1 / 2.0)
                / denom
                * (jnp.sum(charge_t) ** 2 + jnp.sum(charge_b) ** 2)
            )
            / 2
        )
        # zero K term of long-range part
        e_charged_k0 += -(
            2 * jnp.exp(-((self.alpha * self.hz) ** 2)) * jnp.pi ** (dm1 / 2.0) / denom
            - 2
            * jnp.pi
            * self.hz
            * jax.lax.erfc(self.alpha * self.hz)
            / self.cellvolume
        ) * (jnp.sum(charge_t) * jnp.sum(charge_b))
        return e_self, e_charged_k0

    def intralayer_real_part(self, charge, pos):
        """Real-space intralayer contribution for one layer.

        Args:
            charge (array): Charges of particles in this layer, shape (n,).
            pos (array): Positions in this layer, shape (n, ndim).

        Returns:
            float: Real-space intralayer energy for this layer.
        """
        disp = geo.displace_matrix(pos, pos, disp_fn=self.disp_fn)
        rvec = disp[None, :, :, :] + self.lattice_displacements[:, None, None, :]
        r = jnp.linalg.norm(rvec + jnp.eye(pos.shape[0])[..., None], axis=-1)
        charge_ij = charge[:, None] * charge[None, :]
        e_real = jnp.sum(jnp.triu(charge_ij * jax.lax.erfc(self.alpha * r) / r, k=1))
        e_real += 0.5 * jnp.sum(charge**2) * self.simg_const  # self image
        return e_real

    def intralayer_recip_part(self, charge, pos):
        """Reciprocal-space intralayer contribution for one layer.

        Args:
            charge (array): Charges of particles in this layer, shape (n,).
            pos (array): Positions in this layer, shape (n, ndim).

        Returns:
            float: Reciprocal-space intralayer energy for this layer.
        """
        sofk_val = sofk.structure_factor(self.gpoints, pos, charge)
        e_recip = self.gweight @ sofk_val
        return e_recip

    def interlayer_real_part(self, charge_t, pos_t, charge_b, pos_b):
        """Real-space interlayer contribution between top and bottom layers.

        Args:
            charge_t (array): Top layer charges, shape (n_t,).
            pos_t (array): Top layer positions, shape (n_t, ndim).
            charge_b (array): Bottom layer charges, shape (n_b,).
            pos_b (array): Bottom layer positions, shape (n_b, ndim).

        Returns:
            float: Real-space interlayer energy.
        """
        disp = geo.displace_matrix(pos_t, pos_b, disp_fn=self.disp_fn)
        rvec = disp[None, :, :, :] + self.lattice_displacements[:, None, None, :]
        r = (jnp.linalg.norm(rvec, axis=-1) ** 2 + self.hz**2) ** 0.5
        charge_ij = charge_t[:, None] * charge_b[None, :]
        e_real = jnp.sum(charge_ij * jax.lax.erfc(self.alpha * r) / r)
        return e_real

    def interlayer_recip_part(self, charge_t, pos_t, charge_b, pos_b):
        """Reciprocal-space interlayer contribution between top and bottom layers.

        Args:
            charge_t (array): Top layer charges, shape (n_t,).
            pos_t (array): Top layer positions, shape (n_t, ndim).
            charge_b (array): Bottom layer charges, shape (n_b,).
            pos_b (array): Bottom layer positions, shape (n_b, ndim).

        Returns:
            float: Reciprocal-space interlayer energy.
        """
        g_dot_r_t = self.gpoints @ pos_t.T  # [n_gpoints, n_particle]
        rhok_t = jnp.exp(1j * g_dot_r_t) @ charge_t  # [n_gpoints,]
        g_dot_r_b = self.gpoints @ pos_b.T  # [n_gpoints, n_particle]
        rhok_b = jnp.exp(1j * g_dot_r_b) @ charge_b  # [n_gpoints,]
        sofk = (rhok_t * rhok_b.conj()).real
        # factor 2: no double counting for interlayer
        e_recip = 2 * self.gweight_interlayer @ sofk
        return e_recip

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

        charge_t, charge_b = jnp.split(charge, [self.n_up])
        pos_t, pos_b = jnp.split(posn, [self.n_up])
        return (
            sum(self.const_part(charge))
            + self.intralayer_real_part(charge_t, pos_t)
            + self.intralayer_real_part(charge_b, pos_b)
            + self.intralayer_recip_part(charge_t, pos_t)
            + self.intralayer_recip_part(charge_b, pos_b)
            + self.interlayer_real_part(charge_t, pos_t, charge_b, pos_b)
            + self.interlayer_recip_part(charge_t, pos_t, charge_b, pos_b)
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
