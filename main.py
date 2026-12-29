#!/usr/bin/env python3
"""Demo: Ewald geometry optimization for a 2D Wigner crystal.

Minimizes the Coulomb energy of point charges in a 2D periodic cell with
respect to the cell shape (at fixed area) and the positions, using
ezwald.relax. Run with --verbose for timing; --gpu to use GPU if available.
"""

import numpy as np
from time import time


def main():
  """Parse arguments and run geometry optimization.

  Prints the energy of the ideal triangular crystal for reference, then relaxes
  randomly placed particles, starting from a square cell of the same area.
  Saves axes and positions before/after to axes0.dat, pos0.dat, axes1.dat, pos1.dat.

  Returns:
    None.
  """
  from argparse import ArgumentParser
  parser = ArgumentParser()
  parser.add_argument('--seed', type=int, default=52)
  parser.add_argument('--nx', '-n', type=int, default=3)
  parser.add_argument('--vg_threshold', '-vg', type=float, default=1e-12)
  parser.add_argument('--max_rotation', '-rot', type=float, default=60.)
  parser.add_argument('--lr', type=float, default=0.01)
  parser.add_argument('--gradient_clip', '-clip', type=float, default=1.0)
  parser.add_argument('--decay_steps', '-ds', type=int, default=200)
  parser.add_argument('--decay_rate', '-dr', type=float, default=0.5)
  parser.add_argument('--nstep', '-r', type=int, default=2000)
  parser.add_argument('--verbose', '-v', action='store_true')
  parser.add_argument('--gpu',action='store_true')
  args = parser.parse_args()
  nx = args.nx
  import os
  if not args.gpu:
    os.environ['JAX_PLATFORM_NAME'] = 'cpu'
  import jax
  import jax.numpy as jnp
  import optax
  from ezwald import ewald, lattice, relax, geometry as geo
  print(jax.devices())
  rng = np.random.default_rng(args.seed)

  # square box with one particle per unit area
  axes0 = nx*np.eye(2)
  npart = nx*nx
  print('N=', npart)
  charge = -jnp.ones(npart)
  area = geo.calc_volume(axes0)

  # ideal triangular crystal
  a = (area/np.sin(np.pi/3))**0.5
  axes_tri = a*np.array([[1, 0], [0.5, 3**0.5/2]])
  pos_tri = geo.gen_lattice(axes_tri/nx, (nx, nx), kspace=False)
  rc, kc, alpha = ewald.cutoffs(axes_tri, vg_threshold=args.vg_threshold)
  lat = lattice.make_lattice(axes_tri, rc, kc)
  ref = ewald.energy(axes_tri, pos_tri, charge, lat, alpha)
  print('expect: E = %f' % ref)

  # initialize random particles in the square box
  pos0 = rng.random((npart, 2)) @ axes0
  np.savetxt('axes0.dat', axes0)
  np.savetxt('pos0.dat', pos0)

  # geometry optimization
  schedule = optax.exponential_decay(
    args.lr,
    args.decay_steps,
    args.decay_rate,
  )
  optimizer = optax.chain(
    optax.clip(args.gradient_clip),
    optax.adam(schedule),
  )
  chunk = 20  # steps between callbacks

  def report(ichunk, cells, energies):
    """Print the energy every 100 steps."""
    nstep = (ichunk+1)*chunk
    if nstep % 100 == 0:
      print(f'step {nstep}, energy: {energies[0]}')

  tick = time()
  result = relax(
    axes0, pos0, charge, max_rotation=args.max_rotation,
    vg_threshold=args.vg_threshold, optimizer=optimizer, nstep=args.nstep,
    chunk=chunk, callback=report)
  if args.verbose:
    print('relax took %.1f s' % (time()-tick))

  # save optimized geometry
  axes1, pos1 = result.cell[0], result.pos[0]
  np.savetxt('axes1.dat', axes1)
  np.savetxt('pos1.dat', geo.pos_in_axes(axes1, pos1))
  print('status:', result.status[0])
  print('optimized: E = %f' % result.energy[0])

if __name__ == '__main__':
  main()
