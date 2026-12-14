"""Time and accuracy of torchfdtd.cylindrical_band against the Cartesian solver on the same structure.

The structure is a lattice of rectangular pillars on a substrate with a uniform current sheet below them. Both
solvers step the same grid shape (nr x n_phi x nz = nx x ny x nz).

  kernels        update_E + update_H alone on one grid: the sector kernels (mu' per radius) against the Cartesian
                 kernels they extend (FusedYeeCUDA, FusedComplexYeeCUDA with mu = 1), alternating short bursts
  band real      BandSimulation.run, m = 0 (real fields, periodic seam), no plane monitors
  cartesian real Simulation(project).run(monitors_only=True), fused kernel, CUDA graph, one point monitor
  band complex   BandSimulation.run, m = 1 (Bloch seam), fused complex kernel
  cartesian Bloch Simulation with a Bloch y seam (its resident path steps complex fields with the Torch kernels)

Whole runs report the best of --repeat alternating runs of the stepping loop after setup. The accuracy case puts the
sector at r_min = 1e5 um, where the mapped media differ from vacuum by less than 1e-4, and compares the transmitted
Er (normalized by the run without pillars) with Ex of the Cartesian field monitor on the same Yee samples.

    python benchmarks/cylindrical_band_vs_cartesian.py --output band_vs_cartesian.json [--repeat 5]
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from torchfdtd import Simulation
from torchfdtd import cylindrical_band as cb
from torchfdtd.cuda_complex import FusedComplexYeeCUDA
from torchfdtd.models import (Boundaries, BoundaryFace, FieldMonitor, Material, Monitor, Project, Region, RunControl,
                              Source, SpectrumSettings, Structure)

D, PML = .02, 16
NZ = 132
Z_SUB, T = .885, .80                   # substrate top and pillar height above the region bottom, um
Z_SRC, Z_MON = .50, 2.04
PERIOD, WIDTH = .40, .245              # pillar lattice in x and y, um
# Every interface lies a quarter cell from the Yee samples, so both solvers' point sampling gives the same media.
WL = .53


def pillars(x, y, z):
    """Relative permittivity at mapped coordinates measured from the region corner (um)."""
    px, py = (x % PERIOD)-PERIOD/2, (y % PERIOD)-PERIOD/2
    inside = (px.abs() < WIDTH/2) & (py.abs() < WIDTH/2) & (z >= Z_SUB) & (z < Z_SUB+T)
    return torch.where(inside, 4., torch.where(z < Z_SUB, 1.46**2, 1.))


def band(nr, nphi, m, r_min, precision='float32'):
    n_fold = max(1, round(2*math.pi*r_min/(nphi*D)))
    g = cb.BandRegion(r_min=r_min, radius=r_min+nr*D, length=NZ*D, n_fold=n_fold, n_phi=nphi, m=m, dr=D, dz=D,
                      pml_cells=PML, pml_cells_z=PML, precision=precision)
    sim = cb.BandSimulation(g, [WL])
    r_ref = D/g.dphi
    eps = sim.sample(lambda r, phi, z: pillars(r-r_min+0*phi, phi*r_ref+0*r, z+0*r), subsamples=1)
    return sim, eps


def run_band(nx, ny, m, steps, r_min=40., structure=True, planes=(Z_MON,), precision='float32'):
    sim, eps = band(nx, ny, m, r_min, precision)
    if not structure:
        eps = sim.sample(lambda r, phi, z: torch.where(z < Z_SUB, 1.46**2, 1.)+0*r, subsamples=1)
    src = sim.sheet(Z_SRC, Er=torch.ones(sim.region.shape[:2], dtype=sim.dtype, device=sim.device))
    return sim, sim.run(eps, src, planes=planes, steps=steps, check_steps=10**9)


def kernel_times(nx, ny, m, steps):
    """ns per cell-step of update_E + update_H alone, sector kernel and Cartesian kernel on the same grid, alternating."""
    sim, eps = band(nx, ny, m, 40.)
    grids = [sim._grid(eps)[0] for _ in range(2)]
    grids[1].inverse_permeability = torch.ones(1, device=eps.device, dtype=eps.dtype)     # the Cartesian mu = 1
    complex_ = sim.dtype.is_complex
    kernels = ((cb.SectorComplexYeeCUDA if complex_ else cb.SectorYeeCUDA)(grids[0]),
               (FusedComplexYeeCUDA if complex_ else cb.FusedYeeCUDA)(grids[1]))
    cells, out = math.prod(sim.region.shape), ([], [])
    for _ in range(5):
        for k, kernel in enumerate(kernels):
            kernel.update_E(); kernel.update_H()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(steps):
                kernel.update_E(); kernel.update_H()
            b.record()
            torch.cuda.synchronize()
            out[k].append(1e6*a.elapsed_time(b)/(cells*steps))
    return {'sector': min(out[0]), 'cartesian': min(out[1]), 'runs': out}

def project(nx, ny, steps, bloch, structure=True, field_monitor=False):
    lx, ly, lz = nx*D, ny*D, NZ*D
    seam = BoundaryFace(kind='bloch' if bloch else 'periodic')
    pml = BoundaryFace(kind='pml', layers=PML)
    region = Region(dimension='3d', size=(lx, ly, lz), mesh_steps=(D, D, D), material_sampling='yee', steps=steps,
                    boundaries=Boundaries(x_min=pml, x_max=pml, y_min=seam, y_max=seam, z_min=pml, z_max=pml),
                    bloch_phase=(0, 2*math.pi*1e-3 if bloch else 0, 0), cuda_kernel='auto', backend='cuda',
                    run_control=RunControl(divergence_check=False))
    materials = [Material(name='pillar', index=2.), Material(name='substrate', index=1.46)]
    structures = [Structure(name='substrate', kind='rectangle', center=(0, 0, -lz/2+Z_SUB/2), size=(2*lx, 2*ly, Z_SUB),
                            material='substrate', mesh_order=1)]
    if structure:
        for i in range(round(lx/PERIOD)):
            for j in range(round(ly/PERIOD)):
                structures.append(Structure(name=f'p{i}_{j}', kind='rectangle', material='pillar', mesh_order=2,
                                            center=(-lx/2+(i+.5)*PERIOD, -ly/2+(j+.5)*PERIOD, -lz/2+Z_SUB+T/2),
                                            size=(WIDTH, WIDTH, T)))
    source = Source(kind='plane', normal='z', center=(0, 0, -lz/2+Z_SRC), size=(lx, ly, 0), component='Ex',
                    wavelength=WL, extend_through_pml=True)
    monitors = [Monitor(component='Ex', center=(0, 0, -lz/2+Z_MON))]
    if field_monitor:
        monitors.append(FieldMonitor(name='top', normal='z', center=(0, 0, -lz/2+Z_MON), size=(lx-2*PML*D, ly, 0),
                                     record_fields=('Ex', 'Ey', 'Hx', 'Hy'), spatial_interpolation='nearest',
                                     spectrum=SpectrumSettings(sampling='custom', apodization='none',
                                                               custom_frequencies_hz=[299792458/(WL*1e-6)])))
    return Project(region=region, materials=materials, structures=structures, sources=[source], monitors=monitors)


def run_cartesian(nx, ny, steps, bloch, structure=True, field_monitor=False):
    sim = Simulation(project(nx, ny, steps, bloch, structure, field_monitor))
    started = time.perf_counter()
    result = sim.run(monitors_only=not field_monitor)
    torch.cuda.synchronize()
    return result, time.perf_counter()-started


def timing(args):
    """Kernel pairs on one grid, then whole runs (setup excluded) as the best of `repeat` alternating runs.

    The best run is used because another process may share the GPU; kernel pairs alternate in short bursts.
    """
    nx, ny, steps = args.nx, args.ny, args.steps
    cells = nx*ny*NZ
    record = {'cells': cells, 'shape': (nx, ny, NZ), 'steps': steps,
              'kernels': {name: kernel_times(nx, ny, m, 300) for name, m in (('real', 0), ('complex', 1))}}
    print('kernels', {k: (round(v['sector'], 4), round(v['cartesian'], 4)) for k, v in record['kernels'].items()}, flush=True)
    rows = {}
    for _ in range(args.repeat):
        for name, call in (('band real', lambda: run_band(nx, ny, 0, steps, planes=())[1]),
                           ('cartesian real', lambda: run_cartesian(nx, ny, steps, False)),
                           ('band complex', lambda: run_band(nx, ny, 1, steps, planes=())[1]),
                           ('cartesian Bloch', lambda: run_cartesian(nx, ny, steps, True))):
            out = call()
            if isinstance(out, tuple):
                seconds, kernel, done = out[0].summary['seconds'], out[0].summary.get('cuda_kernel'), steps
            else:
                seconds, kernel, done = out.timing['compute_s'], out.timing['kernel'], out.steps
            rows.setdefault(name, []).append({'seconds': seconds, 'steps': done, 'kernel': kernel,
                                              'ns_per_cell_step': 1e9*seconds/(cells*done)})
            print(name, rows[name][-1], flush=True)
            torch.cuda.empty_cache()
    record.update(best={k: min(r['ns_per_cell_step'] for r in v) for k, v in rows.items()}, runs=rows)
    return record


def accuracy(args):
    """Er of the band at a large radius against Ex of the Cartesian solver, each divided by its own unpatterned run."""
    nx, ny, steps = args.nx, args.ny, args.accuracy_steps
    band, cart = {}, {}
    for structure in (True, False):
        # float64 keeps the absolute radii (1e5 um) exact to well below the quarter-cell margin of the interfaces.
        _, res = run_band(nx, ny, 0, steps, r_min=args.accuracy_radius, structure=structure, precision='float64')
        band[structure] = res.fields['Er'][0, 0].cpu().numpy()
        result, _ = run_cartesian(nx, ny, steps, False, structure, field_monitor=True)
        record = next(m for m in result.frequency_fields if m['name'] == 'top')
        shape = tuple(int(n) for n in np.asarray(record['shape']))
        points = np.asarray(record['points_um']).reshape(*shape, 3).squeeze()
        assert np.allclose(np.diff(points[:, 0, 0]), D) and np.allclose(np.diff(points[0, :, 1]), D), 'unexpected order'
        cart[structure] = np.asarray(record['fields'][0])[:, list(record['components']).index('Ex')].reshape(shape).squeeze()
    # The Cartesian monitor spans the x rows outside the PML; the band plane spans all radii.
    band = {k: v[PML:nx-PML] for k, v in band.items()}
    shapes = band[True].shape, cart[True].shape
    if shapes[0] != shapes[1]:
        raise ValueError(f'The planes do not match: band {shapes[0]}, Cartesian {shapes[1]}.')
    inner = (slice(4, shapes[0][0]-4), slice(None))
    t_band = band[True]/band[False][inner].mean()
    t_cart = cart[True]/cart[False][inner].mean()
    difference = np.sqrt(np.mean(np.abs(t_band[inner]-t_cart[inner])**2)/np.mean(np.abs(t_cart[inner])**2))
    flat = np.abs(band[False][inner]/band[False][inner].mean()-1).max()
    return {'r_min_um': args.accuracy_radius, 'steps': steps, 'relative_rms_difference': float(difference),
            'band_flat_nonuniformity': float(flat), 'shape': list(shapes[0])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--nx', type=int, default=320)
    parser.add_argument('--ny', type=int, default=200)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--accuracy-steps', type=int, default=6000)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--accuracy-radius', type=float, default=1e5)
    parser.add_argument('--memory-fraction', type=float, default=.45)
    parser.add_argument('--only', choices=('timing', 'accuracy'))
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    record = {'device': torch.cuda.get_device_name(), 'torch': torch.__version__}
    if args.only != 'accuracy':
        record['timing'] = timing(args)
    if args.only != 'timing':
        record['accuracy'] = accuracy(args)
        print('accuracy', record['accuracy'], flush=True)
    with open(args.output, 'w') as handle:
        json.dump(record, handle, indent=1, default=str)


if __name__ == '__main__':
    main()
