"""Time-stepping speed of TorchFDTD and of Meep's CUDA backend on one GPU: same grids, absorbers, media and planes.

    python -m benchmarks.meep_gpu --solver torchfdtd --output speed.json
    MEEP_BACKEND_END_SYNC=0 MEEP_FINITE_CHECK=off python benchmarks/meep_gpu.py --solver cuda-single --output speed.json
    MEEP_BACKEND_END_SYNC=0 MEEP_FINITE_CHECK=off python benchmarks/meep_gpu.py --solver cuda --output speed.json

"cuda" and "cuda-single" are Meep's backends in double and single precision. Their environment needs neither torch nor
TorchFDTD. Every scene runs once and then three times; the median of the three counts. The scenes extend those of
throughput.py; docs/MEEP_GPU_COMPARISON.md holds the results.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

MESH = .05                         # um
# name: (cells, periodic axes, CPML cells, frequency planes, steps of TorchFDTD, steps of Meep, precisions)
SCENES = {
    'cpml-64': ((64, 64, 64), '', 8, 0, 8000, 8000, (32,)),
    'cpml-128': ((128, 128, 128), '', 8, 0, 8000, 4000, (32, 64)),
    'cpml-256': ((256, 256, 256), '', 8, 0, 4000, 1200, (32, 64)),
    'cpml-512': ((512, 512, 512), '', 8, 0, 2000, 200, (32, 64)),
    'flat-1024': ((1024, 1024, 1), '', 8, 0, 9600, 16000, (32,)),
    'flat-4096': ((4096, 4096, 1), '', 8, 0, 6000, 3000, (32, 64)),
    'unit-cell': ((512, 192, 192), 'yz', 8, 2, 6000, 1000, (32, 64)),
    'unit-cell-every8': ((512, 192, 192), 'yz', 8, 2, 6000, 1000, (32,)),
    'lorentz-256': ((256, 256, 256), '', 8, 0, 1500, 1000, (32, 64)),
    'lorentz-256-fused-ade': ((256, 256, 256), '', 8, 0, 1500, 0, (32,)),
    'bloch': ((512, 192, 192), 'yz', 8, 0, 6000, 600, (32, 64)),
}
PHASE = (0, .3, .2)                # Bloch phase over the cell
INDEX = 1.45                       # sphere or cylinder in the scenes without dispersion


def torchfdtd_speeds(name, bits):
    from benchmarks import throughput
    from torchfdtd import Material, Simulation, Structure
    shape, periodic, layers, planes, steps, _, _ = SCENES[name]
    throughput.SCENES[name] = (shape, periodic, layers, planes, f'float{bits}', steps)
    project = throughput.scene(name)
    project.materials.append(Material(name='glass', index=INDEX))
    project.structures[0].material = 'glass'
    if name.endswith('every8'):
        for monitor in project.monitors:
            if monitor.kind == 'field':
                monitor.time_downsample = 8
    if name.startswith('lorentz'):
        omega, size = 2*math.pi*299792458/1e-6, project.region.size[0]
        project.materials.append(Material(name='dispersive', model='lorentz', epsilon_inf=2.1025, delta_epsilon=.5, resonance_rad_s=omega, linewidth_rad_s=.025*omega))
        project.structures[:] = [Structure(kind='rectangle', size=(size/2, size, size), material='dispersive')]
    if name == 'bloch':
        region = project.region.model_dump()
        for axis in periodic:
            for side in ('min', 'max'):
                region['boundaries'][f'{axis}_{side}']['kind'] = 'bloch'
        project.region = type(project.region)(**region | dict(bloch_phase=PHASE))
    if name.startswith('lorentz'):
        options = dict(fused_ade=name.endswith('fused-ade'))
    else:                          # the fastest number of steps per launch
        options = dict(steps_per_launch={'cpml-64': 3, 'flat-1024': 8, 'flat-4096': 8}.get(name, 4) if bits == 32 else 4 if shape[2] == 1 else 2)
    simulation, loops, walls = Simulation(project), [], []
    for _ in range(4):
        start = time.perf_counter()
        loops.append(simulation.run(monitors_only=True, **options).summary['seconds'])
        walls.append(time.perf_counter()-start)
    return steps, loops[1:], walls[0]


def meep_speeds(name, backend):
    import meep as mp
    import numpy as np
    mp.verbosity(0)
    shape, periodic, layers, planes, _, steps, _ = SCENES[name]
    size, flat = [n*MESH if n > 1 else 0 for n in shape], shape[2] == 1
    start = time.perf_counter()
    if name == 'lorentz-256':
        medium = mp.Medium(epsilon=2.1025, E_susceptibilities=[mp.LorentzianSusceptibility(frequency=1, gamma=.05, sigma=.5)])
        geometry = [mp.Block(mp.Vector3(size[0]/2, mp.inf, mp.inf), material=medium)]
    else:
        medium = mp.Medium(index=INDEX)
        geometry = [mp.Cylinder(.8, material=medium) if flat else mp.Sphere(.8, material=medium)]
    k = False if not periodic else mp.Vector3(*(p/(2*math.pi*s) for p, s in zip(PHASE, size))) if name == 'bloch' else mp.Vector3()
    absorbers = [mp.PML(layers*MESH, direction=d) for d, axis, n in zip((mp.X, mp.Y, mp.Z), 'xyz', shape) if axis not in periodic and n > 1]
    simulation = mp.Simulation(cell_size=mp.Vector3(*size), resolution=1/MESH, geometry=geometry, boundary_layers=absorbers, k_point=k, eps_averaging=False,
                               sources=[mp.Source(mp.GaussianSource(1/1.5, fwidth=.22), component=mp.Ez, center=mp.Vector3(-size[0]/4))],
                               Courant=.99/math.sqrt(2 if flat else 3), dimensions=2 if flat else 3, backend=backend, allow_cpu_fallback=False)
    for q in range(planes):
        simulation.add_dft_fields([mp.Ex, mp.Ey, mp.Ez, mp.Hx, mp.Hy, mp.Hz], np.linspace(.55, .8, 20), center=mp.Vector3(1.2*(2*q-1)*size[0]/4),
                                  size=mp.Vector3(0, size[1], size[2]), decimation_factor=8 if name.endswith('every8') else 1)
    simulation.init_sim()

    def run():
        begin, first = time.perf_counter(), simulation.fields.t
        simulation.run(until=(steps-.5)*simulation.fields.dt)
        simulation.get_field_point(mp.Ez, mp.Vector3())      # waits for the GPU
        assert simulation.fields.t-first == steps and simulation.fields.backend_stats.fallback_steps == 0
        return time.perf_counter()-begin
    run()
    wall = time.perf_counter()-start
    loops = [run() for _ in range(3)]
    simulation.reset_meep()
    return steps, loops, wall


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--solver', required=True, choices=['torchfdtd', 'cuda-single', 'cuda'])
    parser.add_argument('--scenes', nargs='+', default=list(SCENES), choices=list(SCENES))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.output.read_text(encoding='utf-8')) if args.output.exists() else dict(schema='torchfdtd-meep-gpu-v1', scenes={})
    for name in args.scenes:
        shape, periodic, layers, planes, _, meep_steps, precisions = SCENES[name]
        for bits in precisions:
            if args.solver != 'torchfdtd' and (bits != (32 if args.solver == 'cuda-single' else 64) or not meep_steps):
                continue
            steps, loops, first = torchfdtd_speeds(name, bits) if args.solver == 'torchfdtd' else meep_speeds(name, args.solver)
            speed = math.prod(shape)*steps/statistics.median(loops)
            entry = record['scenes'].setdefault(name, dict(shape=shape, periodic=periodic, pml_cells=layers, frequency_planes=planes, solvers={}))
            solver = 'torchfdtd' if args.solver == 'torchfdtd' else 'meep'
            entry['solvers'][f'{solver} float{bits}'] = dict(steps=steps, loop_seconds=loops, first_wall_seconds=first, cell_steps_per_second=speed)
            print(f'{name} {solver} float{bits}: {speed/1e9:.1f} Gcell-steps/s, first run {first:.1f} s', flush=True)
            args.output.write_text(json.dumps(record, indent=1)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
