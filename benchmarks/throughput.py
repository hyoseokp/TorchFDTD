"""Time-stepping speed on one GPU: this TorchFDTD, another version of it, or flaport/fdtd.

    python -m benchmarks.throughput --output throughput.json
    PYTHONPATH=<tree of another version> python benchmarks/throughput.py --output throughput.json
    python -m benchmarks.throughput --solver flaport --scenes cpml-128 cpml-256 cpml-512 --output throughput.json
    python -m benchmarks.throughput --table docs/validation/throughput_gh200.json

Every scene runs once to compile its kernels and then --repeats times; the median counts. TorchFDTD
from 1.9.0 on advances four time steps per kernel launch, or two in FP64, and from 1.10.0 on eight in 2D.
"auto" takes as many, or fewer on small 3D grids such as cpml-128, once equal runs are long enough together. A run adds its solver to the scenes that --output already holds.
--table prints the table of the README.
"""
import argparse
import importlib.metadata
import inspect
import json
import math
import re
import statistics
import time
from pathlib import Path

import torch

import torchfdtd
from torchfdtd import FieldMonitor, Monitor, Project, Region, RunControl, Simulation, Source, SpectrumSettings, Structure

MESH = .05                         # um

# name: (cells, periodic axes, CPML cells, frequency planes, precision, steps)
SCENES = {
    'cpml-128': ((128, 128, 128), '', 8, 0, 'float32', 8000),
    'cpml-256': ((256, 256, 256), '', 8, 0, 'float32', 4000),
    'cpml-512': ((512, 512, 512), '', 8, 0, 'float32', 2000),
    'cpml-256-float64': ((256, 256, 256), '', 8, 0, 'float64', 2000),
    'flat-4096': ((4096, 4096, 1), '', 8, 0, 'float32', 6000),
    'unit-cell': ((512, 192, 192), 'yz', 8, 2, 'float32', 6000),
    'film': ((800, 800, 1056), 'xy', 48, 2, 'float32', 1000),
}
TEXT = {
    'cpml-128': 'Box, CPML on all faces',
    'cpml-256': 'Box, CPML on all faces',
    'cpml-512': 'Box, CPML on all faces',
    'cpml-256-float64': 'Box, CPML on all faces, double precision',
    'flat-4096': '2D, CPML on all sides',
    'unit-cell': 'Unit cell, periodic in y and z, two planes of 20 frequencies',
    'film': 'Film, periodic in x and y, 48 CPML layers, two planes of 20 frequencies',
}


def scene(name):
    shape, periodic, layers, planes, precision, steps = SCENES[name]
    size = tuple(n*MESH if n > 1 else 1. for n in shape)
    region = Region(dimension='3d' if shape[2] > 1 else '2d', size=size, mesh=MESH, steps=steps, pml_cells=layers, backend='cuda',
                    precision=precision, material_sampling='yee', cuda_kernel='fused', cuda_monitor_kernel='fused',
                    snapshot_interval=steps, run_control=RunControl(divergence_check=False))
    for axis in periodic:
        for side in ('min', 'max'):
            getattr(region.boundaries, f'{axis}_{side}').kind = 'periodic'
    assert region.shape == shape
    normal = 'z' if periodic == 'xy' else 'x'
    at = lambda q: tuple(q*size['xyz'.index(normal)]/4 if axis == normal else 0 for axis in 'xyz')
    p = Project(region=region, structures=[Structure(kind='sphere', radius=.8)], monitors=[Monitor(center=at(1))],
                sources=[Source(center=at(-1), wavelength=1.5, pulse_cycles=3)])
    for k in range(planes):
        p.monitors.append(FieldMonitor(id=f'plane-{k}', normal=normal, center=at(1.2*(2*k-1)), size=tuple(0 if a == normal else s for a, s in zip('xyz', size)),
                                       spectrum=SpectrumSettings(sampling='frequency', frequency_points=20, apodization='none')))
    return p


def torchfdtd_runs(project):
    """Seconds of the time loop and time steps per launch, run after run."""
    simulation, options = Simulation(project), dict(monitors_only=True)
    if 'steps_per_launch' in inspect.signature(simulation.run).parameters:
        from torchfdtd import cuda_multistep
        flat = getattr(cuda_multistep, 'FLAT_STEPS', 4)
        options['steps_per_launch'] = 2 if project.region.precision == 'float64' else flat if project.region.dimension == '2d' else 4
    while True:
        summary = simulation.run(**options).summary
        yield summary['seconds'], summary.get('steps_per_launch', 1)


def flaport_runs(project):
    from benchmarks.open_source import upstream_run
    project.region.steps = project.region.snapshot_interval = min(project.region.steps, 500)
    while True:
        yield upstream_run(project)[0]['loop_seconds'], 1


def speed_table(record):
    """The README table of a record: 1e9 cell updates per second."""
    names = sorted({name for scene in record['scenes'].values() for name in scene['solvers']},
                   key=lambda name: [name.split()[0], *map(int, re.findall(r'\d+', name))])
    old, *_, new = (name for name in names if name.startswith('torchfdtd'))
    lines = ['| Scene | Cells | '+' | '.join(name.replace('torchfdtd', 'TorchFDTD') for name in names)+f' | {new.split()[1]} against {old.split()[1]} |',
             '|---|---|'+'---:|'*(len(names)+1)]
    for name, scene in record['scenes'].items():
        speed = {solver: row['cell_steps_per_second']/1e9 for solver, row in scene['solvers'].items()}
        cells = ' × '.join(str(n) for n in scene['shape'] if n > 1)
        lines.append(f'| {TEXT[name]} | {cells} | '+' | '.join(f'{speed[solver]:.1f}' if solver in speed else '' for solver in names)+f' | **{speed[new]/speed[old]:.1f}×** |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--solver', default='torchfdtd', choices=['torchfdtd', 'flaport'])
    parser.add_argument('--scenes', nargs='+', default=list(SCENES), choices=list(SCENES))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--table', type=Path, metavar='RECORD', help='print the table of a record and run nothing')
    args = parser.parse_args()
    if args.table:
        return print(speed_table(json.loads(args.table.read_text(encoding='utf-8'))))
    if not args.output:
        parser.error('--output is needed.')
    label = f'torchfdtd {torchfdtd.__version__}' if args.solver == 'torchfdtd' else f'flaport/fdtd {importlib.metadata.version("fdtd")}'
    solver = torchfdtd_runs if args.solver == 'torchfdtd' else flaport_runs
    record = json.loads(args.output.read_text(encoding='utf-8')) if args.output.exists() else dict(schema='torchfdtd-throughput-v1', scenes={})
    record.update(date=time.strftime('%Y-%m-%d'), gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)
    for name in args.scenes:
        shape, periodic, layers, planes, precision, _ = SCENES[name]
        loops, walls, project = [], [], scene(name)
        runs = solver(project)
        for _ in range(args.repeats+1):
            start = time.perf_counter()
            loop, launch = next(runs)
            loops.append(loop); walls.append(time.perf_counter()-start)
        steps = project.region.steps
        row = dict(steps=steps, steps_per_launch=launch, first_wall_seconds=walls[0], wall_seconds=walls[1:], loop_seconds=loops[1:],
                   cell_steps_per_second=math.prod(shape)*steps/statistics.median(loops[1:]), peak_allocated_bytes=torch.cuda.max_memory_allocated())
        entry = record['scenes'].setdefault(name, dict(shape=shape, periodic=periodic, pml_cells=layers, frequency_planes=planes, precision=precision, solvers={}))
        entry['solvers'][label] = row
        print(f'{name} {label}: {row["cell_steps_per_second"]/1e9:.2f} Gcell-steps/s, {launch} steps per launch, '
              f'loop {statistics.median(loops[1:]):.3f} s, run {statistics.median(walls[1:]):.2f} s, first {walls[0]:.2f} s', flush=True)
        args.output.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
        del runs
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


if __name__ == '__main__':
    main()
