"""Whole runs with several time steps per CUDA launch against the per-step kernels, on one GPU.

    python -m benchmarks.multistep_kernels --output docs/validation/multistep_kernels.json

Every scene runs once per setting to compile its kernels; then the settings alternate and the
median of the timed runs is kept. Fields, traces, plane spectra and frames must be equal bit for bit.
On a GPU that other programs use, --idle-limit-mb waits before every scene until the GPU is idle and
measures a scene again while its timed runs differ by more than 15%.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import cupy
import torch

from benchmarks.cross_solver.common import wait_for_idle_gpu
from benchmarks.provenance import git_revision
from torchfdtd import FieldMonitor, Monitor, Project, Region, Simulation, Source, SpectrumSettings, Structure, __version__
from torchfdtd.tuning import _result_digest

MESH = .05                         # um

# name: (cells, periodic axes, steps, frequency planes)
SCENES = {
    'cpml-64': ((64, 64, 64), '', 6000, 0),
    'cpml-96': ((96, 96, 96), '', 4000, 0),
    'cpml-128': ((128, 128, 128), '', 3000, 0),
    'cpml-192': ((192, 192, 192), '', 2000, 0),
    'cpml-256': ((256, 256, 256), '', 1500, 0),
    'cpml-192-planes': ((192, 192, 192), '', 2000, 2),
    'unit-cell-64': ((256, 64, 64), 'yz', 6000, 2),
    'unit-cell-50': ((256, 50, 50), 'yz', 6000, 2),
    'flat-1024x480': ((1024, 480, 1), '', 10000, 0),
}


def scene(name, precision='float32'):
    shape, periodic, steps, planes = SCENES[name]
    size = tuple(n*MESH if n > 1 else 1. for n in shape)
    region = Region(dimension='3d' if shape[2] > 1 else '2d', size=size, mesh=MESH, steps=steps, pml_cells=8,
                    backend='cuda', precision=precision, cuda_kernel='fused', cuda_monitor_kernel='fused')
    for axis in periodic:
        for side in ('min', 'max'):
            getattr(region.boundaries, f'{axis}_{side}').kind = 'periodic'
    assert region.shape == shape
    x = size[0]/4
    if periodic:
        source = Source(kind='plane', injection='oneway', normal='x', center=(-x, 0, 0), size=(0, size[1], size[2]), wavelength=1.5, pulse_cycles=3)
    else:
        source = Source(center=(-x, 0, 0), wavelength=1.5, pulse_cycles=3)
    p = Project(region=region, structures=[Structure(kind='sphere', radius=.8)], sources=[source], monitors=[Monitor(center=(x, 0, 0))])
    margin = 0 if periodic else 1
    for k in range(planes):
        p.monitors.append(FieldMonitor(id=f'plane-{k}', normal='x', center=((2*k-1)*1.2*x, 0, 0), size=(0, size[1]-margin, size[2]-margin),
                                       spectrum=SpectrumSettings(sampling='frequency', frequency_points=20, apodization='none')))
    return p


def measure(name, settings, repeats, precision):
    project = scene(name, precision)
    cells, steps = math.prod(project.region.shape), project.region.steps
    rows, digest = {}, None
    for repeat in range(repeats+1):
        for setting in list(rows) or settings:
            torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                result = Simulation(project).run(steps_per_launch=setting)
            except ValueError as reason:
                print(name, reason, flush=True)
                continue
            wall = time.perf_counter()-start
            assert digest in (None, _result_digest(result)), f'{name}: {setting} steps per launch change the result'
            digest = _result_digest(result)
            row = rows.setdefault(setting, dict(first_wall_seconds=wall, wall_seconds=[], loop_seconds=[]))
            if repeat:
                row['wall_seconds'].append(wall)
                row['loop_seconds'].append(result.summary['seconds'])
            del result
    for setting, row in rows.items():
        loop, wall = statistics.median(row['loop_seconds']), statistics.median(row['wall_seconds'])
        reference = rows[1]
        row.update(cell_steps_per_second=cells*steps/loop, loop_speedup=statistics.median(reference['loop_seconds'])/loop,
                   wall_speedup=statistics.median(reference['wall_seconds'])/wall)
        print(f'{name} {setting} steps per launch: {cells*steps/loop/1e9:.2f} Gcell-steps/s, loop x{row["loop_speedup"]:.2f}, '
              f'run x{row["wall_speedup"]:.2f} ({wall:.2f} s, first {row["first_wall_seconds"]:.2f} s)', flush=True)
    return dict(name=name, shape=project.region.shape, steps=steps, precision=precision, result_sha256=digest,
                spread=max(max(row['loop_seconds'])/min(row['loop_seconds']) for row in rows.values()),
                settings={str(k): v for k, v in rows.items()})


def measure_undisturbed(name, args):
    for attempt in range(5):
        if args.idle_limit_mb:
            torch.cuda.empty_cache()
            wait_for_idle_gpu(args.idle_limit_mb)
        row = measure(name, args.settings, args.repeats, args.precision)
        if not args.idle_limit_mb or row['spread'] < 1.15:
            break
        print(f'{name}: the timed runs differ by {100*(row["spread"]-1):.0f}%', flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scenes', nargs='+', default=list(SCENES), choices=list(SCENES))
    parser.add_argument('--settings', nargs='+', type=int, default=[1, 2, 3, 4, 6, 8])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--precision', default='float32', choices=['float32', 'float64'])
    parser.add_argument('--idle-limit-mb', type=float, help='GPU memory that other programs may hold while the GPU counts as idle')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.settings[0] != 1 or args.repeats < 1:
        parser.error('The first setting must be 1 and at least one timed repetition is needed.')
    record = dict(schema='torchfdtd-multistep-kernels-v1', date=time.strftime('%Y-%m-%d'), torchfdtd=__version__,
                  revision=git_revision(Path(__file__).parents[1]), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, cupy=cupy.__version__, repeats=args.repeats,
                  scenes=[measure_undisturbed(name, args) for name in args.scenes])
    if args.output:
        args.output.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
