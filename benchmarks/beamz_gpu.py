"""Time-stepping speed of TorchFDTD and BeamZ on one GPU: a box with a sphere in single precision.

    python -m benchmarks.beamz_gpu --solver torchfdtd --output speed.json
    python benchmarks/beamz_gpu.py --solver beamz --backends jax --output speed.json
    python benchmarks/beamz_gpu.py --solver beamz --backends cuda mstep h100 --output speed.json
    python -m benchmarks.beamz_gpu --solver torchfdtd --cells 256 --absorber 8 --steps 4000 --output speed.json

The BeamZ environment needs neither torch nor TorchFDTD. All backends but "jax" need BeamZ's native CUDA component, which is
built from its source package: "cuda" leaves the schedule to BeamZ, "streamed" and "mstep" name one, and "h100" reports the GPU
to BeamZ as an H100, whose measured profile switches on its rolling schedule from 100 million cells on. Every solver runs once
and then three times; the median of the three counts. Repeated calls add runs to the record. Both solvers record Ez at the
same point, and the BeamZ record holds the relative difference of the two traces. Results: docs/BEAMZ_GPU_COMPARISON.md.
"""
import argparse
import importlib.metadata
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

MESH, INDEX = .05, 1.45                               # um, index of the sphere
DT = .99*MESH*1e-6/(299792458*math.sqrt(3))
SPEC = dict(source=dict(waveform=dict(type='gaussian_cycles', wavelength_um=1.5, pulse_cycles=3., amplitude=1.)))


def cells_of(n):
    """Ez cells of the source and the monitor."""
    return (n//4, n//2, n//2-1), (3*n//4, n//2, n//2-1)


def torchfdtd_runs(n, absorber, steps):
    """Loop seconds and wall seconds of four runs, the point trace and the versions."""
    import torch
    from benchmarks import throughput
    from torchfdtd import Material, Simulation
    from torchfdtd.solver import index_at
    throughput.SCENES['cpml-256'] = ((n,)*3, '', absorber, 0, 'float32', steps)
    project = throughput.scene('cpml-256')
    project.materials.append(Material(name='glass', index=INDEX))
    project.structures[0].material = 'glass'
    region = project.region
    assert math.isclose(region.time_step, DT, rel_tol=1e-12)
    assert (index_at(project.sources[0].center, region, 'Ez'), index_at(project.monitors[0].center, region, 'Ez')) == cells_of(n)
    simulation, loops, walls = Simulation(project), [], []
    for _ in range(4):
        start = time.perf_counter()
        result = simulation.run(monitors_only=True, steps_per_launch=4)
        walls.append(time.perf_counter()-start)
        loops.append(result.summary['seconds'])
    return loops, walls, np.asarray(result.signals)[:, 0], dict(torchfdtd=importlib.metadata.version('torchfdtd'), torch=torch.__version__), {}


def beamz_runs(backend, n, absorber, steps):
    sys.path.insert(0, str(Path(__file__).resolve().parent/'cross_solver'))
    import beamz_driver
    import common
    if backend == 'h100':
        import beamz._cuda as component
        info = component.device_info
        component.device_info = lambda *device: {**dict(info(*device)), 'name': 'NVIDIA H100 80GB HBM3'}
    options = dict(backend='jax') if backend == 'jax' else dict(backend='cuda', schedule=backend if backend in ('streamed', 'mstep') else None)
    source, probe = cells_of(n)
    case = dict(n=n, mesh_um=MESH, steps=steps, dt_s=DT, pml_cells=absorber, source_index=source, monitor_index=probe)
    eps = common.sphere_epsilon_yee((n,)*3, MESH, (n*MESH,)*3, .8, INDEX)
    simulation, loops, walls = beamz_driver.build_throughput(SPEC, case, eps, 'dft'), [], []
    for _ in range(4):
        start = time.perf_counter()
        result = simulation.run(performance=True, **options)
        assert np.isfinite(np.asarray(result.monitor('probe').get_dft_component('Ez'))).all() and result.performance.steps == steps
        walls.append(time.perf_counter()-start)
        loops.append(result.performance.runtime_s)
    plan = {key: value for key, value in dict(getattr(result, 'cuda_plan', None) or {}).items() if key in ('schedule', 'depth', 'rolling_band', 'raw_slots', 'reason')}
    simulation.clear_compiled_cache()
    trace = beamz_driver.build_throughput(SPEC, case, eps, 'trace').run(**options).monitor('probe').fields['Ez']
    return loops, walls, np.asarray(trace).reshape(-1), common.package_versions(['beamz', 'beamz-cuda-component', 'jax']), dict(plan=plan) if plan else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--solver', required=True, choices=['torchfdtd', 'beamz'])
    parser.add_argument('--backends', nargs='+', default=['jax'], choices=['jax', 'cuda', 'streamed', 'mstep', 'h100'])
    parser.add_argument('--cells', type=int, default=512, help='per axis')
    parser.add_argument('--absorber', type=int, default=12, help='cells of the CPML on every face')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if 'h100' in args.backends[:-1]:
        parser.error('h100 changes the later runs of the process, so name it last.')
    n, scene = args.cells, f'{args.cells}-cpml-{args.absorber}'
    record = json.loads(args.output.read_text(encoding='utf-8')) if args.output.exists() else dict(schema='torchfdtd-beamz-gpu-v2', mesh_um=MESH, sphere_index=INDEX, precision='float32', scenes={})
    entries = record['scenes'].setdefault(scene, dict(shape=[n]*3, pml_cells=args.absorber, steps=args.steps, solvers={}))
    if entries['steps'] != args.steps:
        parser.error(f'{args.output} holds runs of {entries["steps"]} steps for this scene; use another file for {args.steps}.')
    solvers = entries['solvers']
    reference = args.output.with_suffix(f'.{scene}.npy')          # the trace of TorchFDTD
    for name in ['torchfdtd'] if args.solver == 'torchfdtd' else [f'beamz {backend}' for backend in args.backends]:
        loops, walls, trace, versions, extra = torchfdtd_runs(n, args.absorber, args.steps) if name == 'torchfdtd' else beamz_runs(name.split()[1], n, args.absorber, args.steps)
        entry = solvers.setdefault(name, dict(versions=versions, loop_seconds=[], wall_seconds=[], first_wall_seconds=[], **extra))
        entry['loop_seconds'] += loops[1:]
        entry['wall_seconds'] += walls[1:]
        entry['first_wall_seconds'].append(walls[0])
        entry['cell_steps_per_second'] = n**3*args.steps/statistics.median(entry['loop_seconds'])
        if name == 'torchfdtd':
            np.save(reference, trace)
        elif reference.exists():
            expected = np.load(reference).astype(float)
            entry['trace_relative_l2'] = float(np.linalg.norm(trace-expected)/np.linalg.norm(expected))
        print(f'{name}: {entry["cell_steps_per_second"]/1e9:.1f} Gcell-steps/s, loops {[round(t, 3) for t in loops]}, '
              f'trace difference {entry.get("trace_relative_l2")}', flush=True)
        args.output.write_text(json.dumps(record, indent=1)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
