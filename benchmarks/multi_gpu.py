"""Time-stepping speed of one run on several GPUs, and of its spectral gradient.

    python -m benchmarks.multi_gpu --output multi_gpu.json
    python -m benchmarks.multi_gpu --devices 4 --scenes large --output multi_gpu.json
    python -m benchmarks.multi_gpu --table docs/validation/multi_gpu_gh200.json

Every scene runs on each number of devices once to compile its kernels and then --repeats times; the median counts. All runs take four time
steps per kernel launch. The spectra of the planes, or the gradient, must be those of the first number of devices bit for bit.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import torchfdtd
from benchmarks import throughput
from torchfdtd import DifferentiableSimulation, Simulation, SpectralAdjointOptions

# name: (text, cells, periodic axes, CPML cells, frequency planes, steps). The gradient is that of a layer of 16 cells in every column.
SCENES = {
    'film': ('Film, two planes of 20 frequencies', (800, 800, 1056), 'xy', 48, 2, 1000),
    'box': ('Box, CPML on all faces', (512, 512, 512), '', 8, 0, 2000),
    'large': ('Film, two planes of 20 frequencies', (2560, 1024, 1024), 'xy', 48, 2, 400),
    'gradient': ('Gradient of a metasurface layer, 3 frequencies', (1024, 1024, 256), 'xy', 16, 1, 2000),
}


def project_of(name):
    _, shape, periodic, layers, planes, steps = SCENES[name]
    throughput.SCENES[name] = shape, periodic, layers, planes, 'float32', steps
    project = throughput.scene(name)
    if name == 'gradient':
        project.monitors = project.monitors[1:]
        lateral = project.region.actual_size
        source = project.sources[0]
        project.sources = [source.model_copy(update=dict(kind='plane', normal='z', size=(lateral[0], lateral[1], 0), component='Ex', pulse_cycles=6))]
        project.monitors[0] = project.monitors[0].model_copy(update=dict(center=(0, 0, -project.monitors[0].center[2])))
    return project


def forward_runs(project, count):
    simulation = Simulation(project, devices=count)
    while True:
        result = simulation.run(monitors_only=True, steps_per_launch=4)
        yield result.summary['seconds'], [plane['fields'] for plane in result.frequency_fields]+[result.signals]


def gradient_runs(project, count):
    """Seconds of the forward and the backward run together, with the start of the kernels but without the first compilation."""
    shape, middle = project.region.shape, project.region.shape[2]//2
    options = SpectralAdjointOptions(design_cells=(None, None, (middle-8, middle+8)), sample_every=4, devices=count)
    epsilon = torch.ones(shape, device='cuda')
    epsilon[:, :, middle-8:middle+8] += 3*torch.rand((*shape[:2], 1), generator=torch.Generator('cuda').manual_seed(1), device='cuda')
    model = DifferentiableSimulation(project, options, observation='plane')
    while True:
        leaf = epsilon.requires_grad_()
        start = time.perf_counter()
        plane, = model(leaf, [299792458/(v*1e-6) for v in (1.4, 1.5, 1.6)]).values()
        gradient, = torch.autograd.grad((plane.fields.abs()/project.region.time_step).square().sum(), leaf)
        torch.cuda.synchronize()
        yield time.perf_counter()-start, [plane.fields.detach().cpu().numpy(), gradient[:, :, middle-8:middle+8].cpu().numpy()]


def table(record):
    """The table of a record: 1e9 cell updates per second and the speedup."""
    counts = sorted({int(n) for scene in record['scenes'].values() for n in scene['devices']})
    lines = ['| Scene | Cells | '+' | '.join(f'{n} GPU'+'s'*(n > 1) for n in counts)+' |', '|---|---|'+'---:|'*len(counts)]
    for name, scene in record['scenes'].items():
        speed = {int(n): row['cell_steps_per_second']/1e9 for n, row in scene['devices'].items()}
        cells = [('' if n not in speed else f'{speed[n]:.0f}'+(f' ({speed[n]/speed[1]:.2f}×)' if n > 1 and 1 in speed else '')) for n in counts]
        lines.append(f'| {SCENES[name][0]} | {" × ".join(map(str, scene["shape"]))} | '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--devices', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--scenes', nargs='+', default=['film', 'box', 'gradient'], choices=list(SCENES))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--table', type=Path, metavar='RECORD', help='print the table of a record and run nothing')
    args = parser.parse_args()
    if args.table:
        return print(table(json.loads(args.table.read_text(encoding='utf-8'))))
    if not args.output:
        parser.error('--output is needed.')
    record = json.loads(args.output.read_text(encoding='utf-8')) if args.output.exists() else dict(schema='torchfdtd-multi-gpu-v1', scenes={})
    record.update(date=time.strftime('%Y-%m-%d'), gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda, torchfdtd=torchfdtd.__version__)
    for name in args.scenes:
        project, reference = project_of(name), None
        updates = math.prod(project.region.shape)*project.region.steps*(2 if name == 'gradient' else 1)
        for count in args.devices:
            for device in range(count):
                torch.cuda.reset_peak_memory_stats(device)
            loops, walls, runs = [], [], (gradient_runs if name == 'gradient' else forward_runs)(project, count)
            for _ in range(args.repeats+1):
                start = time.perf_counter()
                loop, values = next(runs)
                loops.append(loop); walls.append(time.perf_counter()-start)
                reference = reference or values
                if not all(np.array_equal(a, b) for a, b in zip(reference, values, strict=True)):
                    raise ArithmeticError(f'{name}: {count} devices change the result.')
            row = dict(steps=project.region.steps, first_wall_seconds=walls[0], wall_seconds=walls[1:], loop_seconds=loops[1:],
                       cell_steps_per_second=updates/statistics.median(loops[1:]),
                       peak_allocated_bytes=[torch.cuda.max_memory_allocated(device) for device in range(count)])
            record['scenes'].setdefault(name, dict(shape=project.region.shape, devices={}))['devices'][str(count)] = row
            print(f'{name} {count}: {row["cell_steps_per_second"]/1e9:.1f} Gcell-steps/s, loop {statistics.median(loops[1:]):.2f} s, '
                  f'run {statistics.median(walls[1:]):.2f} s, first {walls[0]:.2f} s', flush=True)
            args.output.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
            del runs
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
