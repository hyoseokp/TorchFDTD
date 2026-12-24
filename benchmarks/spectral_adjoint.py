"""Time and memory of one material gradient: gradient="spectral" against the recorded adjoint, with the same lens-like loss.

    python -m benchmarks.spectral_adjoint --core 11 --steps 1200 --output spectral.json

The tile is that of benchmarks.reversible_cpml_fused_updates: a periodic pillar layer of 0.7 um on glass at 20 nm, nine
wavelengths, CPML along z. The recorded adjoint is the exact derivative of the truncated sums and gives the gradient error.
"""
import argparse
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
import statistics
import time
import warnings

import torch

from benchmarks.reversible_cpml_fused_updates import MODES, build_tile, design
from torchfdtd import DifferentiableSimulation, SpectralAdjointOptions, __version__


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--core', type=float, default=8., help='side of the monitor in um; the tile is 3.6 um wider')
    parser.add_argument('--steps', type=int, default=1200)
    parser.add_argument('--gray', action='store_true', help='a continuous design in place of a binary one')
    parser.add_argument('--modes', nargs='+', default=['split', 'all', 'spectral'], choices=[*MODES, 'spectral'])
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--gpu-gib', type=float, default=60.)
    parser.add_argument('--trace', choices=['device', 'cpu'], default='device', help='where the recorded adjoint keeps its trace')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    warnings.simplefilter('ignore')
    tile = build_tile(core=args.core, over=1.8, steps=args.steps, trace=args.trace, gpu_gib=args.gpu_gib)
    q, f, dt = design(tile), tile['freq'].cuda(), tile['project'].region.time_step
    if args.gray:
        q = .1+.8*q+.1*torch.rand(q.shape, generator=torch.Generator().manual_seed(1)).to(q)
    layer = torch.nonzero(tile['pil']).flatten().tolist()
    recorded = replace(tile['adj_options'], interior_z=(layer[0], layer[-1]), diagnostic_chunk_elements=1 << 24)
    record = dict(torchfdtd=__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(), shape=tile['shape'],
                  cells=math.prod(tile['shape']), steps=args.steps, frequencies=len(f), gray=args.gray, trace=args.trace, modes={})
    print(record['gpu'], tile['shape'], f"{record['cells']/1e6:.1f} Mcell, {args.steps} steps", flush=True)
    reference = None
    for mode in args.modes:
        options = SpectralAdjointOptions(design_cells=(None, None, (layer[0], layer[-1]+1))) if mode == 'spectral' else replace(recorded, **MODES[mode])
        model = DifferentiableSimulation(tile['project'], options, observation='plane', quadrature_counts=tile['qc'])
        rows = []
        for sample in range(args.samples+1):                  # the first one compiles the kernels
            leaf = q.clone().requires_grad_()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            held = torch.cuda.memory_allocated()
            torch.cuda.synchronize()
            start = time.perf_counter()
            plane = model(tile['eps_of'](leaf), f, **({} if mode == 'spectral' else dict(fixed_epsilon=tile['eps_bg'])))['xy']
            x = plane.points_um
            phase = -2*math.pi*f[:, None]/299.792458e12*(torch.sqrt((x[:, :2]**2).sum(1)+400)-20)
            coupled = (plane.fields[..., :2]/dt*torch.polar(torch.ones_like(phase), phase)[..., None]).sum(1)
            loss = (coupled[:, 0].abs()**2+.1*coupled[:, 1].abs()**2).sum()/1e6
            torch.cuda.synchronize()
            middle = time.perf_counter()
            gradient, = torch.autograd.grad(loss, leaf)
            torch.cuda.synchronize()
            rows.append((middle-start, time.perf_counter()-middle))
            report, value = plane.report, float(loss)
            del plane, loss, coupled
        row = dict(zip(('forward_seconds', 'backward_seconds'), map(statistics.median, zip(*rows[1:]))), first_seconds=sum(rows[0]), samples=rows[1:],
                   seconds=statistics.median(map(sum, rows[1:])), peak_gib=torch.cuda.max_memory_allocated()/2**30, caller_gib=held/2**30,
                   estimate_gib=report['gpu_reservation_bytes']/2**30, loss=value, last_backward=report['last_backward'])
        if mode == 'spectral':
            row.update(forward_residual=report['forward_residual'], sample_every=report['sample_every'], steps_per_launch=report['steps_per_launch'])
        if reference is None:
            reference = gradient.cpu().double()
        else:
            g = gradient.cpu().double()                       # sums of 10^7 products lose digits in FP32
            row.update(cosine=float((g*reference).sum()/(g.norm()*reference.norm())), relative_l2=float((g-reference).norm()/reference.norm()))
        record['modes'][mode] = row
        print(mode, {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items() if k != 'samples'}, flush=True)
        del model, gradient
    if args.output:
        args.output.write_text(json.dumps(record, indent=1)+'\n')


if __name__ == '__main__':
    main()
