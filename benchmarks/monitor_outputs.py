"""Compare output policies on one GPU. Run python -m benchmarks.monitor_outputs."""
import argparse
import json
import statistics
import time

import cupy
import numpy as np
import torch

from torchfdtd import (FieldMonitor, LorentzPole, Material, Monitor, Project, Region,
                       Simulation, Source, SpectrumSettings, Structure)


def scene(n, steps, dispersive):
    p = Project(
        region=Region(dimension='3d', size=(4.8,)*3, mesh=4.8/n, steps=steps,
                      material_sampling='yee', pml_cells=8, precision='float32',
                      backend='cuda', cuda_kernel='fused', cuda_monitor_kernel='fused'),
        structures=[Structure(kind='sphere', radius=.55, material='sample')],
        materials=[Material(name='sample', index=1.5)],
        sources=[Source(center=(-1.2, 0, 0), wavelength=1.55, pulse_cycles=2)],
        monitors=[Monitor(center=(1.2, 0, 0)),
                  FieldMonitor(name='power', center=(1.2, 0, 0), size=(0, 2.4, 2.4),
                               record_fields=(), record_poynting=(), record_flux=True,
                               spectrum=SpectrumSettings(sampling='frequency',
                                                         frequency_points=9, apodization='none'))])
    if dispersive:
        p.materials[0] = Material(name='sample', model='multipole', epsilon_inf=2,
                                 poles=[LorentzPole(resonance_rad_s=w, strength_rad_s_squared=s,
                                                    damping_rad_s=4e14) for w, s in
                                        [(0, 1e30), (2e15, 4e30), (3e15, 2e30)]])
    return p


def measure(p, repeats):
    sim = Simulation(p)
    modes = {'full': {}, 'monitors': {'monitors_only': True},
             'monitors_graph8': {'monitors_only': True, 'cuda_graph_steps': 8}}
    if p.materials[0].oscillators:
        modes['monitors_graph8_ade'] = dict(modes['monitors_graph8'], fused_ade=True)
    rows = {k: [] for k in modes}
    reference = None
    for rep in range(repeats+1):
        # Warm every variant, then rotate order between repetitions.
        order = list(modes)
        offset = rep % len(order)
        for name in order[offset:]+order[:offset]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = sim.run(**modes[name])
            torch.cuda.synchronize()
            wall = time.perf_counter()-start
            power = result.field_monitor('power')['flux']
            if reference is None:
                reference = result.signals, power
            for value, expected in zip((result.signals, power), reference):
                scale = float(np.max(abs(expected)))
                assert scale > 0 and np.isfinite(value).all()
                np.testing.assert_allclose(value, expected, rtol=5e-5, atol=5e-5*scale)
            if rep:
                rows[name].append({'wall_s': wall, 'loop_s': result.summary['seconds'],
                                   'diagnostic_readbacks': result.summary.get('diagnostic_readbacks',
                                                                               len(result.summary['diagnostics']))})
            del result
    return {k: dict(wall_median_s=statistics.median(x['wall_s'] for x in v),
                    loop_median_s=statistics.median(x['loop_s'] for x in v), runs=v)
            for k, v in rows.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=96)
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('Use at least one timed repetition.')
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          cupy=cupy.__version__, settings=vars(args),
                          dielectric=measure(scene(args.size, args.steps, False), args.repeats),
                          dispersive=measure(scene(args.size, args.steps, True), args.repeats)), indent=2))
