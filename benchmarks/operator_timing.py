"""Compare resident and raw staggered field loops on a single idle CUDA device.

Invoke this file with PYTHONPATH pointing at the revision under test. It
uses the same input construction across revisions without importing SPLG.
"""

import argparse
import gc
import json
import math
from pathlib import Path
from statistics import median

import torch

from torchfdtd import (DifferentiableSimulation, FieldMonitor, Material, Project,
                       Region, Simulation, Source, Structure)
from torchfdtd.hodge import GENERAL, HodgeGrid, Lorentz, Metric

LAM = (.52, .58, .65)
POLES = ((.12, .3), (.18, .8))
M = (.001, -.02, .001, .003, .004, .006)


def mesh(case):
    if case == "bulk":
        return HodgeGrid((96, 96, 96), .06, 144, 29, 47, LAM)
    # D = 10 um, two 2 um margins, 3.84 um stack, 600 nm cladding.
    # Same coarse extent as the full lens. Synthetic coefficients below
    # isolate the field solver from network and geometry preparation.
    return HodgeGrid((234, 234, 110), .06, 384, 10, 100, LAM, pml=8, pml_profile="symmetric")


def data(g, case, dtype, device):
    x, y, z = g.shape
    if case == "bulk":
        scales = tuple(torch.full(s, 1/1.5, dtype=dtype, device=device) for s in g.edge_shapes())
        return scales, None, tuple(torch.full_like(s, .2) for s in scales)
    axis = (torch.arange(x, device=device) - x/2) * g.dx
    radius = torch.hypot(axis[:, None], axis[None, :])
    depth = torch.arange(z+1, device=device)[:, None, None]
    stack = ((depth >= 18) & (depth < 82) & (radius < 5) &
             ((torch.floor(radius/.18) + (depth-18)//4) % 2 == 0)).to(dtype)[None]
    scales = tuple(1 - .36*a for a in (stack, stack, stack[:, :-1]))
    pairs = .0015*stack[:, :, None].expand(1, z+1, 12, y, x)
    return scales, pairs.contiguous(), tuple(.22*a for a in (stack, stack, stack[:, :-1]))


def reporting(g, times, peak, level):
    return dict(shape=list(g.shape), steps=g.steps, samples_ms=times, median_ms=median(times),
                step_ms=median(times)/g.steps, ns_per_cell_step=median(times)*1e6/(math.prod(g.shape)*g.steps),
                peak_bytes=int(peak), peak_output=float(level))


@torch.no_grad()
def tensor_run(g, case, dtype, mode, repeats):
    from torchfdtd.hodge import cuda

    time = torch.arange(g.steps, dtype=torch.double, device="cuda") - 32
    wave = (torch.cos(2*math.pi*g.dx*g.courant*time/.58)*torch.exp(-(time/10)**2)).to(dtype)
    sim = DifferentiableSimulation(g, wave=wave, operator="hodge", engine="cuda")
    scales, pairs, weights = data(g, case, dtype, "cuda")
    if mode != "weighted":
        weights = None
    if mode == "identity":
        pairs = None
    k, n = (None, None) if mode == "identity" else (GENERAL.k0, GENERAL.n0)
    cy = cuda.CudaYee(sim.schedule(), k, n)
    if weights is not None:
        cy.set_poles(POLES, M)
    state, buffers = cy.new_state(1), cy.buffers(1)
    acc = wave.new_zeros((1, len(LAM), 2, 2, cy.ny, cy.nx))

    def reset():
        for v in state.values():
            v.zero_()
        acc.zero_()

    def step():
        for i in range(g.steps):
            cy.step(state, i, scales, None, "x", acc, buffers, OD=pairs, W=weights)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
        expected = acc.clone()
        reset()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    reset()
    graph.replay()
    torch.testing.assert_close(acc, expected, atol=0, rtol=0)
    assert torch.isfinite(acc).all() and acc.abs().max() > 0
    times = []
    for _ in range(repeats):
        reset()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return times, acc.abs().max().item()


def resident_project(g, mode, precision):
    size = tuple(n*g.dx for n in g.shape)
    faces = {a+"_"+side: dict(kind="pec" if a == "z" else "periodic")
             for a in "xyz" for side in ("min", "max")}
    p = Project(region=Region(dimension="3d", backend="cuda", cuda_kernel="fused",
                              precision=precision, mesh=g.dx, size=size, steps=g.steps,
                              courant_factor=math.sqrt(3)*g.courant, material_sampling="yee",
                              boundaries=faces, run_control=dict(divergence_check=False)),
                sources=[Source(kind="plane", normal="z", component="Ex", size=(*size[:2], 0),
                                center=(0, 0, (g.source_z-g.nz/2)*g.dx), wavelength=.58,
                                time_definition="standard", pulse_length=1.4e-15, pulse_offset=32*g.dt_s)],
                monitors=[FieldMonitor(normal="z", size=(*size[:2], 0),
                                       center=(0, 0, (g.monitor_z-g.nz/2)*g.dx),
                                       record_fields=("Ex", "Ey"), record_flux=False, record_poynting=(),
                                       spectrum=dict(sampling="custom", apodization="none",
                                                     custom_frequencies_hz=sorted(299792458e6/l for l in LAM)))])
    if mode == "yee_ade":
        rate = 299792458e6/g.dx
        p.materials = [Material(name="medium", model="multipole", epsilon_inf=2.25, poles=[
            dict(resonance_rad_s=math.sqrt(w2)*rate, strength_rad_s_squared=.2*s*rate**2,
                 damping_rad_s=0.) for s, w2 in POLES])]
        p.structures = [Structure(size=size, material="medium")]
    elif mode == "yee":
        p.region.background_index = 1.5
    return p


@torch.no_grad()
def resident_run(g, dtype, mode, repeats):
    p = resident_project(g, mode, str(dtype).split(".")[-1])
    if mode.startswith("yee"):
        sim = Simulation(p)
    else:
        scales, _, weights = data(g, "bulk", dtype, "cuda")
        sim = Simulation(p, operator="hodge", metric=Metric(1.5, scales=scales),
                         poles=Lorentz(POLES, weights, M))
    times = []
    for i in range(repeats + 1):
        result = sim.run(monitors_only=True, cuda_graph_steps=4,
                         fused_ade=mode in ("yee_ade", "weighted_fused"))
        if i:
            times.append(1000*result.summary["seconds"])
    peak = abs(result.frequency_fields[0]["fields"]).max()
    assert math.isfinite(peak) and peak > 0
    return times, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--precision", choices=["float32", "float64"], default="float32")
    parser.add_argument("--without-fused-weights", action="store_true", help="Run the pre-C2 baseline")
    parser.add_argument("--cases", nargs="+", choices=["bulk", "lens"], default=["bulk", "lens"])
    args = parser.parse_args()
    if args.repeats < 1 or not torch.cuda.is_available():
        parser.error("Choose a positive repeat count and a CUDA device.")
    dtype = getattr(torch, args.precision)
    results = dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                   cuda=torch.version.cuda, precision=args.precision, rows=[])
    for case in args.cases:
        g = mesh(case)
        modes = [(tensor_run, name) for name in ("identity", "filtered", "weighted")]
        if case == "bulk":
            modes.extend((resident_run, name) for name in ("yee", "yee_ade", "weighted"))
            if not args.without_fused_weights:
                modes.append((resident_run, "weighted_fused"))
        for run, mode in modes:
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            times, level = run(g, case, dtype, mode, args.repeats) if run is tensor_run else run(g, dtype, mode, args.repeats)
            row = reporting(g, times, torch.cuda.max_memory_allocated()-base, level)
            row.update(case=case, mode=mode, engine=run.__name__)
            results["rows"].append(row)
            print(case, row["engine"], mode, row["step_ms"], flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
