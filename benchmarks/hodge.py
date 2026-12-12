"""Reproducible block sweep, CUDA replay, copy calibration and long-time test.

Run from the repository root with python benchmarks/hodge.py --output hodge.json.
This measures the field loop on preallocated tensors. End-to-end inverse design
and native Yee comparisons are in SPLG-FDTD/code/benchmark_engines.py.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import HodgeGrid
from torchfdtd.hodge import cuda


def timer(fn, repeat=7, reset=None):
    samples = []
    for _ in range(repeat):
        if reset is not None:
            reset()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return median(samples)


def capture(fn):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def sweep(n, dtype):
    g = HodgeGrid((n, n, 48), 0.06, 32, 10, 38, (0.51, 0.58, 0.67), 6)
    wave = torch.zeros(g.steps, device="cuda", dtype=dtype)
    wave[:4] = wave.new_tensor([1.0, -1.0, 0.5, -0.5])
    sim = DifferentiableSimulation(g, operator="hodge", wave=wave, engine="cuda")
    start = perf_counter()
    cy = cuda.CudaYee(sim.schedule(), g.fit.k0, g.fit.n0)
    torch.cuda.synchronize()
    setup = (perf_counter() - start) * 1e3
    gen = torch.Generator(device="cuda").manual_seed(45)
    t = torch.rand((1, 49, 8, 6, n, n), device="cuda", dtype=dtype, generator=gen) * 0.01
    t[:, :, :, :3] += 0.55
    sx, sy, sz, _, od = cuda.plane_inputs(t)
    st, buf = cy.new_state(1), cy.buffers(1)
    acc = sx.new_zeros((1, 3, 2, 2, n, n))

    def advance():
        for k in range(g.steps):
            cy.step(st, k, (sx, sy, sz), None, "x", acc, buf, OD=od)

    def clear():
        for v in st.values():
            v.zero_()
        acc.zero_()

    clear()
    advance()
    baseline = acc.clone()
    info = {
        name: {
            k: int(v)
            for k, v in cy.k[name].attributes.items()
            if k in ("num_regs", "local_size_bytes", "shared_size_bytes")
        }
        for name in ("fe1", "fe2", "f3", "f4")
    }
    rows = []
    for block in ((16, 8, 1), (32, 1, 8), (32, 2, 4), (32, 4, 2), (64, 2, 2)):
        cy.block = block
        graph = capture(advance)
        clear()
        graph.replay()
        torch.testing.assert_close(acc, baseline)
        t_ms = timer(graph.replay, reset=clear)
        rows.append(dict(block=block, ms=t_ms, ns_per_cell_step=t_ms * 1e6 / (n * n * g.nz * g.steps)))
    caps = []
    if dtype == torch.float32:
        # Vary FE2 alone, keeping the grid, all other kernels and block fixed.
        # Prepare each variant before interleaving runs to reduce clock bias.
        from torchfdtd.hodge._kernels import _module

        cy.block = cuda.BLOCK
        graphs, samples = [], []
        for cap in (40, 48, 56, 64, None):
            cy.k["fe2"] = _module(dtype, cap, open_cpml=cy.open_cpml).get_function("fe2")
            graph = capture(advance)
            clear()
            graph.replay()
            torch.testing.assert_close(acc, baseline)
            graphs.append(graph)
            samples.append([])
            attr = cy.k["fe2"].attributes
            caps.append(
                dict(cap=cap, registers=int(attr["num_regs"]), local_bytes=int(attr["local_size_bytes"]))
            )
        for j in range(7):
            for k in range(len(graphs)):
                i = (k + j) % len(graphs)
                samples[i].append(timer(graphs[i].replay, repeat=1, reset=clear))
        for values, row in zip(samples, caps):
            row.update(ms=median(values), ns_per_cell_step=median(values) * 1e6 / (n * n * g.nz * g.steps))
    # Live, checkpointable fields and temporary curls, excluding materials/DFT.
    size = sum(v.nbytes for v in st.values()) + sum(v.nbytes for v in buf["g"])
    return dict(dtype=str(dtype), setup_ms=setup, kernels=info, blocks=rows, fe2_sweep=caps, live_bytes=size)


def stability(dtype, steps):
    # No absorbing layers or forcing. A full-spectrum, admissible initial state.
    g = HodgeGrid((16, 16, 24), 0.06, 100, 5, 18, (0.55,), 0)
    wave = torch.zeros(g.steps, dtype=dtype, device="cuda")
    sim = DifferentiableSimulation(g, operator="hodge", wave=wave, engine="cuda")
    cy = cuda.CudaYee(sim.schedule(), g.fit.k0, g.fit.n0)
    gen = torch.Generator(device="cuda").manual_seed(102)
    t = torch.rand((1, 25, 8, 6, 16, 16), device="cuda", dtype=dtype, generator=gen) * 0.02
    t[:, :, :, :3] += 0.6
    sx, sy, sz, _, od = cuda.plane_inputs(t)
    st, buf = cy.new_state(1), cy.buffers(1)
    fields = [st[k] for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
    acc = sx.new_zeros((1, 1, 2, 2, 16, 16))

    def step100():
        for k in range(100):
            cy.step(st, k, (sx, sy, sz), None, "x", acc, buf, OD=od)

    graph = capture(step100)
    for v in fields:
        v.normal_(generator=gen)
    for v in fields[:2]:
        v[:, [0, -1]] = 0

    def norm():
        return sum(x.double().square().sum() for x in fields).sqrt()

    values = [norm()]
    for _ in range(steps // 100):
        graph.replay()
        values.append(norm())
    relative = torch.stack(values) / values[0]
    if not relative.isfinite().all() or relative.max() >= 2:
        raise RuntimeError("Unexpected lossless field growth")
    return dict(
        dtype=str(dtype), steps=steps, sample_stride=100, peak=float(relative.max()), end=float(relative[-1])
    )


def calibration():
    # Device-to-device read+write throughput and CPU enqueue of a minimal kernel.
    cp = cuda.prepare_cuda_kernels()
    nop = cp.RawKernel('extern "C" __global__ void nop() {}', "nop")
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    nop((1,), (1,), (), stream=stream)
    torch.cuda.synchronize()
    launch = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(1000):
            nop((1,), (1,), (), stream=stream)
        launch.append((perf_counter() - start) * 1e3)
        torch.cuda.synchronize()
    a = torch.zeros(64 * 1024**2, device="cuda")
    b = torch.empty_like(a)
    b.copy_(a)
    ms = timer(lambda: b.copy_(a))
    return dict(nop_enqueue_us=median(launch), copy_read_write_GBs=2 * a.nbytes / (ms * 1e6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument(
        "--fp32-widths", type=int, nargs="*", default=[], help="Additional transverse widths for tuning"
    )
    args = parser.parse_args()
    if args.steps % 100 or args.steps < 100 or min([args.width, *args.fp32_widths]) < 4:
        parser.error("Choose a positive multiple of 100 steps and width >= 4")
    if not torch.cuda.is_available():
        parser.error("CUDA and CuPy required")
    data = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        calibration=calibration(),
        shape=[args.width, args.width, 48],
        steps_per_replay=32,
        median_samples=7,
        sweep=[],
        stability=[],
    )
    for dtype in (torch.float32, torch.float64):
        data["sweep"].append(sweep(args.width, dtype))
        data["stability"].append(stability(dtype, args.steps))
    data["additional_fp32"] = [dict(width=n, **sweep(n, torch.float32)) for n in args.fp32_widths]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
