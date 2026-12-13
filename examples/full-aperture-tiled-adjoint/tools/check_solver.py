"""Compare recorded CPML fields and gradients before and after the example hooks.

Run in a dedicated process. The example installs process-wide CUDA and trace hooks.
"""

import argparse
from pathlib import Path
import sys

import torch

from torchfdtd import (DifferentiableSimulation, FieldMonitor, Project, Region,
                       ReversibleCPMLOptions, Source)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import b200_kernels
import fa_keep_trace
import fast_spec_patch


def solve(project, device, *, host_trace=False):
    options = ReversibleCPMLOptions(trace_storage="cpu" if host_trace else "device",
                                    trace_transfers="async" if host_trace else "sync", trace_chunk_steps=7)
    options = b200_kernels.solver_options(options)
    model = DifferentiableSimulation(project, options, gradient="reverse", observation="plane",
                                     quadrature_counts={"xy": (3, 4)})
    f = [299792458 / .55e-6]
    plan = model.plan(f, device=device, material_components=3, block_size=8)
    fixed = torch.full((*project.region.shape, 3), 1.4, device=device, dtype=torch.float32)
    design = torch.linspace(1.6, 2., 8*8*6*3, device=device, dtype=fixed.dtype).view(8, 8, 6, 3)
    design.requires_grad_()
    epsilon = fixed.clone()
    epsilon[:, :, 9:15] = design

    def plane():
        return model(epsilon, f, fixed_epsilon=fixed, block_size=8)["xy"]

    with torch.no_grad():
        forward = plane()
    recorded = plane()
    torch.testing.assert_close(recorded.fields, forward.fields, rtol=0., atol=0.)
    loss = (recorded.fields / project.region.time_step).abs().square().mean()
    gradient, = torch.autograd.grad(loss, design)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0

    report = recorded.report
    eligible = device == "cuda" and not project.region.complex_fields
    for role in ("forward", "adjoint"):
        requested = getattr(options, role + "_kernel")
        assert report[role + "_kernel_requested"] == requested
        used = report[role + "_kernel_used"]
        assert used == (requested if eligible else "split"), report["fallback_reason"]
        assert (plan["fused_" + role + "_buffer_bytes"] > 0) == (used != "split")
        if requested != used:
            assert report["fallback_reason"][role]
    assert forward.report["forward_kernel_used"] == report["forward_kernel_used"]
    if report["forward_kernel_used"] == "fused_eh":
        layout = "gather" if b200_kernels.CFG["fused_eh"] == "naive" else "marching"
        assert report["forward_kernel_variant"] == forward.report["forward_kernel_variant"] == layout
    if eligible and options.block_size is not None:
        labels = []
        if report.get("forward_kernel_variant") == "gather":
            labels.append("forward_fused_eh_gather")
        if report["adjoint_kernel_used"] == "one_pass":
            labels.append("adjoint_one_pass")
        for label in labels:
            launch = report["cuda_launches"][label]
            assert launch["requested"] == options.block_size
            if isinstance(options.block_size, int):
                assert launch["block_size"] == options.block_size
    return recorded.fields.detach(), gradient, tuple(model.interior_z), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--all-kernels", action="store_true",
                        help="Check split, marching, gather and one-pass modes plus Bloch fallback.")
    args = parser.parse_args()
    device = args.device
    periodic = {a+"_"+s: {"kind": "periodic"} for a in "xy" for s in ("min", "max")}
    project = Project(
        region=Region(dimension="3d", size=(.4, .4, 1.2), mesh=.05, pml_cells=3, steps=48,
                      boundaries=periodic, material_sampling="yee", precision="float32", backend=device),
        sources=[Source(kind="plane", normal="z", center=(0., 0., -.3), size=(.4, .4, 0.),
                        component="Ex", wavelength=.55, pulse="continuous")],
        monitors=[FieldMonitor(id="xy", normal="z", center=(0., 0., .25), size=(.3, .3, 0.))],
    )
    reference = solve(project, device)
    if args.all_kernels:
        bloch = project.model_copy(deep=True)
        for face in bloch.region.boundaries.pair(0):
            face.kind = "bloch"
        bloch.region.bloch_phase = (.17, 0., 0.)
        bloch_reference = solve(bloch, device)
    pillar = torch.zeros(project.region.shape[2], dtype=torch.bool)
    pillar[9:15] = True
    fast_spec_patch.enable()
    b200_kernels.enable({"pil": pillar}, interval="pil", fast_obs=True, autotune=False)
    fa_keep_trace.install()

    def compare(scene, baseline, host):
        fields, gradient, full, _ = baseline
        actual, grad, restricted, report = solve(scene, device, host_trace=host)
        assert restricted == (9, 14) and full != restricted
        torch.testing.assert_close(actual, fields, rtol=0., atol=0.)
        error = (grad-gradient).norm() / gradient.norm()
        assert error < 1e-4, float(error)
        if host:
            assert fa_keep_trace.POOL.count > 0
        print(dict(device=device, pinned_trace=host, interval=restricted, gradient_relative_l2=float(error),
                   forward=report["forward_kernel_used"], variant=report.get("forward_kernel_variant"),
                   adjoint=report["adjoint_kernel_used"], fallback=report["fallback_reason"]), flush=True)

    if args.all_kernels:
        for forward in (False, "march", "naive"):
            for adjoint in (False, True):
                b200_kernels.configure(fused_eh=forward, fused_adj=adjoint)
                for host in ([False, True] if device == "cuda" else [False]):
                    compare(project, reference, host)
        # A nonzero Bloch phase makes both real-only kernels ineligible.
        compare(bloch, bloch_reference, False)
    else:
        for host in ([False, True] if device == "cuda" else [False]):
            compare(project, reference, host)


if __name__ == "__main__":
    main()
