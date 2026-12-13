"""Compare a small recorded tile with and without the full-aperture solver hooks.

Run in its own process. The example installs process-wide kernel and archive hooks.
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
    model = DifferentiableSimulation(project, options, gradient="reverse", observation="plane",
                                     quadrature_counts={"xy": (3, 4)})
    f = [299792458 / .55e-6]
    model.plan(f, device=device, material_components=3, block_size=8)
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
    return recorded.fields.detach(), gradient, tuple(model.interior_z)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    device = parser.parse_args().device
    periodic = {a+"_"+s: {"kind": "periodic"} for a in "xy" for s in ("min", "max")}
    project = Project(
        region=Region(dimension="3d", size=(.4, .4, 1.2), mesh=.05, pml_cells=3, steps=48,
                      boundaries=periodic, material_sampling="yee", precision="float32", backend=device),
        sources=[Source(kind="plane", normal="z", center=(0., 0., -.3), size=(.4, .4, 0.),
                        component="Ex", wavelength=.55, pulse="continuous")],
        monitors=[FieldMonitor(id="xy", normal="z", center=(0., 0., .25), size=(.3, .3, 0.))],
    )
    fields, gradient, full = solve(project, device)
    pillar = torch.zeros(project.region.shape[2], dtype=torch.bool)
    pillar[9:15] = True
    fast_spec_patch.enable()
    b200_kernels.enable({"pil": pillar}, interval="pil", fast_obs=True, autotune=False)
    fa_keep_trace.install()
    for host in ([False, True] if device == "cuda" else [False]):
        actual, grad, restricted = solve(project, device, host_trace=host)
        assert restricted == (9, 14) and full != restricted
        torch.testing.assert_close(actual, fields, rtol=0., atol=0.)
        error = (grad-gradient).norm() / gradient.norm()
        assert error < 1e-4, float(error)
        if host:
            assert fa_keep_trace.POOL.count > 0
        print(dict(device=device, pinned_trace=host, interval=restricted, gradient_relative_l2=float(error)))


if __name__ == "__main__":
    main()
