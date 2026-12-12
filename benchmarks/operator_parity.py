"""Compare CUDA plane responses and individual material VJPs across revisions.

Run this file by absolute path with PYTHONPATH set to the checkout under
test. Use --save on the baseline, then --compare with the resulting NPZ on
the candidate. Keep the same GPU, driver, PyTorch and CuPy in both runs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import CUDAOptions, HodgeGrid, Lorentz, Metric


def experiment(shape, steps, depth, seed, dtype, *, batch=2, profile="symmetric", schedule="checkpoint",
               planes=None):
    nx, ny, nz = shape
    source, monitor = planes or (5, nz - 6)
    g = HodgeGrid(shape, .06, steps, source, monitor, (.53, .68), pml=depth, pml_profile=profile)
    rng = np.random.RandomState(seed)

    def sample(size, scale, offset=0.):
        return torch.from_numpy(rng.random_sample(size)*scale + offset).to(device="cuda", dtype=dtype)

    wave = sample((steps,), 1., -.5)
    scales = tuple(sample(s, .18, .62).requires_grad_() for s in g.edge_shapes(batch))
    pairs = sample((batch, nz+1, 12, ny, nx), .04, -.02)
    weights = tuple(sample(s, .25, .03) for s in g.edge_shapes(batch))
    options = None
    if schedule != "checkpoint":
        # Keep the entire pole support inside the recorded interval.
        for v in (pairs, *weights):
            v[:, :10] = v[:, nz-10:] = 0
        options = CUDAOptions(reverse=(7, nz-7), trace="cpu" if schedule == "segments" else "device",
                              segments=3 if schedule == "segments" else 1, graph=schedule == "graph")
    poles = Lorentz(((.12, .3), (.18, .8)), tuple(w.requires_grad_() for w in weights),
                    (.001, -.02, .001, .003, .004, .006))
    metric = Metric(1.7, scales=scales, pairs=pairs.requires_grad_())
    model = DifferentiableSimulation(g, operator="hodge", wave=wave, polarization="y", chunk=8, engine="cuda")
    for iteration in range(3 if schedule == "graph" else 1):
        response = model(metric=metric, poles=poles, cuda=options)
        if iteration == 0:
            cotangent = torch.complex(sample(response.shape, 1., -.5), sample(response.shape, 1., -.5))
        gradients = torch.autograd.grad(response, (*scales, pairs, *weights), cotangent)
    if schedule == "graph" and not any(model._planes._cuda[1]._graphs.values()):
        raise RuntimeError("CUDA graph was not captured")
    if options is not None:
        gradients = tuple(v[:, 9:nz-9] for v in gradients)
    names = ("field", "Sx", "Sy", "Sz", "O", "Wx", "Wy", "Wz")
    return {k: v.detach().cpu().numpy() for k, v in zip(names, (response, *gradients), strict=True)}


def experiments():
    yield "original", experiment((4, 3, 12), 37, 2, 1718, torch.float64, batch=1, planes=(3, 8))
    for dtype, suffix in ((torch.float64, "64"), (torch.float32, "32")):
        yield "ragged"+suffix, experiment((13, 9, 17), 41, 3, 12, dtype)
        yield "project"+suffix, experiment((9, 7, 23), 47, 4, 420, dtype, profile="default")
        yield "pec"+suffix, experiment((9, 11, 19), 51, 0, 260, dtype, batch=1)
        for mode in ("checkpoint", "segments", "graph"):
            yield mode+suffix, experiment((7, 6, 26), 43, 3, 2212, dtype, schedule=mode)


def compare(actual, reference):
    if actual.keys() != set(reference.files):
        raise ValueError("Revision outputs have different cases")
    report = {}
    for key, value in actual.items():
        baseline = reference[key]
        if value.shape != baseline.shape or value.dtype != baseline.dtype:
            raise ValueError(f"Output layout changed for {key}")
        kind = np.complex128 if np.iscomplexobj(value) else np.float64
        a, b = value.astype(kind), baseline.astype(kind)
        scale = float(np.linalg.norm(b.ravel()))
        error = float(np.linalg.norm((a-b).ravel()))
        if not np.isfinite(error) or not np.isfinite(scale) or scale == 0:
            raise ValueError(f"Invalid reference or result for {key}")
        double = value.dtype in (np.float64, np.complex128)
        response = key.endswith("__field")
        rtol = 1e-13 if double else (5e-6 if response else 3e-6)
        atol = 0. if double or response else 4e-10
        report[key] = dict(precision="FP64" if double else "FP32", relative_l2=error/scale,
                           absolute_l2=error, reference_norm=scale, passed=error <= rtol*scale + atol)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", type=Path)
    mode.add_argument("--compare", type=Path)
    parser.add_argument("--output", type=Path, help="Write JSON differences when comparing")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if args.save and args.output:
        parser.error("--output requires --compare")
    arrays = {f"{name}__{key}": v for name, values in experiments() for key, v in values.items()}
    if args.save:
        with args.save.open("wb") as f:
            np.savez(f, **arrays)
        return
    with np.load(args.compare, allow_pickle=False) as ref:
        report = compare(arrays, ref)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for precision in ("FP64", "FP32"):
        entries = {k: v for k, v in report.items() if v["precision"] == precision}
        worst = max(entries, key=lambda k: entries[k]["relative_l2"])
        print(precision, len(entries), "arrays, worst", worst, entries[worst]["relative_l2"])
    failed = [key for key, row in report.items() if not row["passed"]]
    if failed:
        raise SystemExit(f"Outside tolerance for {failed}")


if __name__ == "__main__":
    main()
