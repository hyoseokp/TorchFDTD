"""FP64 Yee checks for the operator matrix.

The legacy reversible and recorded-interface Yee solvers are FP32 only.
The FP64 cells here exercise actual checkpoint replay, including slab halos
and overlapping tile crops, against the native project forward solver.
"""
import torch

from torchfdtd import (AdjointOptions, DifferentiableSimulation,
                       Material, Simulation, StreamedAdjointOptions, Structure,
                       plan_tiles, run_tiled)
from torchfdtd.solver import voxelize
from test_differentiable import project
from test_tiled import small_row


def _tile_plan(p):
    plan = plan_tiles(p, 1.6, .4)
    assert len(plan.tiles) == 2
    return plan


def _case(execution, dispersion):
    if execution == 'tiled':
        p = small_row(count=3, half=(.1, .15), precision='float64', component='Ez')
        p.region.steps = 36
        p.sources[0].pulse = 'continuous'
        # Tiling is approximate. The reference must use the same cuts and
        # absorbers, with native field monitors instead of adjoint observers.
        reference = run_tiled(p, _tile_plan(p), backend='cpu').fields / p.region.time_step
        return p, (torch.from_numpy(voxelize(p)[0]),), reference

    p = project(steps=21)
    rates = ()
    if dispersion == 'ade':
        material = Material(name='matrix', model='lorentz', epsilon_inf=1.8,
                            resonance_rad_s=1.7e15, linewidth_rad_s=3e14, delta_epsilon=.8)
        p.materials.append(material)
        p.structures = [Structure(material=material.name, size=(10, 10, 10))]
        # Differentiate all three oscillator parameters in dimensionless units.
        (omega, strength, gamma), = material.oscillators
        rates = (torch.tensor([strength / 1e30, omega / 1e15, gamma / 1e15], dtype=torch.float64),)
    else:
        p.region.background_index = 1.3
    reference = Simulation(p, operator='yee').run(cuda_graph=False).signals
    return p, (torch.from_numpy(voxelize(p)[0]), *rates), torch.from_numpy(reference)


def _arguments(epsilon, rates=None):
    if rates is None:
        return dict(epsilon=epsilon)
    return dict(epsilon=epsilon, ade=(rates[:1] * 1e30, rates[1] * 1e15, rates[2] * 1e15))


def _check_device(execution, project, values, reference, device):
    p = project.model_copy(deep=True)
    p.region.backend = device
    p.region.cuda_kernel = 'fused' if device == 'cuda' else 'torch'
    if execution == 'streamed':
        options = StreamedAdjointOptions(device=device, slab_width=6, temporal_depth=4,
                                         checkpoints=2, local_checkpoints=1)
    else:
        options = AdjointOptions(checkpoints=2, backward_kernel=p.region.cuda_kernel)
    material = 'ade' if len(values) == 2 else None
    model = DifferentiableSimulation(p, options, operator='yee', execution=execution, material=material,
                                     gradient="checkpoint", tile_plan=_tile_plan(p) if execution == 'tiled' else None)

    def evaluate(epsilon, rates=None):
        if execution == 'tiled':
            result = model(epsilon, p.monitors[0].spectrum.custom_frequencies_hz)
            return result.fields / p.region.time_step, [tile.report for tile in result.tile_planes]
        result = model(**_arguments(epsilon, rates))
        return result.signals, [result.report]

    # A streamed solve keeps its full input and output tensors on the host.
    location = 'cpu' if execution == 'streamed' else device
    inputs = tuple(v.detach().to(location).requires_grad_() for v in values)
    output, reports = evaluate(*inputs)
    torch.testing.assert_close(output.detach().cpu(), reference, rtol=2e-11, atol=2e-13)
    gradients = torch.autograd.grad(output.abs().square().sum(), inputs)
    peak, replay = (('peak_block_checkpoints', 'replayed_blocks') if execution == 'streamed'
                    else ('peak_checkpoints', 'replayed_steps'))
    assert reports and all(r[peak] > 0 and r[replay] > 0 for r in reports)
    if device == 'cpu' and execution != 'tiled':
        # Full-time autograd checks each entry, including the separate ADE
        # strength, resonance and damping gradients in the mixed direction.
        oracle = DifferentiableSimulation(p, material=material)
        signals = oracle.reference(**_arguments(*inputs))
        expected = torch.autograd.grad(signals.abs().square().sum(), inputs)
        torch.testing.assert_close(gradients, expected, rtol=2e-10, atol=2e-12)

    # Keep vacuum cells fixed so both perturbations respect epsilon >= 1.
    rng = torch.Generator().manual_seed(307)
    directions = [(2 * torch.rand(v.shape, dtype=v.dtype, generator=rng) - 1).to(location) for v in values]
    directions[0].masked_fill_(inputs[0] == 1, 0)
    derivative = sum((g * d).sum() for g, d in zip(gradients, directions))
    with torch.no_grad():
        def loss(h):
            shifted = (v + h * d for v, d in zip(inputs, directions))
            return evaluate(*shifted)[0].abs().square().sum()

        h = 1e-5
        finite = (loss(h) - loss(-h)) / (2 * h)
    assert abs(float(finite)) > 1e-10
    error = float(((derivative - finite) / finite).abs())
    assert error <= 1e-7, (error, derivative, finite)
    return (output.detach().cpu(), *(g.cpu() for g in gradients)), error


def check_yee(execution, dispersion, gradient, device):
    """Compare FP64 output, directional derivative and every CPU/CUDA gradient."""
    assert gradient == 'checkpoint'
    case = _case(execution, dispersion)
    cpu, error = _check_device(execution, *case, 'cpu')
    if device == 'cuda':
        cuda, cuda_error = _check_device(execution, *case, 'cuda')
        torch.testing.assert_close(cuda, cpu, rtol=2e-10, atol=2e-12)
        error = max(error, cuda_error)
    return error
