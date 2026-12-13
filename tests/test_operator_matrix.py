"""FP64 operator / dispersion / execution / derivative contract.

Every cell has a positive oracle or a specific refusal. CUDA cells add an
independent CPU comparison. No backend falls back to a different method.
"""

from functools import lru_cache
from itertools import product

import pytest
import torch

from examples.hodge import project
from torchfdtd import DifferentiableSimulation, Material, Simulation, Structure
from torchfdtd.capabilities import fp64_adjoint_solver
from torchfdtd.hodge import CUDAOptions, Lorentz, Metric

OPERATORS = ("yee", "corrected", "hodge")
DISPERSION = ("none", "ade", "lorentz")
EXECUTION = ("resident", "streamed", "tiled")
GRADIENTS = ("checkpoint", "reverse", "graph")
MATRIX = tuple(product(OPERATORS, DISPERSION, EXECUTION, GRADIENTS))

# The literal allow-list is independent of the implementation selector.
CHECKPOINTS = {
    ("yee", "none", "resident"), ("yee", "ade", "resident"),
    ("yee", "none", "streamed"), ("yee", "ade", "streamed"),
    ("yee", "none", "tiled"), ("corrected", "none", "resident"),
    ("hodge", "none", "resident"), ("hodge", "lorentz", "resident"),
}
CUDA_RECORDS = {
    ("yee", "none", "resident"), ("corrected", "none", "resident"), ("hodge", "none", "resident"),
    ("hodge", "lorentz", "resident"),
}


def refusal(op, dispersion, execution, gradient, device):
    route = (op, dispersion, execution)
    if gradient == "checkpoint" and route in CHECKPOINTS:
        return None
    if gradient != "checkpoint" and device == "cuda" and route in CUDA_RECORDS:
        return None
    if dispersion == "lorentz" and op != "hodge":
        return "Spatial Lorentz weights"
    if execution != "resident" and op != "yee":
        return "Nonlocal derivatives require resident"
    if execution == "tiled" and dispersion != "none":
        return "Tiled gradients require nondispersive"
    if execution != "resident":
        return "use checkpoints"
    if op != "yee" and dispersion == "ade":
        return "Project ADE derivatives"
    if dispersion == "ade":
        return "Recorded project ADE gradients currently require FP32"
    return "require CUDA"


def _sheet(device):
    p = project(device)
    r, src, mon = p.region, p.sources[0], p.monitors[0]
    r.precision, r.steps, r.pml_cells = "float64", 48, 3
    r.cuda_kernel = "fused" if device == "cuda" else "torch"
    r.size = (.36, .36, 1.44)
    src.center, mon.center = (0., 0., -.36), (0., 0., .36)
    src.size = mon.size = (.36, .36, 0.)
    src.pulse, src.time_definition, src.wavelength = "gaussian", "standard", .55
    src.pulse_length, src.pulse_offset = .45e-15, .65e-15
    return p


def _inputs(op, dispersion, x):
    # All design support lies strictly inside the recorded interval.
    # A uniform transverse sheet makes staggered and interpolated samples agree.
    z = torch.arange(25, device=x.device)
    slab = ((z >= 10) & (z < 14)).to(x.dtype)[None, :, None, None].expand(1, 25, 6, 6)
    edges = slab, slab, slab[:, :-1]
    eps = tuple(1 + (.85 + .21*x[0])*m for m in edges)
    if op in ("yee", "corrected"):
        return dict(epsilon=eps)
    pairs = x.new_zeros((1, 25, 12, 6, 6))
    pairs[:, :, :4] = .003*(1 + x[1])*slab[:, :, None]
    data = dict(metric=Metric(1.5, scales=tuple(v.rsqrt() for v in eps), pairs=pairs))
    if dispersion == "lorentz":
        weights = tuple(.2*(1 + x[2])*m for m in edges)
        data["poles"] = Lorentz(((.14, .38),), weights, (.001, -.02, .001, .003, .004, .006))
    return data


def _loss(y):
    return y.abs().square().mean() + .37*y.real.mean() + .13*y.imag.mean()


@torch.no_grad()
def _resident_dft(op, dispersion, x, *, fused_ade=False):
    """Reference through the xyz project engine, including interpolation and SI DFT."""
    p = _sheet(x.device.type)
    if op in ("yee", "corrected"):
        p.region.material_sampling = "cell"
        p.structures = [Structure(kind="rectangle", size=(.36, .36, .24), material="layer")]
        p.materials = [Material(name="layer", index=float((1.85 + .21*x[0]).sqrt()))]
        data = {}
    else:
        data = _inputs(op, dispersion, x)
    result = Simulation(p, operator=op, **data).run(fused_ade=fused_ade)
    assert result.summary.get("fused_ade", False) == fused_ade
    plane = result.frequency_fields[0]
    return torch.from_numpy(plane["fields"]).reshape(3, 6, 6, 2).permute(0, 3, 2, 1)[None] * 1e15


@lru_cache(maxsize=None)
def _reference(op, dispersion):
    x = torch.zeros(1 + int(op == "hodge") + int(dispersion == "lorentz"), dtype=torch.double)
    d = torch.eye(len(x), dtype=x.dtype)
    step = 2e-5

    def loss(v):
        return _loss(_resident_dft(op, dispersion, v))

    fd = torch.stack([(loss(x+step*v)-loss(x-step*v))/(2*step) for v in d])
    assert fd.abs().min() > 1e-9
    return _resident_dft(op, dispersion, x), fd


def _planes(op, dispersion, gradient, device):
    reference, fd = _reference(op, dispersion)
    opts = CUDAOptions() if gradient == "checkpoint" else CUDAOptions(
        reverse=(7, 17), graph=gradient == "graph")
    model = DifferentiableSimulation(_sheet(device), opts, operator=op, chunk=8,
                                     execution="resident", gradient=gradient, observation="staggered")
    # A graph must actually be captured and replayed, not just warmed up.
    for _ in range(3 if gradient == "graph" else 1):
        x = torch.zeros_like(fd, device=device, requires_grad=True)
        fields = model(**_inputs(op, dispersion, x))
        grad, = torch.autograd.grad(_loss(fields), x)
        torch.testing.assert_close(fields.cpu(), reference, rtol=2e-11, atol=1e-13)
        error = float(((grad.cpu()-fd)/fd).abs().max())
        assert error <= 1e-7, (error, grad, fd)
    if gradient == "graph":
        assert any(model._planes._cuda[1]._graphs.values())
    if device == "cuda":
        if dispersion == "lorentz":
            resident = _resident_dft(op, dispersion, x.detach(), fused_ade=True)
            torch.testing.assert_close(resident, reference, rtol=2e-11, atol=1e-13)
        cpu_model = DifferentiableSimulation(_sheet("cpu"), operator=op, chunk=8, observation="staggered")
        cpu_x = torch.zeros_like(fd, requires_grad=True)
        cpu_fields = cpu_model(**_inputs(op, dispersion, cpu_x))
        cpu_grad, = torch.autograd.grad(_loss(cpu_fields), cpu_x)
        torch.testing.assert_close(fields.cpu(), cpu_fields, rtol=2e-11, atol=1e-13)
        torch.testing.assert_close(grad.cpu(), cpu_grad, rtol=2e-10, atol=1e-13)
    return error


def _reject_public(op, dispersion, execution, gradient, device, reason):
    # The query sees every axis at once. The public API learns about a
    # Lorentz tensor at evaluation, after checking the schedule itself.
    if dispersion == "lorentz" and op != "hodge":
        if execution != "resident" and op != "yee":
            reason = "Nonlocal derivatives require resident"
        elif execution != "resident" and gradient != "checkpoint":
            reason = "use checkpoints"
        elif execution != "resident":
            reason = "Staggered planes require resident"
        elif device == "cpu" and gradient != "checkpoint":
            reason = "require CUDA"
        else:
            reason = "Lorentz inputs require"
    with pytest.raises(ValueError, match=reason):
        model = DifferentiableSimulation(_sheet(device), operator=op,
                                         execution=execution, gradient=gradient,
                                         observation="staggered", material="ade" if dispersion == "ade" else None)
        if dispersion == "lorentz":
            model(**_inputs("hodge", "lorentz", torch.zeros(3, dtype=torch.double, device=device)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("op,dispersion,execution,gradient", MATRIX)
def test_operator_matrix(op, dispersion, execution, gradient, device, request):
    args = op, dispersion, execution, gradient, device
    reason = refusal(*args)
    if reason:
        with pytest.raises(ValueError, match=reason):
            fp64_adjoint_solver(*args)
        _reject_public(*args, reason)
        request.node.user_properties.append(("refusal", reason))
        return
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    assert fp64_adjoint_solver(*args) is DifferentiableSimulation
    if op == "yee" and gradient == "checkpoint":
        from operator_matrix_yee import check_yee
        error = check_yee(execution, dispersion, gradient, device)
    else:
        error = _planes(op, dispersion, gradient, device)
    assert error <= 1e-7
    request.node.user_properties.append(("directional_error", error))
