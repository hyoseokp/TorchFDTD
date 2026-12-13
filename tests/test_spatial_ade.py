"""Spatial Lorentz weights on the resident project ADE and plane adjoint paths."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest
import torch

from torchfdtd import DifferentiableSimulation, Monitor, Simulation, cuda_kernels
from torchfdtd.cuda_material import FusedMaterial
from torchfdtd.hodge.stencils import stencil
from torchfdtd.materials import MaterialADE
from torchfdtd.run_control import StateDiagnostics
from test_hodge_cuda import poles
from test_operator_matrix import _inputs, _loss, _sheet
from test_resident_hodge import CUDA, material


def _project(wall, device):
    p = _sheet(device)
    for face in p.region.boundaries.pair(2):
        face.kind = wall
    p.region.steps = 56
    return p


def _layered(weight):
    # Use the matrix's off-diagonal slab with a z-varying, transversely
    # uniform pole profile. Raw staggered and interpolated Ex/Ey then agree.
    data = _inputs("hodge", "none", weight.new_zeros(2))
    weights = []
    for edge in data["metric"].scales:
        profile = torch.linspace(.6, 1., edge.shape[1], dtype=weight.dtype, device=weight.device)
        weights.append(weight * profile[None, :, None, None].expand_as(edge))
    data["poles"] = poles(tuple(weights))
    return data


def _report(sim, result, fused):
    summary = result.summary
    assert summary["material_update"] == "lossless staggered Lorentz"
    assert summary["dispersive_samples"] == 3 * np.prod(sim.project.region.shape) * len(sim.poles.coefficients)
    assert summary.get("fused_ade", False) == fused
    if fused:
        assert summary["backend"] == "cuda" and summary["cuda_kernel"] == "fused"


def _tensor(wall, value, device):
    model = DifferentiableSimulation(_project(wall, device), operator="hodge", chunk=8)
    weight = torch.tensor(value, dtype=torch.double, device=device, requires_grad=True)
    fields = model(**_layered(weight))
    grad, = torch.autograd.grad(_loss(fields), weight)
    return fields.detach().cpu(), grad.cpu()


@lru_cache(maxsize=None)
def _reference(wall, value):
    return _tensor(wall, value, "cpu")


@pytest.mark.parametrize("wall", ["pec", "pml"])
@pytest.mark.parametrize("value", [0., .16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_weight_gradient_against_resident_dft(wall, value, device):
    p = _project(wall, device)
    fused = device == "cuda"
    reference, expected = _reference(wall, value)

    def solve(x):
        weight = torch.tensor(x, dtype=torch.double, device=device)
        sim = Simulation(p, operator="hodge", **_layered(weight))
        result = sim.run(cuda_graph=False, fused_ade=fused)
        _report(sim, result, fused)
        # Project DFTs are in seconds. Tensor planes use femtoseconds and y,x order.
        fields = torch.from_numpy(result.frequency_fields[0]["fields"])
        return fields.reshape(3, 6, 6, 2).permute(0, 3, 2, 1)[None] * 1e15

    fields = solve(value)
    assert reference.norm() > .1
    assert (fields - reference).norm() / reference.norm() < 1e-13
    if fused:
        cuda_fields, actual = _tensor(wall, value, device)
        torch.testing.assert_close(cuda_fields, reference, rtol=2e-11, atol=1e-13)
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=1e-13)
    else:
        actual = expected
    h = 5e-6
    plus = _loss(solve(value + h))
    if value == 0:
        # Weights cannot be negative. Use the second-order right derivative.
        finite = (-3*_loss(fields) + 4*plus - _loss(solve(2*h))) / (2*h)
    else:
        finite = (plus - _loss(solve(value - h))) / (2*h)
    assert finite.abs() > 1e-4
    torch.testing.assert_close(actual, finite, rtol=1e-7, atol=0)


@pytest.fixture
def grids(monkeypatch):
    grids = []
    configure = cuda_kernels.configure_cuda_kernel

    def inspect(grid, choice, *, fused_ade):
        configure(grid, choice, fused_ade=fused_ade)
        state, = grid.material_states
        assert isinstance(state, MaterialADE) and state.post_source
        assert state is grid.constitutive.ade
        assert state.P.shape == state.Q.shape == (len(state.coefficients), *grid.E.shape)
        assert state.current.shape == grid.E.shape
        advance, = grid.after_source_ade
        if fused_ade:
            assert isinstance(advance.__self__, FusedMaterial) and advance.__self__.state is state
            # A mirror must not put the M drive back on the Torch path.
            if any(state.m):
                assert advance.__self__.wm is not None
        else:
            assert advance.__self__ is state
        assert grid.constitutive.kernel == ("fused_tile" if choice == "fused" else "torch")
        # Before the monitor is allocated, only CPML and the ADE own state.
        psi = [seg["psi"] for segments in grid.cpml.values() for seg in segments]
        if choice == "fused":
            assert all(tuple(s["psi"].shape) == (2, *s["shape"]) for segments in grid.cpml.values() for s in segments)
            assert grid.constitutive.cpml_extra_bytes == sum(t[1].numel() * t.element_size() for t in psi)
        expected = [*psi, state.P, state.Q, state.current]
        assert sorted(map(id, grid.memory_states)) == sorted(map(id, expected))
        grids.append(grid)

    monkeypatch.setattr(cuda_kernels, "configure_cuda_kernel", inspect)
    return grids


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("count", [1, 2])
def test_single_ade_bank_source_timing_and_diagnostics(device, count, grids):
    p = _project("pml", device)
    p.region.steps, p.region.snapshot_interval = 12, 1
    p.region.run_control.divergence_check = True
    p.region.run_control.check_interval = 4
    data = _layered(torch.tensor(.16, device=device, dtype=torch.double))
    bank = data["poles"]
    data["poles"] = replace(bank, coefficients=bank.coefficients[:count])
    sim = Simulation(p, operator="hodge", **data)
    first = []

    def progress(frame):
        if frame["step"] == 1:
            state, = grids[0].material_states
            assert not torch.as_tensor(state.P).count_nonzero()
            first.append(torch.as_tensor(state.Q).cpu().clone())

    fused = device == "cuda"
    result = sim.run(progress=progress, cuda_graph=False, fused_ade=fused)
    _report(sim, result, fused)
    grid, = grids
    state, = grid.material_states
    q, = first
    # The first curl is zero. The injected sheet must already drive every
    # pole, including the neighbouring planes reached by the M filter.
    (component, loc, samples, profile), = sim.plan.source_terms
    assert component == "Ex" and profile is None and samples[0] != 0
    weight = sim.poles.weights[0][:, :-1].cpu()
    sheet = torch.zeros_like(weight)
    sheet[:, loc[2]] = float(samples[0])
    drive = (weight * stencil(sheet, sim.poles.m, 0))[0].permute(2, 1, 0)
    for current, (strength, _) in zip(q, sim.poles.coefficients):
        torch.testing.assert_close(current[..., 0], grid.courant_number * strength * drive,
                                   rtol=2e-13, atol=1e-17)
    assert not q[..., 1:].count_nonzero()

    history = result.summary["diagnostics"]
    assert result.summary["diagnostic_backend"] == ("fused_cuda" if fused else "numpy")
    assert [d["step"] for d in history] == [4, 8, 12]
    e, h, inverse, pol, cur, total = map(torch.as_tensor, (
        grid.E, grid.H, grid.inverse_permittivity, state.P, state.Q, state.current))
    torch.testing.assert_close(total, cur.sum(0), rtol=1e-13, atol=1e-16)
    # Uniform cells have unit volume. Count P and Q exactly once, even
    # though the summed current is also retained for the next electric step.
    norm = (e.square()/inverse + h.square()).sum() + pol.square().sum() + cur.square().sum()
    assert history[-1]["state_norm"] == pytest.approx(float(norm), rel=2e-13, abs=0)
    diagnostics = StateDiagnostics(grid)
    total.reshape(-1)[0] = float("nan")
    with pytest.raises(FloatingPointError, match="Non-finite"):
        diagnostics.measure()
    # A new run on the same object cannot inherit the poisoned current.
    repeated = sim.run(cuda_graph=False, fused_ade=fused)
    np.testing.assert_array_equal(repeated.electric, result.electric)
    assert repeated.summary["diagnostics"] == history


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("wall,precision", [("pec", "float64"), ("pml", "float64"),
                                            ("antisymmetric", "float32"), ("antisymmetric", "float64")])
def test_fused_spatial_ade_repeated_graph_and_eager_runs(wall, precision, grids):
    def build(device):
        p = _project(wall, device)
        p.region.precision = precision
        p.region.run_control.divergence_check = True
        p.region.run_control.check_interval = 11
        p.monitors.append(Monitor(component="Ex", center=(.06, 0., -.24)))
        data = material(p.region, device)
        data["poles"] = poles(data["poles"].weights)
        return Simulation(p, operator="hodge", **data)

    cpu = build("cpu").run(cuda_graph=False)
    sim = build("cuda")
    unfused = sim.run(cuda_graph=False)
    _report(sim, unfused, False)
    eager = sim.run(cuda_graph=False, fused_ade=True)
    _report(sim, eager, True)
    assert not eager.summary["cuda_graph"] and eager.summary["cuda_graph_replays"] == 0
    tol = 3e-12 if precision == "float64" else 3e-5

    def arrays(result):
        diagnostics = np.array([[d["state_norm"], d["field_peak"]] for d in result.summary["diagnostics"]])
        return (result.electric, result.magnetic, result.signals, result.frames,
                result.frequency_fields[0]["fields"], diagnostics)

    for baseline in (cpu, unfused):
        for a, b in zip(arrays(eager), arrays(baseline)):
            scale = np.max(np.abs(b))
            assert scale > 0
            np.testing.assert_allclose(a, b, rtol=tol, atol=tol*scale)
    for _ in range(2):
        graph = sim.run(cuda_graph=True, cuda_graph_steps=4, fused_ade=True)
        _report(sim, graph, True)
        assert graph.summary["cuda_graph_replays"] > 0 and graph.summary["cuda_graph_steps"] == 4
        for a, b in zip(arrays(graph), arrays(eager)):
            np.testing.assert_array_equal(a, b)
