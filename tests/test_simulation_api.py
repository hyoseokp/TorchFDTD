"""Input contracts at the two Cartesian entry points."""

from dataclasses import replace

import pytest
import torch

from torchfdtd import (
    AdjointOptions, DifferentiableSimulation, ReversibleCPMLOptions, ReversibleOptions, StreamedAdjointOptions,
)
from torchfdtd.hodge import CUDAOptions
from test_differentiable import project as points
from test_operator_matrix import _sheet, _inputs, _loss
from test_reversible import fixture as periodic
from test_reversible_cpml import fixture as recorded


pytestmark = pytest.mark.filterwarnings("error::DeprecationWarning")


@pytest.mark.parametrize("kw,reason", [
    (dict(execution="disk"), "execution"),
    (dict(observation="flux"), "observation"),
    (dict(gradient="autograd"), "gradient"),
    (dict(material="lorentz"), "material"),
    (dict(execution="tiled"), "tile_plan"),
    (dict(tile_plan=object(), execution="streamed"), "tile_plan"),
    (dict(tile_plan=object()), "TilePlan"),
    (dict(launch=object(), observation="point"), "launch"),
    (dict(launch=object(), observation="plane"), "ModalLaunch"),
    (dict(gradient="graph"), "staggered"),
    (dict(options=ReversibleOptions(), gradient="checkpoint"), "conflict"),
    (dict(options=AdjointOptions(), gradient="reverse"), "conflict"),
    (dict(options=ReversibleCPMLOptions(), execution="streamed"), "checkpoints"),
    (dict(options=StreamedAdjointOptions(device="cpu"), execution="resident"), "conflict"),
    (dict(execution="streamed", options=AdjointOptions()), "StreamedAdjointOptions"),
    (dict(execution="streamed", material="tensor_ade"), "Tensor ADE"),
    (dict(material="tensor", observation="plane"), "point or spectrum"),
    (dict(material="geometry", execution="resident"), "streamed"),
    (dict(material="density", execution="resident"), "streamed"),
    (dict(material="tensor", operator="hodge"), "edge epsilon"),
    (dict(cpml_material="tensor"), "full tensor"),
    (dict(material="tensor", cpml_background_epsilon=2., cpml_material="tensor"), "isotropic"),
    (dict(material="ade", decomposition=object()), "decomposition"),
    (dict(cpml_background_epsilon=1.), "resident dielectric tensor"),
    (dict(quadrature_counts={}), "quadrature_counts"),
    (dict(cancel=object()), "cancel"),
    (dict(observation="plane", decomposition=object(), material="ade"), "decomposition"),
    (dict(observation="staggered", options=AdjointOptions()), "CUDAOptions"),
    (dict(observation="point", options=CUDAOptions()), "staggered"),
    (dict(observation="staggered", options=CUDAOptions(reverse="auto"), gradient="checkpoint"), "conflict"),
])
def test_incompatible_choices_fail_before_stepping(kw, reason):
    with pytest.raises((TypeError, ValueError), match=reason):
        DifferentiableSimulation(points(), **kw)


def test_point_inputs_are_not_ignored():
    p = points(steps=12)
    model = DifferentiableSimulation(p)
    e = torch.full(p.region.shape, 1.3, dtype=torch.double, requires_grad=True)
    f = e.new_tensor([1.e13])
    for kw, reason in [
        (dict(ade=(1., 2., 3.)), "ade"),
        (dict(blend="linear"), "tiled"),
        (dict(fixed_epsilon=e), "recorded"),
        (dict(cuda=CUDAOptions()), "staggered"),
        (dict(frequency_hz=f), "spectrum"),
        (dict(block_size=4), "spectrum"),
    ]:
        with pytest.raises(ValueError, match=reason):
            model(e, **kw)
    with pytest.raises(ValueError, match="fixed"):
        model.spectrum(e, f.requires_grad_())
    with pytest.raises(ValueError, match="fixed"):
        model.spectrum(e, f.detach(), window=torch.ones(12, requires_grad=True))
    with pytest.raises(ValueError, match="ade"):
        model.spectrum(e, f.detach(), ade=(1., 2., 3.))
    output = model(e)
    assert output.signals.requires_grad
    assert not model(e.detach()).signals.requires_grad
    assert model.plan_hash == DifferentiableSimulation(p, execution="resident", gradient="checkpoint").plan_hash


def test_explicit_ade_requires_all_three_parameters():
    model = DifferentiableSimulation(points(steps=12), material="ade")
    e = torch.ones(model.project.region.shape, dtype=torch.double)
    for wrong in (None, 1., (2.,), (2., 1.), (2., 1., 1., 1.)):
        with pytest.raises(ValueError, match="strength, omega0, gamma"):
            model(e, ade=wrong)
    with pytest.raises(ValueError, match="waveforms"):
        model(e, ade=(1., 1., 0.), waveforms=e)


def test_auto_reverse_binds_the_correct_exterior():
    p, e = periodic(15)
    model = DifferentiableSimulation(p, gradient="reverse")
    assert isinstance(model.options, ReversibleOptions) and not isinstance(model.options, ReversibleCPMLOptions)
    output = model(e.requires_grad_()).signals
    assert torch.autograd.grad(output.square().sum(), e)[0].abs().max() > 0
    p, e, background = recorded(16)
    model = DifferentiableSimulation(p, gradient="reverse")
    assert isinstance(model.options, ReversibleCPMLOptions)
    with pytest.raises(ValueError, match="fixed_epsilon"):
        model(e)
    with pytest.raises(ValueError, match="must not require gradients"):
        model(e, fixed_epsilon=background.requires_grad_())
    signals = model(e.requires_grad_(), fixed_epsilon=background.detach()).signals
    assert torch.autograd.grad(signals.square().sum(), e)[0].abs().max() > 0


def test_plane_observations_are_not_interchangeable():
    p = _sheet("cpu")
    raw = DifferentiableSimulation(p, observation="staggered")
    edges = _inputs("yee", "none", torch.zeros(1, dtype=torch.double))["epsilon"]
    assert raw(edges).shape == (1, 3, 2, 6, 6)
    with pytest.raises(ValueError, match="frequency_hz"):
        raw(edges, [1.e13])
    with pytest.raises(ValueError, match="wave"):
        raw(edges, waveforms=torch.zeros(48, 1))
    with pytest.raises(ValueError, match="wavelengths"):
        raw.spectrum(edges, [1.e13])
    with pytest.raises(ValueError, match="once"):
        DifferentiableSimulation(p, CUDAOptions())(edges, cuda=CUDAOptions())
    with pytest.raises(ValueError, match="conflict"):
        DifferentiableSimulation(p, observation="staggered", gradient="checkpoint")(
            edges, cuda=CUDAOptions(reverse="auto")
        )


def test_endpoint_options_must_describe_the_faces():
    nodes = (tuple(range(10)),)*3
    kw = dict(dt_seconds=1e-16, sources=[], observations=[])
    closed = (("pec", "pmc"),)*3
    with pytest.raises(ValueError, match="PML face"):
        DifferentiableSimulation.endpoints(nodes, closed, pml_cells=3, background_epsilon=1., **kw)
    with pytest.raises(ValueError, match="background_epsilon"):
        DifferentiableSimulation.endpoints(nodes, (("pml", "pec"),)*3, pml_cells=3, **kw)


@pytest.mark.cuda
@pytest.mark.parametrize("operator", ["yee", "corrected", "hodge"])
@pytest.mark.parametrize("mode", ["reverse", "graph"])
def test_named_staggered_schedules_without_options(operator, mode):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    p = _sheet("cuda")
    model = DifferentiableSimulation(p, operator=operator, observation="staggered", gradient=mode)
    opts = CUDAOptions(reverse="auto", graph=mode == "graph")
    reference = DifferentiableSimulation(p, opts, operator=operator)
    for _ in range(3 if mode == "graph" else 1):
        x = torch.zeros(3, dtype=torch.double, device="cuda", requires_grad=True)
        data = _inputs(operator, "lorentz" if operator == "hodge" else "none", x)
        a, b = model(**data), reference(**data)
        torch.testing.assert_close(a, b, rtol=1e-13, atol=0)
        ga, = torch.autograd.grad(_loss(a), x, retain_graph=True)
        gb, = torch.autograd.grad(_loss(b), x)
        torch.testing.assert_close(ga, gb, rtol=1e-13, atol=0)
    if mode == "graph":
        assert any(model._planes._cuda[1]._graphs.values())
    with pytest.raises(ValueError, match="conflict"):
        model(**data, cuda=replace(opts, graph=not opts.graph))


@pytest.mark.parametrize("kind,streamed", [("tensor", False), ("tensor", True), ("ade", True), ("ade", False)])
def test_cached_material_models_reject_live_project_changes(kind, streamed):
    from test_simulation_material_migration import _point_inputs, _options, scale

    p, inputs, collar = _point_inputs(kind, streamed, "cpu")
    model = DifferentiableSimulation(p, _options(streamed, "cpu"), material=kind, **collar)
    epsilon, *ade = scale(inputs) if kind == "ade" else inputs
    args = dict(ade=tuple(ade) or None)
    assert model.plan_hash
    model.project.sources[0].amplitude *= 2.
    with pytest.raises(ValueError, match="changed"):
        model(epsilon, **args)
    with pytest.raises(ValueError, match="changed"):
        model.spectrum(epsilon, [1.e14], **args)
    if not streamed:
        with pytest.raises(ValueError, match="changed"):
            model.reference(epsilon, **args)


def test_fixed_tiles_reject_a_different_global_signature():
    from torchfdtd import plan_tiles
    from test_tiled import small_row

    p = small_row(count=3, half=(.1, .15), precision="float64", component="Ez")
    plan = plan_tiles(p, 1.6, .4)
    model = DifferentiableSimulation(p, tile_plan=plan)
    assert model.plan is plan
    model.project.sources[0].amplitude *= 2.
    with pytest.raises(ValueError, match="changed"):
        model(torch.ones(p.region.shape, dtype=torch.double), [1.e14])


def test_auto_backend_uses_host_streaming_when_cuda_is_absent(monkeypatch):
    p = points(steps=11)
    p.region.backend = "auto"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = DifferentiableSimulation(p, execution="streamed")
    assert model.options.device == "cpu"
    assert model.execution == "streamed"
    e = torch.ones(p.region.shape, dtype=torch.double)
    a, b = model(e), DifferentiableSimulation(p)(e)
    torch.testing.assert_close(a.signals, b.signals, rtol=1e-13, atol=0)
    # An explicit device policy still takes precedence.
    opts = StreamedAdjointOptions(device="cuda")
    assert DifferentiableSimulation(p, opts).options is opts


def test_waveform_and_material_budget_changes_are_never_ignored():
    model = DifferentiableSimulation(points(steps=12))
    wave = model.default_waveforms()
    x = torch.full(model.project.region.shape, 1.5, dtype=torch.double)
    model.options = replace(model.options, resident_budget_bytes=1)
    with pytest.raises(ValueError, match="budget"):
        model(x, waveforms=wave)
    model = DifferentiableSimulation(points(steps=12), material="ade")
    model.options = replace(model.options, resident_budget_bytes=1)
    with pytest.raises(ValueError, match="options changed"):
        model(x, ade=(1.e30, 1.7e15, 1.e14))


def test_fixed_configuration_and_nested_gradients_are_checked():
    p = points(steps=12)
    epsilon = torch.full(p.region.shape, 1.5, dtype=torch.double)
    model = DifferentiableSimulation(p)
    s = torch.tensor(1.e30, dtype=torch.double, requires_grad=True)
    with pytest.raises(ValueError, match="fixed observation"):
        model.spectrum(epsilon, [s])
    model.project.sources[0].amplitude *= 2.
    with pytest.raises(ValueError, match="changed"):
        model.reference(epsilon)

    model = DifferentiableSimulation(p, material="ade")
    with pytest.raises(ValueError, match="torch.stack"):
        model(epsilon, ade=([s], 1.7e15, 1.e14))
    output = model(epsilon, ade=(torch.stack([s]), 1.7e15, 1.e14))
    assert torch.autograd.grad(output.signals.square().sum(), s)[0].abs() > 0


def test_execution_choice_cannot_be_changed_after_binding():
    model = DifferentiableSimulation(points(steps=12))
    for key, value in (("execution", "tiled"), ("observation", "plane"), ("gradient", "reverse"),
                       ("operator", "hodge"), ("fit", object())):
        with pytest.raises(AttributeError):
            setattr(model, key, value)


@pytest.mark.parametrize("plane,streamed,expected", [
    (False, False, "DispersiveSimulation"),
    (False, True, "StreamedDispersiveSimulation"),
    (True, False, "DispersivePlaneSimulation"),
])
def test_ade_refusal_names_public_solver(plane, streamed, expected):
    p = _sheet("cpu") if plane else points()
    p.region.pml_dispersion = "frozen"
    with pytest.raises(ValueError, match=f"not by {expected}, whose oscillators are parameter tensors"):
        DifferentiableSimulation(p, material="ade", observation="plane" if plane else "point",
                                 execution="streamed" if streamed else "resident")


def test_pmc_plane_refusal_names_public_solver():
    from test_pmc_general import gradient_scene

    p = gradient_scene("float32")
    with pytest.raises(ValueError, match=r"not implemented by DifferentiablePlaneSimulation\."):
        DifferentiableSimulation(p, observation="plane")
