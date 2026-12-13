"""Migration contracts for the public material, slab and plane adjoints."""

import threading

import pytest
import torch

import torchfdtd as td
from torchfdtd.anisotropy_dispersive import TensorDispersiveSimulation
from torchfdtd.mode_branches import prepare_aperture_modal_launch
from torchfdtd.solver import voxelize
from torchfdtd.streamed import StreamCancelled
from torchfdtd.streamed_tensor import StreamedTensorSimulation
from test_adjoint_planes import scene as plane_project
from test_anisotropy import matrix
from test_anisotropy_cpml import material as collared, scene as cpml_project
from test_anisotropy_dispersive import parameters as tensor_poles, scale
from test_anisotropy_walls import scene as tensor_project
from test_differentiable import gpu, project
from test_mode_branches import guide, tiny_project, yee_epsilon
from test_simulation_input_migration import _legacy, _match, _observations, _vjp
from test_tiled import small_row


pytestmark = pytest.mark.filterwarnings("error::DeprecationWarning")


def _options(streamed, device):
    if device == "cuda":
        gpu()
    if streamed:
        return td.StreamedAdjointOptions(device=device, slab_width=6, temporal_depth=3,
                                         checkpoints=2, local_checkpoints=1)
    return td.AdjointOptions(checkpoints=2, backward_kernel="fused" if device == "cuda" else "torch")


def _point_inputs(material, streamed, device):
    if material == "tensor":
        p = cpml_project("float64")
        epsilon = collared(p.region, matrix(torch.double)).to(device).requires_grad_()
        collar = dict(cpml_material="tensor") if streamed else dict(cpml_background_epsilon=2.)
        return p, (epsilon,), collar
    if material == "tensor_ade":
        p = tensor_project(dict.fromkeys("xyz", "periodic"), "float64", size=.6, steps=11)
        inputs = tensor_poles(p, torch.Generator().manual_seed(7), torch.double, device)
        return p, inputs, dict(cpml_material="tensor")
    p = project(steps=13)
    epsilon = torch.full(p.region.shape, 1.7, dtype=torch.float64, device=device)
    if material == "ade":
        # The stored epsilon and damping are frozen. Both pole vectors train.
        strength = epsilon.new_tensor([.8, .4], requires_grad=True)
        omega = epsilon.new_tensor([0., 1.7], requires_grad=True)
        return p, (epsilon, strength, omega, epsilon.new_tensor([.2, .3])), {}
    return p, (epsilon.requires_grad_(),), {}


@pytest.mark.parametrize("cls,material,streamed,device", [
    (td.TensorDielectricSimulation, "tensor", False, "cpu"),
    (TensorDispersiveSimulation, "tensor_ade", False, "cpu"),
    (td.DispersiveSimulation, "ade", False, "cpu"),
    (td.StreamedSimulation, None, True, "cpu"),
    (StreamedTensorSimulation, "tensor", True, "cpu"),
    (td.StreamedDispersiveSimulation, "ade", True, "cpu"),
    pytest.param(td.DispersiveSimulation, "ade", False, "cuda", marks=pytest.mark.cuda),
    pytest.param(td.StreamedDispersiveSimulation, "ade", True, "cuda", marks=pytest.mark.cuda),
])
@pytest.mark.parametrize("spectral", [False, True], ids=["signals", "spectrum"])
def test_point_material_migration(cls, material, streamed, device, spectral):
    options = _options(streamed, device)
    p, inputs, collar = _point_inputs(material, streamed, "cpu" if streamed else device)
    if device == "cuda":
        p.region.cuda_kernel = "fused"
    old = _legacy(cls, p, options, **collar)
    # Exercise explicit execution and typed option inference on the same input.
    execution = "streamed" if streamed and not spectral else None
    new = td.DifferentiableSimulation(p, options, material=material, execution=execution, **collar)
    assert old.plan_hash == new.plan_hash
    epsilon, *ade = scale(inputs) if len(inputs) == 4 else inputs
    poles = tuple(ade) or None
    dt = p.region.time_step
    if spectral:
        f = epsilon.new_tensor([.027, .051]) / dt
        window = torch.linspace(.2, 1., p.region.steps, device=epsilon.device, dtype=epsilon.dtype)
        a = old.spectrum(epsilon, *ade, f, window=window, block_size=4)
        b = new.spectrum(epsilon, f, ade=poles, window=window, block_size=4)
        assert isinstance(b, td.DifferentiableSpectrum)
    else:
        a = old(epsilon, *ade)
        b = new(epsilon, ade=poles)
        assert isinstance(b, td.DifferentiableResult)
    report = _observations(a, b, inputs, dt)
    assert report.get("spatial_streaming", False) is streamed
    assert report["replayed_blocks" if streamed else "replayed_steps"] > 0
    if ade:
        assert report["oscillator_count"] == 2
    if device == "cuda":
        assert report["forward_backend"] == "fused CUDA ADE"
        assert report["backward_backend"] == "fused CUDA ADE transpose"
    if not streamed and not spectral and device == "cpu":
        if material in ("tensor", "tensor_ade"):
            kw = {"pole_count": 2, "iterations": report["neumann_terms"]-1} if ade else {}
            before, after = old.reservation(**kw), new.reservation(**kw)
            for key in ("memory_reservation_bytes", "host_reservation_bytes", "tensor_reservation_bytes"):
                assert before[key] == after[key]
        if ade:
            with torch.no_grad():
                _match(old.reference(epsilon, *ade), new.reference(epsilon, ade=poles))


@pytest.mark.parametrize("cls,streamed,device", [
    (td.DifferentiablePlaneSimulation, False, "cpu"),
    (td.DispersivePlaneSimulation, False, "cpu"),
    (td.DispersivePlaneSimulation, True, "cpu"),
    pytest.param(td.DispersivePlaneSimulation, False, "cuda", marks=pytest.mark.cuda),
])
def test_interpolated_plane_migration(cls, streamed, device):
    options = _options(streamed, device)
    p = plane_project("3d")
    if device == "cuda":
        p.region.cuda_kernel = "fused"
    counts = {p.monitors[0].id: (3, 2)}
    eps = torch.full(p.region.shape, 1.7, dtype=torch.float64, device=device, requires_grad=True)
    f = eps.new_tensor([.025, .06]) / p.region.time_step
    ade = cls is td.DispersivePlaneSimulation
    strength = eps.new_tensor([.8e30], requires_grad=ade)
    poles = (strength, eps.new_tensor([1.5e15]), eps.new_tensor([2e14])) if ade else ()
    old = _legacy(cls, p, options, quadrature_counts=counts)
    new = td.DifferentiableSimulation(p, options, observation="plane", quadrature_counts=counts,
                                      material="ade" if ade else None)
    assert old.plan_hash == new.plan_hash
    a = old(eps, *poles, f, block_size=4)
    b = new(eps, f, ade=poles or None, block_size=4)
    assert list(b) == [m.id for m in p.monitors]
    assert b[p.monitors[0].id].fields.shape == (2, 6, 6)
    report = _observations(a, b, (eps, strength), p.region.time_step)
    assert report.get("spatial_streaming", False) is streamed


@pytest.mark.parametrize("execution", [None, "tiled"])
def test_tiled_plane_migration(execution):
    p = small_row(count=3, half=(.1, .15), precision="float64", component="Ez")
    p.region.steps = 36
    p.sources[0].pulse = "continuous"
    tiles = td.plan_tiles(p, 1.6, .4)
    options = td.AdjointOptions(checkpoints=2)
    epsilon = torch.from_numpy(voxelize(p)[0]).requires_grad_()
    f = p.monitors[0].spectrum.custom_frequencies_hz
    old = _legacy(td.TiledPlaneSimulation, p, tiles, options)
    new = td.DifferentiableSimulation(p, options, execution=execution, tile_plan=tiles)
    assert old.plan is new.plan is tiles
    a, b = (model(epsilon, f, blend="linear", block_size=5) for model in (old, new))
    assert isinstance(b, td.StitchedPlane)
    assert b.blend == "linear" and len(b.tile_planes) == 2
    _match(a.poynting(), b.poynting())
    _vjp(a.fields, b.fields, (epsilon,), dt=p.region.time_step)


@pytest.mark.parametrize("streamed", [False, True])
def test_fixed_mode_launch_migration(streamed):
    p = tiny_project("float64", steps=24)
    p.monitors = [td.FieldMonitor(id="out", normal="x", center=(.2, 0., 0.), size=(0., 1.2, .5))]
    launch = prepare_aperture_modal_launch(p, guide)
    epsilon = yee_epsilon(p.region, lambda x, y, z: guide(y, z)).requires_grad_()
    options = _options(streamed, "cpu")
    f = [299792458/1.55e-6]
    old = _legacy(td.ModeInjectedPlaneSimulation, p, launch, options)
    new = td.DifferentiableSimulation(p, options, observation="plane", launch=launch)
    assert old.plan_hash == new.plan_hash
    a, b = (model(epsilon, f, block_size=5) for model in (old, new))
    report = _observations(a, b, (epsilon,), p.region.time_step)
    assert report["modal_source_identity"] == launch.identity
    assert report["source_neighborhood_gradient"] == "frozen"
    assert report.get("spatial_streaming", False) is streamed
    if not streamed:
        with torch.no_grad():
            refs = [model.reference(epsilon, f, block_size=5)["out"].fields for model in (old, new)]
        _match(*refs)


def test_streamed_cancellation_migration():
    p = project(steps=11)
    cancel = threading.Event()
    cancel.set()
    options = _options(True, "cpu")
    epsilon = torch.full(p.region.shape, 1.7, dtype=torch.float64, requires_grad=True)
    old = _legacy(td.StreamedSimulation, p, options, cancel=cancel)
    new = td.DifferentiableSimulation(p, options, cancel=cancel)
    for model in (old, new):
        with pytest.raises(StreamCancelled, match="forward cancelled"):
            model(epsilon)
        cancel.clear()
        result = model(epsilon)
        cancel.set()
        with pytest.raises(StreamCancelled, match="backward cancelled"):
            torch.autograd.grad(result.signals.sum(), epsilon)
