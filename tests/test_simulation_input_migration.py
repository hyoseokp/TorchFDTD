"""Numerical migration of parameter packets, drives, reverse runs and endpoints."""

import warnings

import numpy as np
import pytest
import torch

import torchfdtd as td
from torchfdtd.pmc_simulation import C_UM_S
from test_differentiable import gpu
from test_reversible import fixture as periodic
from test_reversible_cpml import fixture as recorded
from test_reversible_cpml_planes import fixture as recorded_planes
from test_reversible_lorentz_api import configuration, declaration
from test_source_adjoint import scene
from test_streamed_geometry import solids


# Only construction through the old spelling may emit a deprecation warning.
pytestmark = pytest.mark.filterwarnings("error::DeprecationWarning")


def _legacy(cls, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, message=cls.__name__ + " is deprecated")
        return cls(*args, **kwargs)


def _match(old, new):
    assert (new.shape, new.dtype, new.device) == (old.shape, old.dtype, old.device)
    tolerance = 1e-13 if old.real.dtype == torch.float64 else 1e-4
    norm = old.detach().abs().double().norm()
    error = (new.detach() - old.detach()).abs().double().norm()
    assert torch.isfinite(norm) and error <= tolerance * norm, (error, norm)


def _vjp(old, new, inputs, *, dt=1., repeats=1):
    """Compare raw outputs, scaling only the seed for SI time-integrated fields."""
    _match(old, new)
    assert old.detach().abs().max() > 0
    active = tuple(x for x in inputs if x.requires_grad)
    assert old.requires_grad == new.requires_grad == bool(active)
    if not active:
        return
    rng = torch.Generator(device=old.device).manual_seed(817)
    for i in range(repeats):
        seed = torch.randn(old.shape, generator=rng, device=old.device, dtype=old.dtype) / dt
        # Geometry packets can share the same differentiable packing operation.
        expected = torch.autograd.grad(old, active, seed, retain_graph=True)
        actual = torch.autograd.grad(new, active, seed, retain_graph=i + 1 < repeats)
        for a, b in zip(expected, actual):
            assert a.abs().max() > 0
            _match(a, b)


def _observations(old, new, inputs, dt, *, repeats=1):
    if isinstance(old, dict):
        assert tuple(old) == tuple(new)
        for key, plane in old.items():
            result = new[key]
            assert result.run_signature == plane.run_signature
            assert result.run_fingerprint == plane.run_fingerprint
            assert (result.normal, result.shape, result.components) == (plane.normal, plane.shape, plane.components)
            for attr in ("fields", "frequency_hz", "points_um", "weights"):
                _match(getattr(plane, attr), getattr(result, attr))
            _match(plane.flux(), result.flux())
        a, b = (torch.cat([p.fields.flatten() for p in output.values()]) for output in (old, new))
        report = next(iter(new.values())).report
    else:
        assert new.monitor_components == old.monitor_components
        report = new.report
        if hasattr(old, "signals"):
            assert old.time_step == new.time_step == dt
            a, b, dt = old.signals, new.signals, 1.
        else:
            _match(old.frequency_hz, new.frequency_hz)
            a, b = old.fields, new.fields
    _vjp(a, b, inputs, dt=dt, repeats=repeats)
    return report


@pytest.mark.parametrize("kind,point,plane", [
    ("geometry", td.StreamedGeometrySimulation, td.StreamedGeometryPlaneSimulation),
    ("density", td.StreamedDensitySimulation, td.StreamedDensityPlaneSimulation),
])
@pytest.mark.parametrize("mode", ["point", "spectrum", "plane"])
def test_streamed_packet_migration(kind, point, plane, mode):
    p = configuration(True, planes=mode == "plane")
    p.region.precision, p.region.steps = "float64", 13
    options = td.StreamedAdjointOptions(device="cpu", slab_width=3, temporal_depth=2, checkpoints=1)
    if kind == "geometry":
        x = torch.tensor([3.1, -.04, .24], dtype=torch.double, requires_grad=True)
        packet = td.streamed_geometry(p.region, solids(x), chunk_cells=211)
    else:
        x = torch.linspace(.12, .88, 6, dtype=torch.double).reshape(3, 2).requires_grad_()
        packet = td.streamed_density_layer(x, p.region, bottom_um=-.135, top_um=.174,
                                           background_epsilon=1.1, design_epsilon=3.24)
    dt = p.region.time_step
    freq = x.new_tensor([.033, .057]) / dt
    if mode == "plane":
        counts = {"plane": (2, 3)}
        old = _legacy(plane, p, options, quadrature_counts=counts)
        new = td.DifferentiableSimulation(p, options, material=kind, observation="plane", quadrature_counts=counts)
        a, b = (model(packet, freq, block_size=4) for model in (old, new))
    else:
        old = _legacy(point, p, options)
        new = td.DifferentiableSimulation(p, options, material=kind)
        if mode == "point":
            a, b = old(packet), new(packet)
        else:
            window = torch.linspace(.2, .9, p.region.steps, dtype=x.dtype)
            a, b = (model.spectrum(packet, freq, window=window, block_size=4) for model in (old, new))
    assert old.plan_hash == new.plan_hash
    report = _observations(a, b, (x,), dt)
    assert report["spatial_streaming"] and report["slab_width"] == 3
    assert report["dense_material_storage_bytes"] == report["dense_material_vjp_bytes"] == 0
    assert report["geometry_parameter_bytes"] == packet.parameters.numel() * x.element_size()


def _source_project(mode):
    p = scene(complex_fields=True)
    p.region.precision = "float64"
    if mode == "plane":
        p.monitors = [td.FieldMonitor(id="plane", normal="z", center=(0, 0, .1), size=(.2, .2, 0))]
    return p


@pytest.mark.parametrize("mode,train_e,train_w", [
    ("point", True, False), ("point", False, True), ("point", True, True),
    ("spectrum", True, True), ("plane", True, True), ("plane", True, False), ("plane", False, True),
    ("point", False, False),
])
def test_soft_source_migration(mode, train_e, train_w):
    p = _source_project(mode)
    dt = p.region.time_step
    options = td.AdjointOptions(checkpoints=1)
    if mode == "plane":
        counts = {"plane": (2, 3)}
        old = _legacy(td.SourceWaveformPlaneSimulation, p, options, quadrature_counts=counts)
        new = td.DifferentiableSimulation(p, options, observation="plane", quadrature_counts=counts)
    else:
        old = _legacy(td.SourceWaveformSimulation, p, options)
        new = td.DifferentiableSimulation(p, options)
    assert old.plan_hash == new.plan_hash
    assert old.term_layout == new.term_layout
    _match(old.source_times(), new.source_times())
    _match(old.default_waveforms(), new.default_waveforms())
    e = torch.full((*p.region.shape, 3), 1.4, dtype=torch.double, requires_grad=train_e)
    # A frozen drive still replaces the default source at all three E/H terms.
    w = (.7 * old.default_waveforms() + .032j).requires_grad_(train_w)
    freq = e.new_tensor([.033, .057]) / dt
    if mode == "spectrum":
        window = torch.linspace(.2, .9, p.region.steps, dtype=e.dtype)
        a = old.spectrum(e, w, freq, window=window, block_size=4)
        b = new.spectrum(e, freq, waveforms=w, window=window, block_size=4)
    elif mode == "plane":
        a = old(e, w, freq, block_size=4)
        b = new(e, freq, waveforms=w, block_size=4)
    else:
        a, b = old(e, w), new(e, waveforms=w)
        if train_e and train_w:
            _vjp(old.reference(e, w), new.reference(e, waveforms=w), (e, w))
    assert (e.requires_grad, w.requires_grad) == (train_e, train_w)
    report = _observations(a, b, (e, w), dt, repeats=2)
    assert report["source_term_layout"] == old.term_layout
    assert report["source_waveform_complex"]


@pytest.mark.parametrize("mode", ["point", "plane"])
def test_prepared_waveforms_recheck_the_live_project(mode):
    model = td.DifferentiableSimulation(_source_project(mode), observation=mode)
    wave = model.default_waveforms()
    e = wave.new_full(model.project.region.shape, 1.4)
    model.project.sources[0].amplitude *= 2
    calls = [model.default_waveforms, model.source_times, lambda: model.term_layout]
    if mode == "plane":
        calls.append(lambda: model(e, [1e14], waveforms=wave))
    else:
        calls.extend((
            lambda: model(e, waveforms=wave),
            lambda: model.spectrum(e, [1e14], waveforms=wave),
            lambda: model.reference(e, waveforms=wave),
        ))
    for evaluate in calls:
        with pytest.raises(ValueError, match="changed"):
            evaluate()


@pytest.mark.parametrize("mode", ["periodic", "cpml", "plane", "lorentz"])
def test_reverse_migration(mode):
    if mode == "periodic":
        p, e = periodic(16)
        options = td.ReversibleOptions()
        old = _legacy(td.ReversibleSimulation, p, options)
        new = td.DifferentiableSimulation(p, options, gradient="reverse")
        kw = {}
    else:
        options = td.ReversibleCPMLOptions(trace_storage="cpu")
        if mode == "plane":
            p, e, fixed = recorded_planes(complex_fields=True)
            counts = {"incident": (3, 4), "detector": (3, 4)}
            old = _legacy(td.ReversibleCPMLPlaneSimulation, p, options, quadrature_counts=counts)
            new = td.DifferentiableSimulation(p, options, gradient="reverse", observation="plane",
                                              quadrature_counts=counts)
        elif mode == "lorentz":
            p, material = configuration(True), declaration(2)
            p.region.steps = 18
            e = torch.full(p.region.shape, .43, dtype=torch.float32)
            fixed = torch.linspace(1, 2, p.region.shape[2], dtype=e.dtype)
            old = _legacy(td.ReversibleCPMLSimulation, p, options, material=material)
            new = td.DifferentiableSimulation(p, options, material=material)
        else:
            p, e, fixed = recorded(18)
            old = _legacy(td.ReversibleCPMLSimulation, p, options)
            new = td.DifferentiableSimulation(p, options, gradient="reverse")
        assert old.interior_z == new.interior_z
        kw = {"fixed_epsilon": fixed}
    e.requires_grad_()
    if mode == "plane":
        freq = e.new_tensor([.033, .057]) / p.region.time_step
        plans = [m.plan(freq, material_components=3, block_size=4) for m in (old, new)]
        a, b = (m(e, freq, block_size=4, **kw) for m in (old, new))
        # In SI units the product of these FP32 spectra and tiny surface
        # weights can underflow. Also compare a nonzero FP64 integral.
        def integrated(plane):
            return (plane.poynting().double() * plane.weights.double()).sum(-1)

        for key in a:
            expected = integrated(a[key])
            assert expected.abs().min() > 0
            _match(expected, integrated(b[key]))
    else:
        plans = [m.plan() for m in (old, new)]
        a, b = old(e, **kw), new(e, **kw)
    for key in ("memory_reservation_bytes", "terminal_state_bytes", "checkpoint_replays"):
        assert plans[0][key] == plans[1][key]
    report = _observations(a, b, (e,), p.region.time_step, repeats=2)
    assert report["backward_calls"] == 2 and report["checkpoint_replays"] == 0
    if mode == "lorentz":
        assert report["pole_count"] == 2


@pytest.mark.parametrize("cpml,device", [
    (False, "cpu"), (True, "cpu"), pytest.param(True, "cuda", marks=pytest.mark.cuda),
])
def test_packed_endpoint_migration(cpml, device):
    if device == "cuda":
        gpu()
    nodes = [np.arange(n) * .1 for n in (7, 5, 4)]
    faces = [("pml", "pml") if cpml else ("pec", "pec"), ("pmc", "pmc"), ("pec", "pmc")]
    kw = dict(dt_seconds=.03 / C_UM_S, sources=[(0, (3, 4, 3))], device=device, checkpoints=2,
              observations=[("E", 0, (3, 4, 3)), ("E", 0, (3, 4, 3)), ("H", 1, (3, 4, 2))])
    if cpml:
        kw.update(pml_cells=1, background_epsilon=2.)
    old = _legacy(td.EndpointCPMLSimulation if cpml else td.EndpointSimulation, nodes, faces, **kw)
    new = td.DifferentiableSimulation.endpoints(nodes, faces, **kw)
    assert old.memory_plan(12) == new.memory_plan(12)
    for dof in kw["observations"]:
        assert old.dof(*dof) == new.dof(*dof)
    x = torch.tensor(.2, dtype=torch.float32, device=device, requires_grad=True)
    w = torch.linspace(.02, .25, 12, device=device, dtype=x.dtype).view(-1, 1).requires_grad_()

    def sample(xyz, component):
        # Keep the PML collar at the fixed background.
        inside = (xyz[:, 0] > .21) & (xyz[:, 0] < .39)
        return 2 + x * inside * (1 + xyz[:, 1] + .1 * component)

    a, b = (model.sample_epsilon(sample, chunk_size=16) for model in (old, new))
    _match(a, b)
    _vjp(old(a, w), new(b, waveforms=w), (x, w))
