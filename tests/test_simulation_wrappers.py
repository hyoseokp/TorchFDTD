"""The 1.x names retain their signatures, classes and user-level warnings."""

import ast
from importlib import import_module
import inspect
from pathlib import Path
import warnings

import numpy as np
import pytest
import torch

import torchfdtd as tf
from torchfdtd.anisotropy_dispersive import TensorDispersiveSimulation
from torchfdtd.pmc_simulation import C_UM_S
from torchfdtd.streamed_tensor import StreamedTensorSimulation
from test_reversible import fixture as periodic
from test_reversible_cpml import fixture as cpml
from test_reversible_cpml_planes import fixture as planes
from test_tiled import small_row


_PLANE = "(project, options=None, *, quadrature_counts=None)"
_POINT = "(project, options=None, *, decomposition=None)"
_TENSOR = "(project, options=None, *, cpml_material='tensor')"
_ENDPOINT = "(nodes_um, faces, *, dt_seconds, sources, observations, "
_MEMORY = "device='cpu', checkpoints=4, tensor_budget_bytes=None)"
SIGNATURES = {
    tf.DifferentiablePlaneSimulation: "(project, options=None, *, quadrature_counts=None, decomposition=None)",
    tf.TensorDielectricSimulation: "(project, options=None, *, cpml_background_epsilon=None, cpml_material='isotropic')",
    TensorDispersiveSimulation: _TENSOR,
    tf.DispersiveSimulation: _POINT,
    tf.DispersivePlaneSimulation: _PLANE,
    tf.StreamedSimulation: "(project, options=None, *, cancel=None)",
    StreamedTensorSimulation: _TENSOR,
    tf.StreamedDispersiveSimulation: "(project, options=None)",
    tf.StreamedGeometrySimulation: "(project, options=None)",
    tf.StreamedGeometryPlaneSimulation: _PLANE,
    tf.StreamedDensitySimulation: "(project, options=None)",
    tf.StreamedDensityPlaneSimulation: _PLANE,
    tf.TiledPlaneSimulation: "(project, plan, options=None)",
    tf.SourceWaveformSimulation: _POINT,
    tf.SourceWaveformPlaneSimulation: _PLANE,
    tf.ModeInjectedPlaneSimulation: "(project, launch, options=None, *, quadrature_counts=None)",
    tf.ReversibleSimulation: "(project, options=None, *, material=None)",
    tf.ReversibleCPMLSimulation: "(project, options=None, *, material=None, decomposition=None)",
    tf.ReversibleCPMLPlaneSimulation: "(project, options=None, *, quadrature_counts=None, material=None, decomposition=None)",
    tf.EndpointSimulation: _ENDPOINT + _MEMORY,
    tf.EndpointCPMLSimulation: _ENDPOINT + "pml_cells, background_epsilon, reflection=1e-06, " + _MEMORY,
}


def _arguments(cls):
    if cls in (tf.EndpointSimulation, tf.EndpointCPMLSimulation):
        nodes = [np.arange(7)*.1, np.arange(5)*.1, np.arange(4)*.1]
        faces = [('pmc', 'pmc')]*3
        kw = dict(dt_seconds=.03/C_UM_S, sources=[(0, (3, 4, 3))], observations=[('E', 0, (3, 4, 3))])
        if cls is tf.EndpointCPMLSimulation:
            faces[0] = ('pml', 'pml')
            kw.update(pml_cells=1, background_epsilon=2.)
        return (nodes, faces), kw
    if cls is tf.TiledPlaneSimulation:
        p = small_row(count=3)
        return (p, tf.plan_tiles(p, 1.6, .4), tf.AdjointOptions()), {}
    if cls is tf.ModeInjectedPlaneSimulation:
        from benchmarks.mode_injection import make_case
        p, epsilon = make_case(steps=12)
        return (p, tf.prepare_modal_launch(p, epsilon), tf.AdjointOptions()), {}
    if cls is tf.ReversibleSimulation:
        return (periodic(12)[0], tf.ReversibleOptions()), {}
    if cls is tf.ReversibleCPMLSimulation:
        return (cpml(12)[0], tf.ReversibleCPMLOptions()), {}
    if cls is tf.ReversibleCPMLPlaneSimulation:
        return (planes()[0], tf.ReversibleCPMLOptions()), {}
    p = planes()[0] if cls.__name__.endswith("PlaneSimulation") else periodic(12)[0]
    opt = tf.StreamedAdjointOptions(device="cpu") if cls.__name__.startswith("Streamed") else tf.AdjointOptions()
    return (p, opt), {}


@pytest.mark.parametrize("cls", SIGNATURES, ids=lambda cls: cls.__name__)
def test_one_warning_per_legacy_construction(cls):
    module = import_module(cls.__module__)
    assert getattr(module, cls.__name__) is cls
    driver = getattr(module, "_" + cls.__name__)
    assert issubclass(cls, driver)
    sig = inspect.signature(cls)
    assert sig == inspect.signature(driver)
    assert inspect.getfullargspec(cls) == inspect.getfullargspec(driver)
    untyped = [p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()]
    assert str(sig.replace(parameters=untyped)) == SIGNATURES[cls]
    args, kw = _arguments(cls)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", DeprecationWarning)
        line = inspect.currentframe().f_lineno + 1
        instance = cls(*args, **kw)
        assert type(instance) is cls
        assert len(seen) == 1
        event, = seen
        assert event.category is DeprecationWarning
        assert Path(event.filename).resolve() == Path(__file__).resolve() and event.lineno == line
        message = str(event.message)
        assert cls.__name__ in message and "2.0" in message
        assert ("DifferentiableSimulation.endpoints(" if cls.__name__.startswith("Endpoint")
                else "DifferentiableSimulation(") in message
        if cls.__name__.startswith("Streamed"):
            assert 'execution="streamed"' in message
        warnings.simplefilter("error", DeprecationWarning)
        direct = driver(*args, **kw)
        for name in ("forward", "spectrum", "source_times", "default_waveforms", "reference", "memory_plan"):
            if hasattr(direct, name):
                assert getattr(instance, name).__func__ is getattr(direct, name).__func__
        if hasattr(direct, "plan_hash"):
            assert instance.plan_hash == direct.plan_hash


def test_legacy_inheritance_and_subclass_forward():
    for cls in SIGNATURES:
        if cls.__name__.endswith("PlaneSimulation") and cls is not tf.TiledPlaneSimulation:
            assert issubclass(cls, tf.DifferentiablePlaneSimulation)
        if cls.__name__.startswith("Streamed") and "Plane" not in cls.__name__:
            assert issubclass(cls, tf.StreamedSimulation)
    assert issubclass(TensorDispersiveSimulation, tf.TensorDielectricSimulation)
    assert issubclass(tf.EndpointCPMLSimulation, tf.EndpointSimulation)
    assert issubclass(tf.StreamedDensitySimulation, tf.StreamedGeometrySimulation)
    assert issubclass(tf.StreamedDensityPlaneSimulation, tf.StreamedGeometryPlaneSimulation)

    class Custom(tf.SourceWaveformPlaneSimulation):
        pass

    p, epsilon, _ = planes()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", DeprecationWarning)
        model = Custom(p)
        wave = model.default_waveforms().requires_grad_()
        fields = model(epsilon, wave, [.04/p.region.time_step])["incident"].fields
        grad, = torch.autograd.grad((fields/p.region.time_step).abs().square().sum(), wave)
        assert grad.abs().max() > 0 and len(seen) == 1
        assert "SourceWaveformPlaneSimulation" in str(seen[0].message)


def test_project_adapters_and_streamed_planning_do_not_warn():
    from torchfdtd.endpoint_project import endpoint_from_project
    from torchfdtd.streamed_tuning import _DispersiveTuningWorkload
    from test_endpoint_native_cpml import scene

    p, eps = periodic(12)
    options = tf.StreamedAdjointOptions(device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert isinstance(endpoint_from_project(scene()).simulation, tf.EndpointCPMLSimulation)
        tf.plan_streamed_work(p, options, candidates=[options])
        workload = _DispersiveTuningWorkload(p, eps, [1e30], 1e15, 1e14)
        workload.model(p, options)


def test_public_simulation_names_and_primary_entries():
    primary = {tf.Simulation, tf.DifferentiableSimulation, tf.CylindricalSimulation, tf.BandSimulation}
    module_only = {TensorDispersiveSimulation, StreamedTensorSimulation}
    exported = {getattr(tf, key) for key in tf.__all__ if key.endswith("Simulation")}
    assert exported == primary | (set(SIGNATURES) - module_only)
    assert not any(hasattr(tf, cls.__name__) for cls in module_only)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        p, epsilon = periodic(12)
        native = tf.Simulation(p).run(cuda_graph=False)
        signals = tf.DifferentiableSimulation(p)(torch.ones_like(epsilon)).signals
        torch.testing.assert_close(signals, torch.from_numpy(native.signals))
        region = tf.CylindricalRegion(radius=1.6, length=2., dr=.1, dz=.1, backend="cpu", pml_cells=6)
        cyl = tf.CylindricalSimulation(region, [1.])
        result = cyl.run(1., cyl.dipole(.8), planes=[1.2], max_steps=300, decay=1e-3)
        assert result.fields["Ez"].abs().max() > 0


def test_legacy_tensor_rejects_unrelated_source_parameters():
    p, eps = periodic(12)
    with pytest.warns(DeprecationWarning, match="TensorDielectricSimulation"):
        model = tf.TensorDielectricSimulation(p)
    tensor = eps[..., None, None] * torch.eye(3)
    with pytest.raises(ValueError, match="waveforms"):
        model(tensor, waveforms=torch.ones(12, 1))
    with pytest.raises(ValueError, match="waveforms"):
        model.spectrum(tensor, [1e14], waveforms=torch.ones(12, 1))


def test_examples_and_benchmarks_use_current_constructors():
    root = Path(__file__).resolve().parents[1]
    legacy = {cls.__name__ for cls in SIGNATURES}
    calls = []
    for directory in ("examples", "benchmarks"):
        for path in sorted((root/directory).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            aliases = {a.asname or a.name for node in ast.walk(tree)
                       if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "torchfdtd"
                       for a in node.names if a.name in legacy}
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    if ((isinstance(fn, ast.Name) and fn.id in aliases) or
                            (isinstance(fn, ast.Attribute) and fn.attr in legacy)):
                        calls.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not calls, calls
