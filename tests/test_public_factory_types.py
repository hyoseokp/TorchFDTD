"""1.x factories retain public solver identities without deprecated calls."""

import pytest

import torchfdtd as td
from torchfdtd.endpoint_project import endpoint_from_project
from torchfdtd.plane_execution import plane_model
from test_endpoint_native_cpml import scene as endpoint_scene
from test_endpoint_project import project as closed_endpoint
from test_reversible import fixture as points
from test_reversible_cpml_planes import fixture as planes
from test_reversible_lorentz_api import declaration
from test_simulation_wrappers import _arguments
from test_tensor_project import scene as tensor_scene


pytestmark = pytest.mark.filterwarnings("error::DeprecationWarning")


def _policy(streamed):
    if streamed:
        return td.AdjointExecutionPolicy(device="cpu", streamed=td.StreamedAdjointOptions(device="cpu"))
    return td.AdjointExecutionPolicy(device="cpu", resident=td.AdjointOptions())


@pytest.mark.parametrize("streamed,dispersive,point_cls", [
    (False, False, td.DifferentiableSimulation),
    (False, True, td.DispersiveSimulation),
    (True, False, td.StreamedSimulation),
    (True, True, td.StreamedDispersiveSimulation),
])
def test_policy_selection_and_plane_factory(streamed, dispersive, point_cls):
    policy = _policy(streamed)
    selection = td.AdjointExecutionSelection(policy, {}, dispersive)
    point_project = points(12)[0]
    plane_project = planes()[0]
    plane_cls = td.DispersivePlaneSimulation if dispersive else td.DifferentiablePlaneSimulation
    for result in (policy.simulation(point_project, dispersive=dispersive),
                   selection.simulation(point_project)):
        # Resident execution exposes a CPU-design bridge. Streaming returns
        # the point model directly, as it already accepts host inputs.
        assert isinstance(result if streamed else result.model, point_cls)
    for plane in (plane_model(plane_project, policy.streamed or policy.resident, dispersive),
                  policy.simulation(plane_project, dispersive=dispersive).model,
                  selection.simulation(plane_project).model):
        assert isinstance(plane, plane_cls)
        assert isinstance(plane.model, point_cls)


def test_recorded_plane_policy():
    policy = td.AdjointExecutionPolicy(device="cpu", recorded=td.ReversibleCPMLOptions())
    bridge = policy.simulation(planes()[0], fixed_background_epsilon=1.3)
    assert isinstance(bridge.model, td.ReversibleCPMLPlaneSimulation)
    assert isinstance(bridge.model.model, td.ReversibleCPMLSimulation)


def test_project_adapters():
    for factory in (td.TensorProject, td.tensor_from_project):
        assert isinstance(factory(tensor_scene()).simulation, td.TensorDielectricSimulation)
    closed = endpoint_from_project(closed_endpoint(), boundary_faces=[("pmc", "pmc")]*3)
    assert isinstance(closed.simulation, td.EndpointSimulation)
    assert isinstance(endpoint_from_project(endpoint_scene()).simulation, td.EndpointCPMLSimulation)


def _legacy(cls, *args, **kwargs):
    with pytest.warns(DeprecationWarning, match=cls.__name__) as events:
        instance = cls(*args, **kwargs)
    assert len(events) == 1
    return instance


@pytest.mark.parametrize("plane_cls,point_cls", [
    (td.SourceWaveformPlaneSimulation, td.SourceWaveformSimulation),
    (td.StreamedGeometryPlaneSimulation, td.StreamedGeometrySimulation),
    (td.StreamedDensityPlaneSimulation, td.StreamedDensitySimulation),
    (td.ReversibleCPMLPlaneSimulation, td.ReversibleCPMLSimulation),
])
def test_legacy_plane_children(plane_cls, point_cls):
    args, kwargs = _arguments(plane_cls)
    if plane_cls is td.ReversibleCPMLPlaneSimulation:
        kwargs["material"] = declaration(2)
    plane = _legacy(plane_cls, *args, **kwargs)
    assert isinstance(plane.model, point_cls)


def test_streamed_modal_and_tiled_children():
    options = td.StreamedAdjointOptions(device="cpu")
    (project, launch, _), _ = _arguments(td.ModeInjectedPlaneSimulation)
    modal = _legacy(td.ModeInjectedPlaneSimulation, project, launch, options)
    assert isinstance(modal.model, td.StreamedSimulation)
    (project, plan, _), _ = _arguments(td.TiledPlaneSimulation)
    tiled = _legacy(td.TiledPlaneSimulation, project, plan, options)
    assert len(tiled.models) == len(plan.tiles) > 1
    for plane in tiled.models:
        assert isinstance(plane, td.DifferentiablePlaneSimulation)
        assert isinstance(plane.model, td.StreamedSimulation)


def test_factories_honor_substituted_constructors(monkeypatch):
    from torchfdtd import execution_tuning, plane_execution, streamed_dispersive

    policy = _policy(True)
    project = points(12)[0]
    replacement = object()

    def point(scene, options):
        assert scene is project and options == policy.streamed
        return replacement

    monkeypatch.setattr(execution_tuning, "StreamedSimulation", point)
    monkeypatch.setattr(streamed_dispersive, "StreamedDispersiveSimulation", point)
    assert policy.simulation(project) is replacement
    assert policy.simulation(project, dispersive=True) is replacement

    def plane(scene, options, *, quadrature_counts):
        assert options == policy.streamed and quadrature_counts == {"incident": (2, 2)}
        return replacement

    monkeypatch.setattr(plane_execution, "DifferentiablePlaneSimulation", plane)
    assert plane_model(planes()[0], policy.streamed, False, {"incident": (2, 2)}) is replacement
