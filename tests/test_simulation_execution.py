"""Explicit project execution through Simulation, without a workbench server."""
from dataclasses import replace
import sys
import threading

import numpy as np
import pytest
import torch

from torchfdtd import FieldMonitor, Monitor, Project, Region, Result, Simulation, Source
from torchfdtd import execution_modes as modes
from torchfdtd.hodge import GENERAL
from torchfdtd.plan import PlanInvalidated
from test_tiled import small_row


pytestmark = pytest.mark.filterwarnings("error::DeprecationWarning")
IDENTITY = replace(GENERAL, k0=(0.,)*6, n0=(0.,)*6)


@pytest.fixture(autouse=True)
def resources(monkeypatch):
    record = dict(cuda=False, cupy=False, host_total_bytes=8*2**30, host_available_bytes=4*2**30)
    monkeypatch.setattr(modes, "execution_resources", lambda: record.copy())
    monkeypatch.setitem(sys.modules, "torchfdtd.server", None)
    return record


def _scene(**options):
    region = Region(dimension="3d", size=(1.6, 1.2, 1.2), mesh=.1, pml_cells=3,
                    steps=21, precision="float64", backend="cpu", **options)
    return Project(
        region=region,
        sources=[Source(center=(-.3, 0, 0), component="Ez", wavelength=1., pulse="continuous")],
        monitors=[
            Monitor(id="electric", center=(.3, .1, 0), component="Ez"),
            Monitor(id="magnetic", center=(.2, 0, .1), component="Hy"),
            FieldMonitor(id="plane", center=(.4, 0, 0), normal="x", size=(0, .6, .6),
                         spectrum=dict(sampling="frequency", wavelength_start=.9, wavelength_stop=1.2,
                                       frequency_points=5, apodization="none")),
        ],
    )


def _tiles():
    p = small_row(count=3, half=(.1, .15), precision="float64")
    p.region.steps = 32
    p.sources[0].pulse = "continuous"
    p.region.tiling.size_um = 1.6
    p.region.tiling.overlap_um = .4
    return p


def _close(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if not np.any(expected):
        assert not np.any(actual)
    else:
        assert np.linalg.norm(actual - expected) <= 1e-13 * np.linalg.norm(expected)


@pytest.mark.parametrize("disk", [False, True])
def test_streamed_results_match_resident_and_keep_project(disk, tmp_path, monkeypatch):
    p = _scene(execution_mode="streamed_disk" if disk else "auto").stamped(revision=7)
    original = p.model_dump_json()
    resident = Simulation(p)
    model = Simulation(p, execution="streamed", scratch=tmp_path if disk else None)
    assert model.plan_hash == resident.plan_hash and model.plan is model.plan
    reference = resident.run()
    assert reference.electric.size and "execution" not in reference.summary
    progress = []
    monkeypatch.setenv("TORCHFDTD_SCRATCH", str(tmp_path/"unused"))
    result = model.run(progress=progress.append)
    assert isinstance(result, Result)
    assert p.model_dump_json() == model.project.model_dump_json() == result.project.model_dump_json() == original
    assert result.project.content_matches()
    assert not result.electric.size and not result.magnetic.size
    assert result.frame_steps.tolist() == [p.region.steps]
    assert progress[-1]["step"] == p.region.steps
    info = result.summary["execution"]
    assert info["mode"] == ("streamed_disk" if disk else "streamed_host")
    assert info["policy"]["state_storage"] == ("disk" if disk else "host")
    assert info["scratch_directory"] == (str(tmp_path.resolve()) if disk else None)
    assert info["reservation"]["host_reservation_bytes"] > 0
    assert (info["reservation"]["disk_reservation_bytes"] > 0) == disk
    assert info["report"]["completed_blocks"] == info["blocks"]
    assert "resident reference" in result.summary["estimated_memory_scope"]
    assert not list(tmp_path.iterdir())
    for name in ("signals", "times", "epsilon"):
        _close(getattr(result, name), getattr(reference, name))
    _close(result.frames[-1], reference.frames[-1])
    plane, expected = result.field_monitor("plane"), reference.field_monitor("plane")
    assert plane["run_signature"] == expected["run_signature"]
    for key in ("fields", "flux"):
        assert np.any(expected[key])
        _close(plane[key], expected[key])


@pytest.mark.parametrize("action", ["cancel", "fail", "finish"])
def test_disk_scratch_owns_only_its_transient_banks(action, tmp_path):
    keep = tmp_path/"keep.txt"
    keep.write_text("caller data", encoding="utf-8")
    model = Simulation(_scene(execution_mode="streamed_disk"), execution="streamed", scratch=str(tmp_path))
    cancel = threading.Event()

    def progress(event):
        if event["block"] == 2:
            assert len(list(tmp_path.glob("torchfdtd-state-*"))) == 1
            if action == "cancel":
                cancel.set()
            elif action == "fail":
                raise RuntimeError("callback failed")

    if action == "fail":
        with pytest.raises(RuntimeError, match="callback failed"):
            model.run(progress=progress, cancel=cancel)
    else:
        result = model.run(progress=progress, cancel=cancel)
        assert result.summary["cancelled"] == (action == "cancel")
        assert result.summary["execution"]["report"]["forward_backing_store"]["closed"]
        assert 0 < len(result.signals) <= model.project.region.steps
        if action == "cancel":
            assert len(result.signals) < model.project.region.steps
    assert list(tmp_path.iterdir()) == [keep] and keep.read_text(encoding="utf-8") == "caller data"


def test_tiled_result_matches_existing_job_and_cancels(resources, tmp_path):
    p = _tiles()
    original = p.model_dump_json()
    expected = p.model_copy(deep=True)
    expected.region.execution_mode = "tiled"
    resolved = modes.resolve_execution(expected, health=resources, scratch=tmp_path)
    reference = modes.run_tiled_job(expected, resolved)
    sim = Simulation(p, execution="tiled")
    progress = []
    result = sim.run(progress=progress.append)
    info = result.summary["execution"]
    assert info["mode"] == "tiled" and info["plan"]["tiles"] == 2
    assert info["plan"]["largest_tile_cells"] < info["plan"]["global_cells"]
    assert info["plan"]["largest_tile_estimate_bytes"] > 0
    assert not info["full_fields_saved"] and "approximate" in info["indicator"]["explanation"]
    assert progress[-1]["step"] == progress[-1]["total"] == 2*p.region.steps
    assert p.model_dump_json() == sim.project.model_dump_json() == original
    _close(result.frames, reference.frames)
    for key in ("fields", "flux"):
        expected = reference.field_monitor("out")[key]
        assert np.any(expected)
        _close(result.field_monitor("out")[key], expected)
    event = threading.Event()
    cancelled = sim.run(progress=lambda _: event.set(), cancel=event)
    assert cancelled.summary["cancelled"] and not cancelled.frequency_fields


def test_live_memory_before_allocation_and_no_automatic_fallback(resources, monkeypatch, tmp_path):
    p = _scene(resident_cell_limit=100)
    p.region.tiling.allow_approximate = True
    with pytest.raises(ValueError, match="resident_cell_limit"):
        Simulation(p)
    model = Simulation(p, execution="streamed")
    assert model.run().summary["execution"]["mode"] == "streamed_host"
    resources["host_available_bytes"] = 1

    def forbidden(*args, **kwargs):
        pytest.fail("Started a job before memory admission")

    monkeypatch.setattr(modes, "run_streamed_job", forbidden)
    monkeypatch.setattr(modes, "run_tiled_job", forbidden)
    with monkeypatch.context() as patch:
        patch.setattr(modes, "BrowserObservations", forbidden)
        with pytest.raises(ValueError, match="host budget"):
            model.run()
    # Admit the metadata but refuse the largest resident tile.
    resources["host_available_bytes"] = 300_000
    with pytest.raises(ValueError, match="largest tile"):
        Simulation(_tiles(), execution="tiled").run()
    resources["host_available_bytes"] = 4*2**30
    monkeypatch.setattr("torchfdtd.state_store.disk_free", lambda root: 1)
    p.region.execution_mode = "streamed_disk"
    with pytest.raises(ValueError, match="disk budget"):
        Simulation(p, execution="streamed", scratch=tmp_path/"banks").run()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["streamed", "tiled"])
def test_job_options_rejected_before_preflight(mode, monkeypatch):
    sim = Simulation(_scene(), execution=mode)
    monkeypatch.setattr(modes, "execution_resources", lambda: pytest.fail("probed resources"))
    for name, value in (("cuda_graph", False), ("cuda_graph_steps", 2), ("cuda_graph_steps", True),
                        ("fused_ade", True), ("monitors_only", True)):
        with pytest.raises(ValueError, match="require resident"):
            sim.run(**{name: value})


def test_explicit_storage_and_execution_errors(tmp_path):
    for mode in ("auto", "streamed_host", "streamed_disk", None, False):
        with pytest.raises(ValueError, match="execution must be"):
            Simulation(_scene(), execution=mode)
    for mode in ("resident", "tiled", "streamed"):
        with pytest.raises(ValueError, match="scratch"):
            Simulation(_scene(), execution=mode, scratch=tmp_path)
        with pytest.raises(ValueError, match="Budgeted"):
            Simulation(_scene(memory_mode="budgeted"), execution=mode)
    disk = _scene(execution_mode="streamed_disk")
    for scratch in (None, "", False, []):
        with pytest.raises(ValueError, match="scratch"):
            Simulation(disk, execution="streamed", scratch=scratch)
    occupied = tmp_path/"occupied"
    occupied.write_bytes(b"important")
    with pytest.raises(ValueError, match="directory"):
        Simulation(disk, execution="streamed", scratch=occupied)
    assert occupied.read_bytes() == b"important"
    with pytest.raises(ValueError, match="Tiling rejected"):
        Simulation(_scene(), execution="tiled").run()


def test_zero_fit_uses_the_same_yee_job_and_keeps_placement_separate():
    # The browser's preferred mode cannot turn a direct request into a
    # different computation. Only an explicit disk request selects disk.
    p = _scene(execution_mode="tiled")
    expected = Simulation(p, execution="streamed").run()
    sim = Simulation(p, operator="corrected", fit=IDENTITY, execution="streamed")
    result = sim.run()
    assert result.summary["execution"]["mode"] == "streamed_host"
    assert sim.project.region.execution_mode == p.region.execution_mode == "tiled"
    assert sim.plan_hash == Simulation(p).plan_hash
    np.testing.assert_array_equal(result.signals, expected.signals)
    np.testing.assert_array_equal(result.field_monitor("plane")["fields"],
                                  expected.field_monitor("plane")["fields"])
    for operator in ("corrected", "hodge"):
        for mode in ("streamed", "tiled"):
            with pytest.raises(ValueError, match="Nonlocal operators require resident"):
                Simulation(p, operator=operator, execution=mode)


def test_streamed_forward_does_not_drop_active_project_poles(monkeypatch):
    from torchfdtd import Material, Structure

    p = _scene(memory_mode="streamed")
    p.materials = [Material(name="glass", model="lorentz", delta_epsilon=1.5)]
    p.structures = [Structure(material="glass", size=(.2, .2, .2), enabled=False)]
    assert Simulation(p, execution="streamed").run().summary["execution"]["mode"] == "streamed_host"
    p.structures[0].enabled = True
    monkeypatch.setattr(modes, "execution_resources", lambda: pytest.fail("probed resources"))
    with pytest.raises(ValueError, match="nondispersive materials"):
        Simulation(p, execution="streamed")


def test_node_tensor_dispatch_precedes_scalar_material_and_preserves_results(monkeypatch):
    from test_tensor_native import scene
    from torchfdtd import anisotropy
    from torchfdtd.tensor_native import run_tensor

    p = scene(cpml=True)
    expected = run_tensor(p)
    bindings = []
    bind = anisotropy.TensorConstitutive.__init__

    def record(self, epsilon, *args, **kwargs):
        bindings.append(tuple(epsilon.shape))
        bind(self, epsilon, *args, **kwargs)

    def scalar(*args, **kwargs):
        pytest.fail("Scalar rasterization cannot bind a node tensor")

    monkeypatch.setattr(anisotropy.TensorConstitutive, "__init__", record)
    monkeypatch.setattr("torchfdtd.solver.voxelize", scalar)
    model = Simulation(p, operator="yee")
    assert model.plan.materials[0]["model"] == "tensor" and not bindings
    actual = model.run()
    assert bindings == [(*p.region.shape, 3, 3)]
    for name in ("signals", "electric", "magnetic", "frames"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    for mode in ("streamed", "tiled"):
        with pytest.raises(ValueError, match="node tensors require resident"):
            Simulation(p, execution=mode)
    with pytest.raises(ValueError, match="project node tensor"):
        Simulation(p, operator="hodge")


@pytest.mark.parametrize("dispersive", [False, True])
def test_subpixel_plan_binds_once_and_rejects_a_second_operator(monkeypatch, dispersive):
    from test_subpixel_dispersive import drude_scene
    from torchfdtd import subpixel

    p = drude_scene(dimension="2d")
    if not dispersive:
        p.structures[0].material = "Si (constant n)"
    p.region.steps = 32
    p.sources[0].pulse = "continuous"
    reference = Simulation(p).run()
    build = subpixel.prepare_interfaces
    prepared = []

    def record(project):
        prepared.append(build(project))
        return prepared[-1]

    monkeypatch.setattr(subpixel, "prepare_interfaces", record)
    model = Simulation(p, operator="corrected", fit=IDENTITY, execution="resident")
    assert model.plan.interface_method == "subpixel" and not prepared
    dtype = torch.get_default_dtype()
    for _ in range(2):
        result = model.run()
        assert np.any(result.electric)
        np.testing.assert_array_equal(result.electric, reference.electric)
        np.testing.assert_array_equal(result.signals, reference.signals)
        assert torch.get_default_dtype() == dtype
    assert len(prepared) == 1 and model.plan.material.interface is prepared[0]
    assert (prepared[0].dispersive is not None) == dispersive
    with pytest.raises(ValueError, match="staircase"):
        Simulation(p, execution="streamed")
    with pytest.raises(ValueError, match="second electric metric"):
        Simulation(_scene(interface_method="subpixel", material_sampling="yee"), operator="hodge")


@pytest.mark.parametrize("mode", ["resident", "streamed", "tiled"])
def test_plan_guards_project_edits_and_can_be_rebuilt(mode):
    p = _tiles() if mode == "tiled" else _scene()
    sim = Simulation(p, execution=mode)
    plan = sim.plan
    sim.plan = replace(plan, plan_hash="override")
    assert sim.plan_hash == "override"
    before = sim.run()
    sim.project.sources[0].amplitude *= 2
    for read in (lambda: sim.plan, lambda: sim.plan_hash, sim.run):
        with pytest.raises(PlanInvalidated, match="changed"):
            read()
    del sim.plan
    assert sim.plan_hash not in ("override", plan.plan_hash)
    after = sim.run()
    x, y = (result.frequency_fields[0]["fields"] for result in (before, after))
    assert np.any(x)
    _close(y, 2*x)


@pytest.mark.parametrize("enabled", [False, True])
def test_valid_material_change_before_binding_uses_current_project(enabled):
    from test_tensor_native import scene
    p = scene()
    p.structures[0].enabled = not enabled
    sim = Simulation(p)
    sim.project.structures[0].enabled = enabled
    reference = Simulation(sim.project).run()
    result = sim.run()
    assert result.summary["engine"] == reference.summary["engine"]
    assert ("full-tensor" in result.summary["engine"]) == enabled
    np.testing.assert_array_equal(result.signals, reference.signals)


@pytest.mark.parametrize("name,value", [
    ("execution", "streamed"), ("operator", "hodge"), ("fit", GENERAL), ("scratch", "other"),
])
def test_live_options_cannot_silently_switch_solver(name, value):
    model = Simulation(_scene())
    setattr(model, name, value)
    with pytest.raises(PlanInvalidated, match="changed"):
        model.run()


def test_invalid_mesh_and_added_metric_cannot_bypass_cached_admission():
    from torchfdtd.hodge import Metric
    sim = Simulation(_scene())
    original = sim.plan
    sim.metric = Metric(index=1.)
    with pytest.raises(ValueError, match="require operator"):
        sim.run()
    sim.metric = None
    assert sim.plan is original
    sim.project.region.size = (200_000., 2., 2.)
    with pytest.raises(PlanInvalidated, match="mesh changed"):
        sim.run()


def test_streamed_cpu_fallback_reports_the_actual_tile_device():
    p = _scene()
    p.region.backend = "cuda"
    p.region.cuda_kernel = "torch"
    result = Simulation(p, execution="streamed").run()
    assert result.summary["backend"] == result.summary["execution"]["policy"]["tile_device"] == "cpu"
    assert any("CuPy is unavailable" in message for message in result.summary["warnings"])


@pytest.mark.parametrize("disk", [False, True])
def test_streamed_cannot_switch_to_another_storage_before_first_run(disk, tmp_path):
    model = Simulation(_scene(execution_mode="streamed_disk" if disk else "streamed_host"),
                       execution="streamed", scratch=tmp_path if disk else None)
    model.project.region.execution_mode = "streamed_host" if disk else "streamed_disk"
    with pytest.raises(PlanInvalidated, match="storage changed"):
        model.run()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["resident", "streamed", "tiled"])
def test_mutation_during_callback_cannot_mislabel_a_result(mode):
    model = Simulation(_tiles() if mode == "tiled" else _scene(), execution=mode)

    def edit(_):
        model.project.sources[0].amplitude = 3.

    with pytest.raises(PlanInvalidated, match="changed"):
        model.run(progress=edit)


def test_streamed_final_partial_block_progress_and_cancellation():
    sim = Simulation(_scene(), execution="streamed")
    progress = []
    result = sim.run(progress=progress.append)
    assert any("Full-domain divergence" in w for w in result.summary["warnings"])
    assert [event["block"] for event in progress] == sorted(event["block"] for event in progress)
    assert progress[-1]["block"] == progress[-1]["blocks"] == 6
    assert progress[-1]["step"] == 21
    stop = threading.Event()

    def cancel_last(event):
        if event["block"] == event["blocks"]:
            stop.set()

    cancelled = sim.run(progress=cancel_last, cancel=stop)
    assert cancelled.summary["cancelled"] and cancelled.summary["steps"] == 20
    assert cancelled.summary["execution"]["report"]["completed_blocks"] == 5
    _close(cancelled.signals, result.signals[:20])


@pytest.mark.parametrize("pre_cancelled", [False, True])
def test_cancelled_tiles_do_not_stitch_incomplete_results(pre_cancelled, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Attempted to compute cancelled tiles or stitch partial fields")

    monkeypatch.setattr("torchfdtd.tiled.stitch_planes", forbidden)
    cancel = threading.Event()
    if pre_cancelled:
        cancel.set()
        monkeypatch.setattr("torchfdtd.tiled.run_tiled", forbidden)
    sim = Simulation(_tiles(), execution="tiled")
    result = sim.run(progress=lambda _: cancel.set(), cancel=cancel)
    assert result.summary["cancelled"] and not result.frequency_fields
    assert result.summary["mcells_per_second"] == 0.
    assert result.summary["execution"]["indicator"]["max_mismatch"] is None


@pytest.mark.parametrize("mode", ["streamed", "tiled"])
def test_nonresident_fixed_step_controls_are_enforced(mode):
    p = _tiles() if mode == "tiled" else _scene()
    p.region.run_control.auto_shutoff = True
    with pytest.raises(ValueError, match="auto_shutoff"):
        Simulation(p, execution=mode).run()
    p.region.run_control.auto_shutoff = False
    p.region.run_control.field_limit = 1e-20
    p.region.run_control.check_interval = 2
    if mode == "streamed":
        with pytest.raises(ValueError, match="field_limit"):
            Simulation(p, execution=mode).run()
        p.region.run_control.field_limit = None
        with pytest.raises(ValueError, match="check_interval"):
            Simulation(p, execution=mode).run()
    else:
        with pytest.raises(FloatingPointError, match="Field magnitude limit"):
            Simulation(p, execution=mode).run()
