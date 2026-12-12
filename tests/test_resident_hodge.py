"""Project operators share the Yee loop and its physical observation conventions."""

from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from examples.hodge import project
from torchfdtd import (DifferentiableSimulation, FieldMonitor, Material, Monitor,
                       Project, Region, Result, Simulation, Source, Structure)
from torchfdtd.hodge import GENERAL, Lorentz, Metric

IDENTITY = replace(GENERAL, k0=(0.,)*6, n0=(0.,)*6)
COURANT = GENERAL.courant * math.sqrt(3)
CUDA = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def scene(kind="point", backend="cpu", precision="float64"):
    region = Region(dimension="3d", mesh=.06, size=(.96, .96, 1.44), pml_cells=3,
                    steps=64, precision=precision, material_sampling="yee", backend=backend,
                    courant_factor=COURANT, snapshot_interval=16)
    if kind == "bloch":
        for face in region.boundaries.pair(1):
            face.kind = "bloch"
        region.bloch_phase = (0, .55, 0)
    if kind == "pmc":
        for face in region.boundaries.pair(0):
            face.kind = "pmc"
        region.boundaries.y_max.kind = "symmetric"
    sources = [Source(center=(-.06, .06, 0), component="Ey", wavelength=.55, pulse_cycles=1),
               Source(center=(.06, 0, .12), component="Hz", wavelength=.7, pulse_cycles=1)]
    monitors = [Monitor(center=(0, .06, .06), component="Ey"),
                Monitor(center=(.12, 0, .12), component="Hx")]
    if kind == "pmc":
        sources[0].center = (.48, 0, 0)
        monitors[0].center = (.48, 0, 0)
    else:
        for axis in (0, 2):
            size = [.36, .36, .36]
            size[axis] = 0
            monitors.append(FieldMonitor(name=f"power{axis}", center=(.06, 0, .12), normal="xyz"[axis],
                                         size=tuple(size), time_downsample=2, spectrum=dict(
                                             sampling="frequency", frequency_points=4, apodization="none")))
    p = Project(region=region, sources=sources, monitors=monitors)
    if kind == "ade":
        p.structures = [Structure(kind="sphere", material="glass", radius=.15)]
        p.materials = [Material(name="glass", model="lorentz", delta_epsilon=1.5)]
    return p


def material(region, device, octants=False):
    x, y, z = region.shape
    gen = torch.Generator().manual_seed(17)
    dtype = getattr(torch, region.precision)

    def rand(*shape):
        return torch.rand(*shape, generator=gen, dtype=dtype).to(device)

    if octants:
        t = rand(1, z+1, 8, 6, y, x) * .005
        t[:, :, :, :3] += .6
        return dict(metric=Metric(1.5, octants=t))
    pairs = rand(1, z+1, 12, y, x)*.003
    scales = tuple(rand(1, k, y, x)*.03 + .7 for k in (z+1, z+1, z))
    poles = Lorentz(((.14, .7),), tuple(v*.05 for v in scales), (.001, -.02, .001, .003, .004, .006))
    return dict(metric=Metric(1.5, scales=scales, pairs=pairs), poles=poles)


@pytest.mark.parametrize("layers", [0, 4, 10])
@pytest.mark.parametrize("fit", [GENERAL, IDENTITY], ids=["corrected", "zero"])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_plane_ends_and_units(backend, layers, fit):
    p = project(backend)
    p.region.precision = "float64"
    p.region.cuda_kernel = "torch" if backend == "cpu" else "fused"
    if layers == 0:
        for face in p.region.boundaries.pair(2):
            face.kind = "pec"
    elif layers == 10:
        p.region.pml_cells = layers
        p.region.size = (.6, .6, 2.52)
    result = Simulation(p, operator="corrected", fit=fit).run()
    plane = result.frequency_fields[0]["fields"] * 1e15
    raw = DifferentiableSimulation(p, operator="corrected", fit=fit)().cpu().numpy()
    raw = raw[0].transpose(0, 3, 2, 1).reshape(plane.shape)
    assert np.linalg.norm(raw - plane) / np.linalg.norm(raw) < 1e-13


def test_resident_controls_results_and_reference(tmp_path):
    p = scene()
    p.sources[0].kind = "plane"
    p.sources[0].normal = "x"
    p.sources[0].size = (0, .24, .24)
    sim = Simulation(p, operator="corrected")
    frames = []
    result = sim.run(progress=frames.append)
    assert isinstance(result, Result) and len(frames) == len(result.frames) == 4
    assert result.summary["operator_estimated_bytes"] > 0
    assert result.summary["plan_hash"] == sim.plan_hash != Simulation(p).plan_hash
    assert result.signals.shape == (p.region.steps, 2)
    assert all(np.max(abs(result.signals[:, c])) > 0 for c in (0, 1))
    assert len(result.frequency_fields) == 2
    compact = sim.run(monitors_only=True)
    np.testing.assert_array_equal(compact.signals, result.signals)
    path = tmp_path / "corrected.npz"
    result.save(path)
    loaded = Result.load(path)
    np.testing.assert_array_equal(loaded.magnetic, result.magnetic)
    for name in ("power0", "power2"):
        power = compact.field_monitor(name)["flux"]
        assert np.max(abs(power)) > 0
        np.testing.assert_array_equal(power, loaded.field_monitor(name)["flux"])
    from torchfdtd import normalize_flux
    with pytest.raises(ValueError, match="reference|Reference"):
        normalize_flux(result.field_monitor("power0"), Simulation(p).run().field_monitor("power0"))


@pytest.mark.parametrize("axis,comp,direction", [(0, 2, "+"), (1, 0, "-"), (2, 1, "+")])
def test_filtered_tfsf_no_scattered_field(axis, comp, direction):
    from benchmarks.tfsf_sources import box_project, reference

    p = box_project(axis, comp, direction)
    p.region.courant_factor = COURANT
    p.region.steps = 56
    _, masks = reference(p)
    result = Simulation(p, operator="hodge").run()
    assert np.max(abs(result.signals[:, 0])) > .1
    assert np.max(abs(result.signals[:, 1])) < 2e-13
    for field, mask in zip((result.electric, result.magnetic), masks):
        assert np.max(abs(field[~mask])) < 2e-13 * np.max(abs(field))


@pytest.mark.parametrize("direction", ["+", "-"])
def test_filtered_oneway(direction):
    p = project()
    p.region.precision = "float64"
    p.region.size = (.6, .6, 4.8)
    p.region.steps = 80
    p.sources[0].injection = "oneway"
    p.sources[0].direction = direction
    p.sources[0].center = (0, 0, 0)
    result = Simulation(p, operator="corrected").run()
    a, b = (np.max(abs(v)) for v in (result.electric[:, :, :40], result.electric[:, :, 41:]))
    forward, backward = (b, a) if direction == "+" else (a, b)
    assert forward > .1 and backward < 1e-10


def test_bloch_conjugate_seam_and_material():
    p = scene("bloch")
    kw = material(p.region, "cpu")
    a = Simulation(p, operator="hodge", **kw).run()
    p.region.bloch_phase = (0, -.55, 0)
    b = Simulation(p, operator="hodge", **kw).run()
    assert np.max(abs(a.electric.imag)) > 1e-5
    np.testing.assert_allclose(a.electric, b.electric.conj(), atol=1e-14)


def test_pmc_matches_mirror_extension():
    walls = {a+"_"+s: dict(kind="pec") for a in "xyz" for s in ("min", "max")}
    p = Project(region=Region(dimension="3d", mesh=.06, size=(.72, .84, .96), steps=65,
                              boundaries=walls, material_sampling="yee", courant_factor=COURANT,
                              backend="cpu", precision="float64"),
                sources=[Source(component="Ez", wavelength=.55, pulse_cycles=1)])
    p.region.boundaries.x_max.kind = "pmc"
    half = Simulation(p, operator="corrected").run()
    p.region.boundaries.x_max.kind = "pec"
    p.region.size = (1.44, .84, .96)
    p.sources[0].center = (-.36, 0, 0)
    p.sources.append(p.sources[0].model_copy(update=dict(center=(.36, 0, 0), id="mirror")))
    full = Simulation(p, operator="corrected").run()
    for name in ("electric", "magnetic"):
        np.testing.assert_allclose(getattr(half, name), getattr(full, name)[:12], atol=2e-14)
    np.testing.assert_allclose(half.endpoint_fields["H_upper"], full.magnetic[12, :, :, 0].ravel(), atol=2e-14)


def test_reference_and_material_identities():
    from torchfdtd.identity import cache_key, reference_key

    p = scene()
    kw = material(p.region, "cpu")
    sim = Simulation(p, operator="hodge", **kw)
    before = sim.plan
    assert reference_key(before) != reference_key(Simulation(p).plan)
    kw["metric"].pairs[0, 7, 0, 3, 2] *= .8
    after = sim.plan
    assert reference_key(before) == reference_key(after)
    assert before.plan_hash != after.plan_hash and cache_key(before) != cache_key(after)
    assert sim.run().summary["plan_hash"] == after.plan_hash


def test_tfsf_refuses_a_scatterer_in_the_filter_halo():
    from benchmarks.tfsf_sources import box_project

    p = box_project()
    p.region.courant_factor = COURANT
    p.structures = [Structure(size=(.12, .2, .2), center=(.57, 0, 0))]
    with pytest.raises(ValueError, match="homogeneous"):
        Simulation(p, operator="corrected").run()


def test_tensor_lorentz_and_pairs_use_the_same_boundary_as_the_project():
    p = project()
    p.region.precision = "float64"
    p.region.steps = 96
    kw = material(p.region, "cpu")
    # Constant transverse coefficients isolate endpoint differences from
    # interpolation between staggered edges and the monitor centres.
    for a in (*kw["metric"].scales, kw["metric"].pairs, *kw["poles"].weights):
        a.copy_(a[..., :1, :1].clone().expand_as(a))
    raw = DifferentiableSimulation(p, operator="hodge")(**kw).numpy()
    plane = Simulation(p, operator="hodge", **kw).run().frequency_fields[0]["fields"] * 1e15
    np.testing.assert_allclose(raw[0].transpose(0, 3, 2, 1).reshape(plane.shape), plane,
                               rtol=1e-11, atol=1e-14)


def test_reject_uncalibrated_material_mesh_and_double_metric():
    p = scene()
    p.region.mesh_steps = (.06, .05, .06)
    with pytest.raises(ValueError, match="nonuniform"):
        Simulation(p, operator="corrected")
    p = scene()
    p.sources[1].wavelength = .3
    with pytest.raises(ValueError, match="fit band"):
        Simulation(p, operator="corrected")
    p = scene("ade")
    with pytest.raises(ValueError, match="vacuum"):
        Simulation(p, operator="hodge", **material(p.region, "cpu"))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["point", "octants", "poles", "bloch", "ade", "pmc", "tfsf"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_resident_cuda_parity_and_graph(kind, precision):
    p = scene(kind, precision=precision)
    if kind == "tfsf":
        from benchmarks.tfsf_sources import box_project
        p = box_project()
        p.region.steps, p.region.precision, p.region.courant_factor = 56, precision, COURANT
        p.structures = [Structure(kind="sphere", radius=.25)]
    def run(backend, **opts):
        p.region.backend = backend
        p.region.cuda_kernel = "torch" if backend == "cpu" or kind == "bloch" else "fused"
        kw = material(p.region, backend, kind == "octants") if kind in ("poles", "bloch", "octants") else {}
        return Simulation(p, operator="hodge", **kw).run(**opts)
    cpu = run("cpu")
    graph = run("cuda", cuda_graph_steps=3)
    eager = run("cuda", cuda_graph=False)
    assert graph.summary["cuda_graph_replays"] > 0
    assert graph.summary["cuda_kernel"] == ("torch" if kind == "bloch" else "fused")
    tol = 2e-5 if precision == "float32" else 3e-12
    for name in ("electric", "magnetic", "signals", "frames"):
        a, b = getattr(cpu, name), getattr(graph, name)
        np.testing.assert_allclose(a, b, rtol=tol, atol=tol)
        np.testing.assert_array_equal(b, getattr(eager, name))
    if kind == "pmc":
        for key, a in cpu.endpoint_fields.items():
            np.testing.assert_allclose(a, graph.endpoint_fields[key], rtol=tol, atol=tol)
    for a, b in zip(cpu.frequency_fields, graph.frequency_fields):
        for key in ("fields", "flux"):
            np.testing.assert_allclose(a[key], b[key], rtol=tol, atol=tol*np.max(abs(a[key])))
    if kind == "ade":
        fused = run("cuda", fused_ade=True)
        np.testing.assert_allclose(fused.electric, cpu.electric, rtol=tol, atol=tol)
