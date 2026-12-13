"""The same FP64 staggered tensor experiment through each adjoint schedule."""

from dataclasses import replace
from functools import lru_cache

import pytest
import torch

from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import CUDAOptions, Metric
from torchfdtd.hodge.strips import GH, LocalComm, ghosted, interior, strip_rows
from test_hodge_cuda import case, poles


TRACES = {"yee": "cpu", "corrected": "device", "hodge": "auto", "hodge-poles": "cpu"}
INTERVAL = (7, 17)


@pytest.mark.parametrize("count,owned", [(1, 2), (3, 2), (2, 3), (3, 4), (2, 7)])
def test_periodic_strip_exchange(count, owned):
    # Start with invalid ghosts. The outer rows on a narrow strip must
    # travel through its immediate neighbours before the next field step.
    assert GH == 4
    rows = count * owned
    fields = [torch.arange(2 * z * rows * 5).reshape(2, z, rows, 5) for z in (6, 6, 5)]
    reference, strips = [], []
    for s in range(count):
        start, stop = strip_rows(rows, count, s)
        reference.append(tuple(ghosted(v, start, stop) for v in fields))
        strip = tuple(torch.full_like(v, -1) for v in reference[-1])
        for dst, src in zip(strip, fields):
            interior(dst).copy_(src[..., start:stop, :])
        strips.append(strip)
    LocalComm.exchange(strips)
    torch.testing.assert_close(strips, reference, rtol=0, atol=0)


@pytest.mark.parametrize("width", [2, 3, 6])
def test_bloch_ghosts_follow_plane_wave_across_multiple_periods(width):
    from torchfdtd.hodge.profiles import _ghost_plan

    theta = torch.tensor([[.17, -.4], [-.32, .19]], dtype=torch.double)
    source, rotation = _ghost_plan(width, theta, theta.dtype)
    assert source.min() >= GH and source.max() < GH + width
    phase = 1j * theta.T[..., None] / width
    expected = torch.exp(phase * torch.cat((torch.arange(-GH, 0), torch.arange(width, width + GH))))
    actual = torch.view_as_complex(rotation) * torch.exp(phase * (source - GH))
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)


def _edges(grid):
    gen = torch.Generator().manual_seed(734)
    return tuple(1.4 + .4 * torch.rand(s, generator=gen, dtype=torch.double) for s in grid.edge_shapes())


def test_auto_reconstruction_reaches_the_grid_interval_check():
    from types import SimpleNamespace

    state = SimpleNamespace()
    CUDAOptions(reverse="auto", trace="auto", segments=2, strips=2).apply(state)
    assert not state.graph
    with pytest.raises(ValueError, match="integer plane"):
        CUDAOptions(reverse="unknown").apply(state)


@pytest.mark.parametrize("profile", ["default", "symmetric"])
def test_yee_uses_identity_on_the_supplied_grid(profile):
    grid, wave, _, _ = case(torch.double)
    # Neither the default fitted coefficients nor a hard-coded Courant
    # number may leak into the Yee schedule.
    g = replace(grid, courant=.37, fit=replace(grid.fit, courant=.37), pml_profile=profile)
    local = replace(g, fit=replace(g.fit, k0=(0.,) * 6, n0=(0.,) * 6))
    yee = DifferentiableSimulation(g, operator="yee", wave=wave)
    identity = DifferentiableSimulation(local, operator="corrected", wave=wave)
    fitted = DifferentiableSimulation(g, operator="corrected", wave=wave)
    schedule = yee.schedule()
    assert (schedule.g.n, schedule.g.ny, schedule.g.nz) == g.shape
    assert schedule.g.courant == g.courant and schedule.g.dt_s == g.dt_s
    assert schedule.g.open_cpml == g.open_cpml
    torch.testing.assert_close(schedule.cpml, g.cpml("cpu", wave.dtype), rtol=0, atol=0)
    edges = _edges(g)
    actual = yee(epsilon=edges)
    expected = identity(epsilon=edges)
    assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))
    assert not g.fit.identity and (actual - fitted(epsilon=edges)).norm() > 1e-5


def _forward(model, tensors, options=None):
    kwargs = {} if options is None else {"cuda": options}
    if len(tensors) == 3:
        return model(epsilon=tensors, **kwargs)
    return model(metric=Metric(1.5, tensors[0]), poles=poles(tensors[1:]), **kwargs)


def _loss(y):
    return y.abs().square().sum() + y.imag.sum()


def _vjp(model, values, options=None):
    tensors = tuple(v.to(model.schedule().device).detach().requires_grad_() for v in values)
    y = _forward(model, tensors, options)
    loss = _loss(y)
    gradients = torch.autograd.grad(loss, tensors, retain_graph=True)
    # Retaining the graph rules out PyTorch's ordinary freed-buffer error.
    with pytest.raises(RuntimeError, match="one backward"):
        torch.autograd.grad(loss, tensors)
    return y.detach().cpu(), tuple(v.cpu() for v in gradients)


@torch.no_grad()
def _differences(model, values):
    # Perturb only planes strictly inside the reverse interval. Check pole
    # weights separately so their smaller contribution cannot be masked.
    checks = []
    groups = [((0, 1, 2), .2)] if len(values) == 3 else [((0,), .2), ((1, 2, 3), 1.)]
    for group, scale in groups:
        direction = tuple(torch.zeros_like(v) for v in values)
        for i in group:
            direction[i][:, 9:15] = scale * values[i][:, 9:15]

        def loss(h):
            return _loss(_forward(model, tuple(x + h*d for x, d in zip(values, direction))))

        h = 2e-5
        finite = (loss(h) - loss(-h)) / (2*h)
        assert finite.abs() > 1e-6
        checks.append((direction, finite))
    return checks


def _check_derivatives(gradients, checks):
    for direction, finite in checks:
        derivative = sum((g * d).sum() for g, d in zip(gradients, direction))
        torch.testing.assert_close(derivative, finite, rtol=1e-7, atol=0)


@lru_cache(maxsize=None)
def _cpu(name):
    g, wave, octants, weights = case(torch.double)
    op = name.split("-")[0]
    values = tuple(v[:1] for v in (octants, *weights)) if name == "hodge-poles" else _edges(g)
    model = DifferentiableSimulation(g, operator=op, wave=wave, engine="torch", chunk=8)
    reference = _vjp(model, values)
    return g, wave, op, values, reference, _differences(model, values)


@pytest.mark.parametrize("name", TRACES)
def test_tensor_checkpoint_cpu(name):
    _, _, _, _, (y, gradients), checks = _cpu(name)
    assert y.dtype == torch.complex128 and y.norm() > 0
    _check_derivatives(gradients, checks)


def _capture(model, values, options, monkeypatch):
    # First warm the kernels, then capture a different material. The next
    # solve must copy fresh inputs into the very same two graphs.
    _vjp(model, values, options)
    _vjp(model, tuple(.999*v for v in values), options)
    cy = model._planes._cuda[1]
    graph, = (g for g in cy._graphs.values() if g is not None)
    assert graph.fwd is not None and graph.bwd is not None and not graph.pending
    calls = []
    replay = torch.cuda.CUDAGraph.replay

    def count(obj):
        if obj is graph.fwd or obj is graph.bwd:
            calls.append(obj)
        return replay(obj)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", count)
    return graph, calls


def _archives(monkeypatch):
    from torchfdtd.reversible_trace import TraceArchive

    records = []
    init = TraceArchive.__init__

    def record(self, *args, **kwargs):
        init(self, *args, **kwargs)
        assert self.archive.device.type == ("cuda" if self.trace == "device" else "cpu")
        assert self.archive.dtype == torch.double
        records.append((self.trace, self.shape))

    monkeypatch.setattr(TraceArchive, "__init__", record)
    return records


@pytest.mark.cuda
@pytest.mark.parametrize("name", TRACES)
@pytest.mark.parametrize("mode", ["checkpoint", "segments", "strips", "graph"])
def test_tensor_schedules_cuda(name, mode, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    g, wave, op, values, (expected, gradients), checks = _cpu(name)
    model = DifferentiableSimulation(g, operator=op, wave=wave.cuda(), engine="cuda", chunk=8)
    if mode == "checkpoint":
        options = CUDAOptions()
    elif mode == "graph":
        options = CUDAOptions(reverse=INTERVAL, graph=True)
        graph, calls = _capture(model, values, options, monkeypatch)
    else:
        trace = TRACES[name]
        strips = 2 if mode == "strips" else 1
        options = CUDAOptions(reverse="auto" if mode == "strips" else INTERVAL,
                              trace=trace, segments=2, strips=strips)
        records = _archives(monkeypatch)

    y, got = _vjp(model, values, options)
    torch.testing.assert_close(y, expected, rtol=2e-11, atol=1e-13)
    planes = slice(None) if mode == "checkpoint" else slice(8, 17)
    for actual, target in zip(got, gradients):
        torch.testing.assert_close(actual[:, planes], target[:, planes], rtol=2e-10, atol=1e-13)
    _check_derivatives(got, checks)
    if mode == "graph":
        assert calls == [graph.fwd, graph.bwd] and not graph.pending
    elif mode != "checkpoint":
        # Exact lengths for the two uneven segments, once per local grid.
        assert sorted(shape[0] for _, shape in records) == [20]*strips + [21]*strips
        allowed = ("cpu", "device") if trace == "auto" else (trace,)
        for location, shape in records:
            assert location in allowed
            assert shape[1:] == (6, 1, 6, 3 + 2 * GH if strips == 2 else 6, 7)


@pytest.mark.cuda
@pytest.mark.parametrize("op", ["yee", "corrected", "hodge"])
@pytest.mark.parametrize("field", ["wave", "taper"])
def test_cuda_rechecks_drive_gradients_after_backend_creation(op, field):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    g, wave, _, _ = case(torch.double)
    drive = dict(wave=wave.cuda(), taper=torch.ones_like(wave, device="cuda"))
    model = DifferentiableSimulation(g, operator=op, engine="cuda", **drive)
    edges = tuple(v.cuda() for v in _edges(g))
    model(epsilon=edges)
    drive[field].requires_grad_()
    with pytest.raises(ValueError, match="materials only"):
        model(epsilon=edges)


@pytest.mark.cuda
def test_strip_guards_before_reconstruction():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    g, wave, octants, _ = case(torch.double)
    model = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda")
    # The first active O couples to the half-plane just below the interval.
    octants[:, :9, :, 3:] = octants[:, 15:, :, 3:] = 0
    metric = Metric(1.5, octants[:1].cuda())
    options = CUDAOptions(reverse=INTERVAL, strips=2, active=(9, 14))
    with pytest.raises(ValueError, match="lowest plane"):
        model(metric=metric, cuda=options)
    for invalid in (replace(options, graph=True), replace(options, reverse=None)):
        with pytest.raises(ValueError, match="reverse reconstruction without graph replay"):
            model(metric=metric, cuda=invalid)


def test_yee_plane_project_selects_raw_observations_explicitly():
    from examples.hodge import project
    from torchfdtd import Simulation

    p = project()
    p.region.precision = "float64"
    raw = DifferentiableSimulation(p, CUDAOptions(), operator="yee")()
    resident = Simulation(p).run().frequency_fields[0]["fields"]
    expected = torch.from_numpy(resident) * 1e15
    torch.testing.assert_close(raw[0].permute(0, 3, 2, 1).reshape_as(expected), expected,
                               rtol=1e-13, atol=1e-14)


def test_fixed_filter_rejects_trainable_metadata():
    from torchfdtd.hodge import GENERAL

    coefficient = torch.tensor(.01, requires_grad=True)
    with pytest.raises(ValueError, match="materials only"):
        replace(GENERAL, k0=(coefficient, *GENERAL.k0[1:]))


@pytest.mark.cuda
def test_graph_tape_is_reserved_until_consumed_or_abandoned():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import gc

    g, wave, *_ = case(torch.double)
    model = DifferentiableSimulation(g, operator="yee", engine="cuda", wave=wave.cuda())
    opts = CUDAOptions(reverse=INTERVAL, graph=True)
    edges = tuple(x.cuda().requires_grad_() for x in _edges(g))

    def solve():
        return _loss(model(epsilon=edges, cuda=opts))

    reference = torch.autograd.grad(solve(), edges)
    first = solve()
    graph, = model._planes._cuda[1]._graphs.values()
    assert graph.pending
    second = solve()
    torch.testing.assert_close(torch.autograd.grad(second, edges), reference)
    assert graph.pending
    torch.testing.assert_close(torch.autograd.grad(first, edges), reference)
    assert not graph.pending
    abandoned = solve()
    assert graph.pending
    del abandoned
    gc.collect()
    assert not graph.pending
    torch.testing.assert_close(torch.autograd.grad(solve(), edges), reference)


@pytest.mark.cuda
def test_cached_graph_lifetime_follows_a_pending_backward():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import weakref

    g, wave, *_ = case(torch.double)
    model = DifferentiableSimulation(g, operator="yee", engine="cuda", wave=wave.cuda())
    opts = CUDAOptions(reverse=INTERVAL, graph=True)
    edges = tuple(x.cuda().requires_grad_() for x in _edges(g))
    expected = torch.autograd.grad(_loss(model(edges, cuda=opts)), edges)
    loss = _loss(model(edges, cuda=opts))
    backend = weakref.ref(model._planes._cuda[1])
    graph = weakref.ref(next(iter(backend()._graphs.values())))
    del model
    assert backend() is not None and graph().pending
    torch.testing.assert_close(torch.autograd.grad(loss, edges), expected)
    # No gc.collect(). Releasing graphs inside another capture invalidates it.
    del loss
    assert backend() is None and graph() is None
