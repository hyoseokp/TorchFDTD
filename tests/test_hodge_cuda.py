import pytest
import torch
from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import HodgeGrid, Metric, Lorentz

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def case(dtype):
    g = HodgeGrid((7, 6, 24), 0.06, 41, 5, 16, (0.55, 0.63, 0.74), 3)
    gen = torch.Generator().manual_seed(77)
    rand = lambda s: torch.rand(s, generator=gen, dtype=dtype)
    wave = rand((g.steps,)) - 0.5
    t = rand((2, 25, 8, 6, 6, 7)) * 0.015
    t[:, :, :, :3] += 0.5
    w = tuple(0.1 * rand(s) for s in g.edge_shapes(2))
    for a in w:
        a[:, :9] = a[:, 15:] = 0
    return g, wave, t, w


def poles(w):
    return Lorentz(((0.1, 0.3), (0.15, 0.8)), w, (0.001, -0.02, 0.001, 0.003, 0.004, 0.006))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_forward(dtype):
    g, wave, t, w = case(dtype)
    ref = DifferentiableSimulation(g, operator="hodge", wave=wave, polarization="y")
    cu = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda", polarization="y")
    r = ref(metric=Metric(1.5, t), poles=poles(w))
    a = cu(metric=Metric(1.5, t.cuda()), poles=poles(tuple(v.cuda() for v in w)))
    assert (a.cpu() - r).norm() / r.norm() < (5e-6 if dtype == torch.float32 else 1e-13)


def gradients(sim, t, w, option=None):
    args = tuple(v.to(sim.schedule().device).detach().requires_grad_() for v in (t, *w))
    out = sim(metric=Metric(1.5, args[0]), poles=poles(args[1:]), cuda=option)
    loss = out.abs().square().sum() + out.imag.sum()
    return (out.detach(), *torch.autograd.grad(loss, args))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_transpose_cuda(dtype):
    g, wave, t, w = case(dtype)
    ref = gradients(DifferentiableSimulation(g, operator="hodge", wave=wave, chunk=7), t, w)
    got = gradients(DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda", chunk=7), t, w)
    for x, y in zip(ref, got):
        # Wz has norm 1.6e-5 and both FP32 paths lose ~1e-5 relatively
        # against FP64. Use an absolute floor only at that scale.
        rel, absolute = (3e-6, 4e-10) if dtype == torch.float32 else (2e-13, 1e-18)
        assert (y.cpu() - x).norm() < rel * x.norm() + absolute


@pytest.mark.parametrize(
    "trace,segments,graph", [("device", 1, True), ("cpu", 1, False), ("device", 3, False)]
)
def test_reverse_cuda(trace, segments, graph):
    from torchfdtd.hodge import CUDAOptions

    g, wave, t, w = case(torch.double)
    sim = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda", chunk=9)
    options = CUDAOptions((7, 17), trace, segments, graph)
    for k in range(3 if graph else 1):
        t = t * 0.999
        ref = gradients(sim, t, w)
        got = gradients(sim, t, w, options)
        torch.testing.assert_close(ref[0], got[0], rtol=1e-13, atol=1e-13)
        for x, y in zip(ref[1:], got[1:]):
            a, b = x[:, 8:17], y[:, 8:17]
            assert (a - b).norm() / a.norm() < 2e-10
        assert sim._planes._cuda[1].last_drift < 1e-11
    if graph:
        assert any(sim._planes._cuda[1]._graphs.values())


def test_cuda_active():
    from torchfdtd.hodge import CUDAOptions

    g, wave, t, w = case(torch.double)
    sim = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda")
    with pytest.raises(ValueError, match="cover"):
        gradients(sim, t, w, CUDAOptions(active=(6, 18)))
    t[:, :9, :, 3:] = t[:, 15:, :, 3:] = 0
    ref = gradients(sim, t, w)
    got = gradients(sim, t, w, CUDAOptions(active=(6, 18)))
    torch.testing.assert_close(ref[0], got[0])
    for x, y in zip(ref[1:], got[1:]):
        torch.testing.assert_close(x[:, 9:15], y[:, 9:15], rtol=1e-10, atol=1e-12)
    # Octants on the lowest active plane would lose their coupling to the Ez half plane below it.
    with pytest.raises(ValueError, match="lowest plane"):
        sim(metric=Metric(1.5, t.cuda()), cuda=CUDAOptions(active=(9, 14)))


@pytest.mark.parametrize("owned", [2, 3])
def test_fused_strip_halos(owned):
    from torchfdtd.hodge import CUDAOptions
    from torchfdtd.hodge.strips import GH, LocalComm, ghosted, run_strips

    g, wave, t, w = case(torch.double)
    sim = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda")
    ref = gradients(sim, t, w, CUDAOptions((7, 17)))
    t = t.cuda().requires_grad_()
    w = tuple(v.cuda().requires_grad_() for v in w)
    s, o, _ = Metric(1.5, t).assemble(sim._planes)
    cys, inputs = [], []
    for start in range(0, g.shape[1], owned):
        cy = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda")._planes._backend(poles(w))
        cy.ny = owned + 2 * GH
        cys.append(cy)

        def cut(v):
            return ghosted(v, start, start + owned)

        inputs.append((*map(cut, s), cut(o), tuple(map(cut, w))))
    with pytest.raises(ValueError, match="pole support"):
        run_strips(LocalComm(), cys, inputs, reverse=(9, 17))
    y = torch.cat(run_strips(LocalComm(), cys, inputs, reverse=(7, 17)), dim=-2)
    grads = torch.autograd.grad(y.abs().square().sum() + y.imag.sum(), (t, *w))
    torch.testing.assert_close(y, ref[0], rtol=1e-12, atol=1e-14)
    for a, b in zip(grads, ref[1:]):
        torch.testing.assert_close(a[:, 8:17], b[:, 8:17], rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("width", [2, 3, 6])
def test_bloch_profile_adjoint(width):
    from torchfdtd.hodge.profiles import GH, ProfiledCUDA

    g, wave, t, _ = case(torch.double)
    g = HodgeGrid((width, width, g.nz), g.dx, g.steps, g.source_z, g.monitor_z, g.wavelengths, g.pml)
    data = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda").schedule()
    sim = ProfiledCUDA(data, g.fit.k0, g.fit.n0, 9, dx=g.dx, sponge=.03 if width == 2 else .06)
    t = t[..., :width, :width].cuda().requires_grad_()
    profile = torch.ones((2, 2, width, width), device="cuda", dtype=t.dtype)
    y = sim.run(t, profile)
    sim.set_bloch([[0.0, 0.0], [0.0, 0.0]])
    torch.testing.assert_close(y, sim.run(t, profile), rtol=1e-10, atol=1e-12)
    sim.set_bloch([[0.17, -0.4], [-0.32, 0.19]])
    drive = sim.bloch_phase()

    # Exercise both axes, corners and multiple wraps with a known Ex wave.
    state = sim.new_state(2 * len(t))
    arrays = [state[k] for k in ("Ex", "Ey", "Ez")]
    wave_parts = torch.cat((drive[:, 0].real, drive[:, 0].imag))[:, None]
    for field in arrays:
        field[..., GH:-GH, GH:-GH].copy_(wave_parts)
    sim.refresh(arrays)
    i = torch.arange(-GH, width + GH, dtype=t.dtype, device=t.device)
    x, y = sim.theta.unbind(1)
    phase = x[:, None, None] * (i + .5) + y[:, None, None] * i[:, None]
    expected = torch.exp(1j * phase / width)[:, None]
    for field in arrays:
        actual = torch.complex(*field.chunk(2))
        torch.testing.assert_close(actual, expected.expand_as(actual), rtol=1e-13, atol=1e-14)

    def objective(t):
        return sim.run(t, drive).abs().square().sum()

    loss = objective(t)
    # A subsequent phase change must not alter this backward.
    sim.set_bloch(None)
    (grad,) = torch.autograd.grad(loss, t)
    sim.set_bloch([[0.17, -0.4], [-0.32, 0.19]])
    with torch.no_grad():
        d = t * 0.17
        h = 1e-5
        fd = (objective(t + h * d) - objective(t - h * d)) / (2 * h)
        torch.testing.assert_close((grad * d).sum(), fd, rtol=1e-6, atol=1e-10)


def test_inference_schedule_and_invalid_intervals():
    from torchfdtd.hodge import CUDAOptions

    g, wave, t, _ = case(torch.float32)
    with torch.inference_mode():
        sim = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda")
        material = Metric(1.5, t.cuda())
        first = sim(metric=material)
        assert first.abs().max() > 0
        sim.schedule().wave.zero_()
        assert sim(metric=material).count_nonzero() == 0
        for options in (CUDAOptions(reverse=(7, 17.5)), CUDAOptions(active=(True, 20))):
            with pytest.raises(ValueError, match="integer plane"):
                sim(metric=material, cuda=options)


def test_staggered_permittivity_gradient_cuda():
    g, wave, _, _ = case(torch.double)
    gen = torch.Generator().manual_seed(552)
    eps = tuple(
        (1.4 + torch.rand(s, dtype=wave.dtype, generator=gen)).requires_grad_() for s in g.edge_shapes()
    )
    cpu = DifferentiableSimulation(g, operator="hodge", wave=wave, chunk=10)
    gpu = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda", chunk=10)

    def grad(sim):
        y = sim(epsilon=tuple(v.to(sim.schedule().device) for v in eps))
        return torch.autograd.grad(y.abs().square().sum(), eps)

    for a, b in zip(grad(cpu), grad(gpu)):
        torch.testing.assert_close(a, b, atol=1e-14, rtol=1e-11)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_coupled_ritz_screen(dtype):
    from torchfdtd.hodge.stability import pole_ratio

    g, wave, t, w = case(dtype)
    sim = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda")
    s, o, _ = Metric(1.5, t.cuda()).assemble(sim._planes)
    pole = poles(tuple(v.cuda() for v in w))
    backend = sim._planes._backend(pole)
    expected = pole_ratio(g, s, o, pole, iterations=24)
    backend.active = (7, 17)
    for graph in (False, True):
        backend.graph = graph
        actual = pole_ratio(g, s, o, pole, iterations=24, backend=backend)
        assert backend.active == (7, 17)
        tol = 3e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def test_low_level_schedule_and_edges():
    from torchfdtd.hodge import cuda

    g, wave, _, _ = case(torch.double)
    sim = DifferentiableSimulation(g, operator="hodge", wave=wave.cuda(), engine="cuda")
    data = sim.schedule()
    cy = cuda.CudaYee(data, g.fit.k0, g.fit.n0)
    eps = tuple(sim.schedule().wave.new_full(s, 1.4) for s in g.edge_shapes())
    expected = sim(epsilon=eps)
    y = cuda.run_edges(cy, *(v.reciprocal() for v in eps))
    torch.testing.assert_close(y, expected, rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError, match="positive finite"):
        cuda.run_edges(cy, -eps[0], eps[1], eps[2])


@pytest.mark.parametrize("pml,irregular,ne,nh", [(0, False, 0, 0), (3, False, 5, 4), (3, True, 4, 3)])
def test_compact_cpml_without_curl_storage(pml, irregular, ne, nh):
    from dataclasses import replace

    grid, wave, t, _ = case(torch.double)
    grid = replace(grid, pml=pml)
    ref = DifferentiableSimulation(grid, operator="hodge", wave=wave, chunk=9)
    sim = DifferentiableSimulation(grid, operator="hodge", wave=wave.cuda(), engine="cuda", chunk=9)
    if irregular:
        for obj in (ref, sim):
            obj.schedule().cpml[1][2].zero_()
            obj.schedule().cpml[3][-2].zero_()
    cy = sim._planes._backend(None)
    assert (cy.ne, cy.nh) == (ne, nh)
    state = cy.new_state(2)
    fields = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    memories = ("Pex", "Pey", "Phx", "Phy")
    for name, planes in zip(memories, (ne, ne, nh, nh)):
        src, dst = state[name], state[name + "_next"]
        assert src.shape == dst.shape == (2, planes, 6, 7)
        assert src.is_contiguous() and dst.is_contiguous()
        if planes:
            assert src.data_ptr() != dst.data_ptr()
    # The only persistent volumes are E and H. Both CPML banks are compact.
    assert not hasattr(cy, "buffers")
    volume = sum(state[k].numel() for k in fields)
    assert volume == 2 * 3 * (2 * grid.nz + 1) * 6 * 7
    assert sum(v.numel() for v in state.values()) == volume + 2 * 4 * (ne + nh) * 6 * 7

    def solve(obj):
        coeff = t.to(obj.schedule().device).detach().requires_grad_()
        y = obj(metric=Metric(1.5, coeff))
        return y.detach(), torch.autograd.grad(y.abs().square().sum(), coeff)[0]

    for a, b in zip(solve(ref), solve(sim)):
        torch.testing.assert_close(a, b.cpu(), rtol=2e-11, atol=1e-13)


def test_symmetric_reproduction_uses_pec_ends():
    from dataclasses import replace

    g, wave, t, w = case(torch.double)
    paper = replace(g, pml_profile="symmetric")
    cpu = DifferentiableSimulation(paper, operator="hodge", wave=wave)
    gpu = DifferentiableSimulation(paper, operator="hodge", wave=wave.cuda(), engine="cuda")
    assert not cpu.schedule().g.open_cpml
    for x, y in zip(gradients(cpu, t, w), gradients(gpu, t, w)):
        torch.testing.assert_close(y.cpu(), x, rtol=2e-12, atol=1e-15)


@pytest.mark.parametrize("axis", [0, 1])
def test_staggered_mirror_halo(axis):
    # Two ghost cells, an odd node, an even half cell and an odd half cell.
    g = HodgeGrid((11, 10, 16), 0.06, 8, 4, 12, (0.55,))
    cy = DifferentiableSimulation(g, operator="hodge", wave=torch.ones(8, device="cuda", dtype=torch.float64), engine="cuda")._planes._backend(None)
    st = cy.new_state(2)
    arrays = (st["Ex"], st["Ey"], st["Ez"])
    kinds = (4, 2, 7)
    gen = torch.Generator(device="cuda").manual_seed(34)
    for v in arrays:
        v.normal_(generator=gen)
    original = tuple(x.clone() for x in arrays)
    cy.mirror_halo(arrays, axis, kinds)
    for a, v, k in zip(arrays, original, kinds):
        a, v = a.movedim(-axis - 1, -1), v.movedim(-axis - 1, -1)
        half = bool(k & 2)
        odd = bool(k & 4)
        for i in range(v.shape[-1]):
            x = i + 0.5 * half
            hi = v.shape[-1] - 3
            if not half and odd and i in (2, hi):
                expected = torch.zeros_like(v[..., i])
            elif x < 2 or x > hi:
                src = 2 * (2 if x < 2 else hi) - i - int(half)
                expected = (-1 if odd else 1) * v[..., src]
            else:
                expected = v[..., i]
            torch.testing.assert_close(a[..., i], expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="staggering"):
        cy.mirror_halo(arrays, axis, (4, 2, 6))
