"""Checks independent of CuPy and of the research repository."""

import dataclasses
import math

import numpy as np
import pytest
import torch

from torchfdtd import DifferentiableSimulation, Simulation
from torchfdtd.hodge import GENERAL, Fit, HodgeGrid, phase_velocity
from torchfdtd.hodge.simulation import curl_e, curl_h
from torchfdtd.hodge.stencils import bounds, stencil, symbol


def grid(**kw):
    return HodgeGrid(
        **(
            dict(shape=(5, 4, 12), dx=0.06, steps=13, source_z=3, monitor_z=8, wavelengths=(0.55, 0.7), pml=2)
            | kw
        )
    )


def inner(a, b):
    return sum((u * v).sum() for u, v in zip(a, b))


def test_dispersion_and_cfl():
    assert 0.9799 < GENERAL.cfl() < 0.981
    assert bounds(GENERAL.n0)[0] > 0.94
    # Both transverse branches, a sphere of incident directions and eight media.
    k = np.random.default_rng(17).normal(size=(2048, 3))
    k /= np.linalg.norm(k, axis=-1)[:, None]
    for n in (1.0, 1.2, 1.444, 1.75, 2.0, 2.5, 3.0, 3.5):
        v = phase_velocity(k * (2 * np.pi / max(3.5, 410 / 60 / n)), GENERAL, n)
        assert np.max(abs(v - 1)) < 0.004
    for bad in (
        dict(courant=0.41),
        dict(dx=0.09),
        dict(wavelengths=(0.399,)),
        dict(pml=6),
        dict(source_z=0),
        dict(shape=(1, 1, 1)),
    ):
        with pytest.raises(ValueError):
            grid(**bad)
    with pytest.raises(ValueError, match="CFL"):
        Fit((0.0,) * 6, (0.0,) * 6, 0.6, 2.0, 6.0, 3.0).cfl()
    with pytest.raises(ValueError, match="positive symbol"):
        Fit((-1.0,) * 6, (0.0,) * 6, 0.42, 2.0, 6.0, 3.0)
    # Scale invariance, with separate medium-resolution check.
    GENERAL.validate(0.12, 0.42, (1.5,), 3.5)
    with pytest.raises(ValueError, match="wavelength"):
        GENERAL.validate(0.12, 0.42, (1.4,), 3.5)


@pytest.mark.parametrize("axis", range(3))
def test_25_taps_are_a_principal_submatrix(axis):
    # Independent periodic symbol on a larger z interval followed by restriction.
    gen = torch.Generator().manual_seed(27)
    f = torch.randn(2, 7, 8, 9, dtype=torch.double, generator=gen)
    padded = torch.nn.functional.pad(f, (0, 0, 0, 0, 2, 2))
    ks = [(2 * torch.sin(math.pi * torch.fft.fftfreq(n, dtype=f.dtype))) ** 2 for n in padded.shape[-3:]]
    s = list(reversed(torch.meshgrid(*ks, indexing="ij")))
    p = s.pop(axis)
    for c in (GENERAL.k0, GENERAL.n0):
        ref = torch.fft.ifftn(
            torch.fft.fftn(padded, dim=(-3, -2, -1)) * symbol(c, p, *s), dim=(-3, -2, -1)
        ).real[:, 2:-2]
        torch.testing.assert_close(stencil(f, c, axis), ref, rtol=1e-13, atol=1e-13)
    delta = torch.zeros_like(f)
    delta[0, 3, 4, 4] = 1.0
    assert stencil(delta, GENERAL.n0, axis).count_nonzero() == 25


def test_incidence_and_gauss():
    gen = torch.Generator().manual_seed(3)
    x, y, z = [torch.randn(shape, generator=gen, dtype=torch.double) for shape in grid().edge_shapes()]
    x[:, [0, -1]], y[:, [0, -1]] = 0, 0
    h = tuple(torch.randn(u.shape, generator=gen, dtype=u.dtype) for u in (z, z, x))
    b, _ = curl_e((x, y, z))
    d, _ = curl_h(h)
    torch.testing.assert_close(inner(b, h), inner((x, y, z), d))
    div_b = b[0].roll(-1, -1) - b[0] + b[1].roll(-1, -2) - b[1] + b[2].diff(dim=1)
    div_d = (d[0] - d[0].roll(1, -1) + d[1] - d[1].roll(1, -2))[:, 1:-1] + d[2].diff(dim=1)
    assert max(div_d.abs().max(), div_b.abs().max()) < 1e-14


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_epsilon_gradient(dtype):
    g = grid()
    sim = DifferentiableSimulation(g, operator="corrected", wave=torch.linspace(0.1, 1, g.steps, dtype=dtype), chunk=4)

    def objective(n):
        eps = tuple(n.expand(s) for s in g.edge_shapes())
        return sim(epsilon=eps).abs().square().sum()

    x = torch.tensor(1.8, dtype=dtype, requires_grad=True)
    (grad,) = torch.autograd.grad(objective(x), x)
    step = 0.002 if dtype == torch.float32 else 0.00001
    with torch.no_grad():
        fd = (objective(x + step) - objective(x - step)) / (2 * step)
    assert abs(grad / fd - 1) < (0.002 if dtype == torch.float32 else 1e-7)
    with pytest.raises(ValueError, match="index"):
        objective(x * 8)


def test_taper_gradient_on_every_run():
    g = grid()
    taper = torch.linspace(0.5, 1, g.steps, dtype=torch.double, requires_grad=True)
    sim = DifferentiableSimulation(g, operator="corrected", wave=torch.linspace(0.1, 1, g.steps, dtype=torch.double), taper=taper, chunk=4)
    eps = tuple(torch.full(s, 2.0, dtype=torch.double) for s in g.edge_shapes())
    grads = [torch.autograd.grad(sim(epsilon=eps).abs().square().sum(), taper)[0] for _ in range(2)]
    torch.testing.assert_close(grads[0], grads[1])
    assert grads[0].abs().sum() > 0


def test_octants_reciprocity_and_smoothing():
    from torchfdtd.hodge import Metric, classical
    from torchfdtd.hodge.metrics import electric

    g = grid()
    sim = DifferentiableSimulation(g, operator="hodge", wave=torch.ones(g.steps, dtype=torch.double))
    gen = torch.Generator().manual_seed(8)
    eps = (1.2 + torch.rand((1, 36, 12, 15), generator=gen, dtype=torch.double)).requires_grad_()
    t = classical(eps)
    s, o, _ = Metric(1.5, t).assemble(sim._planes)
    assert o.shape == (1, 13, 12, 4, 5) and (o.abs().sum((0, 1, 3, 4)) > 0).all()
    a, b = [tuple(torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in s) for _ in range(2)]
    ka, kb = [electric(v, s, g.fit, o) for v in (a, b)]
    torch.testing.assert_close(inner(ka, b), inner(a, kb))
    assert inner(ka, a) > 0
    (grad,) = torch.autograd.grad(inner(ka, b), eps)
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    with pytest.raises(ValueError, match="positive definite"):
        Metric(1.5, -t).assemble(sim._planes)
    with pytest.raises(ValueError, match="positive scales"):
        Metric(1.5, scales=s, pairs=o + 1.0).assemble(sim._planes)


def test_ade_and_pair_directional_derivative():
    from torchfdtd.hodge import Metric, Lorentz

    g = grid()
    gen = torch.Generator().manual_seed(21)
    rnd = lambda s: torch.rand(s, generator=gen, dtype=torch.double)
    sim = DifferentiableSimulation(g, operator="hodge", wave=rnd((g.steps,)), chunk=5, polarization="y")
    shapes = g.edge_shapes()
    s = tuple(0.6 + 0.05 * rnd(shape) for shape in shapes)
    o = 0.002 * rnd((1, 13, 12, 4, 5))
    w = tuple(0.15 * rnd(shape) for shape in shapes)

    def objective(*args):
        poles = Lorentz(((0.12, 0.3), (0.18, 0.8)), args[4:], (0.001, -0.02, 0.001, 0.003, 0.004, 0.006))
        y = sim(metric=Metric(1.8, scales=args[:3], pairs=args[3]), poles=poles)
        return y.real.sum() + y.imag.sum()

    args = tuple(x.requires_grad_() for x in (*s, o, *w))
    grads = torch.autograd.grad(objective(*args), args)
    with torch.no_grad():
        for i, grad in enumerate(grads):
            d = rnd(grad.shape) * args[i]

            def along(h):
                return objective(*args[:i], args[i] + h * d, *args[i + 1 :])

            h = 1e-4
            torch.testing.assert_close(
                (grad * d).sum(), (along(h) - along(-h)) / (2 * h), rtol=2e-6, atol=1e-11
            )
        with pytest.raises(ValueError, match="Lorentz CFL"):
            sim(metric=Metric(1.8, scales=s), poles=Lorentz(((5000.0, 0.5),), w))


def test_operator_contract():
    from examples.hodge import project
    from torchfdtd.hodge import Metric

    p = project()
    for kwargs in (dict(operator="other"), dict(fit=GENERAL), dict(operator="corrected", metric=Metric(1))):
        with pytest.raises(ValueError, match="operator"):
            Simulation(p, **kwargs)
    with pytest.raises(TypeError, match="Fit"):
        Simulation(p, operator="corrected", fit=GENERAL.k0)
    with pytest.raises(TypeError, match="Metric"):
        Simulation(p, operator="hodge", metric=object())
    with pytest.raises(ValueError, match="hodge"):
        DifferentiableSimulation(p, operator="corrected")(metric=Metric(1))
    with pytest.raises(ValueError, match="wave"):
        DifferentiableSimulation(grid(), operator="corrected")
    with pytest.raises(ValueError, match="wave"):
        DifferentiableSimulation(p, operator="hodge", wave=torch.zeros(1))


def test_identity_corrected_fit_keeps_the_differentiable_plane_contract():
    from examples.hodge import project

    p = project()
    p.region.precision = "float64"
    p.region.steps = 48
    identity = dataclasses.replace(GENERAL, k0=(0.0,)*6, n0=(0.0,)*6)
    sim = DifferentiableSimulation(p, operator="corrected", fit=identity)
    nx, ny, nz = p.region.shape
    value = torch.tensor(1.2, dtype=torch.double, requires_grad=True)
    raw = sim(tuple(value.expand(1, k, ny, nx) for k in (nz+1, nz+1, nz)))
    assert raw.shape == (1, 3, 2, ny, nx) and raw.is_complex()
    grad, = torch.autograd.grad(raw.abs().square().sum(), value)
    assert grad.isfinite() and grad.abs() > 0


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("wall", ["pec", "pml"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_identity_uses_the_exact_yee_step(backend, wall, precision):
    from examples.hodge import project
    from torchfdtd import Monitor, Structure, Material

    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    p = project(backend)
    p.region.precision = precision
    for face in p.region.boundaries.pair(2):
        face.kind = wall
    p.monitors.append(Monitor(center=(0, 0, 0.24), component="Ex"))
    p.materials.append(Material(name="glass", index=1.53))
    p.structures.append(Structure(kind="sphere", material="glass", radius=0.16))
    identity = dataclasses.replace(GENERAL, k0=(0.0,) * 6, n0=(0.0,) * 6)
    expected = Simulation(p, operator="yee").run()
    assert np.max(abs(expected.signals)) > 0
    for sim in (Simulation(p), Simulation(p, operator="corrected", fit=identity)):
        got = sim.run()
        for key in ("electric", "magnetic", "signals", "frames", "times", "frame_steps"):
            assert getattr(got, key).tobytes() == getattr(expected, key).tobytes()
        assert got.frequency_fields[0]["fields"].tobytes() == expected.frequency_fields[0]["fields"].tobytes()


def test_tensor_project_coefficients():
    from examples.hodge import project
    from torchfdtd.hodge import Metric, Lorentz

    p = project()
    p.region.precision = "float64"
    p.region.steps = 40
    sim = DifferentiableSimulation(p, operator="hodge")
    nx, ny, nz = p.region.shape
    s = tuple(torch.full((1, k, ny, nx), 0.9, dtype=torch.float64, requires_grad=True)
              for k in (nz + 1, nz + 1, nz))
    metric = Metric(index=1.2, scales=s)
    poles = Lorentz(((0.12, 0.3),), tuple(x.detach() * 0.1 for x in s))
    y = sim(metric=metric, poles=poles)
    assert y.shape == (1, 3, 2, ny, nx)
    grads = torch.autograd.grad(y.abs().square().sum(), s)
    assert all(g.isfinite().all() for g in grads) and grads[0].abs().max() > 0
    with torch.no_grad():
        field = Simulation(p, operator="hodge", metric=metric, poles=poles).run()
        # The uniform sheet has no transverse interpolation error. The
        # standard plane integrates seconds, the raw tensor integrates fs.
        observed = torch.from_numpy(field.frequency_fields[0]["fields"]) * 1e15
        torch.testing.assert_close(observed, y[0].permute(0, 3, 2, 1).reshape_as(observed), rtol=2e-12, atol=1e-14)
        assert not torch.equal(y, sim(metric=metric))
    with pytest.raises(ValueError, match="exactly one"):
        sim(s, metric=metric)


def test_project_roundtrip_and_refusals():
    from examples.hodge import project

    p = project()
    before = p.model_dump_json()
    sim = Simulation(p, operator="corrected")
    assert p.model_dump_json() == before
    assert sim.project.region.shape == (10, 10, 30)
    field = sim.run().frequency_fields[0]["fields"]
    assert field.shape == (3, 100, 2) and np.max(abs(field)) > 1e-16
    p.sources[0].kind = "point"
    with pytest.raises(ValueError, match="sheet"):
        DifferentiableSimulation(p, operator="corrected")
    p.monitors[0].record_flux = True
    assert Simulation(p, operator="corrected").run().frequency_fields[0]["flux"] is not None
    p.sources[0].kind = "plane"
    with pytest.raises(ValueError, match="full xy"):
        DifferentiableSimulation(p, operator="hodge")
    p = project()
    p.monitors.append(p.monitors[0].model_copy(update={"id": "second"}))
    with pytest.raises(ValueError, match="one enabled sheet"):
        DifferentiableSimulation(p, operator="corrected")
    p = project()
    p.sources[0].size = (.3, .3, 0)
    with pytest.raises(ValueError, match="full plane"):
        DifferentiableSimulation(p, operator="corrected")
    p = project()
    p.region.courant_factor = 0.99
    with pytest.raises(ValueError, match="Fit requires"):
        Simulation(p, operator="corrected")


def test_lossless_energy_and_reconstruction():
    """Track D and B independently so the energy does not require a dense inverse."""
    from torchfdtd.hodge.metrics import electric
    from torchfdtd.hodge.stencils import filtered
    from torchfdtd.hodge.simulation import _add, _pec

    g = grid(pml=0)
    gen = torch.Generator().manual_seed(19)
    shapes = g.edge_shapes()
    rand = lambda shape: torch.randn(shape, dtype=torch.double, generator=gen)
    s = tuple(0.65 + 0.1 * rand(shape).tanh() for shape in shapes)
    pairs = rand((1, 13, 12, 4, 5)) * 0.001

    def proj(v):
        return (_pec(v[0]), _pec(v[1]), v[2])

    def k(d):
        return proj(electric(d, s, g.fit, pairs))

    def n(b):
        return filtered(b, g.fit.n0)

    def energy():
        return inner(d, e) + inner(b, h) + g.courant * inner(h, curl_e(e)[0])

    d = proj(tuple(rand(shape) for shape in shapes))
    b = tuple(rand(shapes[i]) for i in (2, 2, 0))
    e, h = k(d), n(b)
    before = e + h
    energy0 = energy()
    for _ in range(96):
        u = curl_h(h)[0]
        d, e = _add(d, u, g.courant), _add(e, k(u), g.courant)
        v = curl_e(e)[0]
        b, h = _add(b, v, -g.courant), _add(h, n(v), -g.courant)
    assert abs(energy() / energy0 - 1) < 2e-14
    for _ in range(96):
        h = _add(h, n(curl_e(e)[0]), g.courant)
        e = _add(e, k(curl_h(h)[0]), -g.courant)
    for x, y in zip(e + h, before):
        torch.testing.assert_close(x, y, rtol=1e-13, atol=2e-13)


def test_coupled_pole_limit_and_multiple_samples():
    from torchfdtd.hodge import Lorentz
    from torchfdtd.hodge.stability import pole_ratio

    # A large pole on just one member must not hide behind the other one.
    g = grid(shape=(3, 3, 6), steps=3, source_z=2, monitor_z=4, pml=0)
    eps = tuple(torch.ones(s, dtype=torch.double) for s in g.edge_shapes(2))
    weights = tuple(t.clone() for t in eps)
    for w in weights:
        w[0].zero_()
    poles = Lorentz(((40.0, 0.5),), weights)
    ratios = pole_ratio(g, eps, None, poles)
    assert ratios[0] < 1 < ratios[1]
    sim = DifferentiableSimulation(g, operator="hodge", wave=torch.ones(g.steps, dtype=torch.double))
    with pytest.raises(ValueError, match="Lorentz CFL"):
        sim(epsilon=eps, poles=poles)


def test_single_pole_spectral_limit():
    # For local K=N=M=I and omega0=0, the nonzero squared frequencies
    # shift by the oscillator strength. Check the spectral screen against
    # a closed-form PEC slab eigenvalue without assembling a Maxwell matrix.
    from torchfdtd.hodge import Lorentz
    from torchfdtd.hodge.stability import pole_ratio

    local = Fit((0.0,) * 6, (0.0,) * 6, 0.42, 2, 6, 3)
    g = grid(shape=(4, 4, 6), steps=3, source_z=2, monitor_z=4, pml=0, fit=local)
    s = tuple(torch.ones(shape, dtype=torch.double) for shape in g.edge_shapes())
    poles = Lorentz(((2.0, 0.0),), s)
    got = pole_ratio(g, s, None, poles)
    expected = (8 + 4 * math.cos(math.pi / (2 * g.nz)) ** 2 + 2) * g.courant**2 / 4
    assert abs(got.item() - expected) < 1e-11


def test_shared_cpml_endpoints():
    from examples.hodge import project
    from torchfdtd.boundaries import BoundaryDescription

    # Tensor grading has different electric and magnetic sampling locations.
    be, ce, bh, ch = BoundaryDescription.symmetric_cpml(24, 3, 0.42)
    assert (len(be), len(bh)) == (25, 24)
    for b, c in ((be, ce), (bh, ch)):
        np.testing.assert_array_equal(b, b[::-1])
        np.testing.assert_array_equal(c, c[::-1])
    np.testing.assert_allclose(be[0], np.exp(-3.2 * 0.42))
    np.testing.assert_allclose(ce[0], be[0] - 1)
    np.testing.assert_array_equal(ch[3:-3], 0.0)
    description = BoundaryDescription(project().region)
    tables = description.endpoint_cpml(2)
    for axis in (0, 1):
        eb, ec, hb, hc = description.endpoint_cpml(axis)
        assert (len(eb), len(hb)) == (11, 10)
        np.testing.assert_array_equal(ec, 0.0)
        np.testing.assert_array_equal(hc, 0.0)
    for forward in (False, True):
        b, c = tables[2 * int(forward) : 2 * int(forward) + 2]
        for segment in description.cpml[forward, 2, 0]:
            span = segment["slice"][2]
            start = span.start + int(not forward)
            stop = span.stop + int(not forward)
            np.testing.assert_array_equal(b[start:stop], segment["b"].ravel())
            np.testing.assert_array_equal(c[start:stop], segment["c"].ravel())
    # The tensor default is the grading of a default project face, without a Region.
    r = project().region
    uniform = BoundaryDescription.uniform_cpml(r.shape[2], r.pml_layers(2, 0), r.rectangular_courant)
    for a, b in zip(uniform, tables):
        np.testing.assert_array_equal(a, b)
    sim = DifferentiableSimulation(project(), operator="corrected")._planes
    for a, b in zip(sim.grid.cpml(sim.device, sim.dtype), sim.cpml):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    paper = dataclasses.replace(sim.grid, pml_profile="symmetric").cpml(sim.device, sim.dtype)
    assert not np.array_equal(paper[0].numpy(), sim.cpml[0].numpy())
