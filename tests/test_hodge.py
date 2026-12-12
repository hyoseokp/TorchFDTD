"""Checks independent of CuPy and of the research repository."""

import math

import numpy as np
import pytest
import torch

from torchfdtd.hodge import GENERAL, Fit, HodgeGrid, HodgeSimulation, phase_velocity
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
    sim = HodgeSimulation(g, torch.linspace(0.1, 1, g.steps, dtype=dtype), chunk=4)

    def objective(n):
        eps = tuple(n.expand(s) for s in g.edge_shapes())
        return sim.run(epsilon=eps).abs().square().sum()

    x = torch.tensor(1.8, dtype=dtype, requires_grad=True)
    (grad,) = torch.autograd.grad(objective(x), x)
    step = 0.002 if dtype == torch.float32 else 0.00001
    with torch.no_grad():
        fd = (objective(x + step) - objective(x - step)) / (2 * step)
    assert abs(grad / fd - 1) < (0.002 if dtype == torch.float32 else 1e-7)
    with pytest.raises(ValueError, match="index"):
        objective(x * 8)
