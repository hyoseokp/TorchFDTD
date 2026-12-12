import pytest
import torch
from torchfdtd.hodge import HodgeGrid, HodgeSimulation, Metric, Lorentz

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
    ref = HodgeSimulation(g, wave, polarization="y")
    cu = HodgeSimulation(g, wave.cuda(), engine="cuda", polarization="y")
    r = ref.run(metric=Metric(1.5, t), poles=poles(w))
    a = cu.run(metric=Metric(1.5, t.cuda()), poles=poles(tuple(v.cuda() for v in w)))
    assert (a.cpu() - r).norm() / r.norm() < (5e-6 if dtype == torch.float32 else 1e-13)
