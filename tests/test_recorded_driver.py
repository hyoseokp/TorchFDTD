"""Resident observation blocks, reconstruction retries and cancellation on CPU."""
import pytest
import torch

from torchfdtd import DifferentiableResult, ReversibleCPMLPlaneSimulation
from torchfdtd.adjoint_run import drain, forward_steps, reverse_steps
from torchfdtd.adjoint_spectrum import SpectralObservation
from torchfdtd.differentiable import _System
from torchfdtd.reversible_cpml import PointObservations, PointSeeds
from torchfdtd.reversible_trace import TraceArchive
from test_reversible_cpml import fixture
from test_reversible_lorentz_api import configuration, declaration


@pytest.mark.parametrize("bound", [False, True])
def test_dft_blocks_cross_replay_boundaries(bound):
    project, epsilon, _ = fixture(17)
    region = project.region
    region.precision = "float64"
    epsilon = epsilon.double()
    system = _System(project, epsilon)
    components = tuple(m.component for m in project.monitors)
    frequency = torch.tensor([.022, .058], dtype=epsilon.dtype) / region.time_step
    spectral = SpectralObservation(epsilon, region, components, frequency, block_size=5)
    observations = PointObservations(system, spectral)
    history = []

    def advance(n, frame):
        system.advance(n, n + 1)
        history.append(system.observe(system.state()))

    # Neither the restart points nor the last step coincide with a DFT block.
    bounds = [(0, 3), (3, 12), (12, region.steps)]
    for start, stop in bounds:
        drain(forward_steps(start, stop, advance, observe=observations))
    data = torch.stack(history).requires_grad_()
    expected = DifferentiableResult(data, region.time_step, components).spectrum(frequency)
    torch.testing.assert_close(observations.signals / region.time_step, expected / region.time_step,
                               rtol=1e-12, atol=1e-13)

    seed = torch.randn(len(components), 2, dtype=expected.dtype,
                       generator=torch.Generator().manual_seed(851)).T / region.time_step
    reference, = torch.autograd.grad(expected, data, seed)
    buffer = torch.empty_like(observations.samples) if bound else None
    seeds = PointSeeds(seed, spectral, region.steps, buffer=buffer)
    actual = torch.empty_like(reference)

    def transpose(n, frame, row):
        if bound:
            assert seeds.buffer is buffer
        actual[n].copy_(seeds.buffer[row])

    for start, stop in reversed(bounds):
        drain(reverse_steps(start, stop, transpose, seeds=seeds))
    assert seeds.blocks == 4
    torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("lorentz", [False, True])
def test_recorded_plane_cancellation_and_retained_seed_retry(monkeypatch, lorentz):
    project = configuration(True, planes=True)
    project.region.steps = 23
    model = ReversibleCPMLPlaneSimulation(project, material=declaration(2) if lorentz else None,
                                         quadrature_counts={"plane": (2, 2)})
    parameter = torch.full(project.region.shape, .43 if lorentz else 1.4, requires_grad=True)
    fixed = torch.ones_like(parameter)

    def solve():
        return model(parameter, [4e14], fixed_epsilon=fixed, block_size=7)["plane"]

    closed = []
    close = TraceArchive.close

    def cancel(self, n):
        raise RuntimeError("cancelled during recording")

    def track_close(self):
        close(self)
        closed.append(self.state)

    with monkeypatch.context() as patch:
        patch.setattr(TraceArchive, "commit", cancel)
        patch.setattr(TraceArchive, "close", track_close)
        with pytest.raises(RuntimeError, match="cancelled during recording"):
            solve()
    assert closed == ["closed"]
    result = solve()
    with torch.no_grad():
        assert torch.equal(solve().fields, result.fields)
    loss = (result.fields / project.region.time_step).abs().square().sum()
    transpose = SpectralObservation.transpose

    def interrupted(self, seed, start, stop):
        if start == 7:
            raise RuntimeError("cancelled during transpose")
        return transpose(self, seed, start, stop)

    with monkeypatch.context() as patch:
        patch.setattr(SpectralObservation, "transpose", interrupted)
        with pytest.raises(RuntimeError, match="cancelled during transpose"):
            torch.autograd.grad(loss, parameter, retain_graph=True)
    assert result.report["backward_calls"] == 0
    first, = torch.autograd.grad(loss, parameter, retain_graph=True)
    second, = torch.autograd.grad(loss, parameter)
    assert torch.equal(first, second) and first.abs().max() > 0
    assert result.report["backward_calls"] == 2
    assert result.report["last_backward"]["regenerated_seed_blocks"] == 4
