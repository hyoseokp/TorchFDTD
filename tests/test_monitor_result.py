"""Compact resident outputs, device-side reductions and the optional ADE path."""
import threading

import numpy as np
import pytest
import torch

from torchfdtd import (FieldMonitor, Material, MonitorResult, Result, Simulation,
                       SpectrumSettings, normalize_flux)
from test_multipole import multi_material
from test_run_control import decay_project
from test_solver import small


def scene(backend='cpu', precision='float32'):
    p = small(backend, '3d', precision)
    p.region.steps = 91
    p.region.snapshot_interval = 11
    p.region.run_control.check_interval = 17
    for normal in 'xyz':
        size = tuple(0 if c == normal else 1 for c in 'xyz')
        p.monitors.append(FieldMonitor(name=normal, normal=normal, center=(.8, .1, 0),
                                       size=size, record_fields=(), record_poynting=(),
                                       spectrum=SpectrumSettings(sampling='frequency', frequency_points=5, apodization='none')))
    p.monitors.append(FieldMonitor(name='fields', center=(.8, 0, 0),
                                   spectrum=SpectrumSettings(sampling='frequency', frequency_points=5, apodization='none')))
    return p


def check_results(full, compact):
    assert isinstance(full, Result) and full.frames.size and full.electric.size
    assert isinstance(compact, MonitorResult)
    assert not hasattr(compact, 'electric') and not hasattr(compact, 'frames')
    assert compact.summary['snapshot']['frames'] == 0
    for key in ('steps', 'diagnostics', 'termination_reason', 'field_peak', 'plan_hash'):
        assert compact.summary[key] == full.summary[key]
    np.testing.assert_array_equal(full.signals, compact.signals)
    np.testing.assert_array_equal(full.times, compact.times)
    assert compact.monitor_data() == full.monitor_data()
    assert len(compact.flux_data()) == len(full.flux_data())
    for a in full.frequency_fields:
        b = compact.field_monitor(a['id'])
        assert a['run_signature'] == b['run_signature']
        for name in ('frequency_hz', 'fields', 'poynting', 'weights'):
            np.testing.assert_array_equal(a[name], b[name])
        scale = max(np.max(np.abs(a['flux'])), 1e-100)
        np.testing.assert_allclose(a['flux'], b['flux'], rtol=1e-12, atol=scale*1e-13)


def test_compact_cpu_and_selection():
    p = scene()
    sim = Simulation(p)
    full, slim = sim.run(), sim.run(monitors_only=True)
    check_results(full, slim)
    assert np.any(slim.field_monitor('x')['flux'])
    normalize_flux(slim.field_monitor('x'), full.field_monitor('x'))
    with pytest.raises(ValueError, match='tangential'):
        normalize_flux(slim.field_monitor('x'), full.field_monitor('x'), subtract_incident=True)
    with pytest.raises(ValueError, match='progress'):
        sim.run(monitors_only=True, progress=lambda event: None)
    with pytest.raises(TypeError, match='boolean'):
        sim.run(monitors_only='yes')
    with pytest.raises(ValueError, match='CUDA'):
        sim.run(fused_ade=True)
    p.monitors = []
    with pytest.raises(ValueError, match='enabled'):
        Simulation(p).run(monitors_only=True)


def test_compact_no_diagnostics_and_cancellation():
    p = small()
    p.region.run_control.divergence_check = False
    sim = Simulation(p)
    check_results(sim.run(), sim.run(monitors_only=True))
    stop = threading.Event()
    stop.set()
    r = sim.run(cancel=stop, monitors_only=True)
    assert r.summary['cancelled'] and not len(r.times)
    assert r.summary['field_peak'] == 0


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


@gpu
@pytest.mark.parametrize('precision', ['float32', 'float64'])
@pytest.mark.parametrize('kernel', ['fused', 'torch'])
def test_compact_gpu_without_frame_or_volume_download(monkeypatch, precision, kernel):
    pytest.importorskip('cupy')
    p = scene('cuda', precision)
    p.region.cuda_kernel = p.region.cuda_monitor_kernel = kernel
    sim = Simulation(p)
    full = sim.run()
    copies = []
    original = torch.Tensor.cpu

    def trace(tensor, *args, **kwargs):
        if tensor.is_cuda:
            copies.append(tuple(tensor.shape))
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, 'cpu', trace)
    slim = sim.run(monitors_only=True, cuda_graph_steps=8)
    check_results(full, slim)
    assert slim.summary['diagnostic_readbacks'] == 1
    assert (6, 3) in copies
    assert all(len(shape) < 4 for shape in copies)
    assert tuple(full.frames.shape[1:]) not in copies
    # The plan also verifies small 3D coefficient arrays during setup.
    # Only the full-field monitor should download its DFT plane.
    for normal in 'xyz':
        assert (5, len(slim.field_monitor(normal)['weights']), 4) not in copies
    assert (5, len(slim.field_monitor('fields')['weights']), 6) in copies


@gpu
def test_compact_gpu_decay_and_batched_diagnostics():
    pytest.importorskip('cupy')
    p = decay_project('cuda', 'fused')
    sim = Simulation(p)
    full = sim.run()
    assert full.summary['termination_reason'] == 'decayed'
    compact = sim.run(monitors_only=True, cuda_graph_steps=8)
    check_results(full, compact)
    assert compact.summary['diagnostic_readbacks'] == len(compact.summary['diagnostics'])
    p.region.run_control.auto_shutoff = False
    p.region.run_control.check_interval = 1
    p.region.steps = 263
    sim = Simulation(p)
    compact = sim.run(monitors_only=True)
    check_results(sim.run(), compact)
    assert compact.summary['diagnostic_readbacks'] == 2


@gpu
def test_compact_gpu_diagnostic_errors_retain_step():
    pytest.importorskip('cupy')
    p = small('cuda')
    p.region.run_control.field_limit = 1e-10
    p.region.run_control.check_interval = 25
    with pytest.raises(FloatingPointError, match='diagnostic step 25'):
        Simulation(p).run(monitors_only=True)
    from torchfdtd.cuda_diagnostics import DeferredChecks
    from torchfdtd.run_control import DecayDecision

    class BadReduction:
        output = torch.zeros(3, dtype=torch.float64, device='cuda')

        def _launch(self):
            pass

    d = DeferredChecks(BadReduction(), DecayDecision(p.region.run_control, 0., 1.), 3)
    d.record(25, final=False)
    d.diagnostics.output[2] = 1
    d.record(50, final=False)
    d.diagnostics.output.zero_()
    with pytest.raises(FloatingPointError, match='diagnostic step 50'):
        d.record(75, final=True)


@gpu
@pytest.mark.parametrize('sampling', ['cell', 'yee'])
@pytest.mark.parametrize('precision', ['float32', 'float64'])
@pytest.mark.parametrize('poles', [1, 3])
def test_fused_material_correction(sampling, precision, poles):
    pytest.importorskip('cupy')
    p = small('cuda', '3d', precision)
    p.region.cuda_kernel = 'fused'
    p.region.material_sampling = sampling
    m = multi_material() if poles == 3 else Material(name='metal', model='drude', epsilon_inf=2.3)
    p.materials.append(m)
    p.structures[0].material = m.name
    sim = Simulation(p)
    expected = sim.run()
    actual = sim.run(fused_ade=True, cuda_graph_steps=8)
    assert actual.summary['fused_ade']
    for key in ('signals', 'electric', 'magnetic'):
        a, b = getattr(expected, key), getattr(actual, key)
        assert np.max(np.abs(a)) > 0
        tol = 5e-5 if precision == 'float32' else 1e-12
        np.testing.assert_allclose(b, a, rtol=tol, atol=tol*np.max(np.abs(a)))
    compact = sim.run(monitors_only=True, fused_ade=True, cuda_graph=False)
    check_results(actual, compact)
