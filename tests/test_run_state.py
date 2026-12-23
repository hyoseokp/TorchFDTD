"""A run that stops and continues from its saved state must give the result of an uninterrupted run bit for bit."""
import math
import threading

import numpy as np
import pytest
import torch

from torchfdtd import FieldMonitor, Monitor, RunState, Simulation, Source, SpectrumSettings
from torchfdtd.tuning import _result_digest
from test_cuda_multistep import scene
from test_dispersive_pml_absorber import slab_project
from test_solver import small

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


def project(backend='cpu', dimension='2d', precision='float64', walls=None, **settings):
    p = scene(dimension, precision, walls, **settings) if walls else small(backend, dimension, precision)
    p.region.backend = backend
    p.region.steps, p.region.snapshot_interval = 170, 37
    p.sources = [Source(component='Ez', center=(-.4, .1, 0), wavelength=1, pulse_cycles=1)]
    p.monitors = [Monitor(id='trace', component='Hy', center=(.5, .2, 0), time_downsample=3),
                  *(FieldMonitor(id=f'every {n}', normal='x', center=(.7, 0, 0), size=(0, 1, 1), time_downsample=n,
                                 dft_precision='float64' if n == 5 else 'field',
                                 spectrum=SpectrumSettings(sampling='frequency', frequency_points=3, apodization='none')) for n in (1, 5))]
    return p


def in_parts(p, state, **options):
    """Run in as many calls as it takes, each of which stops as soon as it has advanced."""
    parts = 0
    while True:
        result = Simulation(p).run(checkpoint=state, stop_after=0, **options)
        parts += 1
        assert result.summary['steps'] == len(result.signals)
        if result.summary['termination_reason'] != 'paused':
            return result, parts


def assert_equal(result, reference):
    assert _result_digest(result) == _result_digest(reference)
    for key in ('diagnostics', 'field_peak', 'steps', 'termination_reason', 'steps_per_launch'):
        assert result.summary[key] == reference.summary[key]


@pytest.mark.parametrize('place', ['memory', 'file'])
def test_stopped_cpu_runs_continue_to_the_same_result(tmp_path, place):
    p = project()
    p.region.steps, p.region.snapshot_interval = 21, 4
    p.region.run_control.check_interval = 5
    state = RunState() if place == 'memory' else tmp_path/'new folder'/'run.pt'
    result, parts = in_parts(p, state)
    assert parts == 21 and result.summary['resumed_from'] == 20
    assert_equal(result, Simulation(p).run())
    if place == 'file':
        assert [path.name for path in state.parent.iterdir()] == ['run.pt'] and RunState.load(state).steps == 20


def other_states(name, backend='cpu'):
    """Runs whose state is more than E, H and the CPML memories."""
    p = slab_project(backend=backend) if name == 'dispersive' else project(backend)
    p.region.steps, p.region.snapshot_interval, p.region.run_control.check_interval = 40, 9, 7
    if name == 'bloch':
        p.region.boundaries.y_min.kind = p.region.boundaries.y_max.kind = 'bloch'
        p.region.bloch_phase = 0, .4, 0
    if name == 'tfsf':
        p.sources = [Source(kind='tfsf', size=(1.8, 1.8, 0), component='Ez', wavelength=1, pulse_cycles=1)]
    if name == 'subpixel':
        p.region.material_sampling, p.region.interface_method = 'yee', 'subpixel'
    return p


@pytest.mark.parametrize('name', ['dispersive', 'bloch', 'tfsf', 'subpixel'])
def test_all_states_of_a_run_are_saved(tmp_path, name):
    p = other_states(name)
    result, parts = in_parts(p, tmp_path/'run.pt')
    assert parts == 40 and np.abs(result.signals).max() > 0
    assert_equal(result, Simulation(p).run())


def test_a_cancelled_run_keeps_its_state_and_intervals_save_it(tmp_path):
    p, path = project(), tmp_path/'run.pt'
    cancel = threading.Event()
    p.region.snapshot_interval = 17
    stopped = Simulation(p).run(checkpoint=path, cancel=cancel, progress=lambda event: event['step'] >= 60 and cancel.set())
    assert stopped.summary['termination_reason'] == 'cancelled' and RunState.load(path).steps == stopped.summary['steps'] == 68
    steps = []
    result = Simulation(p).run(checkpoint=path, checkpoint_interval=50, progress=lambda event: steps.append(RunState.load(path).steps))
    assert sorted(set(steps)) == [68, 100, 150] and result.summary['resumed_from'] == 68
    assert_equal(result, Simulation(p).run())
    # The checks after the save do not enter a state in memory.
    p.region.run_control.check_interval = 10
    state, reference = RunState(), Simulation(p).run()
    for steps in (0, 150):
        result = Simulation(p).run(checkpoint=state, checkpoint_interval=50)
        assert result.summary.get('resumed_from', 0) == steps and state.steps == 150
        assert_equal(result, reference)


def test_a_state_is_refused_by_another_run(tmp_path, monkeypatch):
    p, state = project(), RunState()
    Simulation(p).run(checkpoint=state, stop_after=0)
    with pytest.raises(ValueError, match='monitors_only=False, this one has True'):
        Simulation(p).run(checkpoint=state, monitors_only=True)
    for name, change in (('plan_hash', lambda q: setattr(q.sources[0], 'amplitude', 2)),
                         ("precision='float64', this one has 'float32'", lambda q: setattr(q.region, 'precision', 'float32')),
                         ("field='Ez', this one has 'Hy'", lambda q: setattr(q.region, 'field', 'Hy')),
                         ('snapshot_interval=37, this one has 20', lambda q: setattr(q.region, 'snapshot_interval', 20)),
                         ('run_control', lambda q: setattr(q.region.run_control, 'check_interval', 10))):
        other = p.model_copy(deep=True)
        change(other)
        with pytest.raises(ValueError, match=name):
            Simulation(other).run(checkpoint=state)
    # The version is that of the files at the start of a run, whatever happens to them later.
    from torchfdtd import streamed_restart
    versions = iter('aab')
    monkeypatch.setattr(streamed_restart, 'runtime_sources', lambda: {'solver.py': next(versions)})
    state = RunState()
    for _ in range(2):
        Simulation(p).run(checkpoint=state, stop_after=0)
    with pytest.raises(ValueError, match='Another version'):
        Simulation(p).run(checkpoint=state)
    monkeypatch.undo()
    with pytest.raises(ValueError, match='holds no run'):
        RunState().save(tmp_path/'none.pt')
    torch.save({'steps': 3}, tmp_path/'other.pt')
    with pytest.raises(ValueError, match='not a saved run'):
        Simulation(p).run(checkpoint=tmp_path/'other.pt')
    for options in ({'stop_after': 1.}, {'checkpoint_interval': 5}, {'checkpoint': state, 'checkpoint_interval': 0}):
        with pytest.raises(ValueError, match='checkpoint'):
            Simulation(p).run(**options)
    with pytest.raises(ValueError, match='number of seconds'):
        Simulation(p).run(checkpoint=state, stop_after=math.nan)
    nonlocal_run = Simulation(p)
    nonlocal_run._filtered = True
    with pytest.raises(ValueError, match='nonlocal'):
        nonlocal_run._run(None, None, True, 1, False, False, 'auto', checkpoint=state)


def test_a_loaded_state_does_not_count_as_used_memory(tmp_path, monkeypatch):
    """It is freed before the results need memory."""
    p, path = project(), tmp_path/'run.pt'
    Simulation(p).run(checkpoint=path, stop_after=0)
    loaded, load = [], RunState.load
    monkeypatch.setattr(RunState, 'load', lambda path: loaded.append(path) or load(path))
    monkeypatch.setattr('torchfdtd.memory_profile.host_memory', lambda: dict(available_bytes=0 if loaded else 2**40))
    assert Simulation(p).run(checkpoint=path).summary['resumed_from'] == 1 and loaded


@gpu
@pytest.mark.parametrize('name', ['dispersive', 'bloch', 'tfsf', 'subpixel'])
def test_all_states_of_a_cuda_run_are_saved(name):
    p, state = other_states(name, 'cuda'), RunState()
    result, parts = in_parts(p, state)
    assert parts > 1 and np.abs(result.signals).max() > 0
    assert_equal(result, Simulation(p).run())


@gpu
@pytest.mark.parametrize('steps, options, settings', [
    (4, {}, dict(dimension='3d', precision='float32', walls='oop')),
    (4, {'monitors_only': True}, dict(dimension='3d', precision='float32', walls='ppa')),
    (4, {'monitors_only': True, 'cuda_graph': False}, dict(dimension='3d', precision='float32', walls='aoo')),
    (2, {}, dict(dimension='3d', precision='float64', walls='ppo')),
    (3, {}, dict(dimension='2d', precision='float32', walls='pp')),
    (1, {'cuda_graph_steps': 16}, dict(dimension='3d', precision='float32', walls='ppp')),
    (1, {'monitors_only': True, 'cuda_graph_steps': 16}, dict(dimension='2d', precision='float32', walls='ap')),
])
def test_stopped_cuda_runs_continue_to_the_same_result(tmp_path, steps, options, settings):
    pytest.importorskip('cupy')
    p, state = project('cuda', **settings), RunState()
    p.region.steps = 333
    reference = Simulation(p).run(steps_per_launch=steps, **options)
    if options.get('monitors_only'):
        reference.summary['diagnostic_readbacks'] = None
    for saved in (state, tmp_path/'run.pt'):
        first = Simulation(p).run(steps_per_launch=steps, checkpoint=saved, stop_after=0, **options)
        assert first.summary['termination_reason'] == 'paused' and 0 < first.summary['steps'] < 333
        result, parts = in_parts(p, saved, **options)
        assert result.summary['steps_per_launch'] == steps and parts > 1
        assert np.array_equal(result.signals, reference.signals) and np.abs(result.signals).max() > 0
        for a, b in zip(result.frequency_fields, reference.frequency_fields, strict=True):
            assert np.array_equal(a['flux'], b['flux']) and np.abs(b['flux']).max() > 0
        if not options.get('monitors_only'):
            assert_equal(result, reference)
        assert result.summary['diagnostics'] == reference.summary['diagnostics']
