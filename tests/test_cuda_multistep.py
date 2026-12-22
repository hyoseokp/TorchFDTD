"""Several time steps per CUDA launch must give the output of the per-step kernels bit for bit."""
import threading

import fdtd
import numpy as np
import pytest
import torch

from torchfdtd import FieldMonitor, Material, Monitor, Simulation, Source, SpectrumSettings, cuda_multistep
from torchfdtd.boundaries import YeeGrid
from torchfdtd.cuda_multistep import Unsupported, YeePass, material_codes, prepare_run, tile_plan
from torchfdtd.tuning import _result_digest
from test_solver import small

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
KINDS = {'p': 'pml', 'o': 'periodic', 'e': 'pec'}


@pytest.mark.parametrize('steps', [2, 3, 4])
@pytest.mark.parametrize('shape', [(48, 48), (47, 53), (30, 200), (61, 96), (1, 128), (9, 33)])
@pytest.mark.parametrize('walls', [((0, 0), (0, 0)), ((9, 8), (0, 0)), ((0, 0), (1, 1)), ((13, 12), (9, 8)), ((1, 9), (8, 1))])
def test_tiles_store_every_cell_once_and_far_enough_from_their_cut_edges(steps, shape, walls):
    walls = tuple((0, 0) if n == 1 else w for n, w in zip(shape, walls))
    periodic = tuple(w == (0, 0) for w in walls)
    if not periodic[1]:
        shape = shape[0], -(-shape[1]//4)*4                  # YeePass pads the runs of cells
    try:
        regions = tile_plan(steps, shape, periodic, walls)
    except Unsupported:
        assert steps == 4 and shape[1] % 2                   # rows of eight cells leave nothing between two halos
        return
    stored = np.zeros(shape, dtype=int)
    for region in regions:
        assert region.rows*region.cells <= 256*region.run and region.cells % region.run == 0
        for axis, (tiles, size) in enumerate(((region.slow, region.rows), (region.fast, region.cells))):
            for origin, first, end in tiles:
                whole = size == shape[axis]
                assert first < end
                if not whole:
                    assert first-origin >= steps or origin == 0 and not periodic[axis]
                    assert origin+size-end >= steps or origin+size == shape[axis] and not periodic[axis]
                    assert periodic[axis] or 0 <= origin and origin+size <= shape[axis]
        for _, s0, s1 in region.slow:
            for _, f0, f1 in region.fast:
                rows, cells = np.arange(s0, s1) % shape[0], np.arange(f0, f1) % shape[1]
                stored[np.ix_(rows, cells)] += 1
                for axis, index, wall in ((0, rows, region.slow_wall), (1, cells, region.fast_wall)):
                    low, high = walls[axis]
                    touches = (index < low) | (index >= shape[axis]-high)
                    assert wall or not touches.any()
    assert (stored == 1).all()


def test_argument_checks():
    for value in (0, 5, True, 2.0, 'fast'):
        with pytest.raises(ValueError, match="'auto' or an integer from 1 to 4"):
            Simulation(small()).run(steps_per_launch=value)
    with pytest.raises(ValueError, match='does not support CPU runs'):
        Simulation(small()).run(steps_per_launch=2)
    assert Simulation(small()).run().summary['steps_per_launch'] == 1


@pytest.fixture
def cuda_backend():
    """Grids as Simulation builds them; the upstream package keeps its backend and dtype in globals."""
    pytest.importorskip('cupy')
    old = torch.get_default_dtype()

    def use(precision):
        fdtd.set_backend('torch.cuda.'+precision)
        fdtd.backend.float = getattr(torch, precision)
    yield use
    fdtd.set_backend('numpy')
    fdtd.backend.float = np.float64
    torch.set_default_dtype(old)


def region_of(shape, walls, precision='float32', pml=6, mesh=.1):
    region = small('cuda', '2d' if shape[2] == 1 else '3d', precision).region
    steps = mesh if isinstance(mesh, tuple) else (mesh,)*3
    region = region.model_copy(update={'size': tuple(n*h for n, h in zip(shape, steps)), 'pml_cells': pml, 'cuda_kernel': 'fused',
                                       'material_sampling': 'yee', 'mesh': min(steps),
                                       'mesh_steps': steps if isinstance(mesh, tuple) else None}, deep=True)
    for axis, kind in zip('xyz' if shape[2] > 1 else 'xy', walls):
        for side in ('min', 'max'):
            getattr(region.boundaries, f'{axis}_{side}').kind = KINDS[kind]
    assert region.shape == shape
    return region


@gpu
@pytest.mark.parametrize('shape, walls, precision, steps, options', [
    ((40, 48, 48), 'ooo', 'float32', 4, {}),
    ((40, 48, 48), 'ppp', 'float32', 4, {}),
    ((40, 48, 48), 'ppp', 'float32', 3, {}),
    ((40, 48, 48), 'ppp', 'float32', 2, {'grey': True}),
    ((37, 47, 53), 'ppo', 'float32', 3, {}),
    ((37, 53, 47), 'eep', 'float32', 3, {'grey': True}),
    ((40, 41, 50), 'poe', 'float32', 3, {'mesh': (.1, .08, .12)}),
    ((64, 44, 48), 'pop', 'float32', 3, {'chunk': 17, 'pml': 7}),
    ((9, 20, 36), 'ooo', 'float32', 3, {'chunk': 4}),
    ((24, 48, 48), 'oop', 'float64', 2, {}),
    ((90, 71, 1), 'pp', 'float32', 4, {}),
    ((64, 130, 1), 'oe', 'float64', 3, {'grey': True}),
])
def test_pass_equals_single_steps_from_random_fields(cuda_backend, shape, walls, precision, steps, options):
    cuda_backend(precision)
    from torchfdtd.cuda_kernels import FusedYeeCUDA
    options = dict(options)
    grey = options.pop('grey', False)
    grid = YeeGrid(region_of(shape, walls, precision, options.pop('pml', 6), options.pop('mesh', .1)))
    random = torch.Generator('cuda').manual_seed(3)
    values = torch.rand(grid.inverse_permittivity.shape, device='cuda', dtype=grid.E.dtype, generator=random)
    grid.inverse_permittivity.copy_(.2+.8*(values if grey else (4*values).round()/4))
    codes = material_codes(grid.inverse_permittivity)
    assert (codes is None) == grey
    try:
        kernel = YeePass(grid, steps, **options).allocate(codes=codes)
    except Unsupported as exc:
        assert 'shared memory' in str(exc)
        pytest.skip(f'this GPU has too little shared memory: {exc}')
    order = (0, 3, 1, 2) if shape[2] > 1 else (0, 3, 2, 1)
    for name, field in (('E', grid.E), ('H', grid.H)):
        field.normal_(generator=random)
        # Zero tangential E and normal H on lower electric walls, as every run has them.
        for axis in range(3):
            if walls[axis:axis+1] == 'e':
                lower = [slice(None)]*4
                lower[axis] = 0
                for component in range(3):
                    if (component == axis) == (name == 'H'):
                        lower[3] = component
                        field[tuple(lower)] = 0
        kernel.view(name).copy_(field.permute(*order))
    reference = FusedYeeCUDA(grid)
    plan = [steps, steps, 1, steps, steps-1, steps]          # full passes and passes of fewer steps
    for _ in range(sum(plan)):
        reference.update(False)
        reference.update(True)
    for count in plan:
        kernel.launch(count)
    for name, field in (('E', grid.E), ('H', grid.H)):
        assert torch.isfinite(field).all() and field.abs().max() > 0
        assert torch.equal(kernel.view(name).contiguous(), field.permute(*order).contiguous())
    for banks in kernel.memory.values():
        assert torch.isfinite(banks[kernel.parity]).all()


def scene(dimension='3d', precision='float32', walls='ppp', *, source='point', **region):
    p = small('cuda', dimension, precision)
    r = p.region
    r.steps, r.snapshot_interval, r.material_sampling = 163, 37, 'yee'
    r.cuda_kernel = r.cuda_monitor_kernel = 'fused'
    for axis, kind in zip('xyz' if dimension == '3d' else 'xy', walls):
        for side in ('min', 'max'):
            getattr(r.boundaries, f'{axis}_{side}').kind = KINDS[kind]
    for name, value in region.items():
        setattr(r, name, value)
    if source != 'point':
        lateral = p.region.actual_size
        p.sources = [Source(kind='plane', injection='oneway', normal='x', direction=source, center=(-.8 if source == '+' else .8, 0, 0),
                            size=(0, lateral[1], lateral[2] if dimension == '3d' else 0), wavelength=1, pulse_cycles=1)]
        p.monitors.append(FieldMonitor(id='cross-section', normal='x', center=(1.2, 0, 0), size=(0, lateral[1], lateral[2]),
                                       spectrum=SpectrumSettings(sampling='frequency', frequency_points=2, apodization='none')))
    for k, component in enumerate(('Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz')):
        p.monitors.append(Monitor(id=component, component=component, center=(.3*k-.7, .1*k, 0)))
    return p


def planes(p, **options):
    p.monitors += [FieldMonitor(id='x-plane', normal='x', center=(.7, 0, 0), size=(0, 1.03, 1),
                                spectrum=SpectrumSettings(sampling='frequency', frequency_points=5, apodization='none')),
                   FieldMonitor(id='y-plane', normal='y', center=(0, .2, 0), size=(1.17, 0, .8), downsample=2,
                                spectrum=SpectrumSettings(sampling='wavelength', frequency_points=3, apodization='end'), **options)]
    return p


def assert_same(project, steps, **options):
    reference = Simulation(project).run(steps_per_launch=1, **options)
    result = Simulation(project).run(steps_per_launch=steps, **options)
    assert (reference.summary['steps_per_launch'], result.summary['steps_per_launch']) == (1, steps)
    assert _result_digest(result) == _result_digest(reference)
    for key in ('diagnostics', 'field_peak', 'steps', 'termination_reason'):
        assert result.summary[key] == reference.summary[key]
    assert np.max(np.abs(result.signals)) > 0
    return result


@gpu
@pytest.mark.parametrize('steps, project', [
    (3, lambda: planes(scene())),
    (4, lambda: planes(scene())),
    (2, lambda: planes(scene(precision='float64', walls='oop'))),
    (3, lambda: planes(scene(walls='poo', source='+'), dft_precision='float64')),
    (4, lambda: planes(scene(walls='oop'), time_downsample=3)),
    (2, lambda: planes(scene(walls='pep', mesh_type='graded', mesh_auto_refine=False, mesh_max=.2))),
    (4, lambda: planes(scene('2d'))),
    (3, lambda: scene('2d', 'float64', 'po', source='-')),
])
def test_runs_are_bitwise_equal(steps, project):
    pytest.importorskip('cupy')
    result = assert_same(project(), steps)
    assert result.summary['cuda_graph_replays'] < result.summary['steps']


@gpu
def test_host_events_and_compact_results():
    pytest.importorskip('cupy')
    project = planes(scene(walls='oop'))
    events = []
    result = Simulation(project).run(steps_per_launch=3, progress=lambda state: events.append((state['step'], state['diagnostics'])))
    reference = Simulation(project).run(steps_per_launch=1)
    assert [step for step, _ in events] == reference.frame_steps.tolist() and _result_digest(result) == _result_digest(reference)
    assert_same(project, 3, cuda_graph=False)
    a, b = (Simulation(project).run(steps_per_launch=n, monitors_only=True) for n in (1, 3))
    assert np.array_equal(a.signals, b.signals) and a.summary['diagnostics'] == b.summary['diagnostics']
    for x, y in zip(a.frequency_fields, b.frequency_fields):
        assert np.array_equal(x['fields'], y['fields']) and np.array_equal(x['flux'], y['flux'])
    # Decay is judged on the same steps, and a cancelled run keeps its completed steps.
    from test_run_control import decay_project
    decayed = assert_same(decay_project('cuda', 'fused'), 3)
    assert decayed.summary['termination_reason'] == 'decayed'
    event = threading.Event()
    cancelled = Simulation(project).run(steps_per_launch=3, cancel=event, progress=lambda state: event.set())
    assert cancelled.summary['cancelled'] and cancelled.summary['steps'] == 37


@gpu
@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_state_checks_read_the_current_bank(cuda_backend, precision):
    """The energy sum of the per-step layout, bit for bit, and every non-finite value of the bank in use."""
    cuda_backend(precision)
    from torchfdtd.run_control import StateDiagnostics
    grid = YeeGrid(region_of((40, 47, 50), 'oop', precision))
    counter = torch.zeros(1, dtype=torch.long, device='cuda')
    run = prepare_run(grid, 2, 1, {'E': [], 'H': []}, [], [], counter, None)
    checks = StateDiagnostics(grid, stepper=run)
    random = torch.Generator('cuda').manual_seed(5)
    fields = {name: torch.randn(grid.E.shape, device='cuda', dtype=grid.E.dtype, generator=random) for name in 'EH'}
    for bank in (0, 1):
        run.kernel.parity = bank
        for name, field in fields.items():
            run.kernel.view(name).copy_(field.permute(0, 3, 1, 2))
        energy, peak = checks.measure()
        assert peak == max(float(field.abs().max()) for field in fields.values())
        for memory in run.kernel.memory.values():
            memory[bank][-1, -1, -1, 0] = float('nan')
            with pytest.raises(FloatingPointError, match='Non-finite'):
                checks.measure()
            memory[bank].zero_()
            memory[1-bank][-1, -1, -1, 0] = float('nan')     # the other bank is overwritten by the next pass
            assert checks.measure() == (energy, peak)
            memory[1-bank].zero_()
    grid.E.copy_(fields['E'])
    grid.H.copy_(fields['H'])
    reference = StateDiagnostics(grid).measure()
    assert (energy, peak) == reference
    assert energy == pytest.approx(StateDiagnostics(grid, fused=False).measure()[0], rel=1e-14)


@gpu
def test_field_limit_names_the_step():
    pytest.importorskip('cupy')
    project = scene(walls='oop')
    project.region.run_control.field_limit, project.region.run_control.check_interval = 1e-10, 25
    with pytest.raises(FloatingPointError, match='diagnostic step 25'):
        Simulation(project).run(steps_per_launch=3)


@gpu
def test_unsupported_scenes_keep_the_per_step_kernels(monkeypatch):
    pytest.importorskip('cupy')
    monkeypatch.setattr(cuda_multistep, 'COMPILE_SECONDS', 0)
    project = scene('2d')
    assert Simulation(project).run().summary['steps_per_launch'] == 4
    for reason, change in (
            ('Bloch fields', lambda p: (setattr(p.region, 'cuda_kernel', 'torch'), setattr(p.region.boundaries.y_min, 'kind', 'bloch'),
                                        setattr(p.region.boundaries.y_max, 'kind', 'bloch'), setattr(p.region, 'bloch_phase', (0, .3, 0)))),
            ('dispersive materials', lambda p: (p.materials.append(Material(name='metal', model='drude', epsilon_inf=2.3)),
                                                setattr(p.structures[0], 'material', 'metal'))),
            ('the Torch kernels', lambda p: setattr(p.region, 'cuda_kernel', 'torch'))):
        project = scene('2d')
        change(project)
        if reason == 'Bloch fields':
            project.region.cuda_monitor_kernel = 'torch'
        assert Simulation(project).run().summary['steps_per_launch'] == 1
        with pytest.raises(ValueError, match='does not support '+(reason if reason != 'Bloch fields' else 'the Torch kernels')):
            Simulation(project).run(steps_per_launch=2)


@gpu
def test_automatic_choice_counts_equal_runs(monkeypatch):
    """A short run does not repay compiling the kernel; enough equal runs together do."""
    pytest.importorskip('cupy')
    monkeypatch.setattr(cuda_multistep, '_elapsed', {})
    project = scene('2d')
    first = Simulation(project).run()
    assert first.summary['steps_per_launch'] == 1
    elapsed, = cuda_multistep._elapsed.values()
    monkeypatch.setattr(cuda_multistep, 'COMPILE_SECONDS', elapsed/2)
    results = [first]+[Simulation(project).run() for _ in range(9)]
    assert results[1].summary['steps_per_launch'] == 1 and results[-1].summary['steps_per_launch'] > 1
    assert len({_result_digest(result) for result in results}) == 1


@gpu
def test_memory_admission_covers_the_allocations(cuda_backend, monkeypatch):
    cuda_backend('float32')
    from torchfdtd import cuda_memory
    counter = torch.zeros(1, dtype=torch.long, device='cuda')
    for shape, walls in (((96, 96, 96), 'ppp'), ((90, 91, 93), 'ppp'), ((128, 96, 96), 'ooo')):
        grid = YeeGrid(region_of(shape, walls))
        requested = []
        monkeypatch.setattr(cuda_memory, 'cuda_budget_limit', lambda device, size: requested.append(size) or size)
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        run = prepare_run(grid, 3, 1, {'E': [], 'H': []}, [], [], counter, None)
        assert torch.cuda.max_memory_allocated()-before <= requested[-1]
        del run
        monkeypatch.setattr(cuda_memory, 'cuda_budget_limit', lambda device, size: size-1)
        with pytest.raises(ValueError, match='free GPU memory'):
            prepare_run(grid, 3, 1, {'E': [], 'H': []}, [], [], counter, None)
        assert prepare_run(grid, 'auto', 10**9, {'E': [], 'H': []}, [], [], counter, None) is None
