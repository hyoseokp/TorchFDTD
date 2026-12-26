"""Bloch fields on the fused kernels, one and several steps per launch, against the per-step kernels and the Torch kernels."""
import math

import numpy as np
import pytest
import torch

from torchfdtd import FieldMonitor, Material, Monitor, Simulation, Source, SpectrumSettings, Structure, cuda_multistep
from torchfdtd.boundaries import YeeGrid, chosen_absorber_faces
from torchfdtd.cuda_multistep import TILES, YeePass, material_codes, tile_plan
from test_cuda_multistep import KINDS, cuda_backend, gpu, planes, region_of, scene, tiles_of_large_grids, uneven  # noqa: F401 (fixtures)

KINDS['b'] = 'bloch'
PHASE = .7, -1.9, 2.6


def phases(region):
    region.bloch_phase = tuple(PHASE[a] if region.boundaries.pair(a)[0].kind == 'bloch' else 0. for a in range(3))
    return region


@pytest.mark.parametrize('steps, shape', [(steps, shape) for shape in [(48, 48), (47, 53), (30, 200), (5, 6), (61, 21), (12, 16), (33, 7), (1, 128), (1, 70), (1, 5), (1, 121), (1, 300)]
                                          for steps in ((2, 3, 4) if shape[0] > 1 else (2, 4, 8))])
@pytest.mark.parametrize('bloch', [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize('interior', TILES)
def test_tiles_of_bloch_axes_store_every_cell_once_and_from_one_period(steps, shape, bloch, interior):
    if shape[0] == 1:
        bloch, interior = (False, bloch[1]), (1, 4)
    cells, shape = shape[1], (shape[0], -(-shape[1]//4)*4)
    layout = dict(interior=interior, **(dict(threads=32, frame=(64, 2)) if shape[0] == 1 else {}))
    slow, fast, regions = tile_plan(steps, shape, (shape[0] > 1, True), ((0, 0), (0, 0)), seam=cells < shape[1], bloch=bloch, **layout)
    for axis, tiles in enumerate((slow, fast)):
        n, real = shape[axis], (shape[0], cells)[axis]
        stored = np.zeros(n, dtype=int)
        for tile in tiles if bloch[axis] else ():
            assert tile.first < tile.end and -tile.turn == tile.first//n == (tile.end-1)//n
            stored[np.arange(tile.first, tile.end) % n] += 1
            wound = tile.origin < 0 or tile.origin+tile.size > n
            assert tile.wall or not wound or real < n
            held = [cell % n < real for cell in range(tile.origin, tile.origin+tile.size)]
            if tile.wall:                                     # it passes over the padding
                assert sum(held[:tile.first-tile.origin]) >= steps and sum(held[tile.end-tile.origin:]) >= steps
            else:
                assert all(held[tile.first-steps-tile.origin:tile.end+steps-tile.origin])
        assert not bloch[axis] or (stored == 1).all()


@gpu
@pytest.mark.parametrize('shape, walls, precision, steps, options', [
    ((40, 48, 48), 'bbb', 'float64', 2, {}),
    ((40, 48, 48), 'bbp', 'float32', 4, {}),
    ((40, 48, 48), 'bbp', 'float32', 4, {'levels': 2, 'chunk': 13}),
    ((40, 48, 48), 'pbb', 'float32', 4, {'levels': 2}),
    ((37, 47, 53), 'pbb', 'float32', 4, {'levels': 2}),       # three padding cells
    ((37, 47, 53), 'bbb', 'float32', 3, {'grey': True, 'chunk': 9}),
    ((9, 7, 48), 'bbp', 'float64', 2, {}),                    # several periods in a tile
    ((12, 5, 6), 'bbb', 'float64', 2, {}),
    ((12, 33, 21), 'bob', 'float64', 2, {}),
    ((12, 33, 31), 'obb', 'float32', 4, {}),
    ((40, 48, 48), 'pbo', 'float32', 3, {}),
    ((40, 48, 48), 'bpe', 'float32', 4, {'mesh': (.1, .08, .12)}),
    ((40, 41, 42), 'bbp', 'float64', 2, {'uneven': True}),
    ((30, 48, 44), 'bbp', 'float32', 4, {'interior': TILES[1], 'levels': 2}),
    ((30, 48, 44), 'pbb', 'float32', 3, {'interior': TILES[1]}),
    ((40, 48, 48), 'bbp', 'float32', 4, {'pace': True, 'chunk': 13}),
    ((90, 60, 1), 'pb', 'float32', 8, {}),
    ((90, 171, 1), 'pb', 'float32', 6, {}),
    ((90, 121, 1), 'bb', 'float64', 4, {'chunk': 17}),
    ((64, 130, 1), 'bp', 'float32', 8, {}),
    ((64, 7, 1), 'pb', 'float64', 3, {}),
    ((40, 48, 48), 'abb', 'float32', 4, {}),
    ((40, 48, 48), 'bba', 'float64', 2, {}),
    ((40, 48, 48), 'bap', 'float32', 4, {'levels': 2}),
    ((37, 47, 53), 'abb', 'float32', 3, {'grey': True, 'chunk': 13}),
    ((90, 171, 1), 'ab', 'float32', 8, {}),
    ((90, 60, 1), 'ba', 'float64', 4, {}),
])
def test_pass_equals_single_steps_from_random_fields(cuda_backend, shape, walls, precision, steps, options):  # noqa: F811
    cuda_backend(precision)
    from torchfdtd.cuda_complex import FusedComplexYeeCUDA
    options = dict(options)
    grey, levels = options.pop('grey', False), options.pop('levels', 4)
    region = phases(region_of(shape, walls, precision, 6, options.pop('mesh', .1)))
    if options.pop('uneven', False):
        region = region.model_copy(update=uneven(*shape))
    grid = YeeGrid(region, chosen_absorber_faces(region))
    assert grid.E.is_complex()
    random = torch.Generator('cuda').manual_seed(3)
    values = torch.rand(grid.inverse_permittivity.shape, device='cuda', dtype=grid.E.real.dtype, generator=random)
    grid.inverse_permittivity.copy_(.2+.8*(values if grey else ((levels-1)*values).round()/(levels-1)))
    try:
        kernel = YeePass(grid, steps, **options).allocate(codes=material_codes(grid.inverse_permittivity))
    except cuda_multistep.Unsupported as exc:
        assert 'shared memory' in str(exc)
        pytest.skip(f'this GPU has too little shared memory: {exc}')
    order = (0, 3, 1, 2) if shape[2] > 1 else (0, 3, 2, 1)

    def images(name, field):
        for image in (0, 1):
            yield kernel.view(name, image=image), torch.view_as_real(field)[..., image].permute(*order)
    for name, field in (('E', grid.E), ('H', grid.H)):
        torch.view_as_real(field).normal_(generator=random)
        for axis in range(3):
            if walls[axis:axis+1] == 'e':                     # zero tangential E and normal H on the lower wall
                lower = [slice(None)]*4
                lower[axis] = 0
                for component in range(3):
                    if (component == axis) == (name == 'H'):
                        lower[3] = component
                        field[tuple(lower)] = 0
        for view, cells in images(name, field):
            view.fill_(1e9)                                   # nothing may read the padding cells
            kernel.fill(view, cells)
    reference = FusedComplexYeeCUDA(grid)
    plan = [steps, steps, 1, steps, steps-1, steps]
    for _ in range(sum(plan)):
        reference.update(False)
        reference.update(True)
    for count in plan:
        kernel.launch(count)
    tolerance = 1e-13 if precision == 'float64' else 5e-6
    for name, field in (('E', grid.E), ('H', grid.H)):
        for view, cells in images(name, field):
            for a, b in kernel.matched(view, cells):
                assert (a-b).abs().max() < tolerance*cells.abs().max()


def bloch_scene(dimension='3d', precision='float64', walls='bbp', *, normal='z', **region):
    p = scene(dimension, precision, walls, **region)
    phases(p.region)
    p.region.cuda_kernel = p.region.cuda_monitor_kernel = 'auto'
    size = [0 if 'xyz'[a] == normal or dimension == '2d' and a == 2 else v for a, v in enumerate(p.region.actual_size)]
    at = tuple(-.6*(axis == normal) for axis in 'xyz')
    p.sources = [Source(kind='plane', normal=normal, size=size, center=at, component=c, wavelength=1, pulse_cycles=1) for c in ('Ex', 'Hy')]
    p.sources += [Source(component='Ez', center=(.3, -.4, .2 if dimension == '3d' else 0), wavelength=1, pulse_cycles=1)]
    if dimension == '3d':
        p.materials.append(Material(name='pillar', epsilon_inf=4.))
        p.structures.append(Structure(kind='rectangle', size=(.9, .7, .8), center=(.1, .2, .1), material='pillar'))
    return p


def point_only(p):
    p.sources = p.sources[-1:]                                # sheets must not reach into a layer
    return p


def whole(p, normal, **options):
    """A plane over the whole cell, whose interpolation crosses the seams."""
    p.monitors.append(FieldMonitor(id='whole '+normal, normal=normal, center=tuple(.73*(a == normal) for a in 'xyz'),
                                   size=tuple(0 if a == normal else v for a, v in zip('xyz', p.region.actual_size)),
                                   spectrum=SpectrumSettings(sampling='frequency', frequency_points=3, apodization='none'), **options))
    return p


def assert_close(a, b, tolerance):
    def near(x, y):
        assert np.abs(y).max() > 0 and np.abs(x-y).max() < tolerance*np.abs(y).max()
    near(a.signals, b.signals)
    for x, y in zip(a.frequency_fields, b.frequency_fields, strict=True):
        near(x['fields'], y['fields'])
        near(x['flux'], y['flux'])
    if hasattr(a, 'frames'):
        near(a.frames, b.frames)
    assert a.summary['field_peak'] == pytest.approx(b.summary['field_peak'], rel=tolerance)
    for x, y in zip(a.summary['diagnostics'], b.summary['diagnostics'], strict=True):
        assert x == pytest.approx(y, rel=tolerance, abs=1e-30)


@gpu
@pytest.mark.parametrize('steps, project', [
    (2, lambda: whole(planes(bloch_scene()), 'z')),
    (2, lambda: whole(planes(bloch_scene(walls='pbb', normal='x')), 'x', time_downsample=3)),
    (2, lambda: whole(bloch_scene(walls='bbb'), 'y')),
    (2, lambda: whole(bloch_scene(walls='bbp', **uneven(40, 41, 42)), 'z')),
    (4, lambda: whole(planes(bloch_scene(precision='float32')), 'z', dft_precision='float64')),
    (4, lambda: whole(bloch_scene(precision='float32', walls='pbo', normal='x'), 'x')),
    (4, lambda: whole(bloch_scene('2d', walls='pb', normal='x'), 'x')),
    (8, lambda: whole(bloch_scene('2d', walls='bp', normal='y', precision='float32'), 'y')),
    (2, lambda: whole(planes(bloch_scene(walls='bba')), 'z')),
    (4, lambda: whole(bloch_scene(precision='float32', walls='abb', normal='x'), 'x')),
    (4, lambda: whole(bloch_scene('2d', walls='ab', normal='x'), 'x')),
    (1, lambda: point_only(bloch_scene(walls='baa'))),        # absorbers along two axes keep the per-step kernels
])
def test_runs_agree_with_the_torch_kernels(steps, project):
    pytest.importorskip('cupy')
    project = project()
    result = Simulation(project).run(steps_per_launch=steps)
    single = Simulation(project).run(steps_per_launch=1)
    assert (result.summary['steps_per_launch'], single.summary['steps_per_launch']) == (steps, 1)
    assert result.summary['cuda_kernel'] == single.summary['cuda_kernel'] == 'fused'
    assert result.summary['cuda_monitor_kernel'] == ('fused' if steps > 1 else 'torch')
    project.region.cuda_kernel = project.region.cuda_monitor_kernel = 'torch'
    reference = Simulation(project).run()
    assert reference.summary['cuda_kernel'] == 'torch'
    tolerance = 1e-11 if project.region.precision == 'float64' else 2e-4
    for run in (result, single):
        assert_close(run, reference, tolerance)
        near = np.abs(run.electric-reference.electric).max(), np.abs(run.magnetic-reference.magnetic).max()
        assert max(near) < tolerance*np.abs(reference.electric).max()


@gpu
def test_fp64_bloch_planes_fit_a_smaller_tile(cuda_backend):  # noqa: F811
    """Exercise both choices independently of the shared memory of the test GPU."""
    from torchfdtd.field_monitors import FrequencyPlane
    cuda_backend('float64')
    project = whole(planes(bloch_scene(walls='pbb', normal='x')), 'x', time_downsample=3)
    grid = YeeGrid(project.region)
    monitors = [FrequencyPlane(grid, m) for m in project.monitors if m.kind == 'field']
    boxes = [cuda_multistep.PlaneSpectra([m for m in monitors if m.monitor.time_downsample == every]) for every in (1, 3)]
    for kib, interior in ((99, TILES[1]), (227, TILES[0])):
        kernel = cuda_multistep._select_pass(grid, (2,), boxes=boxes, shared=kib*1024)
        assert kernel.sizes['interior'] == interior and kernel.shared <= kib*1024
    with pytest.raises(cuda_multistep.Unsupported, match='shared memory'):
        YeePass(grid, 2, boxes=boxes, shared=99*1024, interior=TILES[0])


@gpu
def test_monitors_only_and_a_saved_state(tmp_path):
    pytest.importorskip('cupy')
    project = whole(bloch_scene(steps=404), 'z', time_downsample=2)
    a = Simulation(project).run(steps_per_launch=2, monitors_only=True)
    state = tmp_path/'state'
    b = Simulation(project).run(steps_per_launch=2, monitors_only=True, checkpoint=state, stop_after=0)
    assert b.summary['termination_reason'] == 'paused'
    b = Simulation(project).run(steps_per_launch=2, monitors_only=True, checkpoint=state)
    assert b.summary['resumed_from'] > 0
    assert np.array_equal(a.signals, b.signals) and np.array_equal(a.frequency_fields[0]['fields'], b.frequency_fields[0]['fields'])
    project.region.cuda_kernel = 'torch'
    project.region.run_control.divergence_check = False       # a check can wait for the end of its launch
    reference = Simulation(project).run(monitors_only=True)
    a.summary['diagnostics'] = []
    assert_close(a, reference, 1e-11)


@gpu
def test_other_phases_use_the_same_kernel(monkeypatch):
    pytest.importorskip('cupy')
    made, allocate = [], YeePass.allocate
    monkeypatch.setattr(YeePass, 'allocate', lambda self, **options: made.append(allocate(self, **options).source) or self)
    signals = []
    for phase in (.1, .9):
        project = bloch_scene(walls='bbp')
        project.region.bloch_phase = (phase, 0, 0)
        signals.append(Simulation(project).run(steps_per_launch=2).signals)
    assert made[0] == made[1] and np.abs(signals[0]-signals[1]).max() > 1e-3*np.abs(signals[0]).max()


@gpu
def test_scenes_without_fused_bloch_kernels():
    pytest.importorskip('cupy')
    project = bloch_scene()
    w = 2*math.pi*299792458/1e-6
    project.materials[-1] = Material(name='pillar', model='lorentz', epsilon_inf=2., delta_epsilon=.5, resonance_rad_s=w, linewidth_rad_s=.02*w)
    assert Simulation(project).run().summary['cuda_kernel'] == 'torch'
    project.region.cuda_kernel = 'fused'
    with pytest.raises(ValueError, match='do not support Bloch fields with dispersive materials'):
        Simulation(project).run()
    project = bloch_scene()
    whole(project, 'z')
    project.region.cuda_monitor_kernel = 'fused'
    with pytest.raises(ValueError, match='Fused frequency monitors require real CUDA fields'):
        Simulation(project).run()


@gpu
def test_single_steps_after_a_trial_use_the_padded_fields(monkeypatch):
    """The trial of an automatic run extends the storage of the fields before the per-step kernels take their addresses."""
    pytest.importorskip('cupy')
    trials, measure = [], cuda_multistep._step_seconds

    def step_seconds(grid, kernel):
        measure(grid, kernel)
        launches = grid.update_E.__self__.launches
        trials.append([launches[False][1][1].data.ptr == grid.E.data_ptr(), launches[True][1][1].data.ptr == grid.H.data_ptr()])
        return 0.                                             # the per-step kernels win
    monkeypatch.setattr(cuda_multistep, '_worthwhile', lambda *args: True)
    monkeypatch.setattr(cuda_multistep, '_slower', set())
    monkeypatch.setattr(cuda_multistep, '_step_seconds', step_seconds)
    project = bloch_scene(walls='bbp', **uneven(40, 41, 42))
    result = Simulation(project).run()
    assert trials == [[True, True]] and result.summary['steps_per_launch'] == 1 and result.summary['cuda_kernel'] == 'fused'
    project.region.cuda_kernel = 'torch'
    assert_close(result, Simulation(project).run(), 1e-11)
