"""Several time steps per CUDA launch must give the output of the per-step kernels bit for bit."""
import gc
import itertools
import math
import threading
import weakref
from types import SimpleNamespace

import fdtd
import numpy as np
import pytest
import torch

from torchfdtd import FieldMonitor, Material, Monitor, Simulation, Source, SpectrumSettings, TimeSignal, cuda_multistep
from torchfdtd.boundaries import CURL_TERMS, YeeGrid, chosen_absorber_faces
from torchfdtd.cuda_multistep import POLARIZATIONS, TILES, TINY, Unsupported, YeePass, material_codes, prepare_run, tile_plan
from torchfdtd.field_monitors import FrequencyPlane
from torchfdtd.tuning import _result_digest
from test_solver import small

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
KINDS = {'p': 'pml', 'o': 'periodic', 'e': 'pec', 'a': 'pml'}                # a: with an absorber in place of the CPML


@pytest.mark.parametrize('steps, shape, interior', [(steps, shape, interior) for shape in [(48, 48), (47, 53), (30, 200), (61, 96), (1, 128), (1, 70), (1, 71), (1, 131), (1, 300), (9, 33)]
                                                    for interior in (TILES if shape[0] > 1 else [(1, 4)]) for steps in ((2, 3, 4) if shape[0] > 1 else (2, 3, 4, 6, 8, 12))])
@pytest.mark.parametrize('walls', [((0, 0), (0, 0)), ((9, 8), (0, 0)), ((0, 0), (1, 1)), ((13, 12), (9, 8)), ((1, 9), (8, 1))])
@pytest.mark.parametrize('narrow', [(True, True), (True, False), (False, False)])
def test_tiles_store_every_cell_once_and_far_enough_from_their_cut_edges(steps, shape, interior, walls, narrow):
    walls = tuple((0, 0) if n == 1 else w for n, w in zip(shape, walls))
    periodic = tuple(w == (0, 0) for w in walls)
    cells, shape = shape[1], (shape[0], -(-shape[1]//4)*4)   # YeePass pads the runs of cells
    seam = periodic[1] and cells < shape[1]
    layout = dict(interior=interior, **(dict(threads=32, frame=(64, 2)) if shape[0] == 1 else {}))
    slow, fast, regions = tile_plan(steps, shape, periodic, walls, narrow=narrow, seam=seam, **layout)
    stored = np.zeros(shape, dtype=int)
    for axis, tiles in enumerate((slow, fast)):
        n, (low, high) = shape[axis], walls[axis]
        for tile in tiles:
            last = tile.origin+tile.size
            assert tile.first < tile.end
            if tile.size < n:
                assert tile.first-tile.origin >= steps or tile.origin == 0 and not periodic[axis]
                assert last-tile.end >= steps or last == n and not periodic[axis]
            assert periodic[axis] or 0 <= tile.origin and last <= n
            assert tile.wall or periodic[axis] or tile.origin >= low and last <= n-high
    for tile in fast if seam else ():                        # a tile passes over the padding cells or stores nothing that depends on them
        padding = [cell+turn for cell in range(cells, shape[1]) for turn in (-shape[1], 0, shape[1])]
        if tile.wall:
            assert all(tile.first <= cell < tile.end for cell in padding if tile.origin <= cell < tile.origin+tile.size)
        else:
            assert not any(tile.first-steps <= cell < tile.end+steps for cell in padding)
    for s in slow:
        for f in fast:
            stored[np.ix_(np.arange(s.first, s.end) % shape[0], np.arange(f.first, f.end) % shape[1])] += 1
            region, = [r for r in regions if (r.slow_wall, r.fast_wall) == (s.wall, f.wall)]
            assert (region.rows, region.cells) == (s.size, f.size) and region.cells % region.run == 0
            assert region.rows*region.cells <= layout.get('threads', 256)*region.run
    assert (stored == 1).all()


def test_polarizations_do_not_act_on_each_other():
    assert sorted(c for fields in POLARIZATIONS for c in fields.E) == sorted(c for fields in POLARIZATIONS for c in fields.H) == [0, 1, 2]
    for axis, component, output, _ in CURL_TERMS:
        for fields in POLARIZATIONS if axis < 2 else ():
            assert (component in fields.H) == (output in fields.E) and (component in fields.E) == (output in fields.H)


def test_argument_checks():
    for value in (0, 9, True, 2.0, 'fast'):
        with pytest.raises(ValueError, match="'auto' or an integer from 1 to 4, in 2D to 8"):
            Simulation(small()).run(steps_per_launch=value)
    with pytest.raises(ValueError, match='does not support CPU runs'):
        Simulation(small()).run(steps_per_launch=2)
    assert Simulation(small()).run().summary['steps_per_launch'] == 1


def test_grids_beyond_the_index_of_the_per_step_kernels_name_what_is_missing():
    grid = SimpleNamespace(region=None, is_torch=True, E=torch.empty((1000, 1000, 716, 3), device='meta'), inverse_permittivity=torch.empty(0))
    with pytest.raises(ValueError, match='2\\^31/3 cells or more needs several time steps per launch, which does not support CPU runs'):
        prepare_run(grid, 'auto', 10, {'E': [], 'H': []}, [], [], None, None)


@pytest.mark.parametrize('dtype, most', [(torch.float32, 191), (torch.float64, 95)])
def test_material_codes_up_to_the_size_of_the_table(dtype, most):
    values = 1+torch.arange(3*most, dtype=dtype).reshape(-1, 3)/1000
    cells = values[torch.arange(4000) % most].reshape(10, 20, 20, 3)
    codes, table = material_codes(cells)
    assert len(table) == most and torch.equal(table[codes.long()], cells.reshape(-1, 3))
    cells[3, 4, 5] = 2.
    assert material_codes(cells) is None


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


@pytest.fixture(autouse=True)
def tiles_of_large_grids(monkeypatch):
    """The grids of these tests are small, but their kernels are to be those of larger ones."""
    monkeypatch.setattr(cuda_multistep, 'TINY', 0)


def same_bits(a, b):
    """Equal bit for bit, which tells 0 and -0 apart."""
    integer = torch.int64 if a.dtype == torch.float64 else torch.int32
    return a.dtype == b.dtype and torch.equal(a.view(integer), b.view(integer))


def set_walls(region, walls):
    for axis, kind in zip('xyz' if region.dimension == '3d' else 'xy', walls):
        for side in ('min', 'max'):
            face = getattr(region.boundaries, f'{axis}_{side}')
            face.kind, face.absorber = KINDS[kind], kind == 'a'


def region_of(shape, walls, precision='float32', pml=6, mesh=.1):
    region = small('cuda', '2d' if shape[2] == 1 else '3d', precision).region
    steps = mesh if isinstance(mesh, tuple) else (mesh,)*3
    region = region.model_copy(update={'size': tuple(n*h for n, h in zip(shape, steps)), 'pml_cells': pml, 'cuda_kernel': 'fused',
                                       'material_sampling': 'yee', 'mesh': min(steps),
                                       'mesh_steps': steps if isinstance(mesh, tuple) else None}, deep=True)
    set_walls(region, walls)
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
    ((40, 70, 1), 'po', 'float32', 4, {}),                   # a periodic axis with two padding cells and with one
    ((37, 71, 1), 'oo', 'float32', 3, {'chunk': 9}),
    ((40, 48, 48), 'ppp', 'float32', 4, {'pace': True, 'chunk': 13}),
    ((40, 48, 48), 'ppp', 'float32', 4, {'pace': False, 'chunk': 13}),
    ((40, 48, 48), 'ppp', 'float32', 4, {'chunk': 1}),       # blocks that start next to the wall
    ((40, 48, 48), 'ooo', 'float32', 4, {'chunk': 1}),
    ((40, 48, 48), 'ppp', 'float32', 4, {'levels': 2}),      # a material bit per component
    ((40, 48, 48), 'oop', 'float32', 3, {'levels': 2, 'chunk': 13}),
    ((24, 48, 48), 'ppp', 'float64', 2, {'levels': 2}),
    ((90, 72, 1), 'pp', 'float32', 4, {'levels': 2}),        # and a table in 2D
    ((37, 47, 53), 'ppo', 'float32', 4, {'levels': 2}),
    ((37, 47, 53), 'ppp', 'float32', 4, {'levels': 2}),      # three padding cells, below two and one, in runs of four and of two cells
    ((37, 47, 53), 'ooe', 'float32', 3, {'levels': 2, 'chunk': 13}),
    ((40, 48, 50), 'ope', 'float32', 4, {'levels': 2}),
    ((40, 48, 51), 'eap', 'float32', 4, {'levels': 2}),
    ((40, 48, 49), 'ooa', 'float32', 3, {'levels': 2}),
    ((24, 47, 53), 'pop', 'float64', 2, {'levels': 2}),
    ((20, 24, 24), 'ooo', 'float32', 4, {}),                 # rows of six runs, which are not in one warp
    ((30, 40, 49), 'ooo', 'float32', 4, {'levels': 2}),      # a periodic axis with three padding cells,
    ((30, 40, 50), 'ppo', 'float32', 4, {}),                 # two, in runs of four and of two cells,
    ((30, 40, 51), 'ppo', 'float32', 3, {'levels': 2, 'uneven': True}),          # and one
    ((24, 40, 49), 'opo', 'float64', 2, {'grey': True}),
    ((24, 24, 22), 'ppo', 'float32', 4, {'levels': 2}),      # in one tile that holds the whole axis
    ((24, 24, 29), 'poo', 'float32', 4, {}),
    ((20, 24, 31), 'ooo', 'float64', 2, {'levels': 2}),
    ((40, 48, 48), 'ppp', 'float32', 4, {'shared': 99*1024}),                    # the shared memory of a GeForce RTX 30 or 40
    ((40, 48, 48), 'ppp', 'float32', 4, {'interior': TILES[1], 'levels': 2}),    # tiles for small grids
    ((40, 48, 48), 'ooo', 'float32', 3, {'interior': TILES[1]}),
    ((30, 48, 48), 'ooo', 'float32', 2, {'interior': TILES[1], 'levels': 2}),    # which start in the middle of a run of four cells
    ((37, 47, 53), 'ppo', 'float32', 4, {'interior': TILES[1], 'levels': 2}),
    ((37, 53, 47), 'eep', 'float32', 2, {'interior': TILES[1], 'grey': True}),
    ((40, 41, 50), 'poe', 'float32', 2, {'interior': TILES[1], 'mesh': (.1, .08, .12)}),
    ((30, 44, 49), 'ooo', 'float32', 2, {'interior': TILES[1], 'levels': 2, 'chunk': 13}),
    ((24, 24, 24), 'poo', 'float32', 3, {'interior': TILES[1], 'pace': True}),
    ((37, 47, 53), 'oap', 'float32', 4, {'interior': TILES[1], 'grey': True}),
    ((30, 48, 66), 'oop', 'float32', 2, {'interior': TILES[1], 'wide': True}),
    ((40, 48, 48), 'aoo', 'float32', 4, {}),
    ((40, 48, 48), 'aop', 'float32', 4, {'levels': 2, 'chunk': 13}),
    ((40, 48, 48), 'ape', 'float32', 3, {'grey': True}),
    ((40, 48, 48), 'oao', 'float32', 4, {}),
    ((40, 48, 48), 'pap', 'float32', 4, {'levels': 2}),
    ((37, 53, 47), 'oao', 'float32', 3, {'grey': True}),
    ((40, 48, 48), 'ooa', 'float32', 4, {}),
    ((40, 48, 48), 'ppa', 'float32', 4, {'levels': 2, 'chunk': 13}),
    ((37, 47, 53), 'eea', 'float32', 3, {'grey': True}),
    ((40, 41, 50), 'pea', 'float32', 4, {'mesh': (.1, .08, .12)}),
    ((40, 41, 42), 'eea', 'float32', 3, {'uneven': True}),
    ((40, 48, 48), 'aee', 'float32', 4, {'uneven': True}),
    ((37, 47, 53), 'eae', 'float32', 3, {'uneven': True, 'grey': True}),
    ((40, 48, 48), 'aoo', 'float64', 2, {}),
    ((24, 48, 48), 'ooa', 'float64', 2, {'levels': 2}),
    ((90, 71, 1), 'ap', 'float32', 4, {}),
    ((90, 71, 1), 'pa', 'float32', 4, {}),
    ((64, 130, 1), 'oa', 'float64', 3, {'grey': True}),
    ((40, 48, 48), 'ppp', 'float32', 4, {'wide': True}),     # the 64-bit index of grids of 2^31/3 cells and more
    ((37, 47, 53), 'poa', 'float32', 3, {'wide': True, 'grey': True}),
    ((24, 48, 48), 'oep', 'float64', 2, {'wide': True, 'levels': 2}),
    ((30, 48, 44), 'ppp', 'float32', 4, {'wide': True}),
    ((30, 40, 50), 'poo', 'float32', 4, {'wide': True}),
    ((24, 47, 53), 'opo', 'float32', 2, {'wide': True}),
    ((24, 31, 31), 'pee', 'float64', 3, {'shared': 99*1024}),          # only narrow tiles fit
    ((90, 171, 1), 'pp', 'float32', 6, {}),                  # more steps in 2D
    ((150, 300, 1), 'pp', 'float32', 8, {'chunk': 40}),
    ((64, 260, 1), 'oo', 'float32', 12, {}),
    ((90, 140, 1), 'pe', 'float32', 8, {'grey': True}),
    ((90, 240, 1), 'ep', 'float32', 12, {'mesh': (.1, .08, .1)}),
    ((90, 200, 1), 'po', 'float32', 10, {}),
    ((37, 71, 1), 'oo', 'float32', 8, {'chunk': 9}),
    ((40, 133, 1), 'po', 'float32', 8, {}),
    ((40, 258, 1), 'oo', 'float32', 12, {'grey': True}),
    ((64, 130, 1), 'pp', 'float64', 4, {}),
    ((90, 200, 1), 'pp', 'float32', 4, {'pace': True, 'chunk': 13}),
    ((90, 200, 1), 'pp', 'float32', 8, {'polarizations': (0,)}),
    ((90, 200, 1), 'pp', 'float32', 5, {'polarizations': (1,)}),
    ((90, 171, 1), 'ap', 'float32', 8, {}),
    ((150, 300, 1), 'pa', 'float32', 6, {'chunk': 40}),
    ((90, 200, 1), 'ae', 'float32', 8, {'polarizations': (0,)}),
    ((64, 260, 1), 'oa', 'float32', 8, {'grey': True, 'polarizations': (1,)}),
    ((90, 200, 1), 'pa', 'float64', 4, {}),
])
def test_pass_equals_single_steps_from_random_fields(cuda_backend, monkeypatch, shape, walls, precision, steps, options):
    cuda_backend(precision)
    from torchfdtd.cuda_kernels import FusedYeeCUDA
    options = dict(options)
    if options.pop('wide', False):
        monkeypatch.setattr(YeePass, 'wide', property(lambda kernel: True, lambda kernel, value: None), raising=False)
    grey, levels = options.pop('grey', False), options.pop('levels', 4)
    region = region_of(shape, walls, precision, options.pop('pml', 6), options.pop('mesh', .1))
    if options.pop('uneven', False):
        region = region.model_copy(update=uneven(*shape))
    grid = YeeGrid(region, chosen_absorber_faces(region))
    random = torch.Generator('cuda').manual_seed(3)
    values = torch.rand(grid.inverse_permittivity.shape, device='cuda', dtype=grid.E.dtype, generator=random)
    grid.inverse_permittivity.copy_(.2+.8*(values if grey else ((levels-1)*values).round()/(levels-1)))
    codes = material_codes(grid.inverse_permittivity)
    assert (codes is None) == grey
    try:
        kernel = YeePass(grid, steps, **options).allocate(codes=codes)
    except Unsupported as exc:
        assert 'shared memory' in str(exc)
        pytest.skip(f'this GPU has too little shared memory: {exc}')
    assert kernel.two == (levels == 2 and shape[2] > 1)
    order = (0, 3, 1, 2) if shape[2] > 1 else (0, 3, 2, 1)
    for name, field in (('E', grid.E), ('H', grid.H)):
        field.normal_(generator=random)
        for component in range(3):
            if not any(component in getattr(fields, name) for fields in kernel.sets):
                field[..., component] = 0
        # Zero tangential E and normal H on lower electric walls, as every run has them.
        for axis in range(3):
            if walls[axis:axis+1] == 'e':
                lower = [slice(None)]*4
                lower[axis] = 0
                for component in range(3):
                    if (component == axis) == (name == 'H'):
                        lower[3] = component
                        field[tuple(lower)] = 0
        kernel.view(name).fill_(1e9)                         # nothing may read the padding cells
        kernel.fill(kernel.view(name), field.permute(*order))
    reference = FusedYeeCUDA(grid)
    plan = [steps, steps, 1, steps, steps-1, steps]          # full passes and passes of fewer steps
    for _ in range(sum(plan)):
        reference.update(False)
        reference.update(True)
    for count in plan:
        kernel.launch(count)
    for name, field in (('E', grid.E), ('H', grid.H)):
        assert torch.isfinite(field).all() and field.abs().max() > 0
        assert all(same_bits(values, cells) for values, cells in kernel.matched(kernel.view(name), field.permute(*order)))
    for banks in kernel.memory.values():
        assert torch.isfinite(banks[kernel.parity]).all()


@gpu
@pytest.mark.parametrize('shape, walls, precision, steps, options', [
    ((40, 48, 48), 'ooo', 'float32', 4, {}),
    ((37, 47, 53), 'oop', 'float32', 4, {}),
    ((40, 48, 49), 'ooo', 'float32', 3, {'chunk': 13}),
    ((37, 47, 53), 'ppo', 'float32', 4, {'interior': TILES[1]}),
    ((24, 48, 48), 'pep', 'float64', 2, {}),
])
def test_boxes_of_cells_take_values_of_their_own(cuda_backend, shape, walls, precision, steps, options):
    cuda_backend(precision)
    from torchfdtd.cuda_kernels import FusedYeeCUDA
    grid = YeeGrid(region_of(shape, walls, precision))
    random = torch.Generator('cuda').manual_seed(4)
    grid.inverse_permittivity.copy_((1+torch.randint(0, 4, grid.inverse_permittivity.shape, device='cuda', generator=random))/5)
    nx, ny, nz = shape
    feeds = [('E', 0, ((0, nx), (0, ny), (21, 23))), ('E', 1, ((3, nx-2), (5, 41), (30, 31))), ('E', 2, ((8, 9), (0, ny), (9, nz-9))),
             ('H', 1, ((0, nx), (10, 12), (7, 34))), ('E', 0, ((5, 19), (2, 40), (22, 27)))]
    kernel = YeePass(grid, steps, feeds=feeds, feed_steps=9, **options).allocate(codes=material_codes(grid.inverse_permittivity))
    kernel.feed.normal_(generator=random)
    reference, rows = FusedYeeCUDA(grid), kernel.feed.clone()
    for step in range(9+steps):                               # the last pass adds nothing
        for magnetic, family, field in ((False, 'E', grid.E), (True, 'H', grid.H)):
            reference.update(magnetic)
            start = 0
            for name, component, box in feeds:
                size = tuple(b-a for a, b in box)
                if name == family and step < 9:
                    field[(*(slice(*edges) for edges in box), component)] += rows[step, start:start+math.prod(size)].view(size)
                start += math.prod(size)
    done = 0
    while done < 9:
        kernel.launch(min(steps, 9-done), done)
        done += min(steps, 9-done)
    kernel.launch(steps, -1)
    for name, field in (('E', grid.E), ('H', grid.H)):
        assert field.abs().max() > 0
        assert all(torch.equal(values, cells) for values, cells in kernel.matched(kernel.view(name), field.permute(0, 3, 1, 2)))


@gpu
@pytest.mark.parametrize('shape, walls, precision, steps, levels', [
    ((24, 40, 49), 'ppp', 'float32', 4, 2),
    ((24, 40, 50), 'ppe', 'float32', 4, 2),
    ((24, 40, 51), 'oop', 'float32', 3, 4),
    ((24, 40, 49), 'ppo', 'float32', 4, 2),
    ((24, 40, 50), 'opo', 'float32', 4, 4),
    ((24, 24, 22), 'opo', 'float32', 2, 2),
    ((24, 24, 29), 'poo', 'float64', 2, 2),
    ((40, 130, 1), 'pp', 'float32', 8, 4),
    ((40, 131, 1), 'po', 'float32', 8, 2),
])
def test_cells_of_the_padding_stay_zero(cuda_backend, shape, walls, precision, steps, levels):
    """The field checks read all CPML memory, also that of these cells."""
    cuda_backend(precision)
    grid = YeeGrid(region_of(shape, walls, precision, 6))
    random = torch.Generator().manual_seed(5)
    values = torch.rand((3, *grid.E.shape), dtype=grid.E.dtype, generator=random).to(grid.E.device)
    grid.inverse_permittivity.copy_(.2+.8*((levels-1)*values[0]).round()/(levels-1))
    kernel = YeePass(grid, steps).allocate(codes=material_codes(grid.inverse_permittivity))
    order = (0, 3, 1, 2) if shape[2] > 1 else (0, 3, 2, 1)
    for name, field in zip('EH', values[1:]):
        kernel.fill(kernel.view(name), field.permute(*order))
    for count in (steps, steps, 1, steps):
        kernel.launch(count)
    for name in 'EH':
        cells = kernel.view(name).clone()
        assert cells.any()
        kernel.fill(cells, torch.zeros_like(grid.E).permute(*order))
        assert not cells.any()
    for axis, banks in kernel.memory.items():
        if axis != kernel.fast:
            cells = banks[kernel.parity].reshape(-1, kernel.width, 4 if shape[2] > 1 else 2)          # in 2D one polarization after the other
            assert cells.any() and not cells[:, kernel.nf:].any()


def scene(dimension='3d', precision='float32', walls='ppp', *, source='point', **region):
    p = small('cuda', dimension, precision)
    r = p.region
    r.steps, r.snapshot_interval, r.material_sampling = 163, 37, 'yee'
    r.cuda_kernel = r.cuda_monitor_kernel = 'fused'
    set_walls(r, walls)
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


def uneven(*shape):
    """Region fields of a mesh whose cell widths differ by up to 20 %."""
    nodes = []
    for phase, cells in enumerate(shape):
        edges = np.concatenate([[0], np.cumsum(.1*(1+.2*np.sin(np.arange(cells)/3+phase)**2))])
        nodes.append(tuple((edges-edges[-1]/2).tolist()))
    return {'mesh_type': 'explicit', 'mesh_coordinates': tuple(nodes), 'size': tuple(v[-1]-v[0] for v in nodes)}


def planes(p, **options):
    p.monitors += [FieldMonitor(id='x-plane', normal='x', center=(.7, 0, 0), size=(0, 1.03, 1),
                                spectrum=SpectrumSettings(sampling='frequency', frequency_points=5, apodization='none')),
                   FieldMonitor(id='y-plane', normal='y', center=(0, .2, 0), size=(1.17, 0, .8), downsample=2,
                                spectrum=SpectrumSettings(sampling='wavelength', frequency_points=3, apodization='end'), **options)]
    return p


def mixed(p):
    """What has kernel code of its own: kappa above 1, other CPML depths and walls at the two ends, H sources, two DFT precisions."""
    for face, values in {'x_min': {'layers': 3}, 'x_max': {'layers': 9}, 'y_min': {'layers': 8}, 'y_max': {}, 'z_max': {'layers': 11}}.items():
        for name, value in {'kappa': 5., 'alpha': .1, **values}.items():
            setattr(getattr(p.region.boundaries, face), name, value)
    p.region.boundaries.z_min.kind = 'pec'
    p.sources = [Source(component=component, center=(.2*k-.6, .1*k, -.1*k), wavelength=1, pulse_cycles=1) for k, component in enumerate(('Hx', 'Hy', 'Hz', 'Ex'))]
    p.monitors.append(FieldMonitor(id='z-plane', normal='z', center=(0, 0, .3), size=(1, 1, 0), dft_precision='float64',
                                   spectrum=SpectrumSettings(sampling='frequency', frequency_points=3, apodization='none')))
    return p


def one_sided(axis, **options):
    """An absorber on one face and CPML on the opposite one, each with its own depth and profile."""
    p = planes(scene(**options))
    lower, upper = (getattr(p.region.boundaries, f'{axis}_{side}') for side in ('min', 'max'))
    lower.layers, upper.layers, upper.sigma_scale, upper.polynomial, upper.absorber = 5, 9, .4, 2, True
    return p


def stacks(p, count=11, exact=()):
    """Thinned stacks of planes along every axis on each fifth step, one plane on each second, flux planes on all steps."""
    def plane(name, normal, position, size, points=3, **options):
        axis = 'xyz'.index(normal)
        p.monitors.append(FieldMonitor(id=name, normal=normal, center=tuple(position*(a == axis) for a in range(3)), size=tuple(v*(a != axis) for a, v in enumerate(size)),
                                       spectrum=SpectrumSettings(sampling='frequency', frequency_points=points, apodization='none'), record_poynting=(),
                                       dft_precision='float64' if name[0] in exact else 'field', **options))
    for normal, downsample in (('x', 3), ('y', 2), ('z', 3)):
        for j in range(count):
            plane(f'{normal}{j}', normal, .23*j-1.21, (2.9, 2.7, 2.5), downsample=downsample, time_downsample=5)
    size = [v if getattr(p.region.boundaries, axis+'_min').kind == 'periodic' else v-1.2 for axis, v in zip('xyz', p.region.actual_size)]
    plane('flux below', 'z', -1.13, size, record_fields=())
    plane('flux above', 'z', 1.17, size, record_fields=())
    plane('second', 'y', .4, size, points=50, record_fields=('Ex', 'Ez', 'Hy'), record_flux=False, downsample=2, time_downsample=2)
    return p


def assert_same(project, steps, *, expected=None, **options):
    reference = Simulation(project).run(steps_per_launch=1, **options)
    result = Simulation(project).run(steps_per_launch=steps, **options)
    assert reference.summary['steps_per_launch'] == 1
    taken = result.summary['steps_per_launch']
    assert taken == (expected or steps) or expected is None and steps == 'auto' and 1 < taken <= 4
    assert _result_digest(result) == _result_digest(reference)
    for key in ('diagnostics', 'field_peak', 'steps', 'termination_reason'):
        assert result.summary[key] == reference.summary[key]
    assert np.max(np.abs(result.signals)) > 0
    return result


def assert_same_monitors(a, b):
    assert np.array_equal(a.signals, b.signals)
    for x, y in zip(a.frequency_fields, b.frequency_fields, strict=True):
        assert np.array_equal(x['fields'], y['fields']) and np.array_equal(x['flux'], y['flux'])


@gpu
@pytest.mark.parametrize('steps, project', [
    (3, lambda: planes(scene())),
    (4, lambda: planes(scene())),
    (2, lambda: planes(scene(precision='float64', walls='oop'))),
    (3, lambda: planes(scene(walls='poo', source='+'), dft_precision='float64')),
    (4, lambda: planes(scene(walls='oop'), time_downsample=3)),
    (2, lambda: planes(scene(walls='pep', **uneven(40, 41, 42)))),
    (2, lambda: planes(scene(walls='poo'))),
    (4, lambda: planes(scene(walls='opo', **uneven(39, 40, 44)))),
    (4, lambda: mixed(planes(scene()))),
    (4, lambda: planes(scene('2d'))),
    (3, lambda: scene('2d', 'float64', 'po', source='-')),
    (4, lambda: planes(scene(walls='ooa'), time_downsample=3)),
    (4, lambda: planes(scene(walls='aop'))),
    (2, lambda: planes(scene(walls='pao', precision='float64'))),
    (4, lambda: scene(walls='aoo', source='+')),
    (4, lambda: planes(scene(walls='poo', source='+', size=(4, 4, 5.3)))),       # a source and a plane across the seam of a periodic axis
    (3, lambda: planes(scene(walls='pea', **uneven(40, 41, 42)))),
    (4, lambda: one_sided('x')),
    (4, lambda: one_sided('y', walls='opp')),
    (4, lambda: one_sided('z')),
    (3, lambda: one_sided('x', dimension='2d')),
])
def test_runs_are_bitwise_equal(monkeypatch, steps, project):
    pytest.importorskip('cupy')
    project = project()
    result = assert_same(project, steps)
    assert result.summary['cuda_graph_replays'] < result.summary['steps']
    if project.region.dimension == '3d' and project.region.precision == 'float32':
        monkeypatch.setattr(cuda_multistep, 'TINY', math.inf)
        monkeypatch.setattr(cuda_multistep, 'TILES', TILES[1:])
        assert_same(project, steps)


@gpu
@pytest.mark.parametrize('steps, project', [
    (6, lambda: planes(scene('2d'))),
    (8, lambda: planes(scene('2d', walls='oo'), time_downsample=3)),
    (8, lambda: planes(scene('2d', walls='po', source='-', size=(6.4, 25.6, 4)))),
    (8, lambda: planes(scene('2d', walls='po', source='+', size=(6.4, 25.7, 4)))),
    (7, lambda: planes(scene('2d', walls='pe', size=(12.8, 12.8, 4)))),
    (8, lambda: planes(scene('2d', walls='pp', size=(12.8, 12.8, 4)), time_downsample=8)),
    (4, lambda: planes(scene('2d', precision='float64'))),
    (8, lambda: planes(scene('2d', walls='ap', size=(12.8, 12.8, 4)))),
    (6, lambda: planes(scene('2d', walls='pa'), time_downsample=2)),
    (5, lambda: one_sided('y', dimension='2d')),
])
def test_more_steps_in_2d(steps, project):
    pytest.importorskip('cupy')
    assert_same(project(), steps)


@gpu
def test_3d_runs_take_at_most_four_steps():
    pytest.importorskip('cupy')
    with pytest.raises(ValueError, match='3D grids, which take at most 4 steps per launch'):
        Simulation(scene()).run(steps_per_launch=5)


@gpu
@pytest.mark.parametrize('components, sets', [(('Ez', 'Hx'), POLARIZATIONS[:1]), (('Ex',), POLARIZATIONS[1:]), (('Ez', 'Hz'), POLARIZATIONS)])
def test_polarizations_without_a_source_are_not_computed(monkeypatch, components, sets):
    pytest.importorskip('cupy')
    project, made, allocate = planes(scene('2d')), [], YeePass.allocate
    monkeypatch.setattr(YeePass, 'allocate', lambda self, **options: made.append(self.sets) or allocate(self, **options))
    project.sources = [Source(component=c, center=(.3*k-.4, .2*k, 0), wavelength=1, pulse_cycles=1) for k, c in enumerate(components)]
    assert_same(project, 4)
    assert made == [sets]


@gpu
@pytest.mark.parametrize('steps, project, graph', [
    (2, lambda: stacks(scene(walls='ooo')), True),
    (3, lambda: stacks(scene(walls='oop')), True),
    (3, lambda: stacks(scene(walls='ppp', size=(3.9, 4.1, 4.3))), False),
    (4, lambda: stacks(scene(walls='ppp'), exact='xf'), True),                  # some spectra in double precision
    (4, lambda: stacks(scene(walls='oop', steps=701, snapshot_interval=211)), True),
    (4, lambda: stacks(scene(walls='opo', **uneven(39, 40, 44)), exact='z'), True),      # cells without a period
    (2, lambda: stacks(scene(walls='opo', precision='float64')), True),
])
def test_any_number_of_planes_with_different_steps(steps, project, graph):
    pytest.importorskip('cupy')
    project = project()
    assert sum(m.kind == 'field' for m in project.monitors) > 32
    result = assert_same(project, steps, cuda_graph=graph)
    assert all(np.abs(plane['fields']).max() > 0 for plane in result.frequency_fields if plane['fields'].size)


@gpu
def test_sources_and_points_on_more_planes_than_a_kernel_distinguishes():
    pytest.importorskip('cupy')
    project = scene(walls='oop')
    project.sources = [Source(component=c, center=(.21*k-1.7, .1*k-.8, .5-.07*k), wavelength=1, pulse_cycles=1) for k, c in enumerate(('Ex', 'Hy', 'Ez', 'Hx')*4)]
    project.monitors += [Monitor(id=f'p{k}', component='EHEH'[k % 4]+'xyz'[k % 3], center=(.13*k-1.6, .3-.05*k, .06*k-.7)) for k in range(24)]
    assert_same(project, 4)


@gpu
@pytest.mark.parametrize('steps, interval, rest', [(4, 50, [2]), (4, 47, [3]), (3, 50, [2]), (4, 48, [])])
def test_left_over_steps_have_a_kernel_of_their_own(monkeypatch, steps, interval, rest):
    pytest.importorskip('cupy')
    made, parts, shorten = [], [], YeePass.shorten

    def shorten_(self, count):
        shorten(self, count)
        made.append(count)
        parts.append(weakref.ref(self.parts[count]))
    monkeypatch.setattr(cuda_multistep, 'COMPILE_SECONDS', 0)
    monkeypatch.setattr(YeePass, 'shorten', shorten_)
    project = planes(scene(walls='oop', steps=1005, snapshot_interval=1005))
    project.region.run_control.check_interval = interval
    gc.collect()
    gc.disable()
    try:
        assert_same(project, steps)
        assert made == rest
        assert not any(part() for part in parts)              # they would keep the fields of the finished run
    finally:
        gc.enable()


@gpu
def test_the_material_table_is_complete_before_it_is_read(cuda_backend):
    cuda_backend('float32')
    for shape, walls, steps in (((40, 48, 1), 'pp', 4), ((40, 40, 1), 'oo', 8), ((40, 128, 1), 'pp', 8)):
        grid = YeeGrid(region_of(shape, walls))
        grid.inverse_permittivity[1:3] = .5
        grid.inverse_permittivity[3:5] = .25
        kernel = YeePass(grid, steps, polarizations=(0,))
        kernel.allocate(codes=material_codes(grid.inverse_permittivity))
        behind = kernel.source.split('rows[n] = table.row[n];')[1]
        assert '__syncthreads();' in behind[:behind.index('rows[')]


@gpu
def test_long_blocks_of_a_narrow_grid_keep_their_samples(monkeypatch):
    """Few threads mark the positions along x at which a block records."""
    pytest.importorskip('cupy')
    p = scene('2d', walls='po', size=(40, .8, 4), steps=400, snapshot_interval=1000)
    p.sources = [Source(component='Ez', center=(2.*j-14, 0, 0), wavelength=1, pulse_cycles=1) for j in range(15)]
    p.monitors = [p.monitors[0], FieldMonitor(id='line', normal='y', size=(16, 0, 4), spectrum=SpectrumSettings(sampling='frequency', frequency_points=3, apodization='none'))]
    allocate = YeePass.allocate
    monkeypatch.setattr(YeePass, 'allocate', lambda self, **options: self.divide(400) or allocate(self, **options))
    assert_same(p, 4)


@gpu
def test_planes_of_many_sizes_share_a_stack(monkeypatch):
    pytest.importorskip('cupy')
    project, made = scene(walls='oop'), []
    for j in range(21):
        project.monitors.append(FieldMonitor(id=f'size{j}', normal='z', center=(.05*j-.5, 0, .1*j-1), size=(.4+.11*j, 2.6-.1*j, 0), record_poynting=(), record_fields=(),
                                             time_downsample=1+j % 2, spectrum=SpectrumSettings(sampling='frequency', frequency_points=3, apodization='none')))
    start = cuda_multistep.PlaneSpectra.__init__
    monkeypatch.setattr(cuda_multistep.PlaneSpectra, '__init__', lambda self, monitors: (start(self, monitors), made.append(self)) and None)
    assert_same(project, 4)
    assert [(spectra.every, len(spectra.monitors), len(spectra.stacks)) for spectra in made] == [(1, 11, 1), (2, 10, 1)]


@gpu
def test_smaller_rings_give_the_same_spectra(monkeypatch):
    """The samples that wait for one launch are halved until they fit the free memory."""
    pytest.importorskip('cupy')
    from torchfdtd import cuda_memory
    project = stacks(scene(walls='oop'), count=2)
    reference, sizes = Simulation(project).run(steps_per_launch=1), []
    monkeypatch.setattr(cuda_memory, 'cuda_budget_limit', lambda device, size: sizes.append(size) or 0)
    with pytest.raises(ValueError, match='free GPU memory'):
        Simulation(project).run(steps_per_launch=4)
    assert sizes == sorted(sizes, reverse=True) and sizes[0] > sizes[-1]
    launch, slots = cuda_multistep.PlaneSpectra.launch, []
    monkeypatch.setattr(cuda_multistep.PlaneSpectra, 'launch', lambda self, *args: slots.append((self.every, self.slots)) or launch(self, *args))
    for limit in sorted(set(sizes)):
        monkeypatch.setattr(cuda_memory, 'cuda_budget_limit', lambda device, size: limit)
        assert _result_digest(Simulation(project).run(steps_per_launch=4)) == _result_digest(reference)
    assert {s for every, s in slots if every == 1} == {4, 8, 16, 32, 64} and {s for every, s in slots if every == 5} == {1, 2, 4, 8, 16, 32, 64}


@gpu
@pytest.mark.parametrize('graph', [True, False])
@pytest.mark.parametrize('steps, every, walls, precision', [(4, 4, 'oop', 'float32'), (4, 8, 'ppp', 'float32'), (3, 6, 'opo', 'float32'), (2, 2, 'ooo', 'float64')])
def test_samples_of_last_steps_are_copied_after_the_pass(monkeypatch, steps, every, walls, precision, graph):
    """Planes that only sample the last steps of passes leave the kernel of the passes alone."""
    pytest.importorskip('cupy')
    project = stacks(planes(scene(walls=walls, precision=precision, steps=203)), count=3, exact='x')
    for monitor in project.monitors[-7:]:
        monitor.time_downsample = every
    copies, gather = [], cuda_multistep.PlaneSpectra.gather
    monkeypatch.setattr(cuda_multistep.PlaneSpectra, 'gather', lambda self, *args: copies.append(self.every) or gather(self, *args))
    a, b = (Simulation(project).run(steps_per_launch=n, monitors_only=True, cuda_graph=graph) for n in (1, steps))
    assert b.summary['steps_per_launch'] == steps and set(copies) == {every}
    assert_same_monitors(a, b)


@gpu
def test_metrics_of_x_are_read_inside_the_grid(cuda_backend):
    """The passes compute some planes beyond the ends of the grid, which have no metric."""
    cuda_backend('float32')
    for walls in ('ppp', 'opp'):
        region = region_of((40, 48, 48), walls).model_copy(update=uneven(40, 48, 48))
        text = YeePass(YeeGrid(region), 4).allocate().source
        before, inside, after = text.partition('#pragma unroll 1')
        assert inside and 'metric10[xq]' in after
        general = after[after.rindex('// level 1'):]
        for name, limits in (('metric10[xq]', 'xq < 39 && xq >= 0 ? '), ('metric00[xp-1]', 'xp > 0 && xp < 40 ? ')):
            assert general.count(name) and all(limits in line for line in general.splitlines() if name in line)


@gpu
def test_equal_runs_share_their_kernel_text():
    """The cached text is that of this scene: moved sources, other walls and other steps write their own."""
    pytest.importorskip('cupy')
    project = scene('2d')
    assert_same(project, 3)
    written = cuda_multistep._kernel_text.cache_info().misses
    assert_same(project, 3)
    assert cuda_multistep._kernel_text.cache_info().misses == written
    project.sources[0].center = (-.7, .2, 0)
    assert_same(project, 3)
    assert_same(scene('2d', walls='pe'), 3)
    assert_same(project, 2)
    assert cuda_multistep._kernel_text.cache_info().misses == written+3


@gpu
def test_host_events_and_compact_results():
    pytest.importorskip('cupy')
    project = planes(scene(walls='oop'))
    events = []
    result = Simulation(project).run(steps_per_launch=3, progress=lambda state: events.append((state['step'], state['diagnostics'])))
    reference = Simulation(project).run(steps_per_launch=1)
    assert [step for step, _ in events] == reference.frame_steps.tolist() and _result_digest(result) == _result_digest(reference)
    assert assert_same(project, 3, cuda_graph=False).summary['cuda_graph_steps'] == 1
    a, b = (Simulation(project).run(steps_per_launch=n, monitors_only=True) for n in (1, 3))
    assert_same_monitors(a, b)
    # Without fields to return, the state is checked at the end of the pass that contains the step of a check.
    a, b = a.summary['diagnostics'], b.summary['diagnostics']
    assert [record['step'] for record in b] == [min(-(-record['step']//3)*3, 163) for record in a]
    assert {**a[-1], 'relative_norm': 0} == {**b[-1], 'relative_norm': 0}               # relative to the largest checked state
    # Decay is judged on the same steps, and a cancelled run keeps its completed steps.
    from test_run_control import decay_project
    decayed = assert_same(decay_project('cuda', 'fused'), 3)
    assert decayed.summary['termination_reason'] == 'decayed'
    event = threading.Event()
    cancelled = Simulation(project).run(steps_per_launch=3, cancel=event, progress=lambda state: event.set())
    assert cancelled.summary['cancelled'] and cancelled.summary['steps'] == 37


@gpu
@pytest.mark.parametrize('precision, levels, large', [('float32', 4, False), ('float64', 4, False), ('float32', 4, True), ('float32', 2, True)])
def test_state_checks_read_the_current_bank(cuda_backend, monkeypatch, precision, levels, large):
    """The energy sum of the per-step layout, bit for bit, and every non-finite value of the bank in use."""
    cuda_backend(precision)
    from torchfdtd.run_control import StateDiagnostics
    if large:                                                 # the material codes take the place of the inverse permittivity
        monkeypatch.setattr(cuda_multistep, 'LARGE', 0)
    grid = YeeGrid(region_of((40, 47, 52 if levels == 2 else 50), 'oop', precision))
    random = torch.Generator('cuda').manual_seed(5)
    inverse = .2+.8*((levels-1)*torch.rand(grid.E.shape, device='cuda', dtype=grid.E.dtype, generator=random)).round()/(levels-1)
    grid.inverse_permittivity.copy_(inverse)
    counter = torch.zeros(1, dtype=torch.long, device='cuda')
    run = prepare_run(grid, 2, 1, {'E': [], 'H': []}, [], [], counter, None)
    assert run.kernel.two == (levels == 2) and (grid.inverse_permittivity is None) == large
    checks = StateDiagnostics(grid, stepper=run)
    fields = {name: torch.randn(grid.E.shape, device='cuda', dtype=grid.E.dtype, generator=random) for name in 'EH'}
    for bank in (0, 1):
        run.kernel.parity = bank
        for name, field in fields.items():
            run.kernel.fill(run.kernel.view(name), field.permute(0, 3, 1, 2))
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
    grid.inverse_permittivity = inverse
    reference = StateDiagnostics(grid).measure()
    assert (energy, peak) == reference
    assert energy == pytest.approx(StateDiagnostics(grid, fused=False).measure()[0], rel=1e-14)


@gpu
@pytest.mark.parametrize('shape, walls', [((40, 44, 47), 'oop'), ((40, 47, 53), 'poo'), ((40, 50, 1), 'op')])
def test_planes_of_the_current_fields(cuda_backend, shape, walls):
    cuda_backend('float32')
    grid = YeeGrid(region_of(shape, walls))
    run = prepare_run(grid, 2, 1, {'E': [], 'H': []}, [], [], torch.zeros(1, dtype=torch.long, device='cuda'), None)
    for bank in (0, 1):
        run.kernel.parity = bank
        field = torch.randn(grid.E.shape, device='cuda')
        run.kernel.fill(run.kernel.view('E'), field.permute(0, 3, run.kernel.slow, run.kernel.fast))
        for axis, n in enumerate(shape):
            for index in {0, n//2, n-1}:
                for component in range(3):
                    assert torch.equal(run.plane('E', component, axis, index), field[..., component].select(axis, index))
        run.finish()
        assert torch.equal(grid.E, field)


@gpu
@pytest.mark.parametrize('steps', [1, 4])
def test_diverged_runs_name_the_step_and_end_early(monkeypatch, steps):
    """A failed check is reported before the frames after it, and the host never runs far ahead of the device."""
    pytest.importorskip('cupy')
    project = scene('2d', size=(25.6, 25.6, 4))
    r, dt = project.region, project.region.time_step
    r.steps, r.snapshot_interval = 1000, 10
    project.sources = [Source(center=(0, 0, 0), amplitude=100, pulse='sampled',
                              signal=TimeSignal(time_s=[0, 348*dt, 349*dt, 1005*dt], amplitude=[0, 0, 1e38, 1e38], phase_rad=[1.57]*4))]
    queued, record = [], torch.cuda.Stream.record_event

    def recorded(stream, event=None):
        if event is None:
            assert len(queued) < 3 or queued[-3].query()
            queued.append(record(stream))
            return queued[-1]
        return record(stream, event)
    monkeypatch.setattr(torch.cuda.Stream, 'record_event', recorded)
    monkeypatch.setattr(torch.cuda.Stream, 'wait_stream', lambda stream, other: stream.wait_event(record(other)))     # for graph captures
    with pytest.raises(FloatingPointError, match='diagnostic step 350'):
        Simulation(project).run(steps_per_launch=steps)
    assert len(queued) > 30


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
    monkeypatch.setattr(cuda_multistep, '_step_seconds', lambda *_: math.inf)
    project = scene('2d')
    assert Simulation(project).run().summary['steps_per_launch'] == 4
    for reason, change in (
            ('Bloch fields', lambda p: (setattr(p.region, 'cuda_kernel', 'torch'), setattr(p.region.boundaries.y_min, 'kind', 'bloch'),
                                        setattr(p.region.boundaries.y_max, 'kind', 'bloch'), setattr(p.region, 'bloch_phase', (0, .3, 0)))),
            ('dispersive materials', lambda p: (p.materials.append(Material(name='metal', model='drude', epsilon_inf=2.3)),
                                                setattr(p.structures[0], 'material', 'metal'))),
            ('subpixel interfaces', lambda p: setattr(p.region, 'interface_method', 'subpixel')),
            ('TFSF sources', lambda p: setattr(p, 'sources', [Source(kind='tfsf', size=(1.8, 1.8, 0), wavelength=1, pulse_cycles=1)])),
            ('absorber faces on more than one axis', lambda p: set_walls(p.region, 'aa')),
            ('the Torch monitor kernels', lambda p: (planes(p), setattr(p.region, 'cuda_monitor_kernel', 'torch'))),
            ('more than 32 source terms or 32 recorded points', lambda p: p.monitors.extend(Monitor(id=f'point {k}', component='Ez', center=(.05*k-1, 0, 0)) for k in range(33))),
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
    monkeypatch.setattr(cuda_multistep, '_slower', set())
    trials = []
    monkeypatch.setattr(cuda_multistep, '_step_seconds', lambda *_: trials.append(1) or math.inf)
    project = scene('2d')
    first = Simulation(project).run()
    assert first.summary['steps_per_launch'] == 1
    elapsed, = cuda_multistep._elapsed.values()
    monkeypatch.setattr(cuda_multistep, 'COMPILE_SECONDS', 2.5*elapsed/2/8)       # repaid by three runs
    moved = project.model_copy(deep=True)
    moved.sources[0].center = (-.7, .2, 0)
    results = [first, Simulation(project).run(), Simulation(moved).run(), Simulation(project).run()]
    assert [result.summary['steps_per_launch'] for result in results] == [1, 1, 1, 4] and trials == [1]
    # Grids whose per-step kernels are faster keep them, without another trial.
    monkeypatch.setattr(cuda_multistep, '_step_seconds', lambda *_: trials.append(1) or 0.)
    results += [Simulation(project).run() for _ in range(2)]
    assert [result.summary['steps_per_launch'] for result in results[4:]] == [1, 1] and trials == [1, 1]
    assert len({_result_digest(result) for result in [*results[:2], *results[3:]]}) == 1


@gpu
@pytest.mark.parametrize('project', [lambda: planes(scene(steps=1005)), lambda: scene('2d', walls='po', steps=1005)])
def test_trial_passes_leave_no_trace(monkeypatch, project):
    pytest.importorskip('cupy')
    monkeypatch.setattr(cuda_multistep, '_blocks', {})
    monkeypatch.setattr(cuda_multistep, '_slower', set())
    monkeypatch.setattr(cuda_multistep, 'COMPILE_SECONDS', 0)
    project = project()
    assert_same(project, 4)
    (_, count, _), = cuda_multistep._blocks
    assert count == 4
    # The automatic choice also times the per-step kernels on the arrays of the run.
    cuda_multistep._blocks.clear()
    measured, choose = [], cuda_multistep._step_seconds
    monkeypatch.setattr(cuda_multistep, '_step_seconds', lambda *args: measured.append(choose(*args)) or math.inf)
    assert_same(project, 'auto')
    monkeypatch.setattr(cuda_multistep, '_step_seconds', lambda *args: measured.append(choose(*args)) or 0.)
    cuda_multistep._blocks.clear()
    assert_same(project, 'auto', expected=1)
    assert len(measured) == 2 and all(0 < seconds < 1 for seconds in measured)


@gpu
def test_trial_passes_hold_for_equal_tiles(monkeypatch):
    """Sources and monitors take shared memory, which can change the tiles of a grid, and other tiles have other block lengths."""
    pytest.importorskip('cupy')
    kernels, init = [], YeePass.__init__

    def init_(self, *args, **options):
        init(self, *args, **options, pace=True, narrow=(True, True) if kernels else None)
        kernels.append(self)
    monkeypatch.setattr(cuda_multistep, '_blocks', {})
    monkeypatch.setattr(YeePass, '__init__', init_)
    project = scene(walls='pee', steps=1000)
    for _ in range(2):
        assert_same(project, 4)
    a, b = kernels
    assert a.tiles < b.tiles and len(cuda_multistep._blocks) == 2
    assert all(k.fixed['progress'].numel() >= k.chunks*(k.tiles+2*len(k.fast_tiles)) for k in kernels)


@gpu
def test_small_grids_take_the_steps_and_tiles_of_least_effort(cuda_backend, monkeypatch):
    """The fastest or nearly the fastest of them on a GH200, which has 132 multiprocessors."""
    cuda_backend('float32')
    monkeypatch.setattr(YeePass, 'running', property(lambda kernel: 132, lambda kernel, value: None), raising=False)
    monkeypatch.setattr(cuda_multistep, 'TINY', TINY)
    monkeypatch.setattr(cuda_multistep, 'COMPILE_SECONDS', 0)
    monkeypatch.setattr(cuda_multistep, '_step_seconds', lambda *_: math.inf)
    monkeypatch.setattr(cuda_multistep, '_slower', set())
    counter = torch.zeros(1, dtype=torch.long, device='cuda')
    large, small = TILES
    for shape, walls, best in (((48, 48, 48), 'ppp', (2, small)), ((128, 32, 32), 'poo', (2, small)), ((50, 50, 200), 'oop', (3, large)), ((128, 128, 128), 'ppp', (3, large)),
                               ((192, 192, 192), 'ppp', (4, large)), ((256, 64, 64), 'poo', (4, large))):
        grid = YeeGrid(region_of(shape, walls, pml=8))
        assert best == min(itertools.product((4, 3, 2), TILES), key=lambda plan: YeePass(grid, plan[0], interior=plan[1], shared=227*1024).effort())
        run = prepare_run(grid, 'auto', 100, {'E': [], 'H': []}, [], [], counter, None)
        assert best == (run.T, run.kernel.sizes['interior'])


@gpu
def test_runs_release_their_memory(monkeypatch):
    """Without the cyclic garbage collector, also where a number of steps is refused or the kernel is not used."""
    pytest.importorskip('cupy')
    monkeypatch.setattr(cuda_multistep, 'COMPILE_SECONDS', 0)
    monkeypatch.setattr(cuda_multistep, '_slower', set())
    plan = cuda_multistep.tile_plan

    def three_at_most(steps, *args, **options):
        if steps > 3:
            raise Unsupported('four steps')
        return plan(steps, *args, **options)
    monkeypatch.setattr(cuda_multistep, 'tile_plan', three_at_most)
    odd = planes(scene(walls='ooo', size=(4, 6.4, 5.3)))
    Simulation(odd).run(steps_per_launch=1)
    gc.collect()
    gc.disable()
    try:
        held = torch.cuda.memory_allocated()
        for steps, seconds, expected in ((3, None, {3}), ('auto', math.inf, {2, 3}), ('auto', 0., {1})):
            monkeypatch.setattr(cuda_multistep, '_step_seconds', lambda *_: seconds)
            assert Simulation(odd).run(steps_per_launch=steps).summary['steps_per_launch'] in expected
            assert torch.cuda.memory_allocated() <= held+2**20
        with pytest.raises(ValueError, match='four steps'):
            Simulation(odd).run(steps_per_launch=4)
        assert torch.cuda.memory_allocated() <= held+2**20
    finally:
        gc.enable()


@gpu
def test_memory_admission_covers_the_allocations(cuda_backend, monkeypatch):
    cuda_backend('float32')
    from torchfdtd import cuda_memory
    counter = torch.zeros(1, dtype=torch.long, device='cuda')
    plane = FieldMonitor(id='p', normal='x', center=(.03, 0, 0), size=(0, 40, 51.2),
                         spectrum=SpectrumSettings(sampling='frequency', frequency_points=1, apodization='none'))
    for shape, walls, monitors in (((96, 96, 96), 'ppp', []), ((90, 91, 93), 'ppp', []), ((128, 96, 96), 'ooo', []), ((8, 400, 512), 'eoo', [plane])):
        grid = YeeGrid(region_of(shape, walls))
        monitors = [FrequencyPlane(grid, monitor) for monitor in monitors]         # 200,000 points with eight corners
        requested = []

        def limit(device, size):
            torch.cuda.reset_peak_memory_stats()
            requested.append((size, torch.cuda.memory_allocated()))
            return size
        monkeypatch.setattr(cuda_memory, 'cuda_budget_limit', limit)
        run = prepare_run(grid, 3, 1, {'E': [], 'H': []}, [], monitors, counter, None)
        size, before = requested[-1]
        assert torch.cuda.max_memory_allocated()-before <= size
        assert all(spectra.maps is None for spectra in run.spectra)
        del run
        monkeypatch.setattr(cuda_memory, 'cuda_budget_limit', lambda device, size: size-1)
        with pytest.raises(ValueError, match='free GPU memory'):
            prepare_run(grid, 3, 1, {'E': [], 'H': []}, [], monitors, counter, None)
        assert prepare_run(grid, 'auto', 10**9, {'E': [], 'H': []}, [], monitors, counter, None) is None


@gpu
def test_large_grids_hold_their_material_in_codes(monkeypatch):
    """No trial against the per-step kernels, which get the inverse permittivity back where they have to run."""
    pytest.importorskip('cupy')
    monkeypatch.setattr(cuda_multistep, 'LARGE', 0)
    monkeypatch.setattr(cuda_multistep, 'COMPILE_SECONDS', 0)
    monkeypatch.setattr(cuda_multistep, '_step_seconds', None)
    assert_same(planes(scene()), 'auto')
    assert_same(scene(walls='ooa'), 'auto')

    def full(run, palette):
        assert palette and run.grid.inverse_permittivity is None
        raise Unsupported('this grid within the free GPU memory')
    monkeypatch.setattr(cuda_multistep.MultistepRun, '_admit', full)
    assert_same(planes(scene()), 'auto', expected=1)
