"""A run on several devices must give the output of one device bit for bit. With fewer than four GPUs the slabs share the devices."""
import dataclasses

import pytest
import torch

from torchfdtd import FieldMonitor, Material, RunState, Simulation, Source, SpectrumSettings, Structure
from torchfdtd.cuda_multistep import Unsupported
from torchfdtd.models import Region
from torchfdtd.multi_gpu import cut
from torchfdtd.tuning import _result_digest
import test_spectral_adjoint as spectral
from test_bloch_multistep import assert_close, bloch_scene, whole
from test_cuda_multistep import scene, uneven
from test_run_control import decay_project

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


def devices(count):
    return [k % torch.cuda.device_count() for k in range(count)]


def planes(p):
    """Frequency planes of all normals. That along z crosses every slab, and one across x lies on the cut of two and four slabs."""
    settings = SpectrumSettings(sampling='frequency', frequency_points=3, apodization='none')
    size = p.region.actual_size
    inner = [.7*s if p.region.boundaries.pair(a)[0].kind != 'periodic' else s for a, s in enumerate(size)]
    p.monitors += [FieldMonitor(id='z', normal='z', center=(0, 0, .43), size=(inner[0], inner[1], 0), spectrum=settings),
                   FieldMonitor(id='y', normal='y', center=(0, .21, 0), size=(inner[0], 0, inner[2]), spectrum=settings, time_downsample=2),
                   FieldMonitor(id='x', normal='x', center=(.01, 0, 0), size=(0, inner[1], inner[2]), spectrum=settings)]
    return p


def same(p, count, **options):
    one = Simulation(p).run(**options)
    several = Simulation(p, devices=devices(count)).run(**options)
    assert several.summary['devices'] == devices(count)
    assert _result_digest(one) == _result_digest(several)
    for a, b in zip(one.summary['diagnostics'], several.summary['diagnostics'], strict=True):
        assert a['step'] == b['step'] and a['field_peak'] == b['field_peak']
        assert a['state_norm'] == pytest.approx(b['state_norm'], rel=1e-9)
    return several


@gpu
@pytest.mark.parametrize('walls', ['ppp', 'ooo', 'opp', 'eop', 'aop', 'poa'])
@pytest.mark.parametrize('count', [2, 3])
def test_fields_traces_planes_and_frames_are_those_of_one_device(walls, count):
    same(planes(scene(walls=walls)), count)


@gpu
@pytest.mark.parametrize('steps', [2, 3, 4])
def test_every_number_of_steps_per_launch(steps):
    assert same(planes(scene(walls='opp')), 2, steps_per_launch=steps).summary['steps_per_launch'] == steps


@gpu
@pytest.mark.parametrize('walls', ['ppp', 'oop'])
def test_double_precision(walls):
    same(planes(scene(precision='float64', walls=walls)), 2)


@gpu
@pytest.mark.parametrize('walls, source, count', [('poo', '+', 2), ('poo', '-', 3), ('aoo', '+', 2)])
def test_one_way_sheet_across_x(walls, source, count):
    same(scene(walls=walls, source=source), count)


def metasurface(**region):
    """A unit cell with pillars across the cuts and the seam, under a one-way sheet along z."""
    p = scene(walls='oop', **region)
    size = p.region.actual_size
    p.sources = [Source(kind='plane', injection='oneway', normal='z', component='Ex', center=(0, 0, -.9), size=(size[0], size[1], 0), wavelength=1, pulse_cycles=1)]
    p.structures = [Structure(kind='rectangle', size=(1.1, .9, .6), center=(x, .1, 0), material='Si (constant n)') for x in (0, size[0]/2)]
    return planes(p)


@gpu
@pytest.mark.parametrize('count', [2, 4])
def test_metasurface(count):
    same(metasurface(size=(6, 3, 4)), count)
    one, several = (Simulation(metasurface(size=(6, 3, 4)), **options).run(monitors_only=True) for options in ({}, {'devices': devices(count)}))
    assert (one.signals == several.signals).all()
    for a, b in zip(one.frequency_fields, several.frequency_fields, strict=True):
        assert (a['fields'] == b['fields']).all() and (a['flux'] == b['flux']).all()


@gpu
@pytest.mark.parametrize('project', [
    lambda: planes(scene(walls='ppp', **uneven(40, 41, 42))),
    lambda: planes(scene(walls='oop', **uneven(40, 41, 42))),
    lambda: scene('2d', walls='pp'),
    lambda: scene('2d', 'float64', 'op'),
], ids=['uneven-closed', 'uneven-periodic', '2d', '2d-float64'])
def test_other_grids(project):
    same(project(), 2)


@gpu
@pytest.mark.parametrize('walls, precision', [('bbp', 'float32'), ('bpp', 'float64'), ('bbb', 'float64')])
def test_bloch_phase_along_x_agrees_to_rounding(walls, precision):
    p = bloch_scene(precision=precision, walls=walls)
    if walls == 'bpp':
        p.sources = p.sources[-1:]                            # sheets must not reach into a layer
    p = whole(p, 'y') if walls == 'bbb' else planes(p)
    p.region.run_control.check_interval = 40
    a, b = Simulation(p).run(), Simulation(p, devices=devices(3)).run()
    assert_close(b, a, 2e-5 if precision == 'float32' else 1e-12)


@gpu
def test_a_run_ends_by_decay_and_continues_from_a_state():
    assert same(decay_project('cuda', 'fused'), 2).summary['termination_reason'] == 'decayed'
    p = planes(scene(walls='opp'))
    state, reference = RunState(), Simulation(p).run()
    assert Simulation(p, devices=devices(2)).run(checkpoint=state, stop_after=0).summary['termination_reason'] == 'paused'
    result = Simulation(p, devices=devices(2)).run(checkpoint=state)
    assert result.summary['resumed_from'] > 0 and _result_digest(result) == _result_digest(reference)
    Simulation(p, devices=devices(2)).run(checkpoint=state, stop_after=0)
    with pytest.raises(ValueError, match='devices'):
        Simulation(p, devices=devices(3)).run(checkpoint=state)


@gpu
def test_one_device_is_an_ordinary_run():
    p = scene()
    assert _result_digest(Simulation(p, devices=[torch.cuda.device_count()-1]).run()) == _result_digest(Simulation(p).run())


def test_slabs_cover_the_grid_and_refuse_a_thin_one():
    periodic, closed = scene(walls='ooo').region, scene(walls='ppp').region
    names = [torch.device('cuda', k) for k in range(3)]
    for region, first in ((periodic, 35), (closed, 0)):
        slabs = cut(region, names, 4)
        assert [(slab.begin, slab.end) for slab in slabs] == [(0, 13), (13, 26), (26, 40)]
        assert slabs[0].places[0] == first and slabs[1].places.tolist() == list(range(8, 31))
    assert cut(periodic, names, 4)[2].local(0, 3) == [(19, 22, 1)]                 # the ghosts beyond the seam
    with pytest.raises(Unsupported, match='40 cells on 8 devices'):
        cut(closed, names[:1]*8, 4)


def test_size_limit_counts_the_cells_of_a_slab():
    region = Region(size=(160, 80, 80), mesh=.05, dimension='3d', backend='cuda', cuda_kernel='fused')
    assert region.resident_refusal(several_steps=True) is not None
    assert region.resident_refusal(several_steps=True, devices=4) is None


@gpu
def test_refusals():
    with pytest.raises(ValueError, match='positive number'):
        Simulation(scene(), devices=0)
    with pytest.raises(ValueError, match='are visible'):
        Simulation(scene(), devices=[0, 99])
    p = scene()
    p.materials.append(Material(name='metal', model='drude', epsilon_inf=2., plasma_rad_s=1.2e16, collision_rad_s=1e14))
    p.structures[0].material = 'metal'
    with pytest.raises(ValueError, match='dispersive'):
        Simulation(p, devices=[0, 0])
    p = scene()
    p.region.backend = 'cpu'
    with pytest.raises(ValueError, match='CPU'):
        Simulation(p, devices=[0, 0])
    with pytest.raises(ValueError, match='more than one axis'):
        Simulation(scene(walls='aap'), devices=[0, 0])
    with pytest.raises(ValueError, match='40 cells on 8 devices'):
        Simulation(scene(), devices=[0]*8).run()
    with pytest.raises(ValueError, match='2 to 4 steps'):
        Simulation(scene(), devices=[0, 0]).run(steps_per_launch=1)
    with pytest.raises(ValueError, match='resident'):
        Simulation(scene(), devices=[0, 0], execution='streamed')


@gpu
@pytest.mark.parametrize('walls, precision, normal, scalar', [('oo', 'float32', 'x', True), ('oo', 'float64', 'z', False), ('cc', 'float32', 'y', False), ('ec', 'float64', 'z', True)])
def test_spectral_gradient(walls, precision, normal, scalar):
    project = spectral.scene(walls, precision, steps=1000, normal=normal)
    epsilon, f, choice = spectral.medium(project, scalar), spectral.frequencies(project), spectral.options(project, sample_every=4)
    _, value, planes = spectral.gradient(project, epsilon, choice, f)
    _, several, several_planes = spectral.gradient(project, epsilon, dataclasses.replace(choice, devices=tuple(devices(2))), f)
    limit = 1e-6 if precision == 'float32' else 1e-13         # the automatic stride may depend on the steps per launch
    for name in planes:
        assert (planes[name].fields == several_planes[name].fields).all()
    assert several.device == value.device and spectral.relative(several, value) < limit
    report = several_planes['out'].report
    assert report['devices'] == devices(2)
    assert report['last_backward']['residual'] == pytest.approx(planes['out'].report['last_backward']['residual'], rel=1e-3)
