"""Diffraction orders of 2D runs, and the warnings for settings that change a result without an error."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from torchfdtd import (AdjointOptions, DifferentiableSimulation, FieldMonitor, Project, Region, SpectrumSettings, Structure,
                       diffraction_efficiency, diffraction_orders, native_radiation_plane, project_farfield)
from torchfdtd.adjoint_planes import DifferentiablePlaneResult
from torchfdtd.radiation import C0, FLUX_UNITS_2D
from torchfdtd.results import diffraction_record
from torchfdtd.solver import estimate, faces_on_nodes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from grating_orders import PERIOD, make_project, order_efficiencies  # noqa: E402


def line_plane(normal, order, period=2., wavelength=.9, n=1.4, bloch=.3, count=32, electric=1.):
    """One forward order with E along z on the line plane of a 2D run."""
    x = (np.arange(count)+.5)*period/count-period/2
    points = np.zeros((count, 3))
    points[:, 1 if normal == 'x' else 0] = x
    k0 = 2*np.pi/wavelength
    kt = bloch+2*np.pi*order/period
    kn = np.sqrt((n*k0)**2-kt**2)
    k = np.array([kn, kt, 0]) if normal == 'x' else np.array([kt, kn, 0])
    e = np.array([0, 0, electric])
    fields = np.r_[e, np.cross(k, e)/k0][None, :]*np.exp(1j*kt*x)[:, None]
    real = lambda v: torch.tensor(v, dtype=torch.float64)
    return DifferentiablePlaneResult(torch.tensor(fields[None], dtype=torch.complex128), real([C0/(wavelength*1e-6)]), real(points),
                                     torch.full((count,), period*1e-6/count, dtype=torch.float64), (count,), normal, 'run', {},
                                     flux_units=FLUX_UNITS_2D)


@pytest.mark.parametrize('period', [2., 2.4])     # 2.4 is not a float32 number
@pytest.mark.parametrize('normal', ['x', 'y'])
def test_a_plane_wave_goes_into_its_order_with_its_full_flux(normal, period):
    plane = line_plane(normal, -1, period=period)
    result = diffraction_orders(plane, [-1, 0, 1], period_um=period, refractive_index=1.4, bloch_wavevector_per_um=np.float64(.3))
    assert result.orders.tolist() == [-1, 0, 1]
    power = result.forward_power[0]/plane.flux()[0]
    np.testing.assert_allclose(power, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(result.backward_power[0]/plane.flux()[0], 0, atol=1e-12)


def test_transverse_interpolation_depends_on_yee_component():
    """Only fields on x nodes are averaged at the x midpoints of a y-normal line."""
    from torchfdtd.field_monitors import interpolation_map, plane_plan
    from torchfdtd.solver import field_axes

    period, dx = 2., .04
    r = Region(size=(period, 4., 1.), mesh=dx, material_sampling='yee',
               boundaries={f'x_{side}': dict(kind='periodic') for side in ('min', 'max')})
    points = plane_plan(r, FieldMonitor(normal='y', size=(period, 0, 1)))['points_um']
    kx = 2*np.pi/period
    for component in ('Ez', 'Hx', 'Ex', 'Hz'):
        x = field_axes(r, component)[0]
        index, weights = interpolation_map(r, component, points)
        sampled = (weights*np.exp(1j*kx*x[index//(3*r.shape[1])])).sum(axis=0)
        factor = np.cos(kx*dx/2) if component in ('Ez', 'Hx') else 1.
        np.testing.assert_allclose(sampled, factor*np.exp(1j*kx*points[:, 0]), rtol=0, atol=1e-12)


def test_2d_arguments_and_uses_are_checked():
    plane = line_plane('y', 0)
    with pytest.raises(ValueError, match='list of integers'):
        diffraction_orders(plane, [(0, 0), (0, 1)], period_um=2.)
    with pytest.raises(ValueError, match='one number'):
        diffraction_orders(plane, [0], period_um=(2., 2.))
    with pytest.raises(ValueError, match='full declared rectangle'):
        diffraction_orders(plane, [0], period_um=1.)
    nonplanar = replace(plane, points_um=plane.points_um.clone())
    nonplanar.points_um[0, 2] = .1
    with pytest.raises(ValueError, match='constant z'):
        diffraction_orders(nonplanar, [0], period_um=2.)
    with pytest.raises(ValueError, match='diffraction_efficiency only'):
        project_farfield({'y_max': plane}, [[0., 1., 0.]], bounds_um=((-1, 1),)*3, open_surface=True)


@pytest.mark.parametrize('key,value', [('period_um', torch.tensor(2+.1j)),
                                       ('bloch_wavevector_per_um', np.complex128(.3+.2j))])
def test_2d_rejects_complex_metadata_before_casting(key, value):
    with pytest.raises(ValueError, match='must be real'):
        diffraction_orders(line_plane('y', 0), [0], **{'period_um': 2., key: value})


@pytest.mark.parametrize('order', [1+1e-8, 2**62, -(2**63)])
def test_check_order_before_rounding_or_overflow(order):
    with pytest.raises(ValueError, match='integer|Nyquist'):
        diffraction_orders(line_plane('x', 0), [order], period_um=2.)


def test_line_record_has_scalar_orders_and_json_null_for_evanescent_efficiency():
    p = line_plane('x', 0, bloch=0.)
    record = diffraction_record(p, p, [0, 4], period_um=2., refractive_index=1.4)
    assert record.units['orders'] == 'integer' and record['orders'].tolist() == [0, 4]
    data = json.loads(json.dumps(record.as_dict(), allow_nan=False))
    assert data['values']['efficiency'][0][0] == pytest.approx(1.)
    assert data['values']['efficiency'][0][1] is None
    assert not data['valid']['efficiency'][0][1] and 'evanescent' in data['reasons']['efficiency'][0][1]
    assert np.isnan(record['efficiency'][0, 1])


def test_line_record_refuses_an_area_reference():
    p = line_plane('x', 0)
    with pytest.raises(ValueError, match='both be 2D or both 3D'):
        diffraction_record(p, replace(p, flux_units='reduced E*H * s^2 * m^2'), [0], period_um=2.)


def test_grating_example_agrees_with_rcwa():
    # RCWA with 61 and 101 orders: T = 0.32112, 0.12288, 0.32112 and R = 0.04004, 0.15479, 0.04004.
    result = order_efficiencies(make_project(mesh=.05, path_um=100., backend='cpu'))
    np.testing.assert_allclose(list(result['T'].values()), [.32112, .12288, .32112], atol=.006)
    np.testing.assert_allclose(list(result['R'].values()), [.04004, .15479, .04004], atol=.006)


def test_the_gradient_of_a_2d_order_matches_a_finite_difference():
    project = make_project(mesh=.1, path_um=20., backend='cpu')
    project.region.precision, project.region.interface_method = 'float64', 'staircase'
    project.structures = []
    model = DifferentiableSimulation(project, AdjointOptions(checkpoints=8), observation='plane')
    frequency = [C0/1.55e-6]
    shape = project.region.shape
    air = torch.ones(shape, dtype=torch.float64)
    reference = model(air, frequency)['transmitted']
    pattern = torch.zeros(shape, dtype=torch.float64)
    pattern[3:9, shape[1]//2-2:shape[1]//2+3] = 1
    value = lambda epsilon: diffraction_efficiency(model(epsilon, frequency)['transmitted'], reference, [1], period_um=PERIOD)[0, 0]
    epsilon = (air+pattern).requires_grad_()
    value(epsilon).backward()
    with torch.no_grad():
        change = (value(epsilon+1e-4*pattern)-value(epsilon-1e-4*pattern))/2e-4
    assert abs(change) > 1e-3
    assert float((epsilon.grad*pattern).sum()) == pytest.approx(float(change), rel=1e-6)


def warned(project, text):
    return [w for w in estimate(project)['warnings'] if text in w]


def test_faces_on_grid_nodes_are_named_for_yee_staircase_sampling_only():
    def project(center=0., **region):
        return Project(region=Region(size=(4, 4, 1), mesh=.05, **region),
                       structures=[Structure(name='film', center=(center, 0, 0), size=(.5, 8, 1))])
    assert 'film' in warned(project(material_sampling='yee'), 'grid nodes')[0]
    assert not warned(project(.025, material_sampling='yee'), 'grid nodes')
    assert not warned(project(material_sampling='cell'), 'grid nodes')
    assert not warned(project(material_sampling='yee', interface_method='subpixel'), 'grid nodes')


def test_an_ignored_custom_frequency_list_is_reported():
    def project(sampling):
        return Project(monitors=[FieldMonitor(name='T', spectrum=SpectrumSettings(sampling=sampling, apodization='none',
                                               custom_frequencies_hz=[2e14, 3e14]))])
    assert 'sampling="custom"' in warned(project('frequency'), 'custom_frequencies_hz is ignored')[0]
    assert not warned(project('custom'), 'custom_frequencies_hz is ignored')


@pytest.mark.parametrize('local,global_sampling', [('frequency', 'custom'), ('custom', 'frequency')])
def test_global_frequency_warning_matches_the_recorded_samples(local, global_sampling):
    from torchfdtd import Simulation

    def spectrum(sampling):
        return SpectrumSettings(sampling=sampling, apodization='none', custom_frequencies_hz=[2.1e14], frequency_points=2)
    p = Project(region=Region(backend='cpu', steps=12), global_monitor=spectrum(global_sampling),
                monitors=[FieldMonitor(id='out', use_global_monitor=True, spectrum=spectrum(local))])
    actual = Simulation(p).run().field_monitor('out')['frequency_hz']
    ignored = not np.array_equal(actual, [2.1e14])
    assert ignored == (global_sampling == 'frequency')
    assert bool(warned(p, 'custom_frequencies_hz is ignored')) == ignored


def test_grid_face_warning_keeps_the_first_five_names_and_ignores_outer_faces():
    r = Region(size=(4, 4, 1), mesh=.05, material_sampling='yee')
    boxes = [Structure(name=str(i), size=(.5, 4, 1)) for i in range(8)]
    p = Project(region=r, structures=[Structure(name='outer', size=(4, 4, 1)), *boxes])
    assert faces_on_nodes(p) == [str(i) for i in range(8)]
    assert warned(p, 'grid nodes')[0].startswith('0, 1, 2, 3, 4 and others')


def test_native_2d_records_are_adapted():
    with pytest.raises(ValueError, match='Enable all six'):
        native_radiation_plane(dict(components=['Ez', 'Hx']))
