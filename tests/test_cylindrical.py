"""Cylindrical solver against exact modes, exact radiated power, power balance and finite differences."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import scipy.special as special
import torch

from torchfdtd import CylindricalRegion, CylindricalSimulation, CylindricalSource, Material
from torchfdtd.cylindrical import C_UM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from validate_cylindrical import sphere_case, sphere_power  # noqa: E402

LORENTZ = Material(name='Lossy', model='lorentz', epsilon_inf=2., delta_epsilon=1.5, resonance_rad_s=6e15, linewidth_rad_s=2e14)
DRUDE = Material(name='Lossless metal', model='drude', epsilon_inf=1., plasma_rad_s=1.2e16, collision_rad_s=0.)


def region(**values):
    return CylindricalRegion(**{**dict(radius=1., length=1., dr=.05, dz=.05, precision='float64', backend='cpu'), **values})


def wavenumbers(sim, epsilon=1.):
    """Wavenumbers (1/um) of all modes of a closed region, from the dense curl-curl matrix of one step."""
    media, count = sim._media(epsilon, None), 3*math.prod(sim.region.shape)
    matrix = np.empty((count, count), dtype=complex)
    for i in range(count):
        state = sim._initial_state(0)
        state['E'].view(-1)[i] = 1
        state['E'] = state['E']*(media['gain'] > 0)
        magnetic = sim._update_h(state, state['E'])
        new = sim._update_e({**magnetic, 'E': torch.zeros_like(state['E'])}, media, None)
        matrix[:, i] = new['E'].numpy().ravel()
    squared = np.linalg.eigvals(matrix)/-(C_UM*sim.dt)**2
    assert np.abs(squared.imag).max() < 1e-6*np.abs(squared).max()
    return np.sort(np.sqrt(np.abs(squared.real)))


@pytest.mark.parametrize('m', [0, 1, 2])
def test_closed_box_has_the_exact_modes_between_electric_walls(m):
    sim = CylindricalSimulation(region(m=m, boundary_r='pec', boundary_z='pec', dr=1/12, dz=1/12), [1.])
    k = wavenumbers(sim)
    assert .95 < k[-1]*C_UM*sim.dt/2/sim.region.courant_factor < 1+1e-9  # the time step follows the largest mode
    exact = sorted([math.hypot(x, p*math.pi) for x in special.jn_zeros(m, 3) for p in range(3)]
                   + [math.hypot(x, p*math.pi) for x in special.jnp_zeros(m, 3) for p in (1, 2)])[:4]
    k = k[k > 1.][:4]
    np.testing.assert_allclose(k, exact, rtol=.012)


@pytest.mark.parametrize('n_fold,m', [(4, 0), (4, 4), (1, 1)])
def test_axis_field_is_free_when_the_sector_contains_order_zero(n_fold, m):
    sim = CylindricalSimulation(region(m=m, n_phi=6, n_fold=n_fold, boundary_r='pec', boundary_z='periodic', length=.05), [1.])
    k = wavenumbers(sim)
    assert .95 < k[-1]*C_UM*sim.dt/2/sim.region.courant_factor < 1+1e-9
    nearest = k[np.abs(k-special.jn_zeros(0, 1)[0]).argmin()]
    assert nearest == pytest.approx(special.jn_zeros(0, 1)[0], rel=2e-3)


def pattern(r, phi):
    return torch.exp(-((r-.55)/.22)**2)*(1+torch.cos(4*phi))/2


def galerkin_te(m0, orders=4, radial=11, points=300, angles=64):
    """Lowest TE wavenumber of a unit metal cylinder with permittivity 1 + 2 pattern, in a Bessel basis."""
    x, w = np.polynomial.legendre.leggauss(points)
    r, w, phi = (x+1)/2, w/2*(x+1)/2, np.arange(angles)*math.pi/2/angles
    field, d_r, d_phi = [], [], []
    for m in range(m0-4*orders, m0+4*orders+1, 4):
        zeros = list(special.jnp_zeros(abs(m), radial))
        for a in ([0.]+zeros[:-1] if m == 0 else zeros):
            bessel, phase = special.jv(abs(m), a*r), np.exp(1j*m*phi)
            field.append(np.outer(bessel, phase).ravel())
            d_r.append(np.outer(a*special.jvp(abs(m), a*r), phase).ravel())
            d_phi.append(np.outer(1j*m*bessel/r, phase).ravel())
    field, d_r, d_phi = map(np.array, (field, d_r, d_phi))
    weight = np.outer(w, np.ones(angles)/angles).ravel()
    inverse = weight/(1+2*pattern(torch.tensor(r)[:, None], torch.tensor(phi)[None]).numpy()).ravel()
    squared = scipy.linalg.eigh((d_r.conj()*inverse)@d_r.T+(d_phi.conj()*inverse)@d_phi.T, (field.conj()*weight)@field.T,
                                eigvals_only=True)
    k = np.sqrt(np.abs(squared))
    return k[k > .05][0]


@pytest.mark.parametrize('m', [0, 1])
def test_patterned_sector_converges_at_second_order(m):
    exact, errors = galerkin_te(m), []
    for nr, n_phi in ((8, 5), (16, 10)):
        sim = CylindricalSimulation(region(m=m, n_phi=n_phi, n_fold=4, dr=1/nr, dz=1/nr, length=1/nr, boundary_r='pec',
                                           boundary_z='periodic'), [1.])
        k = wavenumbers(sim, sim.sample(lambda r, phi, z: 1+2*pattern(r, phi), 1))
        errors.append(k[np.abs(k-exact).argmin()]/exact-1)
    assert 3.3 < errors[0]/errors[1] < 4.7, errors
    assert abs(errors[1]) < 4e-3


@pytest.mark.parametrize('m', [0, 1, 4])
def test_side_absorber_reflects_below_one_part_in_a_thousand(m):
    """Cylindrical wave from r = 0.4 um against a run whose wall is out of reach."""
    fields = []
    for radius in (2., 8.):
        sim = CylindricalSimulation(region(radius=radius, m=m, dr=.02, dz=.02, length=.02, boundary_z='periodic', pml_cells=16), [.45, .55, .65])
        profile = torch.zeros(sim.region.shape[0], dtype=torch.float64)
        profile[20] = 1
        fields.append(sim.run(1., sim.sheet(0, Ez=profile), planes=[0], steps=900).fields['Ez'][0, :, 75, 0])
    assert float(((fields[0]-fields[1])/fields[1]).abs().max()) < 1e-3


def test_side_filters_are_exact_inverses():
    """Waves along z inside the side absorber see s/q times q/s. A mismatch there is gain for guided waves."""
    sim = CylindricalSimulation(region(length=1.6), [.8])
    (_, _, electric), = sim._layers['E'][1]
    (_, _, magnetic), = sim._layers['H'][1]
    torch.manual_seed(1)
    signal = torch.randn(300, 12, dtype=torch.float64)
    for e, h in ((0, 1), (1, 0)):  # Er with Hp and Ep with Hr share their radii
        out = []
        memory = [torch.zeros(12, dtype=torch.float64) for _ in range(4)]
        for value in signal:
            for j, (filters, component) in enumerate(((electric, e), (electric, e), (magnetic, h), (magnetic, h))):
                gain, decay, weight = (c[component, :, 0, 0] for c in filters[j % 2])
                value, memory[j] = gain*value+memory[j], decay*memory[j]+weight*value
            out.append(value)
        torch.testing.assert_close(torch.stack(out), signal, rtol=1e-9, atol=1e-9)


def test_light_trapped_between_plates_does_not_depend_on_the_side_absorber():
    flux = []
    for radius in (1.2, 1.8):
        sim = CylindricalSimulation(region(radius=radius, dr=.04, dz=.04, m=1, boundary_z='pec'), [.65, .75])
        plate = sim.sample(lambda r, phi, z: torch.where(z < .5, 2.25, 1.))
        flux.append(sim.run(plate, sim.dipole(.48), planes=[.72], decay=1e-7).flux(.48)[0].numpy())
    np.testing.assert_allclose(flux[0], flux[1], rtol=.005)


def pipe(length=3., step=.025, wavelengths=(.7, .8), materials=(), **values):
    """Metal pipe of radius 0.35 um driven in its TE11 mode."""
    sim = CylindricalSimulation(region(radius=.35, length=length, dr=.025, dz=step, m=1, boundary_r='pec', pml_cells=round(.5/step), **values),
                                wavelengths, materials)
    kc = special.jnp_zeros(1, 1)[0]/.35
    r_half, r = sim.positions('Er')[0].numpy(), sim.positions('Ep')[0].numpy()
    # E ~ (J1(kc r)/r, i J1'(kc r) kc) exp(i phi); Ep is stored divided by i.
    return sim, sim.sheet(.8, Er=torch.tensor(special.j1(kc*r_half)/r_half), Ep=torch.tensor(kc*special.jvp(1, kc*r))), kc


def test_dispersive_slab_in_a_pipe_transmits_the_exact_power():
    sim, source, kc = pipe(step=.0125, materials=[LORENTZ])
    fill = sim.sample(lambda r, phi, z: ((z > 1.2) & (z < 1.5)).to(r.dtype))[None]
    empty, filled = (sim.run(1., source, fill=f, planes=[2.], decay=1e-9).flux()[0].numpy() for f in (0*fill, fill))
    k = 2*np.pi/sim.wavelengths_um
    omega = 2*np.pi*sim.frequencies
    epsilon = 2+1.5*6e15**2/(6e15**2-omega**2-2j*2e14*omega)
    outside, inside = np.sqrt(k**2-kc**2+0j), np.sqrt(epsilon*k**2-kc**2)
    transmission = np.abs(1/(np.cos(inside*.3)-.5j*(outside/inside+inside/outside)*np.sin(inside*.3)))**2
    np.testing.assert_allclose(filled/empty, transmission, rtol=.015)


def test_flux_is_conserved_and_equals_the_source_power():
    sim, source, _ = pipe()
    epsilon = sim.sample(lambda r, phi, z: torch.where((z > 1.2) & (z < 1.5) & (r < .2), 4., 1.))
    result = sim.run(epsilon, source, planes=[.6, 1.1, 1.35, 1.6, 2.2], volume=True, decay=1e-12)
    flux = result.flux()
    for plane in flux[2:]:
        torch.testing.assert_close(plane, flux[1], rtol=1e-5, atol=0)
    r_half, r = sim.positions('Er')[0], sim.positions('Ep')[0]
    power = sum((.5*source.amplitude[i, :, 0]*phasor[:, :, 0, source.index].real*radius*2*math.pi*.025*.025).sum(-1) for i, phasor, radius in
                ((0, result.volume['Er'], r_half), (1, result.volume['Ep']/1j, r)))
    torch.testing.assert_close(power, flux[1]-flux[0], rtol=1e-5, atol=0)
    assert result.residual < 1e-12


@pytest.mark.parametrize('m', [0, 1])
def test_dipole_at_the_centre_of_a_sphere_radiates_the_exact_power(m):
    wavelengths = (.8, .9, 1.)
    empty, filled, _ = sphere_case(.04, m, index=1.5, radius=.4, wavelengths=wavelengths, backend='cpu', half=.7, absorber=.48)
    np.testing.assert_allclose(empty, 1, rtol=.03)
    np.testing.assert_allclose(filled, [sphere_power(1.5, .4, w) for w in wavelengths], rtol=.03)


def test_a_sector_agrees_with_the_single_order_and_the_mirrored_order():
    def flux(m, n_phi):
        sim = CylindricalSimulation(region(radius=1.2, length=2., m=m, n_phi=n_phi, n_fold=3), [.7, .9])
        epsilon = sim.sample(lambda r, phi, z: torch.where((z > .8) & (z < 1.1) & (r < .4), 3., 1.))
        return sim.run(epsilon, sim.plane_wave(.65, .2, .3), planes=[1.3]).flux(.5)[0].numpy()
    one = flux(1, 1)
    np.testing.assert_allclose(flux(-1, 1), one, rtol=1e-10)
    np.testing.assert_allclose(flux(1, 10), one, rtol=.02)


@pytest.mark.parametrize('n_phi', [1, 4])
def test_gradients_match_finite_differences(n_phi):
    sim = CylindricalSimulation(region(radius=1., length=1.5, m=1, n_phi=n_phi, n_fold=4, pml_cells=8), [.6, .8], [LORENTZ])
    torch.manual_seed(1)
    source = sim.plane_wave(.6, .2, .2)
    shape = (3, *sim.region.shape)
    inputs = [1.5+torch.rand(shape, dtype=torch.float64), .8*torch.rand(shape, dtype=torch.float64), source.amplitude]

    def objective(epsilon, fill, amplitude):
        result = sim.run(epsilon, CylindricalSource(source.index, amplitude), fill=fill, planes=[.9], volume=True, steps=250)
        return result.flux(.4).sum()+(result.volume['Ez'][:, 2:8, :, 12:17].abs()**2).sum()
    leaves = [v.clone().requires_grad_() for v in inputs]
    objective(*leaves).backward()
    for i, leaf in enumerate(leaves):
        direction = torch.randn_like(leaf)
        high, low = (objective(*[v+s*1e-5*direction if j == i else v for j, v in enumerate(inputs)]) for s in (1, -1))
        assert float((leaf.grad*direction.conj()).real.sum()) == pytest.approx(float(high-low)/2e-5, rel=1e-6)


def test_phasors_do_not_depend_on_the_pulse_or_the_precision():
    results = []
    for precision, signal in (('float64', None), ('float32', None), ('float64', lambda t: np.exp(-.5*((t-12e-15)/2e-15)**2)*np.cos(2.4e15*t))):
        sim = CylindricalSimulation(region(length=1.6, m=1, precision=precision), [.7, .9])
        epsilon = sim.sample(lambda r, phi, z: torch.where((z > .8) & (z < .9) & (r < .3), 3., 1.))
        result = sim.run(epsilon, sim.plane_wave(.7, .2), planes=[1.], steps=1500, signal=signal)
        results.append(result.fields['Er'][0, :, :8, 0].to(torch.complex128))
    torch.testing.assert_close(results[1], results[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(results[2], results[0], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('m', [0, 1])
def test_a_dispersive_film_through_the_absorbers_stays_bounded(m):
    """With the pole continued into the side absorber, the energy grows by more than 1e6 within 3000 steps."""
    sim = CylindricalSimulation(region(radius=.56, length=.96, dr=.02, dz=.02, m=m, courant_factor=.99), [.55], [DRUDE])
    fill = torch.zeros((1, 3, *sim.region.shape), dtype=torch.float64)
    fill[..., 18:30] = 1
    media, state = sim._media(1., fill), sim._initial_state(1)
    torch.manual_seed(1)
    state['E'][:, 1:14, :, 14:34] = torch.randn(3, 13, 1, 20, dtype=torch.float64)
    start = sim._energy(state)
    for _ in range(6000):
        electric = sim._update_e(state, media, None)
        state = {**electric, **sim._update_h(state, electric['E'])}
    assert sim._energy(state) < start


def test_a_film_with_permittivity_below_one_can_enter_the_absorbers():
    oxide = Material(name='Oxide', model='drude', epsilon_inf=3.8, plasma_rad_s=2.9e15, collision_rad_s=1.2e14)
    sim = CylindricalSimulation(region(radius=1.6, length=2.4, dr=.04, dz=.04, m=1), [1.25], [oxide])
    fill = sim.sample(lambda r, phi, z: ((z > 1.12) & (z < 1.4)).to(r.dtype))
    assert sim.run(1., sim.plane_wave(.8, .4, .4), fill=fill, steps=1500).residual < 1e-3


@pytest.mark.parametrize('m,n_phi', [(1, 1), (-1, 1), (1, 8), (-1, 8)])
def test_transverse_field_is_continuous_on_the_axis(m, n_phi):
    sim = CylindricalSimulation(region(radius=1.2, length=1.8, m=m, n_phi=n_phi, n_fold=4), [.8])
    result = sim.run(1., sim.plane_wave(.7, .4, .2), planes=[1.], volume=True)
    for name, values in (('Ep', result.fields['Ep'][0, 0]), ('Hr', result.fields['Hr'][0, 0]), ('Ep', result.volume['Ep'][0, ..., 20])):
        assert float((values[0]/values[1]-1).abs().max()) < .05, name


def test_sample_wraps_at_periodic_edges():
    sim = CylindricalSimulation(region(length=.4, n_phi=8, n_fold=4, boundary_z='periodic'), [1.])
    for function in (lambda r, phi, z: torch.where(z < .2, 4., 1.), lambda r, phi, z: torch.where(phi < math.pi/4, 4., 1.)):
        for component in sim.sample(function):
            assert float(component.mean()) == pytest.approx(2.5, rel=1e-6)


def test_a_run_ends_when_the_light_has_left():
    sim = CylindricalSimulation(region(radius=1.2, length=1.6, m=1, precision='float32'), [.5, 1.])
    result = sim.run(1., sim.plane_wave(.7, .3, .2))
    assert result.steps < 1000 and result.residual < 1e-6


def test_axial_sources_take_the_nearest_sample():
    sim = CylindricalSimulation(region(length=1.6), [1.])
    assert [sim.dipole(z).index for z in (.775, .79, .83)] == [15, 15, 16]  # samples at 0.775 and 0.825
    assert sim.sheet(.79, Er=1.).index == 16
    assert sim.dipole(.6).index == 12 and sim.dipole(1.).index == 19  # the limits between the absorbers


@pytest.mark.parametrize('m', [0, 1])
def test_dipole_field_has_the_phase_of_a_unit_current(m):
    """Transverse field at a distance d on a plane, near the axis, from E = i k (1 + grad grad/k^2) exp(i k R)/(4 pi R) J."""
    sim = CylindricalSimulation(region(radius=1.6, length=2.4, dr=.04, dz=.04, m=m), [1.])
    result = sim.run(1., sim.dipole(.8+(.02 if m == 0 else 0)), planes=[1.6])
    k, d, r = 2*math.pi, .8-(.02 if m == 0 else 0), (3+.5)*.04
    distance = math.hypot(r, d)
    x = k*distance
    wave = 1j*k*np.exp(1j*x)/(4*math.pi*distance)
    along, across = 3/x**2-3j/x-1, 1+1j/x-1/x**2
    exact = wave*along*r*d/distance**2 if m == 0 else wave*(across+along*(r/distance)**2)/math.sqrt(2)
    assert abs(complex(result.fields['Er'][0, 0, 3, 0])/exact-1) < .04


def test_sample_averages_over_cells():
    sim = CylindricalSimulation(region(radius=1.2, length=1.2, boundary_r='pec', boundary_z='pec'), [1.])
    sphere = sim.sample(lambda r, phi, z: (r**2+(z-.6)**2 < .4**2).double(), 8)
    for i, offset in enumerate((.5, 0., 0.)):
        radius = (torch.arange(24)+offset)*.05
        volume = 2*math.pi*(sphere[i]*radius[:, None, None]).sum()*.05**2
        assert float(volume) == pytest.approx(4/3*math.pi*.4**3, rel=.02)


@pytest.mark.parametrize('values,message', [
    (dict(radius=1.01), 'whole number'), (dict(n_phi=2), 'n_phi'), (dict(radius=.6), 'radius'), (dict(length=.6), 'length')])
def test_region_rejects_unusable_grids(values, message):
    with pytest.raises(ValueError, match=message):
        region(**values)


def test_run_rejects_inputs_it_cannot_solve():
    sim = CylindricalSimulation(region(length=1.6, m=1), [.8])
    source = sim.plane_wave(.8, .3)
    for epsilon, message in ((.5, 'at least 1'), (float('nan'), 'finite'), (2.25+.5j, 'real'), (torch.ones(3, 2, 1, 4), 'shape')):
        with pytest.raises(ValueError, match=message):
            sim.run(epsilon, source)
    with pytest.raises(ValueError, match='fill'):
        sim.run(1., source, fill=torch.zeros(1, 3, 20, 1, 32))
    with pytest.raises(ValueError, match='outside'):
        sim.run(1., source, planes=[.1])
    with pytest.raises(ValueError, match='fixed number'):
        sim.run(torch.ones(3, 20, 1, 32, requires_grad=True), source)
    with pytest.raises(ValueError, match='no content'):
        sim.run(1., source, steps=50, signal=lambda t: 0*t)
    with pytest.raises(ValueError, match='absorber starts'):
        sim.run(1., source, steps=50, planes=[.8]).flux(.9)
    with pytest.raises(ValueError, match='m = 1'):
        CylindricalSimulation(region(length=1.6), [.8]).plane_wave(.8, .3)
    with pytest.raises(ValueError, match='per wavelength'):
        CylindricalSimulation(region(length=1.6), [.2])
    with pytest.raises(ValueError, match='dispersive'):
        CylindricalSimulation(region(length=1.6), [.8], [Material(name='Glass', index=1.45)])
    with pytest.warns(RuntimeWarning, match='cut off'):
        sim.run(1., source, max_steps=200)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('n_phi', [1, 6])
def test_cuda_matches_the_cpu(n_phi):
    results = []
    for backend in ('cpu', 'cuda'):
        sim = CylindricalSimulation(region(length=1.6, m=1, n_phi=n_phi, n_fold=4, backend=backend), [.7, .9], [LORENTZ])
        fill = sim.sample(lambda r, phi, z: torch.where((z > .8) & (z < .9) & (r*(1+.2*torch.cos(4*phi)) < .3), 1., 0.))
        results.append(sim.run(1., sim.plane_wave(.7, .2), fill=fill, planes=[1.], volume=True, steps=600))
    for group in ('fields', 'volume'):
        for name, value in getattr(results[0], group).items():
            torch.testing.assert_close(getattr(results[1], group)[name].cpu(), value, rtol=1e-9, atol=1e-11)
