"""cylindrical_band: the mapped Cartesian update against the cylindrical Yee update, kernel parity and the adjoint."""
import math

import pytest
import torch

from torchfdtd import CylindricalRegion, CylindricalSimulation
from torchfdtd.cylindrical_band import BandRegion, BandSimulation


def gpu():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    pytest.importorskip('cupy')


def test_region_mapping_and_time_step():
    g = BandRegion(r_min=20., radius=22., length=1., n_fold=64, n_phi=40, dr=.02, dz=.02, pml_cells=12, pml_cells_z=12)
    region = g.cartesian()
    assert tuple(region.shape) == g.shape == (100, 40, 50)
    assert region.boundaries.y_min.kind == 'bloch' and math.isclose(region.bloch_phase[1], 2*math.pi/64)
    assert region.time_step == g.time_step == g.stable_time_step
    # The arc cell r_min dphi is wider than dr here, so the step exceeds the Cartesian limit of the same dr and dz.
    assert g.stable_time_step > .99*.02e-6/(299792458*math.sqrt(3))
    assert not BandRegion(r_min=20., radius=22., length=1., n_fold=64, n_phi=40, m=64, pml_cells=12,
                          pml_cells_z=12).complex_fields
    with pytest.raises(ValueError, match='whole number'):
        BandRegion(r_min=20.01, radius=22., length=1., n_fold=64, n_phi=40)
    with pytest.raises(ValueError, match='stable time step'):
        BandRegion(r_min=20., radius=22., length=1., n_fold=64, n_phi=40, pml_cells=12, pml_cells_z=12,
                   time_step_override=2*g.stable_time_step)


@pytest.mark.parametrize('m,n_fold', [(1, 8), (0, 8), (2, 5)])
def test_mapped_step_is_the_cylindrical_yee_step(m, n_fold):
    """One E and H step from random fields equals CylindricalSimulation's update on the same rows away from absorbers."""
    dr, first, nr, nphi, nz = .05, 20, 40, 8, 24
    band = BandSimulation(BandRegion(r_min=first*dr, radius=(first+nr)*dr, length=nz*dr, n_fold=n_fold, n_phi=nphi, m=m,
                                     dr=dr, dz=dr, pml_cells=5, pml_cells_z=5, precision='float64', backend='cpu'), [3.])
    parent = CylindricalSimulation(CylindricalRegion(radius=(first+nr+10)*dr, length=nz*dr, dr=dr, dz=dr, m=m, n_phi=nphi,
                                                     n_fold=n_fold, pml_cells=6, precision='float64', backend='cpu'), [3.])
    dt = min(parent.dt, band.region.stable_time_step)
    parent.dt = dt
    band = BandSimulation(band.region.model_copy(update={'time_step_override': dt}), [3.])
    generator = torch.Generator().manual_seed(3)
    shape = (3, nr+first+10, nphi, nz)
    random = lambda: torch.complex(torch.randn(shape, generator=generator, dtype=torch.float64),
                                   torch.randn(shape, generator=generator, dtype=torch.float64))
    e, h = random(), random()
    if not band.dtype.is_complex:
        e, h = e.real, h.real
    eps = 1.5+torch.rand((3, *shape[1:]), generator=generator, dtype=torch.float64)
    # Parent: H from E, then E from the new H, as one step of its run loop (without a source).
    media = parent._media(eps, None)
    state = parent._initial_state(0)
    state['E'], state['H'] = e.to(parent.dtype), h.to(parent.dtype)
    magnetic = parent._update_h(state, state['E'])
    expected_h = magnetic['H']
    expected_e = parent._update_e({**state, **magnetic}, media, None)['E']
    # Mapped: E' = a E, H' = a H on the rows first .. first + nr.
    rows = slice(first, first+nr)
    grid, _ = band._grid(eps[:, rows])
    grid.E.copy_((e[:, rows]*band._a['E'][..., None, None]).permute(1, 2, 3, 0))
    grid.H.copy_((h[:, rows]*band._a['H'][..., None, None]).permute(1, 2, 3, 0))
    grid.update_H()
    grid.update_E()
    got_h = grid.H.permute(3, 0, 1, 2)/band._a['H'][..., None, None]
    got_e = grid.E.permute(3, 0, 1, 2)/band._a['E'][..., None, None]
    inner = (slice(None), slice(7, nr-7), slice(None), slice(7, nz-7))
    torch.testing.assert_close(got_h[inner], expected_h[:, rows][inner], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_e[inner], expected_e[:, rows][inner], rtol=1e-12, atol=1e-12)


def scene(m, precision='float64'):
    g = BandRegion(r_min=20., radius=21.6, length=2., n_fold=64, n_phi=32, m=m, dr=.02, dz=.02, pml_cells=12,
                   pml_cells_z=12, precision=precision)
    sim = BandSimulation(g, [.53])

    def eps(r, phi, z):
        j = torch.floor((r-20.)/.3)
        ring = ((r-(20.+(j+.5)*.3)).abs() < .09+.03*torch.sin(9*phi)) & (z >= .6) & (z < 1.2)
        return torch.where(ring, 4., torch.where(z < .6, 2.13, torch.where(z < 1.2, 1.5, 1.)))
    r, phi, _ = sim.positions('Er')
    u = ((r-20.28)/.3).clamp(0, 1)*((21.32-r)/.3).clamp(0, 1)
    profile = torch.sin(.5*math.pi*u)[:, None]**2*(torch.exp(1j*m*phi)[None, :] if m else 1.)
    return sim, sim.sample(eps, 2), sim.sheet(.4, Er=profile)


@pytest.mark.cuda
@pytest.mark.parametrize('m', [0, 1])
def test_fused_kernels_match_torch_update(m):
    gpu()
    sim, eps, source = scene(m, 'float32')
    fused = sim.run(eps, source, planes=[1.5], steps=600, kernel='fused')
    torch_ = sim.run(eps, source, planes=[1.5], steps=600, kernel='torch')
    assert fused.timing['kernel'].startswith('fused') and torch_.timing['kernel'].startswith('torch')
    for name, value in fused.fields.items():
        reference = torch_.fields[name]
        assert float((value-reference).abs().max()) <= 1e-5*float(reference.abs().max())


@pytest.mark.cuda
@pytest.mark.parametrize('m', [0, 1])
def test_adjoint_gradient_against_finite_differences(m):
    gpu()
    sim, eps, source = scene(m)
    r, phi, _ = sim.positions('Er')
    weight = torch.exp(-((r-20.8)/.15)**2)[:, None]*(torch.exp(1j*m*phi)[None, :] if m else 1.)

    def objective(fields):
        return (weight.conj()*fields['Er']).sum().abs().square()

    steps = 14000  # 8000 steps leave a 2e-3 truncation error in the complex case
    value, grad, forward = sim.gradient(eps, source, objective, plane=1.5, design=(.6, 1.2), steps=steps)
    first = round(forward.volume_z[0]/.02)
    count = len(forward.volume_z)
    generator = torch.Generator(device=sim.device).manual_seed(7)
    direction = torch.randn((3, *sim.region.shape[:2], count), generator=generator, device=sim.device, dtype=torch.float64)
    direction[:, :14] = direction[:, -14:] = 0
    direction[2, ..., -1] = 0                  # Ez of the top layer lies above the design range
    step, values = 1e-3, []
    for sign in (1, -1):
        e = eps.clone()
        e[..., first:first+count] += sign*step*direction
        values.append(float(objective({'Er': sim.run(e, source, planes=[1.5], steps=steps).fields['Er'][0, 0]})))
    finite = (values[0]-values[1])/(2*step)
    adjoint = float((grad*direction).sum())
    assert abs(adjoint-finite) <= 1e-3*abs(finite)


def small(m=0):
    g = BandRegion(r_min=2., radius=2.6, length=1.2, n_fold=48, n_phi=6, m=m, dr=.02, dz=.02, pml_cells=8,
                   pml_cells_z=8, precision='float64', backend='cpu')
    return BandSimulation(g, [.6])


def test_inputs_are_checked():
    sim = small()
    with pytest.raises(ValueError, match='at least 1'):
        sim.run(.5, sim.sheet(.3, Er=1.), steps=10)
    with pytest.raises(ValueError, match='shape'):
        sim.run(torch.ones(sim.region.shape[2], dtype=torch.float64), sim.sheet(.3, Er=1.), steps=10)
    with pytest.raises(ValueError, match='between the z absorbers'):
        sim.gradient(1., sim.sheet(.3, Er=1.), lambda f: f['Er'].abs().sum(), plane=.8, design=(.1, .6), steps=10)


def test_design_layers_and_empty_adjoint_runs(monkeypatch):
    """Layers with a sample in the design range, zero outside it and in the radial absorbers, and no run without a source."""
    sim = small()
    calls = []
    run = BandSimulation.run
    monkeypatch.setattr(BandSimulation, 'run', lambda self, *a, **k: calls.append(1) or run(self, *a, **k))
    r, _, _ = sim.positions('Er')
    weight = ((r > 2.24) & (r < 2.36)).to(torch.float64)[:, None]
    value, grad, forward = sim.gradient(2., sim.sheet(.3, Er=1.), lambda f: (weight*f['Er']).sum().real, plane=.9,
                                        design=(.4, .6), steps=300)
    assert len(calls) == 2                     # forward and one adjoint run: dJ/dE is real
    assert forward.volume_z[0] == pytest.approx(.4) and forward.volume_z[-1] == pytest.approx(.6)
    assert grad.shape == (3, 30, 6, 11) and bool(grad[2, :, :, -1].eq(0).all()) and bool(grad[0, :, :, -1].ne(0).any())
    assert bool(grad[:, :8].eq(0).all()) and bool(grad[:, -8:].eq(0).all())
