"""gradient="spectral": derivatives from two runs of the kernels with several steps per launch."""
import math
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from torchfdtd import (AdjointOptions, DifferentiableSimulation, FieldMonitor, Project, Region, Source,
                       SpectralAdjointOptions)
from torchfdtd.spectral_adjoint import _Spectra, _SpectralPlaneSimulation, _full_products, _ordered_sums, _pulses

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
SHAPE = 24, 20, 48
DESIGN = (20, 27)


def scene(walls='cc', precision='float32', steps=3000, injection='soft', normal='z', **region):
    """A plane wave through a patterned layer, whose fields decay within the run."""
    kind = {'o': 'periodic', 'c': 'pml', 'e': 'pec'}
    faces = {f'{a}_{s}': dict(kind=kind[w], **(dict(layers=6) if w == 'c' else {})) for a, w in zip('xyz', walls+'c') for s in ('min', 'max')}
    h = .02 if walls == 'oo' else .04
    size = tuple(n*h for n in SHAPE)
    region = Region(**{**dict(dimension='3d', size=size, mesh=h, mesh_type='uniform', mesh_auto_refine=False, steps=steps, precision=precision,
                              backend='cuda', boundaries=faces, material_sampling='yee'), **region})
    across = (size[0], size[1], 0) if walls == 'oo' else (8*h, 8*h, 0)
    source = Source(kind='plane', normal='z', size=across, center=(0, 0, -12*h), component='Ex', injection=injection, time_definition='standard',
                    **(dict(wavelength=.7, pulse_length=8e-15, pulse_offset=20e-15) if walls == 'oo' else dict(wavelength=.6, pulse_length=2e-15, pulse_offset=5e-15)))
    planes = [FieldMonitor(id='out', normal='z', size=(10*h, 7*h, 0), center=(.4*h, .2*h, 10.7*h))]
    if normal != 'z':
        planes.append(FieldMonitor(id='side', normal=normal, size=(0, 7*h, 5*h) if normal == 'x' else (7*h, 0, 5*h), center=(1.3*h, .7*h, 10*h)))
    for plane in planes:
        plane.spectrum = plane.spectrum.model_copy(update=dict(sampling='frequency', apodization='none'))
    return Project(region=region, sources=[source], monitors=planes)


def walls_of(project):
    return sum(project.region.boundaries.pair(axis)[0].kind == 'pml' for axis in (0, 1))


def medium(project, scalar=False):
    dtype = torch.float64 if project.region.precision == 'float64' else torch.float32
    shape = project.region.shape if scalar else (*project.region.shape, 3)
    epsilon = torch.ones(shape, dtype=dtype)
    epsilon[:, :, :8] = 1.7
    generator = torch.Generator().manual_seed(3)
    layer = 1.05+(1.5 if walls_of(project) == 2 else .2)*torch.rand((SHAPE[0], SHAPE[1], DESIGN[1]-DESIGN[0], *shape[3:]), generator=generator, dtype=dtype)
    epsilon[:, :, slice(*DESIGN)] = layer
    return epsilon.cuda()


def options(project, **more):
    cells = [((7, n-6) if face.kind == 'pml' else None) for n, face in zip(SHAPE, (project.region.boundaries.x_min, project.region.boundaries.y_min))]
    return SpectralAdjointOptions(design_cells=(*cells, DESIGN), **more)


def frequencies(project):
    # Waves at the cutoff of a diffraction order of a periodic cell, here .48 um, hardly decay. The pulse does not hold them.
    values = (.5, .57, .66) if walls_of(project) else (.62, .7, .8)
    return [299792458/(v*1e-6) for v in values]


def loss_of(planes, dt, magnetic=True):
    generator, loss = torch.Generator().manual_seed(5), 0.
    for plane in planes.values():
        u = plane.fields/dt
        weights = torch.randn((*u.shape, 2), generator=generator, dtype=torch.float64).to(u.real)
        weights = torch.view_as_complex(weights)
        if not magnetic:
            weights[..., 3:] = 0
        loss = loss+(u*weights).sum(dim=(1, 2)).abs().square().sum()
    return loss


def gradient(project, epsilon, choice, f, **more):
    leaf = epsilon.clone().requires_grad_()
    model = DifferentiableSimulation(project, choice, observation='plane')
    planes = model(leaf, f, **more)
    loss = loss_of(planes, project.region.time_step)
    value, = torch.autograd.grad(loss, leaf)
    return loss.detach(), value, planes


def inside(value, choice):
    return value[tuple(slice(*(cells or (None, None))) for cells in choice.design_cells)]


def relative(a, b):
    return float(((a-b).norm()/b.norm()).detach())


@gpu
@pytest.mark.parametrize('walls, injection, normal, scalar, limit', [
    ('oo', 'soft', 'z', False, 2e-3), ('oo', 'oneway', 'x', True, 2e-3), ('cc', 'soft', 'y', False, 2e-3), ('ec', 'soft', 'z', True, .02)])
def test_matches_the_discrete_adjoint_where_the_fields_decay(walls, injection, normal, scalar, limit):
    project = scene(walls, injection=injection, normal=normal)
    epsilon, f = medium(project, scalar), frequencies(project)
    choice = options(project)
    loss, value, planes = gradient(project, epsilon, choice, f)
    expected_loss, expected, reference = gradient(project, epsilon, AdjointOptions(checkpoints=40), f)
    report = planes['out'].report
    for name in reference:
        assert relative(planes[name].fields, reference[name].fields) < 1e-4
    assert abs(float(loss/expected_loss)-1) < 1e-4
    assert relative(inside(value, choice), inside(expected, choice)) < limit
    outside = value.clone()
    inside(outside, choice).zero_()
    assert not outside.any() and report['last_backward']['residual'] < .02


@gpu
def test_matches_finite_differences_in_double_precision():
    project = scene('cc', 'float64', steps=2000)
    epsilon, f, choice = medium(project), frequencies(project), options(project)
    _, value, _ = gradient(project, epsilon, choice, f)
    model = DifferentiableSimulation(project, choice)
    change = torch.zeros_like(epsilon)
    target = inside(change, choice)
    target.copy_(torch.randn(target.shape, generator=torch.Generator().manual_seed(8), dtype=torch.float64))
    slopes = []
    for h in (2e-3, 1e-3):
        up, down = (loss_of(model(epsilon+sign*h*change, f), project.region.time_step) for sign in (1, -1))
        slopes.append(float((up-down)/(2*h)))
    slope = (4*slopes[1]-slopes[0])/3
    assert float((value*change).sum()) == pytest.approx(slope, rel=2e-3)


@gpu
def test_short_adjoint_pulse_does_not_alias_on_a_decayed_slab():
    """The forward pulse permits stride 16. Even below its Nyquist limit the shorter adjoint pulse does not."""
    project = scene('oo', 'float64', steps=2000)
    r, source, plane = project.region, project.sources[0], project.monitors[0]
    dt = r.time_step
    f = [.029/dt]
    source.wavelength = 299792458/(f[0]*1e-6)
    source.pulse_length = 2*math.sqrt(math.log(2))*180*dt
    source.pulse_offset = 900*dt
    plane.size = (*r.size[:2], 0)
    plane.center = (0, 0, 10.7*r.mesh)
    choice = options(project)
    model = DifferentiableSimulation(project, choice)
    slab = torch.zeros(r.shape, dtype=torch.float64, device='cuda')
    inside(slab, choice).fill_(1.)

    def loss(epsilon):
        out = model(epsilon, f)['out']
        return (out.fields[..., 0]/dt).mean().abs().square(), out.report

    epsilon = 1+slab*.6
    value, report = loss(epsilon.requires_grad_())
    grad, = torch.autograd.grad(value, epsilon)
    assert max(report['forward_residual'], report['last_backward']['residual']) < 1e-5
    assert report['last_backward']['sample_every'] == report['sample_every'] == 16
    h = 1e-5
    up, down = (loss(epsilon.detach()+sign*h*slab)[0] for sign in (1, -1))
    assert float((grad*slab).sum()) == pytest.approx(float((up-down)/(2*h)), rel=2e-3)


@gpu
def test_zero_drive_has_zero_fields_and_gradient():
    project = scene(steps=100)
    project.sources[0].pulse_offset = 1e-12
    _, value, planes = gradient(project, medium(project), options(project), frequencies(project))
    assert not value.any() and not planes['out'].fields.any()


@gpu
def test_settings_and_repeated_calls_give_one_gradient():
    project = scene('cc')
    epsilon, f, choice = medium(project), frequencies(project), options(project)
    _, value, _ = gradient(project, epsilon, choice, f)
    for more in (dict(sample_every=1), dict(sample_every=5, adjoint_steps=2498, source_steps=700)):
        _, other, planes = gradient(project, epsilon, options(project, **more), f)
        assert relative(other, value) < 2e-3 and planes['out'].report['sample_every'] == more['sample_every']
    assert planes['out'].report['last_backward']['adjoint_steps'] == 2500        # whole strides
    leaf = epsilon.clone().requires_grad_()
    planes = DifferentiableSimulation(project, choice)(leaf, f)
    fields = planes['out'].fields/project.region.time_step
    first, = torch.autograd.grad(fields.abs().square().sum(), leaf, retain_graph=True)
    again, = torch.autograd.grad(3*fields.abs().square().sum(), leaf, retain_graph=True)
    zero, = torch.autograd.grad(0*fields.abs().sum(), leaf)
    assert relative(again, 3*first) < 1e-5 and not zero.any()
    plain = DifferentiableSimulation(project, choice)(epsilon, f)['out']
    assert not plain.fields.requires_grad and relative(plain.fields, planes['out'].fields) < 1e-6


@gpu
def test_warns_where_fields_remain():
    project = scene('cc')
    with pytest.warns(UserWarning, match='of its peak'):
        gradient(project, medium(project), options(project, adjoint_steps=60), frequencies(project)[:1])


@gpu
def test_memory_estimate_covers_the_peak():
    project = scene('cc')
    epsilon, f, choice = medium(project), frequencies(project), options(project)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _, _, planes = gradient(project, epsilon, choice, f)
    assert torch.cuda.max_memory_allocated()-before <= planes['out'].report['gpu_reservation_bytes']
    with pytest.raises(ValueError, match='smaller design_cells box'):
        gradient(project, epsilon, options(project, gpu_budget_bytes=2**20), f)


@gpu
def test_spectral_memory_under_no_grad_and_backward(monkeypatch):
    project = scene(steps=1000)
    leaf, f = medium(project).requires_grad_(), frequencies(project)
    model = DifferentiableSimulation(project, options(project))
    out = model(leaf, f)['out']
    peak, saved = (out.report[key] for key in ('gpu_reservation_bytes', 'design_spectra_bytes'))
    with torch.no_grad():
        plain = model(leaf, f)['out']
    assert not plain.fields.requires_grad and 'forward_residual' not in plain.report
    assert plain.report['design_spectra_bytes'] == 0 and plain.report['gpu_reservation_bytes'] < peak-saved
    torch.testing.assert_close(plain.fields, out.fields, atol=0, rtol=1e-5)
    # The free memory reported at backward excludes the saved forward spectra.
    monkeypatch.setattr('torchfdtd.cuda_memory.cuda_budget_limit', lambda device, required, budget: peak-saved)
    grad, = torch.autograd.grad(loss_of({'out': out}, project.region.time_step), leaf)
    assert torch.isfinite(grad).all() and grad.any()


@gpu
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), .9])
def test_refuses_bad_permittivity(value):
    project = scene()
    epsilon = medium(project)
    epsilon[7, 11, 23, 1] = value
    with pytest.raises(ValueError, match='finite epsilon'):
        DifferentiableSimulation(project, options(project))(epsilon, frequencies(project))


@gpu
def test_memory_estimate_covers_planes_with_few_points():
    """The driven cells fill the box around the points, however few they are."""
    project = scene('oo', steps=600)
    h, n = project.region.mesh, 640
    project.region.size = (n*h, n*h, SHAPE[2]*h)
    project.sources[0].size = (n*h, n*h, 0)
    project.monitors = [project.monitors[0].model_copy(update=dict(id=str(k), size=((n-4)*h, (n-4)*h, 0), center=(0, 0, (8+k)*h))) for k in range(3)]
    epsilon = torch.ones(n, n, SHAPE[2], device='cuda', requires_grad=True)
    model = DifferentiableSimulation(project, SpectralAdjointOptions(design_cells=((200, 210), (200, 210), DESIGN)), quadrature_counts={str(k): (30, 30) for k in range(3)})
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    planes = model(epsilon, frequencies(project))
    sum((plane.fields/project.region.time_step).abs().square().sum() for plane in planes.values()).backward()
    assert torch.cuda.max_memory_allocated()-before <= planes['0'].report['gpu_reservation_bytes']


def test_refuses_what_it_does_not_support():
    project = scene('cc')
    good = options(project)
    for cells in ((None, None, DESIGN), ((6, 18), (7, 14), DESIGN), ((7, 18), (7, 14), (20, 60))):
        with pytest.raises(ValueError, match='outside of the CPML'):
            DifferentiableSimulation(project, SpectralAdjointOptions(design_cells=cells))
    with pytest.raises(ValueError, match='design_cells must hold'):
        SpectralAdjointOptions(design_cells=((3, 2), None, None))
    for more in (dict(source_steps=3001), dict(adjoint_steps=500, source_steps=501)):
        with pytest.raises(ValueError, match='source_steps must not exceed'):
            DifferentiableSimulation(project, options(project, **more))
    with pytest.raises(ValueError, match='positive integer'):
        SpectralAdjointOptions(sample_every=0)
    with pytest.raises(ValueError, match='sample_every'):
        DifferentiableSimulation(project, options(project, sample_every=project.region.steps+1))
    for change in (dict(material_sampling='cell'), dict(mesh_type='graded'), dict(backend='cpu')):
        other = project.model_copy(deep=True)
        for name, value in change.items():
            setattr(other.region, name, value)
        with pytest.raises(ValueError, match='gradient="spectral" requires'):
            DifferentiableSimulation(other, good)
    with pytest.raises(ValueError, match='plane observations'):
        DifferentiableSimulation(project, good, observation='point')
    with pytest.raises(ValueError, match='conflicts'):
        DifferentiableSimulation(project, good, gradient='reverse')
    model = DifferentiableSimulation(project, good)
    assert model.gradient == 'spectral' and model.observation == 'plane'
    with pytest.raises(ValueError, match='CUDA tensor'):
        model(torch.ones(project.region.shape), [5e14])
    with pytest.raises(ValueError, match='fixed_epsilon applies only'):
        model(torch.ones(project.region.shape), [5e14], fixed_epsilon=torch.ones(project.region.shape))


def test_frequency_precision_and_design_nyquist():
    project = scene('oo', 'float64')
    model = _SpectralPlaneSimulation(project, options(project, sample_every=4))
    f = frequencies(project)
    assert torch.equal(model._theta(f), model._theta(torch.tensor(f, dtype=torch.float64)))
    with pytest.raises(ValueError, match='real'):
        model._theta([f[0]+1j])
    with pytest.raises(ValueError, match='Nyquist.*sample_every'):
        model._theta([.13/project.region.time_step])


@pytest.mark.parametrize('first,end', [(2, 7), (15, 19), (0, 16), (16, 64), (2, 64), (0, 63), (7, 61)])
def test_design_samples_across_strip_boundaries(first, end):
    # The CUDA field layout is [strip, x, component, y, z within strip].
    banks = torch.arange(2*4*7*3*5*16, dtype=torch.float64).view(2, 4, 7, 3, 5, 16)
    kernel = SimpleNamespace(strip=16, view=lambda name, bank: banks[bank],
                             _zeros=lambda *shape: banks.new_zeros(shape))
    design = _Spectra(kernel, ((1, 5), (2, 5), (first, end)), torch.tensor([.3]), 4)
    for i, kernel.parity in enumerate((1, 0, 1)):
        design.sample((i+1)*4)
        expected = torch.cat(list(banks[kernel.parity]), dim=-1)[1:5, :, 2:5, first:end]
        assert torch.equal(design.buffer[i], expected)


def test_explicit_stride_warns_for_a_broad_forward_drive():
    project = scene('oo', 'float64', steps=2000)
    manual = _SpectralPlaneSimulation(project, options(project, sample_every=16))
    theta = manual._theta([.029/project.region.time_step])
    impulse = torch.zeros(2000)
    impulse[0] = 1
    with pytest.warns(UserWarning, match='alias the forward drive'):
        assert manual._sampling([impulse], theta, len(impulse), 2) == 16


@pytest.mark.parametrize('every', [1, 5, 16])
def test_pulses_have_the_wanted_transform_and_zero_aliases(every):
    theta = 2*math.pi*torch.tensor([.0171, .0203, .0225], dtype=torch.float64)
    basis, stride = _pulses(theta, 1200, None, every)
    assert stride == every
    wanted = torch.tensor([.3-1j, 2+.5j, -.7j], dtype=torch.complex128)
    series = torch.cat([wanted.real, wanted.imag]) @ basis
    for j in range(every):
        z = torch.exp(1j*(theta[:, None]+2*math.pi*j/every)*(torch.arange(len(series))+1))
        torch.testing.assert_close((z*series).sum(dim=1), wanted if j == 0 else torch.zeros_like(wanted), rtol=0, atol=1e-10)


def test_short_pulse_reduces_the_stride_or_refuses_unresolved_frequencies():
    theta = 2*math.pi*torch.tensor([.0171, .0203, .0225], dtype=torch.float64)
    _, stride = _pulses(theta[:1], 1200, 16, 16)
    assert 1 <= stride < 16
    with pytest.raises(ValueError, match='too close'):
        _pulses(theta*torch.tensor([1, 1, .9001]), 400, None)


def test_overlapping_spectral_settings_restore_after_the_last_exit(monkeypatch):
    # Enter A, enter B, finish A, finish B. This order is possible in different threads.
    matmul = SimpleNamespace(fp32_precision='tf32')
    monkeypatch.setattr(torch.backends.cuda, 'matmul', matmul)
    with pytest.raises(RuntimeError, match='aborted'):
        with ExitStack() as first, ExitStack() as second:
            first.enter_context(_full_products())
            second.enter_context(_full_products())
            first.close()
            assert matmul.fp32_precision == 'ieee'
            raise RuntimeError('aborted')
    assert matmul.fp32_precision == 'tf32'


def test_legacy_precision_restored_on_error(monkeypatch):
    # PyTorch before per-operator precision settings.
    precision = ['medium']
    monkeypatch.setattr(torch.backends.cuda, 'matmul', SimpleNamespace())
    monkeypatch.setattr(torch, 'get_float32_matmul_precision', lambda: precision[-1])
    monkeypatch.setattr(torch, 'set_float32_matmul_precision', precision.append)
    with pytest.raises(RuntimeError, match='aborted'):
        with _full_products():
            assert precision[-1] == 'highest'
            raise RuntimeError('aborted')
    assert precision == ['medium', 'highest', 'medium']


@pytest.mark.parametrize('strict', [True, False])
def test_ordered_sums_preserve_strictness_and_restore_after_overlapping_calls(strict):
    def state():
        return torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    before = state()
    try:
        torch.use_deterministic_algorithms(strict, warn_only=False)
        with ExitStack() as first, ExitStack() as second:
            first.enter_context(_ordered_sums())
            assert state() == (True, not strict)
            second.enter_context(_ordered_sums())
            first.close()
            assert state() == (True, not strict)
        assert state() == (strict, False)
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])


@gpu
def test_tf32_products_do_not_change_the_gradient():
    """Programs and containers may allow TF32 matrix products."""
    project = scene('oo', steps=1000)
    epsilon, f, choice = medium(project), frequencies(project), options(project)
    before, values = torch.get_float32_matmul_precision(), []
    try:
        for precision in ('highest', 'high', 'medium'):
            torch.set_float32_matmul_precision(precision)
            values.append(gradient(project, epsilon, choice, f)[1])
            assert torch.get_float32_matmul_precision() == precision
            assert torch.backends.cuda.matmul.allow_tf32 == (precision != 'highest')
    finally:
        torch.set_float32_matmul_precision(before)
    assert torch.equal(values[0], values[1]) and torch.equal(values[0], values[2])
    cuda = torch.backends.cuda.matmul
    cpu = getattr(torch.backends.mkldnn, 'matmul', None)
    if hasattr(cuda, 'fp32_precision') and hasattr(cpu, 'fp32_precision'):
        # Reading the legacy global setting can raise with different policies on CPU and CUDA.
        saved = cuda.fp32_precision, cpu.fp32_precision
        try:
            cuda.fp32_precision, cpu.fp32_precision = 'tf32', 'ieee'
            assert torch.equal(gradient(project, epsilon, choice, f)[1], values[0])
            assert (cuda.fp32_precision, cpu.fp32_precision) == ('tf32', 'ieee')
        finally:
            cuda.fp32_precision, cpu.fp32_precision = saved


@gpu
def test_sums_over_shared_cells_have_one_order():
    """Points of a plane that share a cell are added on the GPU in one order, so that repeated gradients are equal bit for bit."""
    cells = torch.randint(0, 50, (200000,), device='cuda')
    values = torch.randn(2, 200000, dtype=torch.complex64, device='cuda')
    def total():
        with _ordered_sums():
            return torch.zeros((2, 50), dtype=values.dtype, device='cuda').index_add_(1, cells, values)
    first = total()
    assert all(torch.equal(total(), first) for _ in range(20))
    assert not torch.are_deterministic_algorithms_enabled()
