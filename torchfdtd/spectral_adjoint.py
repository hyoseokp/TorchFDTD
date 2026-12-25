"""Material gradients of frequency planes from two runs of the kernels with several time steps per launch.

The discrete Yee/CPML system is reciprocal at every frequency. With z = exp(i theta), theta = 2 pi f dt, C the Courant
number and X(z) the sum of X[n] z^n over the states n, the fields E, H of impressed increments s, m satisfy

    (1-z) E - z C/eps curl H = s,        (1-z) H + C curl E = m.

Its operator is symmetric after the rows are multiplied by eps/C and -z/C. So a second run, driven at the monitor cells by
the derivative of the loss, gives a field A with dL/d eps = -Re sum_f (1-z) A E / C in every cell. The increments of this
run are pulses whose transform has the wanted value at each of the frequencies.

Both runs keep running transforms of E in the design cells only. The recorded adjoint (reversible_cpml) differentiates the
truncated sums themselves, whereas this gradient takes both runs to have decayed at their end.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from types import SimpleNamespace
import warnings

import numpy as np
import torch

from .adjoint_planes import COMPONENTS, DifferentiablePlaneResult, _plane_signature, _run_fingerprint
from .boundaries import reject_pmc_faces
from .differentiable import _System
from .field_monitors import interpolation_map, plane_plan
from .models import Monitor, Project
from .plan import PlanInvalidated

CONDITION = 300                    # of the equations for the pulses at most: neighbouring frequencies then still separate well in FP32
NAME = 'DifferentiableSimulation(gradient="spectral")'
SAMPLES = 8                        # of the design cells that wait for one matrix product
RESIDUAL = .2                      # part of the peak field at the end of a run from which on it warns


@dataclass(frozen=True)
class SpectralAdjointOptions:
    """Settings of gradient="spectral".

    design_cells: for x, y and z the first cell and the end (exclusive) of the box in which epsilon is differentiated, or
        None for the whole axis. Outside of it the gradient is zero whatever the derivative is. It holds no source and no CPML cell.
    adjoint_steps: time steps of the second run, by default those of the project. Rounded up to whole strides of sample_every.
    source_steps: length of the pulses that drive it, by default as short as the spacing of the frequencies allows.
    sample_every: steps between two samples of the design cells, by default from the spectrum of the sources.
    gpu_budget_bytes: upper bound of the memory estimate, besides 80% of the free GPU memory.
    """
    design_cells: tuple = (None, None, None)
    adjoint_steps: int | None = None
    source_steps: int | None = None
    sample_every: int | None = None
    gpu_budget_bytes: int | None = None

    def __post_init__(self):
        if type(self.design_cells) is not tuple or len(self.design_cells) != 3 or any(
                cells is not None and (type(cells) is not tuple or len(cells) != 2 or any(type(v) is not int for v in cells)
                                       or not 0 <= cells[0] < cells[1]) for cells in self.design_cells):
            raise ValueError('design_cells must hold None or (first, end) with 0 <= first < end for each of x, y and z.')
        for name in ('adjoint_steps', 'source_steps', 'sample_every', 'gpu_budget_bytes'):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f'{name} must be a positive integer or None.')


def _design_box(project, options):
    r = project.region
    box = []
    for axis, (cells, n) in enumerate(zip(options.design_cells, r.shape)):
        first, end = cells or (0, n)
        low, high = (r.pml_layers(axis, side) if r.boundaries.pair(axis)[side].kind == 'pml' else 0 for side in (0, 1))
        # Half nodes of the layers reach one cell further at the lower side.
        if end > n or low and first <= low or high and end > n-high:
            raise ValueError(f'design_cells along {"xyz"[axis]} must lie within {(low+1 if low else 0, n-high)}, outside of the CPML.')
        box.append((first, end))
    return tuple(box)


def _validate(project):
    from .cuda_kernels import resolve_cuda_kernel
    r = project.region
    reject_pmc_faces(r, NAME)
    if (r.dimension != '3d' or r.mesh_type != 'uniform' or r.mesh_steps is not None or r.material_sampling != 'yee'
            or r.interface_method != 'staircase' or r.complex_fields or r.run_control.auto_shutoff or r.memory_mode == 'streamed'):
        raise ValueError('gradient="spectral" requires a uniform 3D mesh, real fields, Yee staircase sampling and a fixed number of '
                         'resident steps. Use gradient="checkpoint" for other scenes.')
    if r.backend == 'cpu' or r.cuda_kernel == 'torch':
        raise ValueError('gradient="spectral" requires the fused CUDA kernels.')
    if any(m.model != 'dielectric' or m.oscillators for m in project.materials):
        raise ValueError('gradient="spectral" supports nondispersive dielectrics only. Use gradient="checkpoint".')
    if any(s.enabled and s.kind == 'tfsf' for s in project.sources):
        raise ValueError('gradient="spectral" does not support TFSF sources.')


class _Spectra:
    """Running transforms of E in the design cells, or their product with those of another run."""

    def __init__(self, kernel, box, theta, every, *, forward=None):
        self.kernel, self.every, self.theta, self.forward = kernel, every, theta, forward
        self.x, self.y, (first, end) = slice(*box[0]), slice(*box[1]), box[2]
        size = kernel.strip
        self.parts = [(a, slice(max(first-a*size, 0), min(end-a*size, size)), slice(max(a*size-first, 0), min(a*size+size, end)-first))
                      for a in range(first//size, (end-1)//size+1)]
        shape = box[0][1]-box[0][0], 3, box[1][1]-box[1][0], end-first
        self.cells, self.shape = math.prod(shape), shape
        self.buffer, self.times, self.peaks = kernel._zeros(SAMPLES, *shape), [], []
        self.total = kernel._zeros(2*len(theta), self.cells) if forward is None else kernel._zeros(self.cells)

    def sample(self, step):
        """Take the state after `step` steps."""
        field, target = self.kernel.view('E'), self.buffer[len(self.times)]
        for strip, cells, place in self.parts:
            target[..., place].copy_(field[strip][self.x, :, self.y, cells])
        self.times.append(step)
        if len(self.times) == SAMPLES:
            self.flush()

    def flush(self):
        if not self.times:
            return
        samples = self.buffer[:len(self.times)].view(len(self.times), -1)
        low, high = samples.aminmax(dim=1)
        self.peaks.append(torch.maximum(-low, high))
        phase = torch.outer(torch.tensor(self.times, dtype=torch.float64), self.theta)
        if self.forward is None:
            weight = torch.cat([phase.cos(), phase.sin()], dim=1).T*self.every
            self.total.addmm_(weight.to(samples), samples)
        else:                                                 # -Re (1-z) z^n E for every sample n of the other field
            z = torch.exp(1j*phase)*(1-torch.exp(1j*self.theta))*-self.every
            weight = torch.cat([z.real, -z.imag], dim=1).to(samples)
            for a in range(0, self.cells, 2**22):
                b = min(a+2**22, self.cells)
                self.total[a:b] += ((weight @ self.forward[:, a:b])*samples[:, a:b]).sum(dim=0)
        self.times = []

    def residual(self):
        """The largest field of the last samples over the largest of all."""
        peaks = torch.cat(self.peaks)
        return float(peaks[-4:].max()/peaks.max().clamp_min(torch.finfo(peaks.dtype).tiny))


def _pulses(theta, steps, length):
    """(pulses [2K][length], their number of steps, matrix from (Re B, Im B) to the amplitudes of the pulses).

    The pulses are cos and sin of every frequency under a sin^2 window. The matrix makes the sum of s[n] z^(n+1) over the
    steps equal to B at all frequencies together."""
    best = None
    for pulse in [length] if length else [steps*eighths//8 for eighths in range(1, 8) if steps*eighths >= 64]:
        at = torch.arange(pulse, dtype=torch.float64)
        phase = torch.outer(theta, at+1)
        window = torch.sin(math.pi*(at+.5)/pulse)**2
        waves = torch.cat([phase.cos(), phase.sin()])
        basis = waves*(window*2/window.sum())
        matrix = waves @ basis.T
        condition = float(torch.linalg.cond(matrix))
        if condition <= CONDITION:
            best = basis, matrix
        if condition <= 4:                                    # longer pulses only shorten the time for the decay
            break
    if best is None:
        raise ValueError(f'The {len(theta)} frequencies are too close to each other for a run of this length. Raise steps or adjoint_steps'
                         f'{", or source_steps" if length else ""}, or use gradient="reverse" or "checkpoint".')
    return best[0], torch.linalg.inv(best[1])


class _SpectralPlaneSimulation:
    """Collocated six-component spectra of field planes with gradients from reciprocity."""

    def __init__(self, project, options=None, *, quadrature_counts=None):
        self.options = options or SpectralAdjointOptions()
        self.project = Project.model_validate(project.model_dump())
        _validate(self.project)
        self.box = _design_box(self.project, self.options)
        if (self.options.source_steps or 0) > (self.options.adjoint_steps or self.project.region.steps):
            raise ValueError('source_steps must not exceed the steps of the backward run.')
        r = self.project.region
        active = [m for m in self.project.monitors if m.enabled]
        if not active or any(m.kind != 'field' for m in active):
            raise ValueError('gradient="spectral" requires enabled field monitors only.')
        counts = dict(quadrature_counts or {})
        if set(counts)-{m.id for m in active}:
            raise ValueError('Quadrature counts must refer to enabled monitor IDs.')
        self.planes = []
        for raw in active:
            monitor = self.project.resolved_monitor(raw)
            if monitor.time_downsample != 1 or monitor.spectrum.apodization != 'none':
                raise ValueError('Differentiable planes require time_downsample=1 and no apodization.')
            if monitor.dft_precision == 'float64' and r.precision != 'float64':
                raise ValueError('Mixed field/DFT precision is not supported by plane adjoints.')
            plan = plane_plan(r, monitor, counts.get(monitor.id))
            maps = [interpolation_map(r, component, plan['points_um']) for component in COMPONENTS]
            self.planes.append((monitor, plan, maps))
        self.driven = sum(math.prod(end-first for first, end in self._cells(*pair)[2]) for _, _, maps in self.planes for pair in maps)
        self.signature, self.fingerprint = _plane_signature(self.project), _run_fingerprint(self.project)
        self._snapshot = self.project.model_dump()
        self._internal = self.project.model_copy(deep=True)
        self._internal.monitors = [Monitor()]

    def _cells(self, index, weight):
        """(points in use, their cells per corner, box of these cells) of an interpolation map."""
        ny, nz = self.project.region.shape[1:]
        used = (weight != 0).any(axis=1)
        cells = index[used]//3
        at = cells//(ny*nz), cells//nz % ny, cells % nz
        return used, at, tuple((int(a.min()), int(a.max())+1) for a in at)

    @property
    def plan(self):
        from .plan import resolve_plan
        return resolve_plan(self.project)

    def _theta(self, frequency_hz):
        f = torch.as_tensor(frequency_hz).detach().reshape(-1).to('cpu', torch.float64)
        if not len(f) or not bool(torch.isfinite(f).all()) or bool((f <= 0).any()) or bool((f*self.project.region.time_step >= .5).any()):
            raise ValueError('Frequencies must be nonempty, finite, positive and below temporal Nyquist.')
        return 2*math.pi*f*self.project.region.time_step

    @staticmethod
    def _rows(every):
        """Steps whose increments are computed together. Among the automatic strides, 15 gives the most."""
        return every*math.ceil(16/every)

    def reservation(self, frequency_count, *, material_components=3):
        """Estimated peak GPU bytes of a forward or backward call besides the tensors of the caller."""
        r = self.project.region
        real = 8 if r.precision == 'float64' else 4
        nx, ny, nz = r.shape
        cells = nx*ny*(-(-nz//16)*16)
        layers = [sum(r.pml_layers(a, s)+1 for s in (0, 1) if r.boundaries.pair(a)[s].kind == 'pml') for a in range(3)]
        psi = 16*real*(layers[0]*ny*nz+layers[1]*nx*nz+layers[2]*nx*ny)
        design = 3*math.prod(end-first for first, end in self.box)
        points = sum(len(plan['weights']) for _, plan, _ in self.planes)
        spectra = 2*frequency_count*design*real
        # Fields in two banks, inverse permittivity with the gains of the kernel or its codes, samples and transforms.
        run = (12+6)*real*cells+psi+(SAMPLES+1)*design*real
        # The driven cells take three copies of their transforms before the backward run, then their amplitudes and the rows of the feed.
        seeds = 6*frequency_count*self.driven*real
        feed = (2*frequency_count+self._rows(self.options.sample_every or 15))*self.driven*real
        total = max(run+feed, 3*real*cells+seeds)+spectra+points*6*(4*frequency_count*real+8*(8+2*real))+2**27
        return dict(gpu_reservation_bytes=total, design_spectra_bytes=spectra)

    def _admit(self, frequencies, device):
        from .cuda_memory import cuda_budget_limit
        needed = self.reservation(frequencies)
        limit = cuda_budget_limit(device, needed['gpu_reservation_bytes'], self.options.gpu_budget_bytes)
        if needed['gpu_reservation_bytes'] > limit:
            raise ValueError(f'gradient="spectral" needs about {needed["gpu_reservation_bytes"]/2**30:.2f} GiB of GPU memory and '
                             f'{limit/2**30:.2f} GiB are available. {needed["design_spectra_bytes"]/2**30:.2f} GiB of it hold the spectra of the '
                             'design cells: use a smaller design_cells box, fewer frequencies or smaller planes.')
        return needed

    def _sampling(self, sources, theta, steps, launch):
        """Steps between samples, whole launches where possible, such that no field of the source spectrum aliases onto a frequency of the planes."""
        if self.options.sample_every:
            return self.options.sample_every
        high = float(theta.max())/(2*math.pi)
        edge = high+8/steps
        size = 8*steps
        wave = sum(torch.fft.rfft(values.double().cpu(), size).abs()/values.abs().max().double().cpu().clamp_min(1e-300)
                   for family in 'EH' for _, _, values, _ in sources[family])
        if torch.is_tensor(wave):
            at = torch.arange(len(wave), dtype=torch.float64)/size
            level = 1e-3*wave[(theta/(2*math.pi)*size).round().long()].min()
            strong = torch.nonzero(wave > level)
            edge = max(edge, float(at[strong[-1, 0]]))
        every = max(1, min(16, math.ceil(1/(high+edge))-1))
        return every//launch*launch or every

    def _prepare(self, epsilon, *, planes=(), feeds=(), feed_steps=0, most=4, codes=None):
        """(system, YeePass of at most `most` steps, its material codes, PlaneSpectra) on empty fields."""
        from .cuda_multistep import SMALL, TILES, TINY, PlaneSpectra, Unsupported, YeePass, _best_steps, material_codes
        with torch.no_grad():
            system = _System(self._internal, epsilon.detach(), prepare_kernels=False)
        grid = system.grid
        grid.region = self._internal.region
        for segments in grid.cpml.values():
            for segment in segments:
                segment['psi'] = None                         # the kernel has CPML memory of its own
        system.segments = []
        sources = {family: [] for family in 'EH'}
        if planes:
            for family in 'EH':
                for loc, component, values, profile in system.sources[family]:
                    if profile is not None:
                        raise ValueError('gradient="spectral" does not support sources with a spatial profile.')
                    box = tuple(i.indices(n)[:2] if isinstance(i, slice) else (int(i), int(i)+1) for i, n in zip(loc, system.shape))
                    if all(a < d and c < b for (a, b), (c, d) in zip(box, self.box)):
                        raise ValueError('design_cells must not hold cells of a source.')
                    sources[family].append((component, box, values))
        for plane in planes:
            plane.grid = grid
        spectra = [PlaneSpectra(planes)] if planes else []
        cells, kernels, reason = math.prod(system.shape), [], None
        tiles = TILES if cells < TINY and epsilon.dtype == torch.float32 else TILES[:1]
        for steps in range(min(most, _best_steps(grid)), 1, -1):
            for interior in tiles:
                try:
                    kernels.append(YeePass(grid, steps, sources=sources, boxes=spectra, feeds=feeds, feed_steps=feed_steps, interior=interior))
                except Unsupported as exc:
                    reason = str(exc)
            if kernels and cells >= SMALL:
                break
        if not kernels:
            raise ValueError(f'gradient="spectral" does not support {reason}.')
        kernel = min(kernels, key=YeePass.effort)
        if codes is None:
            codes = material_codes(grid.inverse_permittivity)
        return system, kernel, codes, spectra

    def _tune(self, kernel, kind):
        """The block length of the fastest trial passes, which later calls on such a grid take over."""
        from .cuda_multistep import _blocks
        r = self._internal.region
        key = repr((kind, r.shape, r.boundaries, r.pml_cells, kernel.dtype, kernel.tensor_device)), kernel.T, repr(kernel.sizes)
        if key not in _blocks:
            seconds = kernel.tune(kernel.options())
            _blocks[key] = kernel.chunk, seconds
        kernel.divide(_blocks[key][0])

    def _observers(self, epsilon, theta):
        """What cuda_multistep.PlaneSpectra needs of a frequency plane, for all six components and the given frequencies."""
        r, dtype, device = self.project.region, epsilon.dtype, epsilon.device
        wide = torch.complex128 if dtype == torch.float64 else torch.complex64
        window = torch.full((r.steps,), r.time_step, dtype=dtype, device=device)
        out = []
        for monitor, plan, maps in self.planes:
            out.append(SimpleNamespace(
                monitor=monitor, components=list(COMPONENTS), frequency=theta.numpy()/(2*math.pi*r.time_step), windows=[window, window],
                maps=[(torch.as_tensor(i, device=device, dtype=torch.long), torch.as_tensor(w, device=device, dtype=dtype)) for i, w in maps],
                omega=(1j*theta).to(device), half_phase=torch.exp(.5j*theta).to(device, wide),
                value=torch.zeros((len(theta), len(plan['weights']), 6), device=device, dtype=wide)))
        return out

    def _forward(self, epsilon, theta, report, record):
        from .cuda_multistep import MultistepRun
        started, r = time.perf_counter(), self.project.region
        planes = self._observers(epsilon, theta)
        system, kernel, codes, spectra = self._prepare(epsilon, planes=planes)
        counter = torch.zeros(1, dtype=torch.long, device=epsilon.device)
        run = MultistepRun(kernel, spectra, counter, None, codes, graph=True)
        system.grid.inverse_permittivity = None
        for plane in planes:
            plane.maps = None
        self._tune(kernel, 'forward')
        every = report['sample_every'] = self._sampling(system.sources, theta, r.steps, kernel.T)
        design = _Spectra(kernel, self.box, theta, every) if record else None
        for step in range(0, r.steps, every if record else r.steps):
            count = min(every if record else r.steps, r.steps-step)
            for part in range(0, count, run.width):
                run.advance(min(run.width, count-part))
            if record and count == every:
                design.sample(step+every)
        run._add()
        fields = torch.cat([plane.value for plane in planes], dim=1)
        if not bool(torch.isfinite(torch.view_as_real(fields)).all()):
            raise RuntimeError('The spectra of the planes became nonfinite.')
        if record:
            design.flush()
            report['forward_residual'] = design.residual()
        torch.cuda.synchronize(epsilon.device)
        report.update(forward_seconds=time.perf_counter()-started, steps_per_launch=kernel.T)
        return fields, design.total if record else None, codes

    def _seeds(self, epsilon, theta, gradient):
        """Boxes of driven cells and the transforms [2K][cell] of their increments, over a common scale."""
        r, C = self.project.region, self.project.region.rectangular_courant
        half, z = torch.exp(.5j*theta), torch.exp(1j*theta)
        feeds, values, start = [], [], 0
        for _, plan, maps in self.planes:
            points = len(plan['weights'])
            for c, (name, (index, weight)) in enumerate(zip(COMPONENTS, maps)):
                g = gradient[:, start:start+points, c].conj().resolve_conj()
                if not bool((g != 0).any()):
                    continue
                used, at, box = self._cells(index, weight)
                sizes = [end-first for first, end in box]
                place = ((at[0]-box[0][0])*sizes[1]+at[1]-box[1][0])*sizes[2]+at[2]-box[2][0]
                q = torch.zeros((len(theta), math.prod(sizes)), dtype=g.dtype, device=g.device)
                for corner, w in zip(place, weight[used]):
                    q.index_add_(1, torch.as_tensor(corner, device=g.device), g*torch.as_tensor(w, device=g.device, dtype=epsilon.dtype))
                family, component = name[0], 'xyz'.index(name[1])
                if family == 'E':
                    medium = epsilon[tuple(slice(*edges) for edges in box)]
                    q *= C/(medium[..., component] if medium.ndim == 4 else medium).reshape(-1)
                else:
                    q *= (-C*half/z).to(q)[:, None]
                feeds.append((family, component, box))
                values.append(q)
            start += points
        if not feeds:
            return [], None, 0.
        values = torch.cat(values, dim=1)*r.time_step
        scale = float(values.abs().max())
        return feeds, torch.cat([values.real, values.imag])/scale, scale

    def _backward(self, epsilon, spectra, codes, theta, gradient, report):
        started, options = time.perf_counter(), self.options
        result = torch.zeros_like(epsilon)
        feeds, values, scale = self._seeds(epsilon, theta, gradient)
        if not feeds or not scale:
            return result
        if not math.isfinite(scale):
            raise RuntimeError('The derivative of the loss is nonfinite.')
        every, steps = report['sample_every'], options.adjoint_steps or self.project.region.steps
        basis, matrix = _pulses(theta, steps, options.source_steps)
        steps = every*math.ceil(steps/every)                  # whole strides, which take in the end of the pulse
        amplitudes = matrix.to(values) @ values
        del values
        pulse = basis.shape[1]
        rows = self._rows(every)
        basis = torch.nn.functional.pad(basis, (0, -pulse % rows)).to(amplitudes)
        system, kernel, codes, _ = self._prepare(epsilon, feeds=feeds, feed_steps=rows, most=report['steps_per_launch'], codes=codes)
        system.grid.E = system.grid.H = None
        kernel.allocate(codes=codes)
        system.grid.inverse_permittivity = None
        self._tune(kernel, 'adjoint')
        design = _Spectra(kernel, self.box, theta, every, forward=spectra)
        for step in range(0, steps, every):
            driven = step < basis.shape[1]
            if driven and step % rows == 0:
                torch.matmul(basis[:, step:step+rows].T, amplitudes, out=kernel.feed)
            for part in range(0, every, kernel.T):
                kernel.launch(min(kernel.T, every-part), step % rows+part if driven else -1)
            design.sample(step+every)
        design.flush()
        residual = design.residual()
        total = design.total.view(design.shape).permute(0, 2, 3, 1)*(scale/self.project.region.rectangular_courant)
        target = result[tuple(slice(*edges) for edges in self.box)]
        target.copy_(total if epsilon.ndim == 4 else total.sum(dim=-1))
        if not bool(torch.isfinite(target).all()):
            raise RuntimeError('The material gradient is nonfinite.')
        torch.cuda.synchronize(epsilon.device)
        report['last_backward'] = dict(seconds=time.perf_counter()-started, residual=residual, source_steps=pulse,
                                       adjoint_steps=steps, steps_per_launch=kernel.T)
        for name, value in (('forward', report['forward_residual']), ('adjoint', residual)):
            if value > RESIDUAL:
                warnings.warn(f'The {name} field in the design cells ends at {value:.0%} of its peak. The spectral gradient takes it to '
                              'have decayed. Raise the number of steps, or use gradient="reverse" or "checkpoint".', stacklevel=2)
        return result

    def __call__(self, epsilon, frequency_hz, *, block_size=32):
        """Ordered mapping from monitor IDs to DifferentiablePlaneResult."""
        if self.project.model_dump() != self._snapshot:
            raise PlanInvalidated('Plane configuration changed. Rebuild the model.')
        if block_size != 32:
            raise ValueError('block_size does not apply to gradient="spectral".')
        r = self.project.region
        dtype = torch.float64 if r.precision == 'float64' else torch.float32
        if (not isinstance(epsilon, torch.Tensor) or epsilon.dtype != dtype or not epsilon.is_cuda
                or tuple(epsilon.shape) not in (tuple(r.shape), (*r.shape, 3))):
            raise ValueError('epsilon must be a CUDA tensor of the project precision with the grid shape, optionally with three Yee components.')
        if not bool((torch.isfinite(epsilon) & (epsilon >= 1)).all()):
            raise ValueError('The CFL contract requires finite epsilon >= 1.')
        from .cuda_bootstrap import prepare_cuda_kernels
        prepare_cuda_kernels()
        theta = self._theta(frequency_hz)
        report = dict(experimental=True, adjoint='reciprocal run with spectra of the design cells', higher_order=False,
                      design_cells=self.box, steps=r.steps, **self._admit(len(theta), epsilon.device))
        fields = _Spectral.apply(epsilon, self, theta, report)
        frequency = torch.as_tensor(frequency_hz, device=epsilon.device, dtype=dtype).detach().reshape(-1).clone()
        output, start = {}, 0
        for monitor, plan, _ in self.planes:
            points = len(plan['weights'])
            output[monitor.id] = DifferentiablePlaneResult(
                fields[:, start:start+points], frequency, torch.as_tensor(plan['points_um'], device=epsilon.device, dtype=dtype),
                torch.as_tensor(plan['weights'], device=epsilon.device, dtype=dtype), plan['shape'], monitor.normal, self.signature,
                report, run_fingerprint=self.fingerprint)
            start += points
        return output


class _Spectral(torch.autograd.Function):
    @staticmethod
    def forward(ctx, epsilon, model, theta, report):
        record = ctx.needs_input_grad[0]
        fields, spectra, codes = model._forward(epsilon, theta, report, record)
        if record:
            ctx.save_for_backward(epsilon, spectra)
            ctx.model, ctx.theta, ctx.report, ctx.codes = model, theta, report, codes
        return fields

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError('gradient="spectral" supports first derivatives only.')
        epsilon, spectra = ctx.saved_tensors
        ctx.model._admit(len(ctx.theta), epsilon.device)
        return ctx.model._backward(epsilon, spectra, ctx.codes, ctx.theta, gradient, ctx.report), None, None, None
