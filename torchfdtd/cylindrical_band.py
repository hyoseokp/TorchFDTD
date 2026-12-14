"""Annular sectors of theta-periodic structures on the Cartesian Yee/CPML grid and its fused CUDA kernels.

A sector r_min <= r <= radius, 0 <= phi < 2 pi / n_fold, 0 <= z <= length maps onto the Cartesian box (r, s, z) with
s = r_ref phi and r_ref = dr / dphi, so that every mapped cell measures dr x dr x dz. In these coordinates Maxwell's
equations keep their Cartesian form for E' = (Er, h Ep, Ez) and H' = (Hr, h Hp, Hz), h = r / r_ref, in the diagonal
media eps' = eps (h, 1/h, h) and mu' = (h, 1/h, h) (Ward and Pendry, J. Mod. Opt. 43, 773 (1996)). On the Yee grid
this is the cylindrical Yee update with 1/r sampled at each component, the update of CylindricalSimulation away from
the axis. The fused kernels of the Cartesian grid (cuda_kernels.FusedYeeCUDA and cuda_complex.FusedComplexYeeCUDA)
step it unchanged except that mu' is read per radius. The sector seam is a Bloch seam with the phase
exp(2 pi i m / n_fold); an m that is a multiple of n_fold steps real fields. Both radial absorbers are the Cartesian
CPML, which stretches d/dr only: a radial UPML whose mismatch with the 1/r terms is small where r >> wavelength.

Materials are nondispersive: give each wavelength its own run and permittivity. At one frequency a constant
permittivity gives the phasor of a dispersive model with that permittivity.

Positions, sources and phasors follow torchfdtd.cylindrical (reduced H, exp(-i omega t), um) with absolute radii.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from pydantic import Field, model_validator

from .boundaries import BoundaryDescription, YeeGrid
from .cuda_complex import FusedComplexYeeCUDA
from .cuda_kernels import FusedYeeCUDA
from .cylindrical import C_UM, OFFSETS, CylindricalResult, CylindricalSimulation, CylindricalSource
from .models import BoundaryFace, Boundaries, Model, Region


class BandRegion(Model):
    """r_min <= r <= radius, one sector 0 <= phi < 2 pi / n_fold and 0 <= z <= length, in um."""
    r_min: float = Field(gt=0)
    radius: float = Field(gt=0)
    length: float = Field(gt=0)
    n_fold: int = Field(ge=1)
    n_phi: int = Field(ge=5)          # cells across one sector
    m: int = 1                        # angular order: the fields carry exp(i m phi)
    dr: float = Field(default=.02, gt=0)
    dz: float = Field(default=.02, gt=0)
    pml_cells: int = Field(default=16, ge=3, le=100)      # radial CPML at both radii
    pml_cells_z: int = Field(default=16, ge=3, le=100)
    # CPML grading of the radial and axial faces (kind 'pml'; their layers come from pml_cells and pml_cells_z).
    radial_pml: BoundaryFace = Field(default_factory=BoundaryFace)
    axial_pml: BoundaryFace = Field(default_factory=BoundaryFace)
    courant_factor: float = Field(default=.99, gt=0, le=.99)
    time_step_override: float | None = Field(default=None, gt=0)   # s, at most `stable_time_step`
    precision: Literal['float32', 'float64'] = 'float32'
    backend: Literal['auto', 'cuda', 'cpu'] = 'auto'

    @model_validator(mode='after')
    def _check(self):
        if self.radial_pml.kind != 'pml' or self.axial_pml.kind != 'pml':
            raise ValueError("radial_pml and axial_pml describe CPML faces: their kind must be 'pml'.")
        if self.time_step_override is not None and self.time_step_override > self.stable_time_step*(1+1e-12):
            raise ValueError(f'time_step_override exceeds the stable time step {self.stable_time_step:.6g} s.')
        for name, span, step in (('r_min', self.r_min, self.dr), ('radius - r_min', self.radius-self.r_min, self.dr),
                                 ('length', self.length, self.dz)):
            if abs(span/step-round(span/step)) > 1e-6*max(1., span/step):
                raise ValueError(f'{name} must be a whole number of cells, got {span/step:.6g}.')
        nr, _, nz = self.shape
        if nr < 2*self.pml_cells+5 or nz < 2*self.pml_cells_z+5:
            raise ValueError('The region must leave at least 5 cells between its absorbers in r and z.')
        return self

    @property
    def boundary_r(self):
        return 'pml'

    @property
    def boundary_z(self):
        return 'pml'

    @property
    def dphi(self):
        return 2*math.pi/(self.n_fold*self.n_phi)

    @property
    def first(self):
        """Index of the first radial node: r = (first + i) dr."""
        return round(self.r_min/self.dr)

    @property
    def shape(self):
        return round((self.radius-self.r_min)/self.dr), self.n_phi, round(self.length/self.dz)

    @property
    def complex_fields(self):
        return self.m % self.n_fold != 0

    @property
    def stable_time_step(self):
        """courant_factor times the Gershgorin bound of the mapped operator, in s.

        The s terms carry 1/h^2, at most 1/(first dphi)^2 at the inner integer row: an arc cell wider than dr allows a
        longer step than the Cartesian grid of the same dr and dz. The r terms couple h(r) / h(r +- dr/2), at most
        1 + 1/(2 first); 1 + 1/first keeps a margin.
        """
        s = 1/(self.first*self.dphi)**2
        r = 1+1/self.first
        return self.courant_factor/(C_UM*math.sqrt(r/self.dr**2+s/self.dr**2+1/self.dz**2))

    @property
    def time_step(self):
        return self.time_step_override or self.stable_time_step

    def cartesian(self):
        """The mapped Cartesian Region: x = r - r_min, y = s, z, with CPML in x and z and a Bloch seam in y."""
        nr, nphi, nz = self.shape
        seam = 'bloch' if self.complex_fields else 'periodic'
        phase = 2*math.pi*self.m/self.n_fold if self.complex_fields else 0.
        radial = self.radial_pml.model_copy(update={'layers': self.pml_cells})
        axial = self.axial_pml.model_copy(update={'layers': self.pml_cells_z})
        # Region validates the Cartesian limit of its steps, which assumes no wave faster than c in the mapped box. The
        # mapped media slow the s direction by 1/h, so the step of `stable_time_step` is set after validation.
        cartesian = self.courant_factor/(C_UM*math.sqrt(2/self.dr**2+1/self.dz**2))
        region = Region(dimension='3d', size=(nr*self.dr, nphi*self.dr, nz*self.dz), mesh_steps=(self.dr, self.dr, self.dz),
                        material_sampling='yee', courant_factor=self.courant_factor,
                        time_step_override=min(self.time_step, cartesian),
                        boundaries=Boundaries(x_min=radial, x_max=radial, y_min=BoundaryFace(kind=seam),
                                              y_max=BoundaryFace(kind=seam), z_min=axial, z_max=axial),
                        bloch_phase=(0., phase, 0.), precision=self.precision, backend=self.backend)
        if tuple(region.shape) != (nr, nphi, nz):
            raise RuntimeError(f'The mapped region has {region.shape} cells instead of {(nr, nphi, nz)}.')
        return region.model_copy(update={'time_step_override': self.time_step})


@dataclass
class BandResult(CylindricalResult):
    """CylindricalResult of a BandSimulation. `flux` assumes the axis: use BandSimulation.flux_between.

    volume_z: z (um) of the Er and Ep samples of `volume`, one per layer; Ez lies half a cell above.
    """
    volume_z: np.ndarray | None = None
    timing: dict | None = None

    def flux(self, radius=None):
        raise NotImplementedError('CylindricalResult.flux assumes the axis; use BandSimulation.flux_between.')


class _SectorGrid:
    """The attributes the Cartesian Yee kernels read. The Torch update is YeeGrid's own."""
    is_torch = True
    constitutive = None
    absorber = None
    subpixel = None
    curl = YeeGrid.curl
    update_E = YeeGrid.update_E
    update_H = YeeGrid.update_H
    _zeros = YeeGrid._zeros

    def __init__(self, template, region, inverse_permittivity, inverse_permeability, dtype):
        device, real = inverse_permittivity.device, inverse_permittivity.dtype
        tensor = lambda value: torch.as_tensor(value, device=device, dtype=real)
        self.E = torch.zeros((*region.shape, 3), device=device, dtype=dtype)
        self.H = torch.zeros_like(self.E)
        self.inverse_permittivity = inverse_permittivity
        self.inverse_permeability = inverse_permeability
        self.courant_number = region.rectangular_courant
        self.time_step = region.time_step
        self.material_states = []
        self.wrap = dict(template.wrap)
        self.pec_upper, self.pmc_lower, self.pmc_upper = {}, {}, {}
        self.pmc_blocks = None
        self.metric = {key: (tensor(value), edge) for key, (value, edge) in template.metric.items()}
        self.cpml, self.memory_states = {}, []
        for key, segments in template.cpml.items():
            self.cpml[key] = []
            for segment in segments:
                psi = torch.zeros(segment['shape'], device=device, dtype=dtype)
                self.memory_states.append(psi)
                self.cpml[key].append({'slice': segment['slice'], 'psi': psi,
                                       **{name: tensor(segment[name]) for name in ('b', 'c', 'inv_k')}})


def _radial_statements(self, forward, inverse, argument, real, lane=False):
    """E reads its inverse permittivity per cell; H reads mu' per radius from inverse[3 x + c]."""
    target = (lambda c: f'dst[2*(3*i+{c})+lane]') if lane else (lambda c: f'dst[3*i+{c}]')
    courant = f'({real})({self.grid.courant_number:.17g})'
    return [f'{target(c)} {"-=" if forward else "+="} ({courant}*inverse[{f"3*x+{c}" if forward else f"3*i+{c}"}])*c{c};'
            for c in range(3)]


class SectorYeeCUDA(FusedYeeCUDA):
    """FusedYeeCUDA with mu' per radius: inverse_permeability is [nr, 1, 1, 3]."""

    def _update_statements(self, forward, inverse, argument, real, *, subpixel=False):
        return _radial_statements(self, forward, inverse, argument, real)


class SectorComplexYeeCUDA(FusedComplexYeeCUDA):
    """FusedComplexYeeCUDA with mu' per radius: inverse_permeability is [nr, 1, 1, 3]."""

    def _update_statements(self, forward, inverse, argument, real):
        return _radial_statements(self, forward, inverse, argument, real, lane=True)


class BandSimulation:
    """Nondispersive FDTD of one sector of a BandRegion on the fused Cartesian kernels."""

    def __init__(self, region, wavelengths_um):
        if not isinstance(region, BandRegion):
            raise TypeError('BandSimulation needs a BandRegion.')
        self.region, self.materials = region, ()
        self.wavelengths_um = np.atleast_1d(np.asarray(wavelengths_um, dtype=float))
        if self.wavelengths_um.ndim != 1 or not self.wavelengths_um.size or not np.all(self.wavelengths_um > 0):
            raise ValueError('wavelengths_um must hold at least one positive wavelength.')
        cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
        if region.backend == 'cuda' and not cuda:
            raise RuntimeError('CUDA is not available.')
        self.device = torch.device('cuda' if cuda and region.backend != 'cpu' else 'cpu')
        self.real = getattr(torch, region.precision)
        self.complex = torch.complex128 if region.precision == 'float64' else torch.complex64
        self.single = False
        self.dtype = self.complex if region.complex_fields else self.real
        self.dt = region.time_step
        self.frequencies = C_UM/self.wavelengths_um
        self.centre_hz = float(self.frequencies.min()+self.frequencies.max())/2
        outer = region.radius*region.dphi
        if self.wavelengths_um.min() < (5-1e-6)*max(region.dr, region.dz, outer):
            raise ValueError('The grid has fewer than five cells per wavelength; reduce dr, dz or the outer arc cell.')
        self.cartesian = region.cartesian()
        self._template = BoundaryDescription(self.cartesian)
        rows = np.arange(region.shape[0])+region.first
        h, half = rows*region.dphi, (rows+.5)*region.dphi        # h = r / r_ref at integer and half radii
        one = np.ones_like(h)
        # E' = a E and eps' = eps b per component, H' = a H and mu' = b, as [3, nr].
        self._a = {'E': self._tensor(np.stack((one, h, one))), 'H': self._tensor(np.stack((one, half, one)))}
        self._b = {'E': self._tensor(np.stack((half, 1/h, h))), 'H': self._tensor(np.stack((h, 1/half, half)))}

    _real = CylindricalSimulation._real
    _tensor = CylindricalSimulation._tensor
    sample = CylindricalSimulation.sample
    plane_wave = CylindricalSimulation.plane_wave
    pulse = CylindricalSimulation.pulse

    def positions(self, component):
        """(r, phi, z) sample positions of a field component, in um and rad, with absolute radii."""
        g = self.region
        r, phi, z = ((self._tensor(np.arange(n))+o)*d for n, o, d in zip(g.shape, OFFSETS[component], (g.dr, g.dphi, g.dz)))
        return r+g.r_min, phi, z

    def _plane_index(self, z, offset=0.):
        g = self.region
        low, high = g.pml_cells_z, g.shape[2]-g.pml_cells_z
        if not low-1e-6 <= z/g.dz <= high+1e-6:
            raise ValueError(f'z = {z:g} um is outside {low*g.dz:.6g} to {high*g.dz:.6g} um, the range between the absorbers.')
        return min(max(math.floor(z/g.dz-offset+.5+1e-9), low), high-1 if offset else high)

    def sheet(self, z, Er=None, Ep=None, Ez=None):
        """Current sheet at the samples next to z, as CylindricalSimulation.sheet. Profiles broadcast to [nr, n_phi]."""
        g, offset, rows = self.region, (.5 if Er is None and Ep is None else 0.), []
        for value in (Er, Ep, Ez):
            value = torch.as_tensor(0. if value is None else value, device=self.device)
            if value.is_complex() and not self.dtype.is_complex:
                raise ValueError('This region steps real fields; run the real and imaginary source profiles separately.')
            value = value.to(self.dtype)
            rows.append((value[:, None] if value.ndim == 1 else value).expand(g.shape[:2]))
        return CylindricalSource(self._plane_index(z, offset), torch.stack(rows))

    def _grid(self, epsilon):
        shape = (3, *self.region.shape)
        eps = self._real(epsilon, 'epsilon')
        if eps.ndim not in (0, 4) or (eps.ndim == 4 and tuple(eps.shape) != shape):
            raise ValueError(f'epsilon must be a number or a tensor of shape {shape}, see BandSimulation.sample.')
        eps = eps.expand(shape)
        if not bool(torch.isfinite(eps).all()) or float(eps.min()) < 1-1e-5:
            raise ValueError('epsilon must be finite and at least 1.')
        inverse = (1/(eps*self._b['E'][..., None, None])).permute(1, 2, 3, 0).contiguous()
        mu = (1/self._b['H']).T.reshape(-1, 1, 1, 3).contiguous()
        return _SectorGrid(self._template, self.cartesian, inverse, mu, self.dtype), eps

    def run(self, epsilon, source, *, planes=(), volume=False, steps=None, signal=None, decay=1e-6,
            max_steps=200_000, kernel='auto', graph=True, graph_blocks=16, check_steps=200):
        """Step the fields and return the phasors on the planes (z in um) and, with `volume`, of E.

        epsilon: a number or [3, nr, n_phi, nz] (`sample`). volume: True for all of E or (z_lo, z_hi) in um for the
        E samples between those heights. signal: source time function of t in s, by default `pulse`; all phasors are
        divided by its transform. steps: fixed number of steps (rounded up to whole DFT strides); without it the run
        ends when the field energy falls below `decay` of its peak. kernel: 'auto' (fused on CUDA), 'fused' or 'torch'.
        """
        started = time.perf_counter()
        g = self.region
        nr, nphi, nz = g.shape
        index = [self._plane_index(float(z)) for z in np.atleast_1d(np.asarray(planes, dtype=float))]
        if tuple(source.amplitude.shape) != (3, nr, nphi):
            raise ValueError('The source belongs to another region.')
        if kernel not in ('auto', 'fused', 'torch'):
            raise ValueError("kernel must be 'auto', 'fused' or 'torch'.")
        fused = kernel == 'fused' or (kernel == 'auto' and self.device.type == 'cuda')
        if fused and self.device.type != 'cuda':
            raise ValueError('The fused kernels need CUDA.')
        if volume is True:
            span = (0, nz)
        elif volume:
            lo, hi = (float(v) for v in volume)
            # Every layer k with an E sample in [lo, hi]: Er, Ep at k dz and Ez at (k + 1/2) dz.
            span = (max(0, math.ceil(lo/g.dz-.5-1e-9)), min(nz, math.floor(hi/g.dz+1e-9)+1))
        else:
            span = None
        with torch.no_grad():
            grid, eps = self._grid(epsilon)
            update = (SectorComplexYeeCUDA if self.dtype.is_complex else SectorYeeCUDA)(grid) if fused else grid
            wave = self.pulse() if signal is None else signal
            stride = 1 if signal is not None else max(1, int(1/(8*self.frequencies.max()*self.dt)))
            limit = max_steps if steps is None else int(steps)
            if limit < 1:
                raise ValueError('The number of steps must be positive.')
            limit = -(-limit//stride)*stride
            # Step n applies the current at (n + 1/2) dt, then E is at (n + 1) dt and H at (n + 3/2) dt.
            times = (np.arange(limit)+.5)*self.dt
            values = np.broadcast_to(np.asarray(wave(times), dtype=float), times.shape)
            active = np.flatnonzero(np.abs(values) > 1e-6*np.abs(values).max())
            active = int(active[-1])+1 if active.size else 0
            omega = 2*np.pi*self.frequencies
            k = source.index
            # E'_c gains c dt J_c a_c / eps_c on the plane of the sheet, as eps_c (dE_c / dt) = curl H_c + J_c.
            drive = (C_UM*self.dt*source.amplitude.to(device=self.device, dtype=self.dtype)
                     * self._a['E'][..., None]/eps[..., k]).permute(1, 2, 0).contiguous()
            device_values = torch.as_tensor(np.array(values), device=self.device, dtype=self.real)
            phases = torch.as_tensor(np.exp(1j*np.outer(times, omega)), device=self.device, dtype=self.complex)
            counter = torch.zeros(1, device=self.device, dtype=torch.long)
            rows = torch.as_tensor(index, device=self.device, dtype=torch.long)
            E, H, F = grid.E, grid.H, len(omega)
            plane_sum = torch.zeros((F, 6, nr, nphi, len(index)), device=self.device, dtype=self.complex)
            volume_sum = (torch.zeros((F, nr, nphi, span[1]-span[0], 3), device=self.device, dtype=self.complex)
                          if span else None)
            plane_E = E[:, :, k, :]

            def dft():
                phase = phases.index_select(0, counter).view(F, 1, 1, 1, 1)
                if index:
                    e, h = E.index_select(2, rows), H.index_select(2, rows)
                    eb, hb = E.index_select(2, rows-1), H.index_select(2, rows-1)
                    plane_sum.add_(phase*torch.stack((e[..., 0], e[..., 1], .5*(e[..., 2]+eb[..., 2]),
                                                      .5*(h[..., 0]+hb[..., 0]), .5*(h[..., 1]+hb[..., 1]), h[..., 2])))
                if span:
                    volume_sum.add_(phase*E[:, :, span[0]:span[1], :])

            def block():
                for j in range(stride):
                    update.update_E()
                    plane_E.addcmul_(drive, device_values.index_select(0, counter))
                    update.update_H()
                    if j == 0 and (index or span):
                        dft()
                    counter.add_(1)
            blocks = limit//stride
            states = [E, H, counter, plane_sum, *grid.memory_states] + ([volume_sum] if span else [])
            replay = None
            if graph and self.device.type == 'cuda':
                from .cuda_graph import CudaStepGraphs
                replay = CudaStepGraphs(block, states, blocks, graph_blocks)
            check = max(1, check_steps//stride)
            done, peak, residual, since = 0, 0., 1., 0
            setup = time.perf_counter()-started
            compute_start = time.perf_counter()
            while done < blocks:
                width = replay.width if replay is not None and blocks-done >= replay.width else 1
                if replay is not None:
                    replay.replay(width)
                else:
                    block()
                done += width
                since += width
                if since >= check or done == blocks:
                    since = 0
                    energy = sum(float(torch.linalg.vector_norm(torch.view_as_real(f) if f.is_complex() else f, dtype=torch.float64))**2
                                 for f in (E, H))
                    if not math.isfinite(energy):
                        raise FloatingPointError(f'The fields diverged before step {done*stride}.')
                    peak = max(peak, energy)
                    residual = energy/peak if peak else 1.
                    if steps is None and done*stride >= active and residual < decay:
                        break
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            compute = time.perf_counter()-compute_start
            done *= stride
            if residual > (decay if steps is None else 1e-3):
                warnings.warn(f'The field energy is still {residual:.1e} of its peak after {done} steps. The spectrum is cut '
                              'off; use more steps (steps or max_steps).', RuntimeWarning, stacklevel=2)
            spectrum = np.exp(1j*np.outer(omega, times[:done]))@values[:done]
            if np.abs(spectrum).min() <= 1e-6*np.abs(values[:done]).sum():
                raise ValueError('The source signal has no content at one of the wavelengths.')
            unit = torch.as_tensor(stride/spectrum, device=self.device, dtype=self.complex).view(-1, 1, 1, 1)
            late = {name: torch.as_tensor(np.exp(1j*omega*self.dt*delay), device=self.device, dtype=self.complex).view(-1, 1, 1, 1)
                    for name, delay in (('E', .5), ('H', 1.))}
            fields = {}
            for i, name in enumerate(OFFSETS):
                a = self._a[name[0]]['rpz'.index(name[1])].view(-1, 1, 1)
                fields[name] = (unit*late[name[0]]*plane_sum[:, i]/a).movedim(-1, 0)
            everywhere = None
            if span:
                everywhere = {name: unit*late['E']*volume_sum[..., c]/self._a['E'][c].view(-1, 1, 1)
                              for c, name in enumerate(('Er', 'Ep', 'Ez'))}
        timing = {'setup_s': setup, 'compute_s': compute, 'cell_steps': math.prod(g.shape)*done,
                  'kernel': ('fused ' if fused else 'torch ')+('complex' if self.dtype.is_complex else 'real'),
                  'graph': replay is not None}
        return BandResult(g, self.wavelengths_um, np.array(index)*g.dz, fields, everywhere, done, residual,
                          time.perf_counter()-started, None if not span else np.arange(span[0], span[1])*g.dz, timing)

    def gradient(self, epsilon, source, objective, *, plane, design, steps=None, **options):
        """A real objective of the E phasors on one plane and its derivative by the permittivity, from two runs.

        objective({'Er': ..., 'Ep': ...}) takes complex [nr, n_phi] tensors at z = `plane` and returns a real scalar
        tensor. design = (z_lo, z_hi) in um, outside the z absorbers, selects the layers of the gradient (as `run`
        with volume=design); samples outside [z_lo, z_hi] and rows in the radial absorbers get zero. dJ/dE in the
        radial absorbers is dropped with a warning: there the adjoint of the stretched system is not A(-m).
        One wavelength per simulation. Returns (value, gradient [3, nr, n_phi, nz_design], forward result);
        options go to `run`.

        The adjoint of the mapped system A(m) E' = -i w c J' (A = c^2 curl mu'^-1 curl - w^2 eps', w the discrete
        frequency 2 sin(omega dt / 2) / dt) is A(-m): the adjoint run reverses the angular order and drives the plane
        with dJ/dE'. dJ/deps_c = b_c dJ/deps'_c = -(2 w / c) h_c Im(E_adj,c E_c), with h_c = r / r_ref at the sample.
        Both runs must decay: the phasors of a cut-off run are not those of A.
        """
        if self.wavelengths_um.size != 1:
            raise ValueError('The adjoint gradient takes one wavelength per BandSimulation.')
        g = self.region
        lo, hi = (float(v) for v in design)
        if not g.pml_cells_z*g.dz-1e-9 <= lo < hi <= (g.shape[2]-g.pml_cells_z)*g.dz+1e-9:
            raise ValueError(f'design must lie between the z absorbers, {g.pml_cells_z*g.dz:.6g} to '
                             f'{(g.shape[2]-g.pml_cells_z)*g.dz:.6g} um.')
        forward = self.run(epsilon, source, planes=[plane], volume=(lo, hi), steps=steps, **options)
        fields = {name: forward.fields[name][0, 0].detach().clone().requires_grad_() for name in ('Er', 'Ep')}
        with torch.enable_grad():
            value = objective(fields)
            value.backward()
        # Torch returns the conjugate Wirtinger derivative times 2 for a real objective: dJ/dE = conj(grad) / 2.
        dj = {name: (field.grad if field.grad is not None else torch.zeros_like(field)).conj()/2
              for name, field in fields.items()}
        inside = torch.zeros(g.shape[0], dtype=torch.bool, device=self.device)
        inside[g.pml_cells:g.shape[0]-g.pml_cells] = True
        largest = max(float(v.abs().max()) for v in dj.values())
        absorbed = max(float(v[~inside].abs().max()) for v in dj.values())
        if absorbed > 1e-6*largest:
            warnings.warn(f'The objective depends on fields in the radial absorbers ({absorbed/largest:.1e} of its largest '
                          'derivative); that part is dropped from the gradient.', RuntimeWarning, stacklevel=2)
        dj = {name: v*inside[:, None] for name, v in dj.items()}
        region = g.model_copy(update={'m': -g.m})
        adjoint = BandSimulation(region, self.wavelengths_um)
        # J'_c = amp_c a_c b_c must equal dJ/dE'_c = g_c / a_c: amp_r = g_r / h(r + 1/2) and amp_p = g_p / h(r).
        amp_r, amp_p = dj['Er']/self._b['E'][0][:, None], dj['Ep']/self._a['E'][1][:, None]
        parts = ((1., amp_r, amp_p),) if adjoint.dtype.is_complex else ((1., amp_r.real, amp_p.real), (1j, amp_r.imag, amp_p.imag))
        e_adj = {name: torch.zeros_like(v) for name, v in forward.volume.items()}
        for weight, er, ep in parts:
            if not (bool(er.any()) or bool(ep.any())):
                continue                        # a run without a source would never decay
            run = adjoint.run(epsilon, adjoint.sheet(plane, Er=er, Ep=ep), volume=(lo, hi), steps=steps, **options)
            e_adj = {k: e_adj[k]+weight*v for k, v in run.volume.items()}
        omega = 2*math.sin(math.pi*float(self.frequencies[0])*self.dt)/self.dt
        h = (self._b['E'][0], self._a['E'][1], self._a['E'][1])     # h at the Er, Ep and Ez radii
        z = torch.as_tensor(forward.volume_z, device=self.device, dtype=self.real)
        grad = torch.stack([-(2*omega/C_UM)*h[c].view(-1, 1, 1)*(e_adj[name][0]*forward.volume[name][0]).imag
                            * ((z+.5*g.dz*(c == 2) >= lo-1e-9) & (z+.5*g.dz*(c == 2) <= hi+1e-9))
                            for c, name in enumerate(('Er', 'Ep', 'Ez'))])
        return value.detach(), grad*inside.view(1, -1, 1, 1), forward

    def flux_between(self, result, r_lo, r_hi):
        """Power toward +z through each plane between the radii r_lo and r_hi (um), all sectors: [plane, wavelength]."""
        g, f = self.region, result.fields
        lo_ok, hi_ok = g.r_min+g.pml_cells*g.dr, g.radius-g.pml_cells*g.dr
        if not lo_ok-1e-9 <= r_lo < r_hi <= hi_ok+1e-9:
            raise ValueError(f'The flux needs {lo_ok:.6g} <= r_lo < r_hi <= {hi_ok:.6g} um, outside the absorbers.')

        def ring(offset):
            centre = (np.arange(g.shape[0])+offset)*g.dr+g.r_min
            low, high = (np.clip(centre+s*g.dr/2, r_lo, r_hi) for s in (-1, 1))
            return torch.as_tensor(math.pi*(high**2-low**2)/g.n_phi, dtype=f['Er'].real.dtype,
                                   device=f['Er'].device)[:, None]
        return .5*((f['Er']*f['Hp'].conj()).real*ring(.5)-(f['Ep']*f['Hr'].conj()).real*ring(0.)).sum(dim=(-2, -1))
