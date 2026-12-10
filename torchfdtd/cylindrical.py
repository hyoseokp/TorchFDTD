"""FDTD in cylindrical coordinates for bodies of revolution and n-fold symmetric sectors (experimental).

Yee grid, positions in cells of (r, phi, z): Er (1/2, 0, 0), Ep (0, 1/2, 0), Ez (0, 0, 1/2), Hr (0, 1/2, 1/2),
Hp (1/2, 0, 1/2), Hz (1/2, 1/2, 0). Every field carries exp(i m phi). With n_phi = 1 that factor is removed
and Ep, Hr and Hz are stored divided by i, which keeps the time stepping real.

Fields are reduced (H in units of E), phasors follow exp(-i omega t), and lengths are in um.
"""
from __future__ import annotations

import cmath
import math
import time
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from pydantic import Field, model_validator
from scipy.linalg import eigvalsh_tridiagonal
from torch.utils.checkpoint import checkpoint

from .materials import permittivity
from .models import Model

C_UM = 299792458e6  # um/s
OFFSETS = {'Er': (.5, 0., 0.), 'Ep': (0., .5, 0.), 'Ez': (0., 0., .5),
           'Hr': (0., .5, .5), 'Hp': (.5, 0., .5), 'Hz': (.5, .5, 0.)}


class CylindricalRegion(Model):
    """Grid and boundaries: 0 <= r <= radius and 0 <= z <= length, in um."""
    radius: float = Field(gt=0)
    length: float = Field(gt=0)
    dr: float = Field(gt=0)
    dz: float = Field(gt=0)
    m: int = 0                          # azimuthal order of exp(i m phi); +1 or -1 for a plane wave along z
    n_phi: int = Field(default=1, ge=1)  # 1 solves the order m alone; more cells resolve one sector of 2 pi / n_fold
    n_fold: int = Field(default=1, ge=1)  # a sector carries the orders m + k n_fold
    boundary_r: Literal['pml', 'pec'] = 'pml'
    boundary_z: Literal['pml', 'pec', 'periodic'] = 'pml'
    pml_cells: int = Field(default=12, ge=4, le=100)
    courant_factor: float = Field(default=.9, gt=0, le=.99)
    precision: Literal['float32', 'float64'] = 'float32'
    backend: Literal['auto', 'cuda', 'cpu'] = 'auto'

    @model_validator(mode='after')
    def _check(self):
        for name, size, step in (('radius', self.radius, self.dr), ('length', self.length, self.dz)):
            if abs(size/step-round(size/step)) > 1e-6*max(1, size/step):
                raise ValueError(f'{name} must be a whole number of cells, got {size/step:.6g}.')
        if 1 < self.n_phi < 4:
            raise ValueError('n_phi must be 1 (one azimuthal order) or at least 4.')
        nr, _, nz = self.shape
        if nr < 4 or (self.boundary_r == 'pml' and nr < self.pml_cells+4):
            raise ValueError('The radius needs at least 4 cells inside the absorber.')
        if self.boundary_z != 'periodic' and nz < 4+(2*self.pml_cells if self.boundary_z == 'pml' else 0):
            raise ValueError('The length needs at least 4 cells between the absorbers.')
        return self

    @property
    def shape(self):
        return round(self.radius/self.dr), self.n_phi, round(self.length/self.dz)

    @property
    def dphi(self):
        return 2*math.pi/(self.n_fold*self.n_phi)

    @property
    def axis_free(self):
        """Ez on the axis is nonzero only for the azimuthal order 0."""
        return self.m == 0 if self.n_phi == 1 else self.m % self.n_fold == 0

    @property
    def time_step(self):
        """Time step in s: courant_factor times the stability limit of the discrete curl.

        The limit is 2/(c k), where k^2 is the largest eigenvalue of the z part plus that of the (r, phi) part, taken over
        Ez and Hz. The (r, phi) part is largest next to the axis. A resolved sector has dt ~ dr dphi / 2, while
        n_phi = 1 with m = 0 or +-1 keeps about the step of a Cartesian grid.
        """
        order = abs(self.m) if self.n_phi == 1 else 2/self.dphi
        r = np.arange(self.shape[0]+1.)
        half = r[:-1]+.5

        def largest(radius, weight, left, right, mu):  # radii in cells; `left` and `right` couple neighbouring rows
            diagonal = (left+right)/weight+(mu/np.maximum(radius, .5))**2
            return eigvalsh_tridiagonal(diagonal, -right[:-1]/np.sqrt(weight[:-1]*weight[1:]), select='i',
                                        select_range=(len(weight)-1, len(weight)-1))[0]
        values = [largest(half, half, r[:-1], np.append(r[1:-1], 0.), order),                  # Hz
                  largest(r[1:-1], r[1:-1], half[:-1], half[1:], order)]                        # Ez off the axis
        if self.axis_free:                                                                      # Ez with the axis
            values.append(largest(r[:-1], np.append(.125, r[1:-1]), np.append(0., half[:-1]), half, 0.))
        axial = 0. if self.shape[2] == 1 and self.boundary_z == 'periodic' else 2/self.dz
        return self.courant_factor*2/(C_UM*math.sqrt(max(values)/self.dr**2+axial**2))


@dataclass(frozen=True)
class CylindricalSource:
    """Current sheet on one z index. The amplitude [3, nr, n_phi] is minus the current density, added to curl H (1/um)."""
    index: int
    amplitude: torch.Tensor


@dataclass
class CylindricalResult:
    """Steady-state phasors for a source of unit amplitude at each wavelength."""
    region: CylindricalRegion
    wavelengths_um: np.ndarray
    planes_um: np.ndarray            # z of the planes
    fields: dict                     # component -> [plane, wavelength, nr, n_phi], all at the z of the plane
    volume: dict | None              # 'Er', 'Ep', 'Ez' -> [wavelength, nr, n_phi, nz] at their own positions
    steps: int
    residual: float                  # field energy at the last step relative to its largest checked value
    seconds: float

    def flux(self, radius=None):
        """Power toward +z through each plane within `radius` (um): [plane, wavelength], reduced 0.5 Re(E x H*) um^2.

        Without a radius the plane ends at the side absorber.
        """
        g = self.region
        inner = g.radius-(g.pml_cells*g.dr if g.boundary_r == 'pml' else 0.)
        limit = inner if radius is None else float(radius)
        if not 0 < limit <= inner*(1+1e-9):
            raise ValueError(f'The flux radius must be positive and at most {inner:.6g} um, where the absorber starts.')
        f = self.fields

        def ring(offset):  # area of each annular cell inside the limit, for all sectors
            centre = (np.arange(g.shape[0])+offset)*g.dr
            low, high = (np.clip(centre+s*g.dr/2, 0, limit) for s in (-1, 1))
            if not offset:
                high[0] = 0  # the conserved power of the grid has no term at r = 0
            return torch.as_tensor(math.pi*(high**2-low**2)/g.n_phi, dtype=f['Er'].real.dtype, device=f['Er'].device)[:, None]
        return .5*((f['Er']*f['Hp'].conj()).real*ring(.5)-(f['Ep']*f['Hr'].conj()).real*ring(0.)).sum(dim=(-2, -1))


def _up(f, dim, ghost=None):
    """f[i+1] - f[i], zero beyond the last sample unless a ghost row is given."""
    tail = torch.zeros_like(f.narrow(dim, 0, 1)) if ghost is None else ghost
    return torch.cat((f.narrow(dim, 1, f.shape[dim]-1), tail), dim)-f


def _down(f, dim, ghost=None):
    """f[i] - f[i-1], the negative transpose of `_up`."""
    head = torch.zeros_like(f.narrow(dim, 0, 1)) if ghost is None else ghost
    return f-torch.cat((head, f.narrow(dim, 0, f.shape[dim]-1)), dim)


class CylindricalSimulation:
    """Cylindrical FDTD with gradients by checkpointed reverse differentiation.

    `materials` are dispersive `Material` objects whose fill fractions are given to `run`. The wavelengths set the
    monitors, the default pulse and the frequency at which materials are frozen inside the absorbers.
    """

    def __init__(self, region, wavelengths_um, materials=()):
        self.region, self.materials = region, tuple(materials)
        self.wavelengths_um = np.atleast_1d(np.asarray(wavelengths_um, dtype=float))
        if self.wavelengths_um.ndim != 1 or not self.wavelengths_um.size or not np.all(self.wavelengths_um > 0):
            raise ValueError('wavelengths_um must hold at least one positive wavelength.')
        if any(material.model in ('tensor', 'dielectric') for material in self.materials):
            raise ValueError('materials takes dispersive materials; put constant permittivity into epsilon.')
        cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
        if region.backend == 'cuda' and not cuda:
            raise RuntimeError('CUDA is not available.')
        self.device = torch.device('cuda' if cuda and region.backend != 'cpu' else 'cpu')
        self.real = getattr(torch, region.precision)
        self.complex = torch.complex128 if region.precision == 'float64' else torch.complex64
        self.single = region.n_phi == 1
        self.dtype = self.complex if region.m and not self.single else self.real
        self.dt = region.time_step
        self.frequencies = C_UM/self.wavelengths_um
        self.centre_hz = float(self.frequencies.min()+self.frequencies.max())/2
        if self.wavelengths_um.min() < (5-1e-6)*max(region.dr, region.dz if region.shape[2] > 1 else 0.):
            raise ValueError('The grid has fewer than five cells per wavelength; reduce dr and dz.')
        nr, _, nz = region.shape
        self._r = self._tensor(np.arange(nr)).view(-1, 1, 1)
        self._r_half = self._r+.5
        self._inv_r = torch.where(self._r > 0, 1/self._r.clamp(min=1), 0.)
        self._phase = cmath.exp(2j*math.pi*region.m/region.n_fold) if self.dtype.is_complex else 1.
        self._layers = self._absorbers()
        inside = torch.ones((nr, 1, nz), device=self.device, dtype=self.real)
        if region.boundary_r == 'pml':
            inside[nr-region.pml_cells:] = 0
        if region.boundary_z == 'pml':
            inside[..., :region.pml_cells] = 0
            inside[..., nz-region.pml_cells:] = 0
        self._inside = inside

    def _real(self, value, name):
        value = torch.as_tensor(value, device=self.device)
        if value.is_complex():
            raise ValueError(f'{name} must be real; describe loss with a dispersive material.')
        return value.to(self.real)

    def _tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=self.real)

    # ---- geometry and sources ---------------------------------------------------------------------------------

    def positions(self, component):
        """(r, phi, z) sample positions of a field component, in um and rad."""
        return tuple((self._tensor(np.arange(n))+o)*d for n, o, d in zip(
            self.region.shape, OFFSETS[component], (self.region.dr, self.region.dphi, self.region.dz)))

    def sample(self, function, subsamples=4):
        """Average function(r, phi, z) over the cell around each E component: [3, nr, n_phi, nz].

        The function receives broadcastable tensors and returns a permittivity or a fill fraction. phi stays in the sector
        from 0 to 2 pi / n_fold, and z in the region.
        """
        if subsamples < 1:
            raise ValueError('subsamples must be positive.')
        shift = (np.arange(subsamples)+.5)/subsamples-.5
        g, out = self.region, []
        for name in ('Er', 'Ep', 'Ez'):
            r0, p0, z0 = self.positions(name)
            total, weight = 0., 0.
            for a in shift:
                r = (r0+a*g.dr).abs().clamp(1e-6*g.dr, g.radius).view(-1, 1, 1)
                for b in (shift if g.n_phi > 1 else (0.,)):
                    phi = ((p0+b*g.dphi) % (2*math.pi/g.n_fold)).view(1, -1, 1)
                    for c in shift:
                        z = (z0+c*g.dz).view(1, 1, -1)
                        z = z % g.length if g.boundary_z == 'periodic' else z.clamp(0, g.length)
                        total = total+r*self._real(function(r, phi, z), 'The sampled function')
                        weight = weight+r
            out.append((total/weight).expand(g.shape))
        return torch.stack(out)

    def _plane_index(self, z, offset=0.):
        """Index of the sample nearest to z among k dz, or (k + 1/2) dz with offset = 1/2."""
        g = self.region
        low = {'pml': g.pml_cells, 'pec': 1, 'periodic': 0}[g.boundary_z]
        high = g.shape[2]-low
        if not low-1e-6 <= z/g.dz <= high+1e-6:
            raise ValueError(f'z = {z:g} um is outside {low*g.dz:.6g} to {high*g.dz:.6g} um, the range between the boundaries.')
        k = math.floor(z/g.dz-offset+.5+1e-9)
        return k % g.shape[2] if g.boundary_z == 'periodic' else min(max(k, low), high-1 if offset else high)

    def sheet(self, z, Er=None, Ep=None, Ez=None):
        """Current sheet at the samples next to z. Profiles broadcast to [nr, n_phi] and are minus the current density (1/um).

        Ez alone takes the nearest of its own samples; together with Er or Ep it lies half a cell above them.
        """
        offset = .5 if Er is None and Ep is None else 0.
        dtype, rows = self.dtype, []
        for value in (Er, Ep, Ez):
            value = torch.as_tensor(0. if value is None else value, device=self.device)
            if value.is_complex() and not dtype.is_complex:
                raise ValueError('This region steps real fields; run the real and imaginary source profiles separately.')
            value = value.to(dtype)
            rows.append((value[:, None] if value.ndim == 1 else value).expand(self.region.shape[:2]))
        amplitude = torch.stack(rows)
        amplitude[2, 0] = amplitude[2, 0].mean()  # one physical sample on the axis
        return CylindricalSource(self._plane_index(z, offset), amplitude)

    def plane_wave(self, z, radius, taper=0.):
        """Circularly polarized sheet of helicity m = +-1 that sends |E| = 1 waves in vacuum toward +z and -z.

        The beam is uniform up to `radius` and falls to zero over `taper` (um) with a cosine edge. In a structure with
        rotational symmetry, the power and the azimuthal mean of the intensity equal those of linear polarization.
        """
        g = self.region
        if abs(g.m) != 1:
            raise ValueError('A plane wave along z needs m = 1 or m = -1.')

        def profile(name):
            r, phi, _ = self.positions(name)
            value = .5+.5*torch.cos(math.pi*((r-radius)/taper).clamp(0, 1)) if taper > 0 else (r <= radius).to(self.real)
            value = value[:, None]*math.sqrt(2)/g.dz
            return value if self.single else value*torch.exp(1j*g.m*phi)[None, :]
        # Ep = i m Er; the stored Ep is already divided by i for a single order.
        return self.sheet(z, Er=profile('Er'), Ep=g.m*profile('Ep')*(1 if self.single else 1j))

    def dipole(self, z):
        """Unit current element on the axis: along z for m = 0, circular in the plane for m = +-1."""
        g = self.region
        if abs(g.m) > 1:
            raise ValueError('An on-axis dipole needs m = 0 or m = +-1.')
        nr = g.shape[0]
        if g.m == 0:
            profile = torch.zeros(nr, device=self.device, dtype=self.real)
            profile[0] = -1/(math.pi*(g.dr/2)**2*g.dz)
            return self.sheet(z, Ez=profile)
        # Er at dr/2 is the sample that surrounds the axis, with the area of the first ring.
        profile = torch.zeros((nr, 1), device=self.device, dtype=self.real)
        profile[0] = -math.sqrt(2)/(math.pi*g.dr**2*g.dz)
        return self.sheet(z, Er=profile if self.single else profile*torch.exp(1j*g.m*self.positions('Er')[1])[None, :])

    def pulse(self):
        """Default Gaussian pulse over the wavelengths, as a function of the time in s."""
        width = max(float(np.ptp(self.frequencies))/3, .08*self.centre_hz)
        sigma = 1/(2*math.pi*width)
        return lambda t: np.exp(-.5*(t/sigma-5.5)**2)*np.sin(2*math.pi*self.centre_hz*(t-5.5*sigma))

    # ---- time stepping ----------------------------------------------------------------------------------------

    def _absorbers(self):
        """First-order filters on the rows of each layer: F = gain C + psi, then psi <- decay psi + weight C.

        z faces: 1/s on the z derivatives of (Hr, Hp) and (Er, Ep). Side: with s = dr~/dr and q = r~/r, the fields
        (s Er, q Ep, Ez) and (s Hr, q Hp, Hz) obey the unstretched curl in a medium with response (q/s, s/q, q s), so two
        filters in series act on the curl, and the 1/r terms are stretched with the derivative.

        Both stretches have the form kappa + sigma/p with p = alpha - i omega, and p follows the bilinear transform. The
        filters s/q and q/s are then exact inverses at every frequency. Any mismatch would amplify waves that the
        structure guides along z inside the side layer.
        Returns {name: (dim, [(first row, rows, [(gain, decay, weight), ...]), ...])}.
        """
        g, layers = self.region, {}
        cells, order, kappa = g.pml_cells, 3.5, 5.
        nr, _, nz = g.shape
        one, zero = np.ones(cells), np.zeros(cells)
        slow = .05*2*math.pi*self.centre_hz*one

        def ratio(a, b, c, e, alpha):  # (a p + b)/(c p + e)
            y = .5*self.dt*(alpha+e/c)
            part = (b-a*e/c)/c*.5*self.dt/(1+y)
            decay = (1-y)/(1+y)
            return a/c+part, decay, part*(1+decay)

        def profile(depth, step):  # kappa and sigma at a depth in cells
            u = np.clip(depth/cells, 0, 1)
            sigma_max = -(order+1)*math.log(1e-8)*C_UM/(2*cells*step)
            return u, 1+(kappa-1)*u**order, sigma_max*u**order
        if g.boundary_z == 'pml':
            def face(depth):
                u, k, sigma = profile(depth, g.dz)
                return [tuple(self._tensor(v) for v in ratio(one, zero, k, sigma, slow*(.05+.95*(1-u))))]
            rows = np.arange(cells)
            for name, offset in (('dz H', 0.), ('dz E', .5)):
                layers[name] = 3, [(0, cells, face(cells-rows-offset)), (nz-cells, cells, face(rows+offset))]
        if g.boundary_r == 'pml':
            first = nr-cells

            def side(component):
                x = np.arange(first, nr)+OFFSETS[component][0]
                u, *s = profile(x-first, g.dr)
                mean = cells*u/((order+1)*x)  # r~/r - 1 over s - 1
                q = 1+(s[0]-1)*mean, s[1]*mean
                stages = {'r': ((*s, *q), (one, zero, one, zero)), 'p': ((*q, *s), (one, zero, one, zero)),
                          'z': ((one, zero, *s), (one, zero, *q))}[component[1]]
                return [ratio(*stage, slow) for stage in stages]
            for kind in 'EH':
                filters = np.array([side(kind+axis) for axis in 'rpz'])  # component, stage, coefficient, row
                layers[kind] = 1, [(first, cells, [tuple(self._tensor(filters[:, j, c])[..., None, None] for c in range(3))
                                                   for j in range(2)])]
        return layers

    def _absorb(self, name, value, state, new):
        if name not in self._layers:
            return value
        dim, slabs = self._layers[name]
        pieces, row = [], 0
        for i, (first, rows, stages) in enumerate(slabs):
            pieces.append(value.narrow(dim, row, first-row))
            part = value.narrow(dim, first, rows)
            for j, (gain, decay, weight) in enumerate(stages):
                memory = state[name, i, j]
                new[name, i, j] = torch.addcmul(decay*memory, weight, part)
                part = torch.addcmul(memory, gain, part)
            pieces.append(part)
            row = first+rows
        pieces.append(value.narrow(dim, row, value.shape[dim]-row))
        return torch.cat(pieces, dim)

    def _initial_state(self, poles):
        shape = self.region.shape
        zeros = lambda *s: torch.zeros(s, device=self.device, dtype=self.dtype)
        state = {'E': zeros(3, *shape), 'H': zeros(3, *shape)}
        if poles:
            state.update(P=zeros(poles, 3, *shape), Q=zeros(poles, 3, *shape))
        for name, (dim, slabs) in self._layers.items():
            for i, (_, rows, stages) in enumerate(slabs):
                size = [3 if name in ('E', 'H') else 2, *shape]
                size[dim] = rows
                state.update({(name, i, j): zeros(*size) for j in range(len(stages))})
        return state

    def _d_phi(self, f, forward):
        if self.single:  # i m acting on fields of which every second one is stored divided by i
            return (self.region.m if forward else -self.region.m)*f
        if forward:
            return _up(f, 1, self._phase*f[:, :1])/self.region.dphi
        return _down(f, 1, f[:, -1:]/self._phase)/self.region.dphi

    def _d_z(self, f, forward):
        if self.region.boundary_z != 'periodic':
            return (_up if forward else _down)(f, 3)
        return _up(f, 3, f[..., :1]) if forward else _down(f, 3, f[..., -1:])

    def _update_e(self, state, media, drive):
        """E from curl H. `media` holds the update coefficients; walls and the axis are zeros in them."""
        hr, hp, hz = state['H']
        g, new = self.region, {}
        cr, cz = C_UM*self.dt/g.dr, C_UM*self.dt/g.dz
        dz_hr, dz_hp = self._absorb('dz H', self._d_z(state['H'][:2], False), state, new)
        curl_r = cr/self._r_half*self._d_phi(hz, False)-cz*dz_hp
        curl_p = cz*dz_hr-cr*_down(hz, 0)
        curl_z = cr*self._inv_r*(_down(self._r_half*hp, 0)-self._d_phi(hr, False))
        # Ampere's law on the disk of radius dr/2 around the axis.
        curl_z = torch.cat((4*cr*hp[:1].mean(dim=1, keepdim=True).expand(1, *hp.shape[1:]), curl_z[1:]))
        curl = self._absorb('E', torch.stack((curl_r, curl_p, curl_z)), state, new)
        if drive is not None:
            index, amplitude = drive
            curl = torch.cat((curl[..., :index], curl[..., index:index+1]+amplitude[..., None], curl[..., index+1:]), -1)
        old = state['E']
        if 'P' not in state:
            new['E'] = torch.addcmul(media['keep']*old, media['gain'], curl)
            return new
        response = (state['Q']-media['a']*state['P'])/media['d']
        new['E'] = media['keep']*old+media['gain']*(curl-response.sum(dim=0))
        delta = response+media['k']*(new['E']+old)
        new['P'], new['Q'] = state['P']+delta, 2*delta-state['Q']
        return new

    def _update_h(self, state, field):
        er, ep, ez = field
        g, new = self.region, {}
        cr, cz = C_UM*self.dt/g.dr, C_UM*self.dt/g.dz
        dz_er, dz_ep = self._absorb('dz E', self._d_z(field[:2], True), state, new)
        curl_r = cr*self._inv_r*self._d_phi(ez, True)-cz*dz_ep
        curl_p = cz*dz_er-cr*_up(ez, 0)
        curl_z = cr/self._r_half*(_up(self._r*ep, 0)-self._d_phi(er, True))
        new['H'] = state['H']-self._absorb('H', torch.stack((curl_r, curl_p, curl_z)), state, new)
        return new

    def _media(self, epsilon, fill):
        """Update coefficients from the permittivity and the fill fractions of the dispersive materials."""
        g, shape = self.region, (3, *self.region.shape)
        eps = self._real(epsilon, 'epsilon')
        if eps.ndim not in (0, 4) or (eps.ndim == 4 and tuple(eps.shape) != shape):
            raise ValueError(f'epsilon must be a number or a tensor of shape {shape}, see CylindricalSimulation.sample.')
        eps = eps.expand(shape)
        if not bool(torch.isfinite(eps).all()) or float(eps.detach().min()) < 1-1e-5:
            raise ValueError('epsilon must be finite and at least 1.')
        poles = []
        if (fill is None) != (not self.materials):
            raise ValueError('Give one fill fraction per dispersive material, and none without materials.')
        if self.materials:
            fill = self._real(fill, 'fill')
            fill = fill[None] if fill.ndim == 4 else fill
            if tuple(fill.shape) != (len(self.materials), *shape):
                raise ValueError(f'fill must have the shape {(len(self.materials), *shape)}.')
            total = fill.sum(dim=0)
            if not bool(torch.isfinite(fill).all()) or float(fill.detach().min()) < -1e-6 or float(total.detach().max()) > 1+1e-6:
                raise ValueError('Fill fractions must lie in [0, 1] and add up to at most 1 in every cell.')
            eps = eps*(1-total)
            for part, material in zip(fill, self.materials):
                # A stretched layer amplifies surface waves of a negative-permittivity band, so the poles stop at the
                # absorbers and the cells there keep the real permittivity at the centre frequency (docs/BOUNDARIES.md).
                # A value below 1 would break the time step.
                frozen = max(1., float(permittivity(material, self.centre_hz, self.dt).real))
                eps = eps+part*(material.epsilon_inf*self._inside+frozen*(1-self._inside))
                poles += [(part*self._inside, pole) for pole in material.oscillators]
        mask = torch.ones(shape, device=self.device, dtype=self.real)
        mask[1, 0] = 0                      # Ep on the axis has no area
        if not g.axis_free:
            mask[2, 0] = 0
        if g.boundary_z != 'periodic':      # electric wall at z = 0; the far walls are the zero ghosts of `_up`
            mask[:2, ..., 0] = 0

        def axis_mean(value):               # Ez on the axis is one sample
            if g.n_phi == 1:
                return value
            row = value[2, :1].mean(dim=1, keepdim=True).expand(1, *value.shape[2:])
            return torch.cat((value[:2], torch.cat((row, value[2, 1:]))[None]))
        eps = axis_mean(eps)
        if not poles:
            return {'keep': mask, 'gain': mask/eps}
        column = lambda values: self._tensor(values).view(-1, 1, 1, 1, 1)
        w0, strength, gamma = np.array([pole for _, pole in poles]).T
        d = 1+.5*gamma*self.dt+.25*(w0*self.dt)**2
        k = torch.stack([axis_mean(part) for part, _ in poles])*column(strength*self.dt**2/(4*d))
        total = k.sum(dim=0)
        return {'keep': mask*(eps-total)/(eps+total), 'gain': mask/(eps+total), 'k': k*mask,
                'a': column(.5*(w0*self.dt)**2), 'd': column(d)}

    def _on_axis(self, azimuthal, radial, sign):
        """Row r = 0 of Ep or Hr (phasors [..., nr, n_phi]), where the grid keeps no sample, from Er or Hp at dr/2.

        Only the orders +-1 have a transverse field on the axis: E = c (r + i mu phi) exp(i mu phi) for mu = +-1.
        """
        g, row = self.region, 0.
        for mu in (1, -1):
            if self.single and mu == g.m:
                row = row+1j*mu*sign*radial[..., :1, :]
            elif not self.single and (g.m-mu) % g.n_fold == 0:
                phi = (torch.arange(g.n_phi, device=self.device, dtype=self.real))*g.dphi
                weight = (radial[..., :1, :]*torch.exp(-1j*mu*phi)).mean(dim=-1, keepdim=True)
                row = row+1j*mu*sign*weight*torch.exp(1j*mu*(phi+.5*g.dphi))
        return azimuthal if isinstance(row, float) else torch.cat((row, azimuthal[..., 1:, :]), -2)

    def _energy(self, state):
        """Sum of |E|^2 + |H|^2 over the volume outside the absorbers."""
        ring = torch.where(self._r > 0, self._r, .125)*self._inside
        between = self._r_half*self._inside
        return float(sum((torch.stack(weights)*state[name].detach().abs()**2).sum(dtype=torch.float64)
                         for name, weights in (('E', (between, ring, ring)), ('H', (ring, between, between)))))

    def run(self, epsilon, source, *, fill=None, planes=(), volume=False, steps=None, signal=None, decay=1e-6,
            max_steps=200_000, checkpoint_steps=None):
        """Step the fields and return the phasors on the planes (z in um) and, with `volume`, of E everywhere.

        epsilon: relative permittivity, a number or [3, nr, n_phi, nz] (`sample`). fill: [materials, 3, nr, n_phi, nz].
        signal: source time function of t in s; the default is `pulse`. All phasors are divided by its transform.
        steps: fixed number of steps. Without it the run ends when the field energy falls below `decay` of its peak.
        Gradients flow from the phasors to epsilon, fill and the source amplitude, and need a fixed number of steps.
        """
        started = time.perf_counter()
        g = self.region
        index = [self._plane_index(float(z)) for z in np.atleast_1d(np.asarray(planes, dtype=float))]
        if tuple(source.amplitude.shape) != (3, *g.shape[:2]):
            raise ValueError('The source belongs to another region.')
        limit = max_steps if steps is None else int(steps)
        if limit < 1:
            raise ValueError('The number of steps must be positive.')
        media = self._media(epsilon, fill)
        drive = C_UM*self.dt*source.amplitude.to(device=self.device, dtype=self.dtype)
        drive = torch.where(media['gain'][..., source.index] > 0, drive, 0.)  # no current on walls
        gradient = torch.is_grad_enabled() and (drive.requires_grad or media['gain'].requires_grad)
        if gradient and steps is None:
            raise ValueError('A run with gradients needs a fixed number of steps.')
        wave = self.pulse() if signal is None else signal
        # Step n applies the current at (n + 1/2) dt, then E is at (n + 1) dt and H at (n + 3/2) dt.
        times = (np.arange(limit)+.5)*self.dt
        values = np.broadcast_to(np.asarray(wave(times), dtype=float), times.shape)
        active = np.flatnonzero(np.abs(values) > 1e-6*np.abs(values).max())
        active = int(active[-1])+1 if active.size else 0
        # The default pulse has no content far above the band, so eight samples per shortest period are enough.
        stride = 1 if signal is not None else max(1, int(1/(8*self.frequencies.max()*self.dt)))
        omega = 2*np.pi*self.frequencies
        # The energy is read after each block, often enough during the pulse to find its peak.
        short = int(checkpoint_steps or max(1, round(math.sqrt(limit)))) if gradient else min(200, max(1, active//20))
        rows = torch.as_tensor(index, device=self.device, dtype=torch.long)

        def collect(state):
            at = lambda f: f.index_select(-1, rows)
            between = lambda f: .5*(f.index_select(-1, (rows-1) % g.shape[2])+f.index_select(-1, rows))
            (er, ep, ez), (hr, hp, hz) = state['E'], state['H']
            return torch.stack((at(er), at(ep), between(ez), between(hr), between(hp), at(hz)))

        def advance(first, last, state, media, drive, plane_sum, volume_sum):
            for n in range(first, last):
                new = self._update_e(state, media, (source.index, values[n]*drive) if values[n] else None)
                new.update(self._update_h(state, new['E']))
                state = new
                if n % stride == 0 and (index or volume):
                    phase = torch.as_tensor(np.exp(1j*omega*times[n]), device=self.device, dtype=self.complex).view(-1, 1, 1, 1, 1)
                    if index:
                        plane_sum = plane_sum+phase*collect(state)
                    if volume:
                        volume_sum = volume_sum+phase*state['E']
            return state, plane_sum, volume_sum

        with torch.set_grad_enabled(gradient):
            state = self._initial_state(len(media['a']) if 'a' in media else 0)
            sums = [torch.zeros((len(omega), n, *g.shape[:2], k), device=self.device, dtype=self.complex)
                    for n, k in ((6, len(index)), (3, g.shape[2] if volume else 0))]
            done, peak, residual = 0, 0., 1.
            while done < limit:
                last = min(limit, done+(short if gradient or done < active else 200))
                if gradient:
                    state, *sums = checkpoint(advance, done, last, state, media, drive, *sums,
                                              use_reentrant=False, preserve_rng_state=False)
                else:
                    state, *sums = advance(done, last, state, media, drive, *sums)
                done = last
                energy = self._energy(state)
                if not math.isfinite(energy):
                    raise FloatingPointError(f'The fields diverged before step {done}.')
                peak = max(peak, energy)
                residual = energy/peak if peak else 1.
                if steps is None and done >= active and residual < decay:
                    break
            if residual > (decay if steps is None else 1e-3):
                warnings.warn(f'The field energy is still {residual:.1e} of its peak after {done} steps. The spectrum is cut off; '
                              'use more steps (steps or max_steps).', RuntimeWarning, stacklevel=2)
            spectrum = np.exp(1j*np.outer(omega, times[:done]))@values[:done]
            if np.abs(spectrum).min() <= 1e-6*np.abs(values[:done]).sum():
                raise ValueError('The source signal has no content at one of the wavelengths.')
            unit = torch.as_tensor(stride/spectrum, device=self.device, dtype=self.complex).view(-1, 1, 1, 1)
            late = {name: torch.as_tensor(np.exp(1j*omega*self.dt*delay), device=self.device, dtype=self.complex).view(-1, 1, 1, 1)
                    for name, delay in (('E', .5), ('H', 1.))}
            fields = {}
            for i, name in enumerate(OFFSETS):
                factor = unit*late[name[0]]*(1j if self.single and name in ('Ep', 'Hr', 'Hz') else 1)
                fields[name] = (factor*sums[0][:, i]).movedim(-1, 0)
            fields['Ep'] = self._on_axis(fields['Ep'], fields['Er'], 1)
            fields['Hr'] = self._on_axis(fields['Hr'], fields['Hp'], -1)
            everywhere = None
            if volume:
                everywhere = {name: unit*late['E']*(1j if self.single and name == 'Ep' else 1)*sums[1][:, i]
                              for i, name in enumerate(('Er', 'Ep', 'Ez'))}
                everywhere['Ep'] = self._on_axis(everywhere['Ep'].movedim(-1, 1), everywhere['Er'].movedim(-1, 1), 1).movedim(1, -1)
        return CylindricalResult(g, self.wavelengths_um, np.array(index)*g.dz, fields, everywhere, done, residual,
                                 time.perf_counter()-started)
