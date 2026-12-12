"""Experimental sheet-to-plane Maxwell calculation. Time unit h/c, lengths in um."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import pi

import torch
from torch.nn.functional import pad
from torch.utils.checkpoint import checkpoint

from ..adjoint_run import single_use
from ..boundaries import BoundaryDescription
from ..materials import subtract_ade_current, weighted_state
from ..solver import C0
from .options import CUDAOptions
from .metrics import Metric, Lorentz, electric, check_edges, edge_shapes, tensor_versions
from .stability import check_poles
from .stencils import Fit, GENERAL, filtered


@dataclass(frozen=True)
class HodgeGrid:
    shape: tuple[int, int, int]  # cell counts x,y,z
    dx: float
    steps: int
    source_z: int
    monitor_z: int
    wavelengths: tuple[float, ...]
    pml: int = 0
    courant: float = 0.42
    fit: Fit = GENERAL
    # "default": the grading of a default project PML face; "symmetric": the SPLG paper profile, for reproduction.
    pml_profile: str = "default"

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "wavelengths", tuple(self.wavelengths))
        if (
            len(self.shape) != 3
            or any(
                type(v) is not int for v in (*self.shape, self.steps, self.pml, self.source_z, self.monitor_z)
            )
            or min(self.shape) < 2
            or self.steps < 1
        ):
            raise ValueError("Expected integer (nx,ny,nz) >= 2 and a positive step count")
        if not 0 <= self.pml < self.nz / 2:
            raise ValueError("pml must leave an interior")
        if self.pml_profile not in ("default", "symmetric"):
            raise ValueError('pml_profile must be "default" or "symmetric"')
        if any(
            not max(1, self.pml) <= k <= self.nz - max(1, self.pml) for k in (self.source_z, self.monitor_z)
        ):
            raise ValueError("Both sheet and monitor must be outside the CPML and PEC")
        self.fit.validate(self.dx, self.courant, self.wavelengths, 1.0)
        self.fit.cfl()

    @property
    def nz(self):
        return self.shape[2]

    @property
    def open_cpml(self):
        # The paper grid closes both ends with PEC, even behind its PML.
        return self.pml > 0 and self.pml_profile == "default"

    @property
    def dt_s(self):
        return self.courant * self.dx * 1e-6 / C0

    def edge_shapes(self, batch=1):
        return edge_shapes(self.shape, batch)

    def cpml(self, device, dtype, *, description=None):
        """Get node and half-plane recurrences from the common boundary module."""
        if description is not None:
            tables = description.endpoint_cpml(2)
        elif self.pml_profile == "symmetric":
            tables = BoundaryDescription.symmetric_cpml(self.nz, self.pml, self.courant)
        else:
            tables = BoundaryDescription.uniform_cpml(self.nz, self.pml, self.courant)
        return tuple(torch.as_tensor(x, device=device, dtype=dtype)[:, None, None] for x in tables)


def _pec(x, open_cpml=False):
    # The extra upper node is absent on the project grid. A project PML
    # retains the lower node and omits only the out-of-domain derivative.
    lo = int(not open_cpml)
    return pad(x[:, lo:-1], (0, 0, 0, 0, lo, 1))


def curl_e(e, psi=None, ab=None, *, open_cpml=False):
    """Forward edge incidence. CPML stretches only the z differences."""
    x, y, z = e
    dy, dx = y.diff(dim=1), x.diff(dim=1)
    if open_cpml:
        dy, dx = _pec(dy, True), _pec(dx, True)
    if psi is not None:
        b, a = ab
        psi = (b * psi[0] + a * dy, b * psi[1] + a * dx)
        dy, dx = dy + psi[0], dx + psi[1]
    return (
        (z.roll(-1, -2) - z - dy, dx - (z.roll(-1, -1) - z), y.roll(-1, -1) - y - (x.roll(-1, -2) - x)),
        psi,
    )


def curl_h(h, psi=None, ab=None, *, open_cpml=False):
    """Backward incidence on the active nodes."""
    x, y, z = h
    dy, dx = (pad(u.diff(dim=1), (0, 0, 0, 0, 1, 1)) for u in (y, x))
    if psi is not None:
        b, a = ab
        psi = (b * psi[0] + a * dy, b * psi[1] + a * dx)
        dy, dx = dy + psi[0], dx + psi[1]
    return (
        (
            _pec(z - z.roll(1, -2) - dy, open_cpml),
            _pec(dx - (z - z.roll(1, -1)), open_cpml),
            y - y.roll(1, -1) - (x - x.roll(1, -2)),
        ),
        psi,
    )


def _add(x, y, d):
    return tuple(a + d * b for a, b in zip(x, y))


class _PlaneSchedule:
    """Fixed drive, observation weights and checkpoint state for DifferentiableSimulation."""

    def __init__(
        self, grid: HodgeGrid, wave, *, polarization="x", taper=None, chunk=32, engine="torch", _boundary=None
    ):
        if polarization not in ("x", "y") or type(chunk) is not int or chunk < 1:
            raise ValueError("Choose polarization x or y and a positive integer chunk")
        if (
            not isinstance(wave, torch.Tensor)
            or wave.shape != (grid.steps,)
            or wave.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(wave).all()
        ):
            raise ValueError("wave must contain one finite FP32/FP64 sample per step")
        if engine not in ("torch", "cuda") or (engine == "cuda" and not wave.is_cuda):
            raise ValueError("Choose torch, or cuda with a CUDA wave")
        if engine == "cuda" and any(v is not None and v.requires_grad for v in (wave, taper)):
            raise ValueError(
                "The CUDA adjoint differentiates materials only. Use engine='torch' for drive gradients."
            )
        self.engine, self._cuda = engine, None
        self.band = ()
        self.grid, self.wave, self.polarization, self.chunk = grid, wave, polarization, chunk
        self.device, self.dtype = wave.device, wave.dtype
        self.cpml = grid.cpml(self.device, self.dtype, description=_boundary)
        t = torch.arange(1, grid.steps + 1, dtype=torch.float64) * grid.dt_s
        freq = C0 / torch.tensor(grid.wavelengths, dtype=torch.float64) * 1e6
        phase = 2 * pi * freq[None, :] * t[:, None]
        dft = torch.stack([phase.cos(), phase.sin()], -1) * (grid.dt_s * 1e15)
        if taper is not None:
            if taper.shape != wave.shape or not torch.isfinite(taper).all():
                raise ValueError("taper must have one finite value per step")
        # A differentiable taper is applied again in each torch run, so every run has its own graph.
        self.taper, self._dft = taper, dft
        self.dft = self._tapered(None if taper is None else taper.detach())
        self.sheet = wave.new_zeros((1, grid.nz + 1, 1, 1))
        self.sheet[:, grid.source_z] = 1

    def _tapered(self, taper):
        return (self._dft if taper is None else self._dft * taper.cpu()[:, None, None]).to(self.wave)

    def apply(
        self,
        *,
        epsilon=None,
        metric: Metric | None = None,
        poles: Lorentz | None = None,
        cuda: CUDAOptions | None = None,
    ):
        if self.engine == "cuda":
            # Check every evaluation, including when reusing a captured graph.
            fixed = (self.wave, self.taper, self.dft, *self.cpml, self.grid.dx, self.grid.courant,
                     *self.grid.wavelengths)
            if metric is not None:
                fixed += (metric.index,)
            if poles is not None:
                fixed += (*poles.m, *(v for row in poles.coefficients for v in row))
            if any(isinstance(v, torch.Tensor) and v.requires_grad for v in fixed):
                raise ValueError("The CUDA adjoint differentiates materials only. Keep the drive and schedule fixed.")
        if (epsilon is None) == (metric is None):
            raise ValueError("Specify exactly one of epsilon or metric")
        if metric is None:
            scales, pairs, upper = self._diagonal(epsilon)
        else:
            if self.band:
                self.grid.fit.validate(self.grid.dx, self.grid.courant, self.band, metric.index)
            scales, pairs, upper = metric.assemble(self)
        if poles is not None:
            poles.validate(self)
            if poles.weights[0].shape != scales[0].shape:
                raise ValueError("Pole batch must match the material")
            if self.grid.pml_profile == "default":
                x, y, z = poles.weights
                keep_lower = self.grid.open_cpml
                poles = replace(poles, weights=(_pec(x, keep_lower), _pec(y, keep_lower), z))
            if self.engine != "cuda":
                check_poles(self.grid, scales, pairs, poles, upper)
        if self.engine == "cuda":
            from .cuda import run_planes

            with torch.cuda.device(self.device):
                cy = self._backend(poles)
                options = cuda or CUDAOptions()
                options.apply(cy)
                if poles is not None:
                    check_poles(self.grid, scales, pairs, poles, upper, backend=cy)
                if options.strips > 1:
                    from .strips import run_local_strips
                    return run_local_strips(cy, scales, pairs, None if poles is None else poles.weights,
                                            self.polarization, options)
                return run_planes(
                    cy,
                    *scales,
                    None,
                    pairs,
                    pol=self.polarization,
                    reverse=options.reverse,
                    trace=options.trace,
                    segments=options.segments,
                    active=options.active,
                    W=None if poles is None else poles.weights,
                )
        if cuda is not None and cuda != CUDAOptions():
            raise ValueError("CUDA options require engine='cuda'")
        return single_use(self._solve(scales, pairs, poles))

    def schedule(self):
        """Expose the fixed samples and CPML tables for low-level kernel experiments.

        Tensor storage is shared. Treat it as read-only during each solve and
        its backward pass. This adapter does not create a CUDA context.
        """
        from types import SimpleNamespace

        g = self.grid
        grid = SimpleNamespace(
            n=g.shape[0],
            ny=g.shape[1],
            nz=g.nz,
            courant=g.courant,
            steps=g.steps,
            dt_s=g.dt_s,
            open_cpml=g.open_cpml,
            spec=dict(k_src=g.source_z, k_mon=g.monitor_z),
        )
        return SimpleNamespace(
            g=grid, device=self.device, dtype=self.dtype, wave=self.wave, dft=self.dft, cpml=self.cpml
        )

    def _backend(self, poles):
        from .cuda import CudaYee

        g = self.grid
        # An inference tensor has no version counter. Never cache its CPU
        # waveform or graph, even when the next call uses the same storage.
        schedule = (self.wave, self.dft, *self.cpml)
        versions = tensor_versions(schedule)
        key = (
            None if poles is None else (tuple(map(tuple, poles.coefficients)), tuple(poles.m)),
            versions,
            self.chunk,
        )
        if self._cuda is None or self._cuda[0] != key:
            cy = CudaYee(self.schedule(), g.fit.k0, g.fit.n0, self.chunk)
            if poles is not None:
                cy.set_poles(poles.coefficients, poles.m)
            self._cuda = key, cy
        return self._cuda[1]

    def _diagonal(self, epsilon):
        check_edges(epsilon, self.grid.shape, self.device, self.dtype)
        with torch.no_grad():
            extrema = torch.stack([torch.stack(torch.aminmax(x)) for x in epsilon])
            if not torch.isfinite(extrema).all() or extrema.min() < 1:
                raise ValueError("Need finite relative permittivity >= 1")
            self.grid.fit.validate(
                self.grid.dx, self.grid.courant, self.grid.wavelengths + self.band, float(extrema.max().sqrt())
            )
        return tuple(x.rsqrt() for x in epsilon), None, 1.0 / float(extrema.min())

    def _solve(self, scales, pairs, poles):
        g = self.grid
        x, y, z = (torch.zeros_like(a) for a in scales)
        e, h = (x, y, z), (z, z, x)
        acc = x.new_zeros((x.shape[0], len(g.wavelengths), 2, 2, *x.shape[-2:]))
        # The three edge families have different z extents. Each holds a
        # bank of (polarization, current) pairs in declared pole order.
        oscillators = () if poles is None else tuple(((v, v),) * len(poles.coefficients) for v in e)
        state = (e, h, (x, y), (z, z), acc, oscillators)
        dft = self._tapered(self.taper) if self.taper is not None and self.taper.requires_grad else self.dft
        inputs = (
            (*scales, self.wave, dft)
            + (() if pairs is None else (pairs,))
            + (() if poles is None else tuple(poles.weights))
        )

        def advance(lo, hi, state):
            e, h, pe, ph, acc, pj = state
            for n in range(lo, hi):
                u, pe = curl_h(h, pe, self.cpml[:2], open_cpml=g.open_cpml)
                if pj:
                    js = tuple(sum(q for _, q in bank) for bank in pj)
                    u = subtract_ade_current(u, js, poles.m)
                    u = (_pec(u[0], g.open_cpml), _pec(u[1], g.open_cpml), u[2])
                e = _add(e, electric(u, scales, g.fit, pairs), g.courant)
                src = self.wave[n] * self.sheet
                e = (
                    _pec(e[0], g.open_cpml) + (src if self.polarization == "x" else 0),
                    _pec(e[1], g.open_cpml) + (src if self.polarization == "y" else 0),
                    e[2],
                )
                if pj:
                    pj = tuple(
                        weighted_state(bank, w, drive, poles.coefficients, g.courant)
                        for bank, w, drive in zip(pj, poles.weights, filtered(e, poles.m))
                    )
                v, ph = curl_e(e, ph, self.cpml[2:], open_cpml=g.open_cpml)
                h = _add(h, filtered(v, g.fit.n0), -g.courant)
                mon = torch.stack([f[:, g.monitor_z] for f in e[:2]], 1)
                acc = acc + dft[n][None, :, :, None, None, None] * mon[:, None, None]
            return e, h, pe, ph, acc, pj

        for lo in range(0, g.steps, self.chunk):
            args = lo, min(g.steps, lo + self.chunk), state
            state = (
                checkpoint(advance, *args, use_reentrant=False)
                if torch.is_grad_enabled() and any(v.requires_grad for v in inputs)
                else advance(*args)
            )
        acc = state[4]
        return torch.complex(acc[:, :, 0], acc[:, :, 1])
