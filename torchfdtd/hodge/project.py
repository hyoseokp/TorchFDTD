"""Translate the supported Project subset into a HodgeSimulation without editing the project."""

import numpy as np
import torch

from ..boundaries import BoundaryDescription
from ..injection import source_terms
from ..models import Project
from ..solver import C0, voxelize
from ..spectra import apodization_window, frequency_samples
from .simulation import HodgeGrid, HodgeSimulation


def _tables(region, wave):
    """Use the same z derivative coefficients as the resident project path."""
    desc = BoundaryDescription(region)
    arrays = []
    for forward in (False, True):
        offset = int(not forward)
        b = wave.new_ones((region.shape[2] + offset, 1, 1))
        a = torch.zeros_like(b)
        for segment in desc.cpml[forward, 2, 0]:
            sl = segment["slice"][2]
            target = slice(sl.start + offset, sl.stop + offset)
            b[target] = torch.as_tensor(segment["b"].reshape(-1, 1, 1)).to(wave)
            a[target] = torch.as_tensor(segment["c"].reshape(-1, 1, 1)).to(wave)
        arrays.extend((b, a))
    return tuple(arrays)


def from_project(project, fit, metric, chunk):
    """Resolved source, monitor schedule, CPML and optional dielectric raster."""
    p = Project.model_validate(project.model_dump())
    r = p.region
    r.require_resident()
    if (
        r.dimension != "3d"
        or r.mesh_type != "uniform"
        or r.mesh_steps is not None
        or r.memory_mode != "resident"
        or r.execution_mode not in ("resident", "auto")
    ):
        raise ValueError("Hodge requires a resident uniform cubic 3D mesh")
    if r.run_control.auto_shutoff or r.run_control.divergence_check:
        raise ValueError("Hodge requires fixed steps. Disable auto_shutoff and divergence_check explicitly.")
    if r.interface_method != "staircase" or r.pml_dispersion != "ade":
        raise ValueError(
            "Use staircase project sampling or supply an external classical metric on a plain grid"
        )
    if any(face.kind != "periodic" for axis in (0, 1) for face in r.boundaries.pair(axis)):
        raise ValueError("Hodge projects require periodic x and y")
    lo, hi = r.boundaries.pair(2)
    if lo.kind != hi.kind or lo.kind not in ("pec", "pml") or any(f.kappa != 1 for f in (lo, hi)):
        raise ValueError("Use z PEC or matching z CPML with kappa=1")
    layers = [r.pml_layers(2, i) for i in range(2)]
    if layers[0] != layers[1]:
        raise ValueError("Use equal CPML thicknesses")
    sources = [p.resolved_source(s) for s in p.sources if s.enabled]
    monitors = [p.resolved_monitor(m) for m in p.monitors if m.enabled]
    if len(sources) != 1 or len(monitors) != 1:
        raise ValueError("Supply one enabled sheet and one enabled tangential DFT plane")
    src, mon = sources[0], monitors[0]
    if (
        src.kind != "plane"
        or src.injection != "soft"
        or src.normal != "z"
        or src.component not in ("Ex", "Ey")
        or src.theta is not None
        or src.pulse == "sampled"
        or src.size[2] != 0
    ):
        raise ValueError("Use a soft z-normal Ex or Ey sheet with a declared wavelength")
    component, loc, samples, profile = next(source_terms(p, src))
    if profile is not None or any(sl != slice(0, n) for sl, n in zip(loc[:2], r.shape[:2])):
        raise ValueError("Source must span the full plane")
    if (
        mon.kind != "field"
        or mon.normal != "z"
        or mon.downsample != 1
        or mon.time_downsample != 1
        or mon.downsample_xyz is not None
        or mon.record_flux
        or mon.record_poynting
        or tuple(mon.record_fields) != ("Ex", "Ey")
        or mon.dft_precision != "field"
        or not np.allclose(mon.size[:2], r.actual_size[:2])
        or not np.allclose(mon.center[:2], 0)
    ):
        raise ValueError("Use one full xy field plane recording only (Ex,Ey), every step at field precision")
    z = np.asarray(r.mesh_nodes[2])
    km = int(np.argmin(abs(z - mon.center[2])))
    if not np.isclose(z[km], mon.center[2], atol=1e-11, rtol=0):
        raise ValueError("Monitor must be on a z node. Hodge returns raw staggered samples.")
    wavelengths = tuple(C0 * 1e6 / frequency_samples(mon.spectrum))
    g = HodgeGrid(
        tuple(map(int, r.shape)),
        r.mesh,
        r.steps,
        int(loc[2].start),
        km,
        wavelengths,
        layers[0] if lo.kind == "pml" else 0,
        r.rectangular_courant,
        fit,
    )
    active = {a.material for a in p.structures if a.enabled}
    if any(m.model != "dielectric" for m in p.materials if m.name in active):
        raise ValueError("Only dielectric project materials supported. Use Lorentz with explicit HodgeGrid.")
    if metric is not None and (active or r.background_index != 1):
        raise ValueError("Use an empty vacuum project when supplying the whole metric")
    nmax = (
        metric.index
        if metric is not None
        else max([r.background_index] + [m.index for m in p.materials if m.name in active])
    )
    band = (src.wavelength_start, src.wavelength_stop) if src.pulse == "broadband" else (src.wavelength,)
    fit.validate(g.dx, g.courant, band, nmax)
    device = "cuda" if r.backend == "cuda" or (r.backend == "auto" and torch.cuda.is_available()) else "cpu"
    if device == "cpu" and r.cuda_kernel == "fused":
        raise ValueError("Fused Hodge needs a CUDA project")
    wave = torch.tensor(samples, device=device, dtype=getattr(torch, r.precision))
    taper = torch.tensor(apodization_window(np.arange(1, g.steps + 1) * g.dt_s, mon.spectrum))
    sim = HodgeSimulation(
        g,
        wave,
        polarization=component[1].lower(),
        taper=taper,
        chunk=chunk,
        engine="cuda" if r.cuda_kernel == "fused" else "torch",
    )
    sim.cpml = _tables(r, wave)
    if metric is None:
        eps, _ = voxelize(p)

        def edge(i):
            a = torch.tensor(eps[..., i] if eps.ndim == 4 else eps, device=device, dtype=wave.dtype).permute(
                2, 1, 0
            )[None]
            return torch.cat([a, a[:, -1:]], 1) if i < 2 else a.contiguous()

        sim._project_input = (tuple(edge(i) for i in range(3)), None)
    else:
        sim._project_input = (None, metric)
    return sim
