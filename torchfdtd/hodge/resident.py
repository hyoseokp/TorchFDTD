"""Nonlocal constitutive operators for the resident Yee grid.

Only the material map depends on the operator. Curl incidence, stretched
derivatives, the project ADE, injection and observation stay on the grid.
"""

from dataclasses import replace
import math
import weakref

import numpy as np
import torch

from ..boundaries import FaceCurl, is_nodal, material_shape, pmc_faces
from ..spectra import highest_frequency
from .metrics import advance_poles, current, electric, off_diagonal, tensor_versions
from .stability import pole_bound
from .stencils import filtered


def _mirror_walls(region):
    # Parity at the node. A physical PEC truncates the nonlocal operator.
    signs = {"pmc": 1, "symmetric": 1, "antisymmetric": -1}
    for axis in range(3):
        low, high = (signs.get(face.kind, 0) for face in region.boundaries.pair(axis))
        if low or high:
            yield axis, low, high


def validate_project(project, fit, metric, poles):
    """Check the calibration against every declared source and observation band."""
    from ..solver import C0

    r = project.region
    if (r.dimension != "3d" or min(r.shape) < 2 or r.execution_mode not in ("resident", "auto")
            or any(not np.allclose(np.diff(a), r.reference_step, rtol=1e-10, atol=0) for a in r.mesh_nodes)):
        raise ValueError("Nonlocal filters require a resident uniform cubic 3D mesh. The Fit uses one "
                         "c dt / h and a translation-invariant stencil, undefined on nonuniform grids.")
    if r.interface_method != "staircase":
        raise ValueError("Use staircase sampling. A subpixel correction would apply a second electric metric.")
    if r.pml_dispersion == "absorber":
        raise ValueError("Nonlocal updates use stretched-coordinate CPML, not conductivity absorbers.")
    active = {s.material for s in project.structures if s.enabled}
    materials = [m for m in project.materials if m.name in active]
    if any(m.model == "tensor" for m in materials):
        raise ValueError("Supply a Metric for nonlocal anisotropy instead of a project node tensor.")
    if metric is not None and (active or r.background_index != 1):
        raise ValueError("Use an empty vacuum project for an external Metric.")
    if poles is not None and any(m.oscillators for m in materials):
        raise ValueError("Use either project ADEs or explicit lossless Lorentz weights.")
    if any(pmc_faces(r)):
        if metric is not None or poles is not None:
            raise ValueError("The external edge format has no stored upper PMC faces. Use project materials.")
        if any(m.oscillators for m in materials) or r.material_sampling != "yee":
            raise ValueError("PMC requires nondispersive project materials with Yee sampling.")
        if any(m.enabled and m.kind != "point" for m in project.monitors):
            raise ValueError("Stored PMC faces require point monitors.")
        if any(s.enabled and s.kind != "point" for s in project.sources):
            raise ValueError("Stored PMC faces require point sources.")
    index = metric.index if metric is not None else max(
        [r.background_index] + [math.sqrt(m.instantaneous_epsilon) for m in materials]
    )
    band = []
    for src in (project.resolved_source(s) for s in project.sources if s.enabled):
        if src.pulse == "sampled":
            raise ValueError("A sampled source has no declared calibration band. Use a HodgeGrid and wave.")
        if src.time_definition in ("frequency", "wavelength"):
            band.extend((src.wavelength_start, src.wavelength_stop))
        else:
            band.append(src.wavelength)
    for mon in (project.resolved_monitor(m) for m in project.monitors if m.enabled):
        if mon.spectrum.sampling != "fft":
            band.append(C0 * 1e6 / highest_frequency(mon.spectrum))
    # An undriven time trace has no specified band. Still check the Courant and index limits.
    fit.validate(r.reference_step, r.rectangular_courant, band or None, index)
    fit.cfl()


def validate_ade(project, fit, ownership):
    """Require the material factors in the passive ADE energy to commute.

    The project pole correction is local. A spatially varying pole block
    need not commute with a nonlocal electric filter. The lossless bound
    for K0 and N0 alone does not control that coupled iteration.
    """
    if fit.identity:
        return
    for index, material in enumerate(project.materials):
        if not material.oscillators or not np.any(ownership == index):
            continue
        if any(face.kind == "pml" for axis in range(3) for face in project.region.boundaries.pair(axis)):
            raise ValueError("Filtered project ADE requires a closed domain without CPML. "
                             "Use operator='yee' for project poles in an absorbing domain.")
        if any(fit.k0) and not np.all(ownership == index):
            raise ValueError("Filtered project ADE with nonlocal K0 requires one uniform material "
                             "on every edge. Use operator='yee' for localized project poles.")


def coefficient_revision(metric, poles):
    values = []
    if metric is not None:
        if metric.octants is not None:
            values.append(metric.octants)
        if metric.scales is not None:
            values.extend(metric.scales)
        if metric.pairs is not None:
            values.append(metric.pairs)
    if poles is not None:
        values.extend(poles.weights)
    if not all(isinstance(x, torch.Tensor) for x in values):
        raise ValueError("Metric and pole weights must contain tensors.")
    return id(metric), id(poles), tensor_versions(values)


def operator_plan(plan, operator, fit, metric, poles):
    """Preserve the standard plan, adding the filter and its resident storage only when active."""
    from ..plan import _canonical, _digest, resources_copy

    r = plan._project.region
    cells = math.prod(material_shape(r))
    real = 8 if r.precision == "float64" else 4
    field = real * (2 if r.complex_fields else 1)
    resources = resources_copy(plan)
    # A shared curl and three scales. Tensor stencils also need rolls,
    # scaled inputs and partial sums. Account for graph replay temporaries.
    extra = 3 * cells * (real + field)
    if resources["memory_model"] != "fused_cuda" or any(_mirror_walls(r)):
        extra += 32 * cells * field
    if metric is not None:
        extra += cells * (24 * real + 24 * field)
    if poles is not None:
        extra += cells * (3 * real + (36 + 18 * len(poles.coefficients)) * field)
    # A filtered incident surface uses a strip up to six cells wide,
    # three outputs, both half steps and six samples per target.
    from ..tfsf import _incident_box
    maps = 0
    for source in plan._project.sources:
        if source.enabled and source.injection == "oneway":
            axis, lo, hi, _ = _incident_box(source, r)
            axes = range(3) if source.kind == "tfsf" else (axis,)
            faces = 2 if source.kind == "tfsf" else 1
            area = sum(math.prod(min(r.shape[b], hi[b]-lo[b]+7) for b in range(3) if b != a) for a in axes)
            maps += faces * area * 6 * 3 * 2 * (8 + 6*(8 + real))
    extra += maps
    resources["host_estimated_mb"] += 2 * maps / 2**20
    resources.update(operator=operator, fit=_canonical(fit), operator_estimated_bytes=extra)
    resources["estimated_memory_mb"] += extra / 2**20
    # The reference key includes the exterior but skips material. This
    # distinguishes filters while still allowing a scatterer-free reference.
    exterior = dict(plan._canonical["exterior"], operator=operator, fit=resources["fit"])
    material = dict(plan._canonical["material"])

    def tensor_record(x):
        if x is None:
            return None
        from ..streamed_restart import sha256_tensor
        if not isinstance(x, torch.Tensor) or x.ndim < 2 or x.shape[0] != 1:
            raise ValueError("Simulation requires a single set of tensor coefficients.")
        return dict(shape=list(x.shape), dtype=str(x.dtype), sha256=sha256_tensor(x[0]))

    if metric is not None:
        material["metric"] = dict(index=metric.index, octants=tensor_record(metric.octants),
                                  scales=[tensor_record(x) for x in (metric.scales or ())],
                                  pairs=tensor_record(metric.pairs))
    if poles is not None:
        material["poles"] = dict(coefficients=_canonical(poles.coefficients), m=_canonical(poles.m),
                                 weights=[tensor_record(w) for w in poles.weights])
    canonical = dict(plan._canonical, exterior=exterior, material=material)
    return replace(plan, resources=resources, _canonical=canonical, plan_hash=_digest(canonical))


def _edges(volume):
    """Three zero-copy (1,z,y,x) views of the resident (x,y,z,component) array."""
    return tuple(t.permute(2, 1, 0).unsqueeze(0) for t in volume.unbind(-1))


def _volume(edges):
    return torch.stack([t[0].permute(2, 1, 0) for t in edges], -1)


class _ResidentFaces(FaceCurl):
    """Restrict a filtered curl to the same disjoint volume, faces and edges."""

    decomposition = None

    def __init__(self, grid, scales):
        self.grid = weakref.proxy(grid)
        self.shape = tuple(grid.region.shape)
        self.faces = {f: tuple(torch.as_tensor(x) for x in a) for f, a in grid.faces.items()}
        self.curls = {f: tuple(torch.empty_like(x) for x in a) for f, a in self.faces.items()}
        inv = [torch.as_tensor(v).sqrt() for v in grid.face_inverse_permittivity]
        self.scales = tuple(v.permute(2, 1, 0)[None] for v in self._extended(scales, inv, "E", self.shape))
        self.keys, self.segments, self.psi = {}, [], []
        for key, segments in grid.cpml.items():
            self.keys[key] = []
            for seg in segments:
                self.keys[key].append(len(self.segments))
                self.segments.append(dict(slice=seg["slice"], **{k: torch.as_tensor(seg[k])
                                                              for k in ("b", "c", "inv_k")}))
                self.psi.append(torch.as_tensor(seg["psi"]))
        for family in self.faces:
            grid.memory_states.extend(grid.faces[family])

    def curl(self, field, forward):
        source, target = ("E", "H") if forward else ("H", "E")
        result, faces, psi = self.curl_faces(torch.as_tensor(field), self.faces[source], self.psi, forward)
        for dst, value in zip(self.curls[target] + tuple(self.psi), faces + psi):
            dst.copy_(value)
        return result

    def apply(self, curl, forward, op):
        family = "H" if forward else "E"
        raw = self._extended(curl, self.curls[family], family, self.shape)
        u = tuple(v.permute(2, 1, 0)[None] for v in raw)
        values = op.map_curl(u, forward, self.scales)
        parts = [v[0].permute(2, 1, 0) for v in values]
        volume, faces = self._restricted(parts, family, self.shape)
        for dst, value in zip((op.fields[forward],) + self.faces[family], (volume,) + faces):
            dst.add_(value, alpha=-op.dt if forward else op.dt)


class Constitutive:
    """One pair of electric/magnetic maps bound to a resident grid."""

    @torch.no_grad()
    def __init__(self, grid, fit, metric, poles):
        self.fit = fit
        self.wrap = grid.wrap
        self.dt = grid.courant_number
        self.fields = (torch.as_tensor(grid.E), torch.as_tensor(grid.H))
        device, dtype = self.fields[0].device, self.fields[0].real.dtype
        r = grid.region
        nz = r.shape[2]
        self.mirrors = tuple(_mirror_walls(r))
        self.pec = [a for a in range(3) if r.boundaries.pair(a)[0].kind in ("pec", "antisymmetric")]
        self.pairs = None
        self.poles = None
        self.state = []
        grid.extra_diagnostics = [v for family in grid.faces.values() for v in family]
        if metric is None:
            self.scales = torch.as_tensor(grid.inverse_permittivity).sqrt()
            upper = 1.0
            if r.pml_dispersion == "frozen":
                upper = float(self.scales.max())**2
                fit.cfl(upper)
        else:
            scales, pairs, upper = metric._assemble(r.shape, fit, device, dtype, wrap=grid.wrap)
            if scales[0].shape[0] != 1:
                raise ValueError("Simulation takes one metric. Use DifferentiableSimulation for batches.")
            self.scales = _volume(tuple(s[:, :nz] for s in scales))
            self.pairs = None if pairs is None else pairs[:, :nz].detach()
            # The diagnostic norm uses the instantaneous diagonal.
            torch.as_tensor(grid.inverse_permittivity).copy_(self.scales.square())
        if poles is not None:
            poles._validate(r.shape, self.dt, device, dtype)
            if poles.weights[0].shape[0] != 1:
                raise ValueError("Simulation takes one set of pole weights.")
            if pole_bound(fit, poles, upper) >= 1:
                raise ValueError("Lorentz CFL bound exceeds one. The plane Ritz screen assumes periodic xy and z PEC.")
            self.poles = replace(poles, weights=tuple(w[:, :nz].detach() for w in poles.weights))
            for _ in poles.coefficients:
                p, j = (grid._zeros(grid.E.shape) for _ in range(2))
                grid.memory_states.extend((p, j))
                grid.extra_diagnostics.extend((p, j))
                self.state.append((_edges(torch.as_tensor(p)), _edges(torch.as_tensor(j))))

        self.pmc = None
        if grid.pmc_upper or grid.pmc_lower:
            self.pmc = _ResidentFaces(grid, self.scales)
            grid.curl = self.pmc.curl

    def check_incident(self, box, index):
        """The commutator assumes a scalar homogeneous shell, including the filter radius."""
        if not torch.allclose(self.scales[box], self.scales.new_tensor(1.0 / index), rtol=1e-6, atol=0):
            raise ValueError("The filtered incident surface requires three homogeneous cells on each side.")
        x, y, z = box
        if self.pairs is not None and self.pairs[:, z, :, y, x].count_nonzero():
            raise ValueError("The filtered incident surface cannot intersect metric pairs.")
        if self.poles is not None and any(w[:, z, y, x].count_nonzero() for w in self.poles.weights):
            raise ValueError("The filtered incident surface cannot intersect pole weights.")

    def _project(self, edges, forward):
        for axis in self.pec:
            for comp, value in enumerate(edges):
                if is_nodal("H" if forward else "E", comp, axis):
                    value.select(-axis - 1, 0).zero_()

    def map_curl(self, u, forward, scales):
        if forward:
            out = filtered(u, self.fit.n0, wrap=self.wrap, mirrors=self.mirrors, family="H")
        else:
            out = electric(u, scales, self.fit, self.pairs, wrap=self.wrap, mirrors=self.mirrors)
        self._project(out, forward)
        return out

    def __call__(self, curl, forward, cuda_filter=None):
        volume = torch.as_tensor(curl)
        u = _edges(volume)
        if self.poles is not None:
            if forward:
                # E already includes the project source. Retain the state
                # addresses across graph warmup, capture and replay.
                updated = advance_poles(_edges(self.fields[0]), self.state, self.poles, self.dt,
                                        wrap=self.wrap, mirrors=self.mirrors)
                for (p, j), (new_p, new_j) in zip(self.state, updated):
                    # A nonlocal M can drive J on a constrained node even
                    # with E=0 there. Match the omitted upper PEC degrees of freedom.
                    self._project(new_j, False)
                    for dst, src in zip(p + j, new_p + new_j):
                        dst.copy_(src)
            else:
                driven = current(u, self.state, self.poles, wrap=self.wrap, mirrors=self.mirrors)
                for dst, src in zip(u, driven):
                    dst.copy_(src)
        self._project(u, forward)
        if self.pmc is not None:
            self.pmc.apply(volume, forward, self)
            return
        if cuda_filter is not None:
            pairs = None if forward or self.pairs is None else _volume(off_diagonal(u, self.pairs, wrap=self.wrap))
            cuda_filter(forward, pairs)
            self._project(_edges(self.fields[forward]), forward)
            return
        out = self.map_curl(u, forward, _edges(self.scales))
        for dst, src in zip(_edges(self.fields[forward]), out):
            dst.add_(src, alpha=-self.dt if forward else self.dt)
