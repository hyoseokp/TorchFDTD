from __future__ import annotations

import json
import math
import threading
import time
from bisect import bisect_left
from contextlib import nullcontext
from dataclasses import dataclass,field
from functools import cached_property
from os import PathLike
from pathlib import Path

import fdtd
import numpy as np
import torch
from fdtd.backend import NumpyBackend

from .waveforms import TAIL_INNER, TAIL_OUTER, pulse_parameters, source_time_signal  # noqa: F401 (re-exported)
from .models import Project, server_admission
from .boundaries import YeeGrid
from .materials import configure_materials, permittivity
from .spectra import point_spectrum, apodization_window
from .mesh import configure_auto_mesh, mesh_summary
from .field_monitors import FrequencyPlane,FrequencyUpdates,monitor_memory,plane_sizes,point_trace_memory

C0 = 299792458.0
# fdtd changes a process-global backend and torch default dtype.
ENGINE_LOCK = threading.Lock()


def hardware():
    # With CUDA_VISIBLE_DEVICES="" this torch build reports is_available() but no device.
    cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    return {'cuda': cuda, 'gpu': torch.cuda.get_device_name(0) if cuda else None,
            'gpu_memory_gb': round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if cuda else 0,
            'torch': torch.__version__, 'engine': 'TorchFDTD Yee/CPML on fdtd grid', 'cpu_threads': torch.get_num_threads()}


def field_axes(region, component):
    """Physical Yee locations: E along its own edge, H on its dual face."""
    axis = 'xyz'.index(component[1].lower())
    offsets = [(.5 if i == axis else 0.) if component[0] == 'E' else (0. if i == axis else .5) for i in range(3)]
    # Nodal axes ending on a PMC/symmetric wall keep that stored upper node.
    from .boundaries import pmc_faces
    upper = pmc_faces(region)[1]
    return [np.array([0.]) if region.dimension == '2d' and i == 2 else
            (nodes[:-1]+nodes[1:])/2 if offsets[i] else (nodes if i in upper else nodes[:-1])
            for i,nodes in enumerate(region.mesh_nodes)]


def voxelize(p: Project, *, with_ownership=False, interface_plan=None):
    from .tensor_project import uses_tensor
    if uses_tensor(p):
        raise ValueError('Tensor materials require tensor_from_project().rasterize(), not scalar Yee voxelization.')
    if p.region.interface_method=='subpixel':
        from .subpixel import prepare_interfaces
        plan=interface_plan if interface_plan is not None else prepare_interfaces(p)
        return (plan.epsilon,plan.counts,plan.ownership) if with_ownership else (plan.epsilon,plan.counts)
    if p.region.material_sampling == 'yee':
        # Every component shares one extended array. Half-cell axes have no
        # upper PMC sample, so their padding row is inert edge replication.
        from .boundaries import material_shape
        target = material_shape(p.region)
        eps, ownership = _background(p, (*target, 3), with_ownership)
        counts = {}
        for c, component in enumerate(('Ex','Ey','Ez')):
            axes = field_axes(p.region, component)
            inner = (*(slice(len(coords)) for coords in axes), c)
            part = _voxelize_at(p, axes, with_ownership, (eps[inner], ownership[inner] if with_ownership else None))
            counts = {key:max(counts.get(key,0),count) for key,count in part[1].items()}
            for axis, n in enumerate(map(len, axes)):
                for array in (eps, ownership) if n < target[axis] else ():
                    if array is not None:
                        rows = np.moveaxis(array[..., c], axis, 0)
                        rows[n:] = rows[n-1]
        return (eps,counts,ownership) if with_ownership else (eps,counts)
    r = p.region
    from .boundaries import pmc_faces
    upper = pmc_faces(r)[1]
    axes = [np.r_[(np.arange(n) + .5) * r.mesh - s / 2, [s / 2]] if i in upper else (np.arange(n) + .5) * r.mesh - s / 2
            for i, (n, s) in enumerate(zip(r.shape, r.actual_size))]
    if r.dimension == '2d':
        axes[2] = np.array([0.])
    return _voxelize_at(p, axes, with_ownership)


def _background(p, shape, with_ownership):
    r = p.region
    return (np.full(shape, r.background_index**2, dtype=np.float64 if r.precision == 'float64' else np.float32),
            np.full(shape, -1, dtype=np.int32) if with_ownership else None)


def _voxelize_at(p, axes, with_ownership, out=None):
    """out: the arrays of _background to fill instead of new ones."""
    from .geometry import contains,object_bounds
    eps, ownership = out or _background(p, tuple(len(axis) for axis in axes), with_ownership)
    active = {obj.material for obj in p.structures if obj.enabled}
    materials = {m.name: (i, m.instantaneous_epsilon) for i, m in enumerate(p.materials) if m.name in active}
    counts = {}
    # Lower mesh order wins. At equal order, the later tree object wins.
    for obj in sorted(p.structures, key=lambda s: -s.mesh_order):
        if not obj.enabled:
            continue
        center,size=object_bounds(obj)
        # Restrict analytic membership to the solid's conservative support.
        # This changes preparation work, never the Yee grid or time stepping.
        slices=[]
        for axis,c,span in zip(axes,center,size):
            tol=128*np.finfo(float).eps*max(abs(c),span,1e-300)
            slices.append(slice(int(np.searchsorted(axis,c-span/2-tol,'left')),
                                int(np.searchsorted(axis,c+span/2+tol,'right'))))
        slices=tuple(slices)
        if any(s.start==s.stop for s in slices):
            counts[obj.id]=0
            continue
        xyz=np.meshgrid(*(axis[s] for axis,s in zip(axes,slices)),indexing='ij',sparse=True)
        mask=contains(obj,*xyz)
        material_id, epsilon = materials[obj.material]
        eps[slices][mask] = epsilon
        if ownership is not None:
            ownership[slices][mask] = material_id
        counts[obj.id] = int(np.count_nonzero(mask))
    return (eps, counts, ownership) if with_ownership else (eps, counts)


# In cells. A coordinate on a cell edge belongs to the cell above it, whichever way (v+s/2)/mesh rounds.
EDGE_TOLERANCE = 1e-9


def index_at(center, region, component=None):
    if component and region.material_sampling == 'yee':
        return tuple(int(np.argmin(abs(axis-c))) for axis,c in zip(field_axes(region,component),center))
    return tuple(0 if n == 1 else min(n-1, max(0, int(math.floor((v+s/2)/region.mesh+EDGE_TOLERANCE))))
                 for v, s, n in zip(center, region.actual_size, region.shape))


def source_slice(src, r):
    if src.kind == 'point':
        return index_at(src.center, r, src.component)
    if r.material_sampling == 'yee':
        parts=[]
        for axis,c,span,n in zip(field_axes(r,src.component),src.center,src.size,r.shape):
            if n == 1: parts.append(slice(0,1))
            elif span == 0:
                k=int(np.argmin(abs(axis-c)));parts.append(slice(k,k+1))
            else:
                indices=np.flatnonzero((axis>=c-span/2-1e-12)&(axis<=c+span/2+1e-12))
                if len(indices)==0:raise ValueError(f'{src.name} is smaller than one mesh cell.')
                parts.append(slice(int(indices[0]),int(indices[-1])+1))
        return tuple(parts)
    parts = []
    for c, span, total, n in zip(src.center, src.size, r.actual_size, r.shape):
        if n == 1:
            parts.append(slice(0, 1))
        elif span == 0:
            k = min(n-1, max(0, int((c+total/2)/r.mesh+EDGE_TOLERANCE)))
            parts.append(slice(k, k+1))
        else:
            # Select cell centres inside the requested support, not a diagonal line.
            lo = max(0, int(math.ceil((c-span/2+total/2)/r.mesh-.5-EDGE_TOLERANCE)))
            hi = min(n, int(math.floor((c+span/2+total/2)/r.mesh-.5+EDGE_TOLERANCE))+1)
            if hi <= lo:
                raise ValueError(f'{src.name} is smaller than one mesh cell.')
            parts.append(slice(lo, hi))
    return tuple(parts)


def source_profile(src, loc, region):
    """Apply the fundamental Bloch spatial phase to an E or H sheet."""
    if src.kind != 'plane' or not region.complex_fields:
        return None
    phase = 0.0
    for axis, (n, span) in enumerate(zip(region.shape, region.actual_size)):
        if n > 1 and region.boundaries.pair(axis)[0].kind == 'bloch':
            coords = (field_axes(region,src.component)[axis] if region.material_sampling == 'yee' else (np.arange(n)+.5)*region.mesh-span/2)[loc[axis]]
            shape = [1, 1, 1]
            shape[axis] = len(coords)
            phase = phase + (region.bloch_phase[axis]*(coords-src.center[axis])/span).reshape(shape)
    return np.exp(1j*phase)


# Resident device model of the fused real CUDA path, calibrated against the peaks in
# docs/validation/resident_memory_fused_3060.json (docs/EXECUTION_MODES.md). Per cell:
# E, H and the inverse permittivity are 9 reals and one more covers the blocks the allocator
# caches; the sampled permittivity copied to the device adds one real (three with Yee
# sampling); every CPML memory element adds one. A
# dispersive scene adds, on every cell, one int64 index per sample and 8 + 42 x poles
# reals: ADE state, diagnostics weights and the step temporaries held by the pools
# of up to two captured CUDA graphs (cuda_graph_steps > 1 captures a second one).
FUSED_CELL_REALS = 10
FUSED_ADE_REALS = (8, 42)
FUSED_FIXED_BYTES = 64*2**20       # CUDA graph pools, diagnostics tables, allocator rounding


def fused_resident_bytes(region, cells, poles, faces=()):
    """Device bytes of a fused resident run before monitors, TFSF and subpixel terms. faces: its absorber faces."""
    from .boundaries import BoundaryDescription
    real = 8 if region.precision == 'float64' else 4
    samples = 3 if region.material_sampling == 'yee' else 1
    psi = sum(math.prod(s['shape']) for segments in BoundaryDescription(region, faces).cpml.values() for s in segments)
    ade = cells*(8*samples+real*(FUSED_ADE_REALS[0]+FUSED_ADE_REALS[1]*poles)) if poles else 0
    return real*((FUSED_CELL_REALS+samples)*cells+psi)+ade+FUSED_FIXED_BYTES


# Host memory of a resident run, measured with tracemalloc (docs/EXECUTION_MODES.md), with about 10%
# added: per cell the plan's sampled material after planning and at its peak while planning (float64
# permittivity and its ownership map: 8.1/16.1 cell, 24.0/48.0 Yee, 78.5/146.0 subpixel), per plane
# point and component the plan's interpolation maps (136), per accumulated sample the peak of
# plane_result (40.0), per step and source term the plan's float64 waveform and sample times (17.6), and
# per structure its plan record and canonical form (6.1 kept, 6.5 while planning). The first
# HOST_COVERED_STRUCTURES (28 MiB) lie within the margins of the recorded peaks (HOST_FIXED_BYTES on
# CUDA, the tensor-expression bound on the CPU; up to 2810 pillars in the metalens records).
HOST_MATERIAL_BYTES = {'cell': (10, 18), 'yee': (27, 53), 'subpixel': (87, 161)}
HOST_PLANE_POINT_BYTES = 150
HOST_PLANE_SAMPLE_BYTES = 44
HOST_WAVEFORM_BYTES = 20
HOST_STRUCTURE_BYTES = 7*1024
HOST_COVERED_STRUCTURES = 4096
HOST_FIXED_BYTES = 512*2**20       # CUDA, CuPy and Python runtime of the run (up to 273 MiB measured at 1M cells)
# Host transient of the pole coefficients of pml_dispersion='absorber' per cell of its slabs, over the material kept
# after planning (163 Yee, 118 cell, measured on a full SiN fill, about 10% added).
HOST_ABSORBER_SLAB_BYTES = {'cell': 130, 'yee': 180}


def display_host_bytes(p):
    """Host bytes of the stored snapshot frames (decimated slices, then stacked) and the trace copy."""
    r = p.region
    field = (8 if r.precision == 'float64' else 4)*(2 if r.complex_fields else 1)
    axis = 'xyz'.index(r.slice_axis)
    pixels = math.prod(min(n, 256) for i, n in enumerate(r.shape) if i != axis)
    # One frame every max(snapshot_interval, ceil(steps/100)) steps, plus the last or an early stop.
    frames = r.steps//max(r.snapshot_interval, math.ceil(r.steps/100))+1
    traces = r.steps*sum(m.enabled and m.kind == 'point' for m in p.monitors)*field
    return 2*frames*pixels*field+traces


# Host bytes the server holds for a project before any memory admission (request validation,
# estimate(), resolve_plan and the resolver), per unit of what the project asks for, from
# tracemalloc through /api/validate (tests/test_server_memory_admission.py) with a margin: per step,
# per source term and step (sampled waveforms and sample times), per frequency sample of a monitor,
# per plane point and field component (plane and interpolation maps), per Bloch sheet cell (the
# complex profile) and per list item (its model, plan record and hash).
PREADMISSION_STEP_BYTES = 96
PREADMISSION_TERM_STEP_BYTES = 32
PREADMISSION_FREQUENCY_BYTES = 48
PREADMISSION_PLANE_BYTES = 320
PREADMISSION_PROFILE_BYTES = 64
PREADMISSION_ITEM_BYTES = 16*1024


def planning_counts(p):
    """What planning a project builds, counted without building it: source terms (one per step each),
    cells of the complex Bloch sheet profiles, monitor frequencies, plane points x recorded components,
    and list items."""
    from .field_monitors import plane_point_count
    from .spectra import frequency_count
    r = p.region
    counts = dict(terms=0, sheet_cells=0, frequencies=0, plane_points=0,
                  items=len(p.structures)+len(p.sources)+len(p.monitors)+len(p.materials)+len(r.mesh_refinements))
    for raw in p.sources:
        s = p.resolved_source(raw)
        if not s.enabled:
            continue
        counts['terms'] += 1 if s.kind == 'tfsf' else len(s.polarization_components)*(2 if s.injection == 'oneway' else 1)
        if s.kind == 'plane' and s.injection != 'oneway' and r.complex_fields:
            for component, _ in s.polarization_components:
                loc = source_slice(s.model_copy(update={'component': component, 'theta': None}), r)
                counts['sheet_cells'] += math.prod(len(range(*part.indices(n))) if isinstance(part, slice) else 1 for part, n in zip(loc, r.shape))
    for raw in p.monitors:
        m = p.resolved_monitor(raw)
        if not m.enabled:
            continue
        if m.spectrum.sampling != 'fft':
            counts['frequencies'] += frequency_count(m.spectrum)
        if m.kind == 'field':
            counts['plane_points'] += plane_point_count(r, m)*len(m.required_fields)
    return counts


def preadmission_bytes(p):
    """Host bytes the workbench spends on a project before its memory admission, from counts alone.

    Nothing here builds an array, so a request asking for 10**12 steps, frequencies or plane points
    is measured, and refused, before any of them is allocated."""
    c = planning_counts(p)
    return (p.region.steps*(PREADMISSION_STEP_BYTES+PREADMISSION_TERM_STEP_BYTES*c['terms'])+c['frequencies']*PREADMISSION_FREQUENCY_BYTES
            +c['plane_points']*PREADMISSION_PLANE_BYTES+c['sheet_cells']*PREADMISSION_PROFILE_BYTES+c['items']*PREADMISSION_ITEM_BYTES)


def admit_planning(p):
    """Refuse, before any of it is built, a project whose planning the workbench server would not hold.

    Under the fixed server limits the Bloch sheet cells and the plane points x recorded components of the
    project are counted against SERVER_LIMITS (sheet_cells, plane_points): they are the sizes planning
    builds that the other limits leave open. Under memory admission (torchfdtd serve --memory-admission)
    preadmission_bytes is compared with 80% of the available host memory. The server calls this where it
    starts planning or running a project, not when a model is validated, so a stored project validated
    again never depends on the free memory."""
    admission = server_admission()
    if admission == 'fixed':
        from .models import server_limit
        counts = planning_counts(p)
        for name, what in (('sheet_cells', 'Bloch source sheet cells'), ('plane_points', 'plane points x recorded components')):
            if counts[name] > server_limit(name):
                raise ValueError(f'{counts[name]:,} {what} exceed the limit of {server_limit(name):,}.')
    if admission != 'memory':
        return
    from .memory_profile import host_memory
    available = host_memory()['available_bytes']
    needed = preadmission_bytes(p)
    if available is not None and needed > .8*available:
        raise ValueError(f'Planning this project would take {needed/2**30:.2f} GiB of host memory before its memory admission '
                         f'(steps, source terms, monitor frequencies, plane points and items), above 80% of the '
                         f'{available/2**30:.2f} GiB available. Reduce the steps, the frequency points or the monitor planes.')


def structure_host_bytes(p):
    """Host bytes of the structures' plan records beyond the ones the recorded margins cover."""
    return HOST_STRUCTURE_BYTES*max(0, len(p.structures)-HOST_COVERED_STRUCTURES)


def resident_host_bytes(p, cells, terms):
    """Host bytes of a resident run whose fields live on a CUDA device.

    Planning holds the material at its peak. After the time loop the host keeps the
    material, the E and H copies and the larger of one field-sized temporary (a copy
    or np.abs) and the plane post-processing (a host copy of the accumulator plus
    the peak of plane_result); the plan maps, waveforms and point traces stay throughout."""
    r = p.region
    field = (8 if r.precision == 'float64' else 4)*(2 if r.complex_fields else 1)
    kept, peak = HOST_MATERIAL_BYTES['subpixel' if r.interface_method == 'subpixel' else r.material_sampling]
    from .boundaries import absorber_faces, absorber_slabs
    slab = sum(math.prod(len(range(n)[b]) for n, b in zip(r.shape, box)) for box in absorber_slabs(r, absorber_faces(p)))
    absorber = slab*HOST_ABSORBER_SLAB_BYTES.get(r.material_sampling, 0)
    planes = plane_sizes(p)
    post = sum(n*nf*nc*(sample+HOST_PLANE_SAMPLE_BYTES) for n, nf, nc, sample in planes)
    base = (sum(n*nc for n, _, nc, _ in planes)*HOST_PLANE_POINT_BYTES+r.steps*terms*HOST_WAVEFORM_BYTES
            +structure_host_bytes(p)+point_trace_memory(p)+display_host_bytes(p)+HOST_FIXED_BYTES)
    return base+max(cells*peak, cells*kept+absorber, cells*(kept+6*field)+max(3*field*cells, post))


def faces_on_nodes(project, *, limit=None):
    """Names of enabled unrotated boxes with two opposite faces on nodes inside the region."""
    names, r = [], project.region
    axes = r.mesh_nodes[:2 if r.dimension == '2d' else 3]

    def on_node(nodes, face):
        if not nodes[0] < face < nodes[-1]:
            return False
        # The mesh is strictly increasing, including on graded and explicit grids.
        i = bisect_left(nodes, face)
        return min(face-nodes[i-1], nodes[i]-face) < 1e-9

    for s in project.structures:
        if not s.enabled or s.kind != 'rectangle' or s.rotation or any(s.rotation_angles):
            continue
        for a, nodes in enumerate(axes):
            center, half = s.center[a], s.size[a]/2
            if on_node(nodes, center-half) and on_node(nodes, center+half):
                names.append(s.name)
                if len(names) == limit:
                    return names
                break
    return names


def estimate(p: Project, *, endpoint_dispatch=True):
    """Native resident estimate. PMC projects describe the endpoint dispatch unless
    endpoint_dispatch is False, which describes the volume-plus-face Yee grid."""
    from .tensor_project import uses_tensor
    if uses_tensor(p):
        from .tensor_native import estimate_tensor
        return estimate_tensor(p)
    from .endpoint_native import uses_endpoint, estimate_endpoint
    if endpoint_dispatch and uses_endpoint(p.region):return estimate_endpoint(p)
    configure_auto_mesh(p)
    r = p.region
    n = math.prod(r.shape)
    from .boundaries import material_shape
    stored = math.prod(material_shape(r))
    dt = r.time_step
    active_materials = [m for m in p.materials if any(s.enabled and s.material == m.name for s in p.structures)]
    warnings = list(p.import_provenance.differences) if p.import_provenance else []
    if r.memory_mode == 'streamed':
        warnings.append('Simulation(project, execution="streamed") checks the streamed memory budget separately. This estimate describes resident storage, not streamed budget admission.')
    for material in active_materials:
        if material.fit_dt_s is not None and not math.isclose(material.fit_dt_s,dt,rel_tol=1e-10,abs_tol=0):
            warnings.append(f'{material.name}: ADE-target material was fitted at a different timestep. Refit or inspect the numerical n/k error at the current timestep.')
        if material.samples is not None and material.fit_band_um is None:
            warnings.append(f'{material.name}: optical samples are retained but no fitted wavelength band is recorded. Inspect the model/data error before quantitative use.')
    for source in p.sources:
        s = p.resolved_source(source)
        shortest = s.wavelength_start if s.time_definition in ('wavelength','frequency') else s.wavelength
        wavelengths = np.linspace(s.wavelength_start, s.wavelength_stop, 201) if s.time_definition in ('wavelength','frequency') else np.array([s.wavelength])
        if s.enabled:
            for material in active_materials:
                if material.fit_band_um is not None:
                    low,high=material.fit_band_um
                    if s.pulse=='sampled':
                        warnings.append(f'{material.name}: supplied time signal may extend beyond its material fit band ({low:g}–{high:g} um). Inspect its spectrum.')
                    else:
                        from .material_fit import fit_band_extrapolation
                        message=fit_band_extrapolation(material,(min(wavelengths),max(wavelengths)),label=s.name)
                        if message:warnings.append(message)
        max_n = max([r.background_index] + [float(np.max(abs(np.sqrt(permittivity(m, C0/(wavelengths*1e-6)))))) for m in active_materials])
        finest=max(r.axis_steps[:2 if r.dimension=='2d' else 3])
        if s.enabled and shortest / (max_n*finest) < 15:
            warnings.append(f'{s.name}: only {shortest/(max_n*finest):.1f} cells per material wavelength on the least-resolved fine axis. Run a mesh convergence study (15+ recommended).')
        if s.enabled and r.mesh_type=='graded' and shortest/(r.background_index*finest)<r.mesh_ppw:
            warnings.append(f'{s.name}: fine mesh step is too large to reach {r.mesh_ppw:g} background cells per wavelength. Reduce the fine step to achieve that target.')
        width, offset = pulse_envelope_parameters(s)
        tail_width=(TAIL_OUTER if s.eliminate_discontinuities else TAIL_INNER)*width
        if s.enabled and s.pulse in ('gaussian','broadband') and r.steps*dt < offset + tail_width:
            warnings.append(f'{s.name}: simulation ends before the Gaussian pulse tail. Increase simulation time.')
        if s.enabled and s.pulse == 'sampled' and r.steps*dt < s.signal.time_s[-1]:
            warnings.append(f'{s.name}: simulation ends before the supplied source time table. Increase simulation time to include the complete signal.')
    if not any(s.enabled for s in p.sources):
        warnings.append('No enabled sources: the fields will remain zero. (device_s_parameters launches its own port modes and needs none.)')
    dispersive = [m for m in active_materials if m.oscillators]
    max_poles = max((len(m.oscillators) for m in dispersive), default=0)
    if dispersive:
        warnings.append('Dispersive materials use passive isotropic trapezoidal ADE. The epsilon field image stores epsilon-infinity; inspect wavelength-dependent n/k in Materials. Resolve skin depth and resonance with a mesh/time convergence study.')
    if r.material_sampling == 'cell' and any(m.model == 'drude' and any(s.enabled and s.material == m.name and s.kind != 'rectangle' for s in p.structures) for m in dispersive):
        warnings.append('Drude curved-interface accuracy is not established for legacy shared-cell staircase sampling. Compare physical Yee sampling and refine space/time before using quantitative results.')
    if any(r.boundaries.pair(i)[0].kind in ('periodic', 'bloch') for i in range(2 if r.dimension == '2d' else 3)):
        warnings.append('Periodic/Bloch cells repeat every structure and source. A point source represents an array of sources, not an isolated dipole.')
    if r.complex_fields:
        warnings.append('Bloch runs retain complex fields and traces. Display selection affects snapshots only; NPZ retains real and imaginary parts.')
    for raw in p.monitors:
        if not raw.enabled:
            continue
        m = p.resolved_monitor(raw)
        if m.spectrum.custom_frequencies_hz and m.spectrum.sampling != 'custom':
            warnings.append(f'{m.name}: custom_frequencies_hz is ignored because sampling is "{m.spectrum.sampling}". Set sampling="custom" to use it.')
        if m.spectrum.apodization in ('start', 'end', 'full'):
            warnings.append(f'{m.name}: apodized fields are not source-normalized power or absolute intensity.')
            if m.spectrum.apodization == 'start' and m.spectrum.apodization_center > r.steps*dt:
                warnings.append(f'{m.name}: start-apodization center is beyond the simulation end.')
    if r.material_sampling == 'yee' and r.interface_method == 'staircase':
        named = faces_on_nodes(p, limit=6)  # five names and whether there are more
        if named:
            warnings.append(f'{", ".join(named[:5])}{" and others" if len(named) > 5 else ""}: opposite faces lie on grid nodes. With '
                            'material_sampling="yee" the field samples on both faces count as inside, so the structure acts up to one cell thicker. '
                            'Move it by half a cell, or use material_sampling="cell" or interface_method="subpixel".')
    if r.mesh_type == 'graded':
        warnings.append('Graded rectilinear mesh coarsens background gaps and retains the fine timestep. Refinement boxes project across each coordinate axis. Check convergence against a uniform Yee mesh, especially near resonances and thin features.')
    interface_bytes=0
    if r.interface_method=='subpixel':
        real_bytes=8 if r.precision=='float64' else 4
        field_bytes=real_bytes*(2 if r.complex_fields else 1)
        interface_bytes=n*(3*8*(field_bytes+4)+24+3*field_bytes)
        warnings.append('Subpixel uses a bounded symmetric edge/face operator on lossless uniform-axis grids. The epsilon image shows only its reciprocal diagonal. Check face-quadrature and mesh convergence, especially at corners, overlaps and unresolved thin features.')
        if dispersive:
            from .subpixel_dispersive import estimated_bytes
            interface_bytes+=estimated_bytes(p)
            warnings.append('Node cells cut by a dispersive surface use the dispersive averaging tensor (D-driven normal and tangential laminate branches). Check mesh convergence near plasmon resonances.')
    from .injection import oneway_metadata
    oneway_planes = [oneway_metadata(s, r) for s in p.sources if s.enabled and s.injection == 'oneway' and s.kind != 'tfsf']
    if oneway_planes:
        warnings.append('One-way planes retain the eight-cell incident-line delay and discrete dispersion. Amplitude scales the incident-line drive. The opposite side contains scattered fields. Check incident PML layer convergence for very small reflections.')
    from .tfsf import tfsf_metadata
    boxes=[tfsf_metadata(s,r) for s in p.sources if s.enabled and s.kind=='tfsf']
    auxiliary_bytes=0
    for box in boxes:
        spans=[h-l+1 for l,h in zip(box['lower_node_indices'],box['upper_node_indices'])]
        # Conservative surface-map bound includes both index tables and real
        # weights. The live auxiliary line has linear, not time-surface memory.
        surface=24*sum(math.prod(spans[b] for b in range(3) if b!=a) for a in range(2 if r.dimension=='2d' else 3))
        real_bytes=8 if r.precision=='float64' else 4
        auxiliary_bytes+=surface*(16+real_bytes)+(10*box['incident_line_cells']+r.steps)*real_bytes
    if boxes:warnings.append('TFSF boxes use normal-incidence live Yee lines and a homogeneous background shell. Inside is total field, outside is scattered field. Amplitude scales the auxiliary soft drive. Check incident PML, mesh and time convergence before quantitative scattering.')
    # The fused real CUDA kernels (explicit backend="cuda") have the calibrated model; every
    # other resident path keeps the tensor-expression bound of the Torch and NumPy updates.
    from .cuda_kernels import resolve_cuda_kernel
    fused = r.backend == 'cuda' and not r.complex_fields and resolve_cuda_kernel(r) == 'fused'
    from .boundaries import absorber_faces, absorber_slabs
    faces = absorber_faces(p)
    volume_bytes = (fused_resident_bytes(r, stored, max_poles, faces) if fused else
                    stored*((400 if r.precision == 'float64' else 200)+(160 if r.precision == 'float64' else 80)*max_poles)*(2 if r.complex_fields else 1))
    # Every soft or one-way source term keeps its sampled waveform, one real per step, on the device.
    terms = sum(len(q.polarization_components)*(2 if q.injection == 'oneway' else 1)
                for q in map(p.resolved_source, p.sources) if q.enabled and q.kind != 'tfsf')
    source_bytes = r.steps*terms*(8 if r.precision == 'float64' else 4)
    host_bytes = resident_host_bytes(p, n, terms)
    absorber_bytes = 0
    if faces:
        # Three coefficients per pole sample with absorber loss, at most every sample of the slabs, and on the torch/NumPy
        # update the decay and gain of E and H there.
        absorber_bytes = (3 if fused else 7)*3*(8 if r.precision == 'float64' else 4)*sum(
            math.prod(len(range(n_)[b]) for n_, b in zip(r.shape, box)) for box in absorber_slabs(r, faces))
    host_extra = 0
    if r.backend != 'cuda':
        # On the CPU the estimate is host memory, and the tensor-expression bound covers the material and the
        # field copies. Add the plan maps and waveforms, the frames, and the part of the plane post-processing that the
        # three per-step accumulator temporaries of monitor_memory do not already cover (they are gone by then).
        planes = plane_sizes(p)
        host_extra = (r.steps*terms*HOST_WAVEFORM_BYTES+sum(n_*nc*HOST_PLANE_POINT_BYTES for n_, _, nc, _ in planes)
                      +structure_host_bytes(p)
                      +display_host_bytes(p))
        host_extra += sum(n_*nf*nc*max(0, HOST_PLANE_SAMPLE_BYTES-3*sample) for n_, nf, nc, sample in planes)
    snapshot = snapshot_frames(p)
    if snapshot['aliased']:
        warnings.append(f'Stored frames alias the carrier: {snapshot["frames_per_period"]:.1f} frames per optical period '
                        f'(period {snapshot["period_steps"]:.1f} steps, one frame every {snapshot["effective_interval"]} steps). '
                        f'The playback will look like backward motion; store a frame at least every {snapshot["period_steps"]/SNAPSHOT_FRAMES_PER_PERIOD:.0f} steps.')
    return {**mesh_summary(p), 'shape': r.shape, 'actual_size_um':r.actual_size, 'cells': n, 'dt_fs': dt*1e15, 'duration_fs': dt*r.steps*1e15,
            'estimated_memory_mb': round((volume_bytes+monitor_memory(p)+auxiliary_bytes+interface_bytes+source_bytes+host_extra+absorber_bytes)/2**20, 1),
            'memory_model': 'fused_cuda' if fused else 'tensor_expression',
            # Host memory the run needs when its fields live on a CUDA device (resident_host_bytes).
            'host_estimated_mb': round(host_bytes/2**20, 1),
            'warnings': warnings, 'oneway_planes':oneway_planes,'tfsf_boxes':boxes,'tfsf_auxiliary_estimated_bytes':auxiliary_bytes,
            'point_trace_estimated_bytes': point_trace_memory(p), 'source_waveform_estimated_bytes': source_bytes, 'snapshot': snapshot,
            **({'absorber_estimated_bytes': absorber_bytes} if absorber_bytes else {})}


def pulse_envelope_parameters(source):
    p = pulse_parameters(source)
    return p.sigma_s, p.offset_s


SNAPSHOT_FRAMES_PER_PERIOD = 4


def snapshot_frames(p: Project):
    """Stored frames per optical period of the shortest enabled source wavelength.

    The solver stores a frame every max(snapshot_interval, ceil(steps/100))
    steps, so at most 100 frames. Below four frames per period the stored
    frames alias the carrier and the playback looks like backward motion."""
    r = p.region
    interval = max(r.snapshot_interval, math.ceil(r.steps/100))
    wavelengths = [s.wavelength_start if s.time_definition in ('wavelength', 'frequency') else s.wavelength
                   for s in (p.resolved_source(x) for x in p.sources) if s.enabled]
    shortest = min(wavelengths) if wavelengths else None
    period = shortest*1e-6/C0/r.time_step if shortest else None
    per_period = period/interval if period else None
    return dict(interval=r.snapshot_interval, effective_interval=interval, frames=r.steps//interval,
                shortest_wavelength_um=shortest, period_steps=period, frames_per_period=per_period,
                aliased=bool(per_period is not None and per_period < SNAPSHOT_FRAMES_PER_PERIOD))


def run_signature(p: Project, steps):
    """Physical identity of a run for matched frequency-plane references.

    Execution placement (backend, kernels, execution mode) and display settings
    are excluded, so resident and streamed runs of one scene share a signature."""
    import hashlib
    r = p.region
    config = dict(region=r.model_dump(exclude={'backend','cuda_kernel','cuda_monitor_kernel','execution_mode','tiling','resident_cell_limit','field','slice_axis','slice_position','complex_display','snapshot_interval'}),
                  sources=[p.resolved_source(s).model_dump() for s in p.sources], steps=steps,
                  nodes=[a.tolist() for a in r.mesh_nodes])
    # Absorber faces follow the structures, so a device and its air reference can differ there.
    from .boundaries import absorber_faces
    faces = absorber_faces(p)
    if faces:
        config['absorber_faces'] = [list(face) for face in faces]
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


class _MonitorAccess:
    """Shared access to point traces and frequency-plane records."""

    @property
    def point_monitors(self):
        return [self.project.resolved_monitor(m) for m in self.project.monitors if m.enabled and m.kind=='point']

    @cached_property
    def spectra(self):
        # H is sampled after its half-step update, E after its full-step update.
        dt = self.times[1]-self.times[0] if len(self.times)>1 else 0
        return [point_spectrum((self.times + (dt/2 if m.component.startswith('H') else 0))[::m.time_downsample], self.signals[::m.time_downsample, k], m.spectrum)
                for k, m in enumerate(self.point_monitors)]

    def monitor_data(self, max_values=None):
        """Point-monitor traces (at most about 4000 samples) and spectra as JSON lists. With max_values, the nine
        series of all monitors together hold at most max_values values: a longer spectrum or trace is strided
        and carries its spectrum_stride or trace_stride."""
        output = []
        monitors = self.point_monitors
        dt = self.times[1]-self.times[0] if len(self.times)>1 else 1
        cap = None if max_values is None or not monitors else max(1, max_values//(9*len(monitors)))
        for k, m in enumerate(monitors):
            signal = self.signals[:, k]
            complex_signal = np.iscomplexobj(signal)
            spec = self.spectra[k]
            f, value = spec['frequency_hz'], spec['value']
            thinned = {}
            if cap is not None and len(f) > cap:
                thinned['spectrum_stride'] = -(-len(f)//cap)
                f, value = f[::thinned['spectrum_stride']], value[::thinned['spectrum_stride']]
            times = self.times + (dt/2 if m.component.startswith('H') else 0)
            stride = max(1, len(signal)//2000)
            if cap is not None and -(-len(signal)//stride) > cap:
                stride = thinned['trace_stride'] = -(-len(signal)//cap)
            output.append({'id': m.id, 'name': m.name, 'component': m.component,
                           'time_fs': (times[::stride]*1e15).tolist(), 'signal': signal[::stride].real.tolist(),
                           'signal_imag': signal[::stride].imag.tolist(), 'complex': complex_signal,
                           'window': apodization_window(times, m.spectrum)[::stride].tolist(),
                           'frequency_thz': (f*1e-12).tolist(), 'wavelength_um': (C0/f*1e6).tolist(),
                           'spectrum': abs(value).tolist(), 'spectrum_real': value.real.tolist(), 'spectrum_imag': value.imag.tolist(),
                           'spectrum_units': spec['units'], 'transform': spec['transform'], 'spectrum_settings': m.spectrum.model_dump(),
                           **thinned})
        return output

    def field_monitor(self, name_or_id):
        """Return full complex E/H arrays, physical coordinates and signed flux."""
        matches = [m for m in self.frequency_fields if name_or_id in (m['id'], m['name'])]
        if len(matches) != 1:
            raise ValueError('Expected one enabled frequency plane with this name or id.')
        return matches[0]

    def flux_data(self, max_values=None):
        """Signed flux per frequency of every plane; with max_values the three series of all planes hold at most
        max_values values, a longer one strided and carrying its flux_stride."""
        planes = [m for m in self.frequency_fields if m['flux'] is not None]
        cap = None if max_values is None or not planes else max(1, max_values//(3*len(planes)))
        output = []
        for m in planes:
            stride = -(-len(m['frequency_hz'])//cap) if cap is not None and len(m['frequency_hz']) > cap else 1
            f = m['frequency_hz'][::stride]
            output.append(dict(id=m['id'],name=m['name'],normal=m['normal_axis'],frequency_thz=(f*1e-12).tolist(),
                               wavelength_um=(C0/f*1e6).tolist(),flux=m['flux'][::stride].tolist(),units=m['flux_units'],
                               points=len(m['weights']),shape=m['shape'],settings=m['settings'],**({'flux_stride': stride} if stride > 1 else {})))
        return output


@dataclass
class MonitorResult(_MonitorAccess):
    """Point traces and frequency planes without frames or final volume fields.

    Use Simulation.run() without monitors_only to save a full NPZ or HDF5 result.
    """
    project: Project
    summary: dict
    signals: np.ndarray
    times: np.ndarray
    frequency_fields: list[dict] = field(default_factory=list)


@dataclass
class Result(_MonitorAccess):
    project: Project
    summary: dict
    frames: np.ndarray
    frame_steps: np.ndarray
    epsilon: np.ndarray
    signals: np.ndarray
    times: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    frequency_fields: list[dict] = field(default_factory=list)
    endpoint_fields: dict | None = None

    def save(self, path, format=None):
        """Write the NPZ layout, or with ``format='hdf5'`` (or a .h5/.hdf5 path)
        the chunked HDF5 layout of torchfdtd.result_store that ``open`` reads lazily."""
        from .result_store import storage_format, save_hdf5
        path = Path(path)
        if storage_format(path, format) == 'hdf5':
            save_hdf5(self, path)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        spectral_arrays = {}
        metadata = []
        for k, (m, spec) in enumerate(zip(self.point_monitors, self.spectra)):
            spectral_arrays[f'monitor_{k}_frequency_hz'] = spec['frequency_hz']
            spectral_arrays[f'monitor_{k}_spectrum'] = spec['value']
            metadata.append({'id': m.id, 'name': m.name, 'component': m.component,
                             'settings': m.spectrum.model_dump(), 'units': spec['units'], 'transform': spec['transform']})
        plane_metadata=[]
        for k,result in enumerate(self.frequency_fields):
            plane_metadata.append({key:v for key,v in result.items() if not isinstance(v,np.ndarray)})
            for key,v in result.items():
                if isinstance(v,np.ndarray):spectral_arrays[f'field_monitor_{k}_{key}']=v
        if self.endpoint_fields is not None:
            spectral_arrays.update({'endpoint_'+key:value for key,value in self.endpoint_fields.items()})
        np.savez_compressed(path, project=self.project.model_dump_json(), summary=json.dumps(self.summary),
                            field_monitors=json.dumps(plane_metadata),
                            **{f'mesh_{a}_um': nodes for a,nodes in zip('xyz',self.project.region.mesh_nodes)},
                            frames=self.frames, frame_steps=self.frame_steps, epsilon=self.epsilon,
                            signals=self.signals, times=self.times, E=self.electric, H=self.magnetic,
                            monitor_spectra=json.dumps(metadata), **spectral_arrays)

    @classmethod
    def open(cls, path):
        """Open a chunked HDF5 result for lazy reads (torchfdtd.result_store.ResultFile)."""
        from .result_store import ResultFile
        return ResultFile(path)

    @classmethod
    def load(cls, path):
        """Load our NPZ result without pickle or an installed CAD application;
        a .h5/.hdf5 path is read whole through ``open``."""
        from .result_store import storage_format
        if storage_format(path) == 'hdf5':
            with cls.open(path) as stored:
                return stored.load()
        with np.load(path, allow_pickle=False) as data:
            planes = json.loads(str(data['field_monitors'])) if 'field_monitors' in data else []
            for k, plane in enumerate(planes):
                prefix = f'field_monitor_{k}_'
                plane.update({key[len(prefix):]: data[key].copy() for key in data.files if key.startswith(prefix)})
            return cls(Project.model_validate_json(str(data['project'])), json.loads(str(data['summary'])),
                       *(data[key].copy() for key in ('frames', 'frame_steps', 'epsilon', 'signals', 'times', 'E', 'H')), planes,
                       {key:data['endpoint_'+key].copy() for key in ('E_upper','H_upper')} if 'endpoint_E_upper' in data else None)


def _checked_field_peak(e, h):
    """Final check even when periodic diagnostics are disabled or cancelled."""
    if isinstance(e, torch.Tensor):
        # Avoid a full-size absolute-value temporary on large domains.
        def peak(a):
            if a.is_complex():
                return torch.stack([v.abs().amax() for v in a.view(-1).split(1 << 20)]).amax()
            lo, hi = torch.aminmax(a)
            return torch.maximum(lo.abs(), hi.abs())
        electric, magnetic = torch.stack((peak(e), peak(h))).cpu().tolist()
    else:
        electric, magnetic = float(np.abs(e).max()), float(np.abs(h).max())
    if not (math.isfinite(electric) and math.isfinite(magnetic)):
        raise FloatingPointError('Non-finite fields detected.')
    return electric


def _operator_fit(operator, fit):
    """Resolve the optional calibration without importing Hodge on a Yee run."""
    if operator == 'yee':
        if fit is not None:
            raise ValueError('A Fit requires operator="corrected" or "hodge".')
        return None
    if operator not in ('corrected', 'hodge'):
        raise ValueError('operator must be "yee", "corrected" or "hodge".')
    from .hodge import Fit, GENERAL
    if fit is not None and not isinstance(fit, Fit):
        raise TypeError('fit must be a Fit.')
    return GENERAL if fit is None else fit


def _check_operator_inputs(operator, metric, poles):
    if metric is None and poles is None:
        return
    if operator != 'hodge':
        raise ValueError('Metric and Lorentz inputs require operator="hodge".')
    from .hodge import Metric, Lorentz
    if metric is not None and not isinstance(metric, Metric):
        raise TypeError('metric must be a Metric.')
    if poles is not None and not isinstance(poles, Lorentz):
        raise TypeError('poles must be a Lorentz.')


def _project_material(project, operator, fit, metric, poles, execution):
    """Choose one electric response before binding a grid or preparing any material maps."""
    from .tensor_project import uses_tensor
    _check_operator_inputs(operator, metric, poles)
    if operator == "hodge" or (operator == "corrected" and not fit.identity):
        if execution != "resident":
            raise ValueError("Nonlocal operators require resident execution.")
        from .hodge.resident import validate_project
        validate_project(project, fit, metric, poles)
        return "nonlocal"
    if uses_tensor(project):
        if execution != "resident":
            raise ValueError("Project node tensors require resident execution.")
        return "tensor"
    if execution == "streamed":
        if project.region.interface_method == "subpixel":
            raise ValueError("Streamed projects require staircase sampling. Subpixel interfaces require resident grids.")
        active = {s.material for s in project.structures if s.enabled}
        if any(m.name in active and m.oscillators for m in project.materials):
            raise ValueError("Streamed forward projects require nondispersive materials. Use resident execution for project ADE.")
    return project.region.interface_method


class Simulation:
    """Run native Yee/CPML operators on the fdtd CPU/CUDA grid backend.

    Coordinates, spans, wavelength and mesh use micrometres. E/H are the
    solver's reduced fields, not calibrated V/m or A/m. The default keeps
    the full fields resident. With execution="streamed", the banks live
    in host memory unless the region requests "streamed_disk", which
    requires a scratch directory. Explicit execution="tiled" runs the
    approximate overlapping tiles configured in region.tiling.
    devices, a number of CUDA devices or their indices, divides a resident
    run along x among several GPUs (docs/MULTI_GPU.md).
    """
    def __init__(self, project: Project, *, operator="yee", fit=None, metric=None, poles=None,
                 execution="resident", scratch=None, devices=None):
        if execution not in ("resident", "streamed", "tiled"):
            raise ValueError('execution must be "resident", "streamed" or "tiled".')
        self.project = Project.model_validate(project.model_dump())
        self.execution = execution
        region = self.project.region
        self._devices = self._device = None                   # the devices of a divided run, and the one that leads any run with `devices`
        if devices is not None:
            from .multi_gpu import check_project, device_list
            if execution != "resident" or operator != "yee" or metric is not None or poles is not None:
                raise ValueError('devices requires resident execution of the Yee operator.')
            found = device_list(devices)
            self._device = found[0]
            if len(found) > 1:
                check_project(self.project)
                self._devices = found
        if execution == "resident" or region.memory_mode == "budgeted":
            region.require_resident(several_steps=True, devices=len(self._devices or (0,)))
        disk = execution == "streamed" and region.execution_mode == "streamed_disk"
        if disk:
            if not isinstance(scratch, (str, PathLike)) or not str(scratch).strip():
                raise ValueError('Set scratch to a working directory for streamed_disk execution.')
            scratch = Path(scratch).expanduser().resolve()
            if scratch.exists() and not scratch.is_dir():
                raise ValueError("scratch must be a directory.")
        elif scratch is not None:
            raise ValueError('scratch applies only to execution="streamed" with region.execution_mode="streamed_disk".')
        self.scratch = scratch
        self.operator = operator
        self.fit = _operator_fit(operator, fit)
        self._material = _project_material(self.project, operator, self.fit, metric, poles, execution)
        self.metric, self.poles = metric, poles
        self._filtered = self._material == "nonlocal"
        # Keep construction metadata-only. In particular, do not build the
        # mesh or retain a second material map to notice pre-plan edits.
        self._selection = execution, scratch, operator, self.fit
        self._coefficients = id(metric), id(poles)
        self._initial_hash = self.project.content_hash()
        self._plan_snapshot = None

    def _check_project(self):
        from .plan import PlanInvalidated, check_snapshot
        if self._selection != (self.execution, self.scratch, self.operator, self.fit):
            raise PlanInvalidated("Simulation execution, scratch, operator or fit changed. Rebuild the simulation.")
        if self.execution == "streamed":
            disk = self.project.region.execution_mode == "streamed_disk"
            if disk != (self.scratch is not None):
                raise PlanInvalidated("Streamed storage changed. Rebuild the simulation with the intended scratch setting.")
        project = self.project
        if self._plan_snapshot is not None:
            try:
                check_snapshot(project, self._plan_snapshot, type(self).__name__)
            except (ValueError, OverflowError) as exc:
                # An invalid edited mesh can fail before its nodes can be
                # compared. Never continue with the old setup in that case.
                raise PlanInvalidated("Simulation project or mesh changed after planning. Rebuild the simulation.") from exc
        elif self._initial_hash != project.content_hash():
            # Before the first plan a valid edit can change the active
            # material or geometry-dependent mesh. Bind both from that edit.
            project = Project.model_validate(project.model_dump())
            if self._devices is not None:
                from .multi_gpu import check_project
                check_project(project)
            if self.execution == "resident" or project.region.memory_mode == "budgeted":
                project.region.require_resident(several_steps=True, devices=len(self._devices or (0,)))
        coefficients = id(self.metric), id(self.poles)
        if project is not self.project or self._coefficients != coefficients:
            self._material = _project_material(project, self.operator, self.fit, self.metric, self.poles,
                                               self.execution)
            self._filtered = self._material == "nonlocal"
            self._coefficients = coefficients
            self.project = project
            self._initial_hash = project.content_hash()

    def _bind_project(self):
        if self._plan_snapshot is None:
            from .plan import project_snapshot
            self._plan_snapshot = project_snapshot(self.project)

    @cached_property
    def _project_plan(self):
        from .plan import resolve_plan
        return resolve_plan(self.project, live_oneway=self._filtered)

    @property
    def plan(self):
        """Cache the resolved plan until the external tensor coefficients change."""
        self._check_project()
        self._bind_project()
        return self._resolved_plan()

    def _resolved_plan(self):
        if "plan" in self.__dict__:
            return self.__dict__["plan"]
        if not self._filtered:
            return self._project_plan
        from .hodge.resident import coefficient_revision, operator_plan
        key = self.operator, self.fit, coefficient_revision(self.metric, self.poles)
        cached = self.__dict__.get("_filtered_plan")
        if cached is None or cached[0] != key:
            resolved = operator_plan(self._project_plan, self.operator, self.fit, self.metric, self.poles)
            self._filtered_plan = key, resolved
        return self._filtered_plan[1]

    @plan.setter
    def plan(self, value):
        # Retain the assignment and deletion contract of the old cached_property.
        self._check_project()
        self._bind_project()
        self.__dict__["plan"] = value

    @plan.deleter
    def plan(self):
        for name in ("plan", "_filtered_plan", "_project_plan"):
            self.__dict__.pop(name, None)
        self._plan_snapshot = None

    @property
    def plan_hash(self):
        return self.plan.plan_hash

    def run(self, progress=None, cancel=None, cuda_graph=True, cuda_graph_steps=1, *, monitors_only=False, fused_ade=False,
            steps_per_launch='auto', checkpoint=None, checkpoint_interval=None, stop_after=None):
        """Return a Result, or a compact MonitorResult with monitors_only=True.

        The compact path skips display frames and final E/H copies. It supports
        resident Cartesian grids without tensor materials or endpoint storage.
        Fixed-step fused CUDA diagnostics can report failure at the end of a
        batch of checks. A field limit or decay shutoff keeps checks immediate.
        fused_ade=True opts into the experimental real CUDA material correction.
        steps_per_launch is the number of time steps one CUDA kernel launch advances: 'auto', or 1 to 4, in 2D to 8.
        The result is the same bit for bit. 'auto' takes several steps where the scene supports it and the
        run is long enough to repay compiling the kernel.
        checkpoint: a file, or a RunState in host memory, for the state of an unfinished resident run. It is written
        when the run is cancelled, every checkpoint_interval steps, and once stop_after seconds have passed since the
        call. After stop_after the run returns what it has recorded, with the termination reason 'paused'. The same
        call continues from the state, and the result is that of an uninterrupted run bit for bit.
        """
        from .cuda_multistep import validate_steps
        validate_steps(steps_per_launch)
        if stop_after is not None and not stop_after >= 0:
            raise ValueError('stop_after must be a number of seconds from 0 on.')
        deadline = None if stop_after is None else time.perf_counter()+stop_after
        if checkpoint is None and (checkpoint_interval is not None or stop_after is not None):
            raise ValueError('checkpoint_interval and stop_after require a checkpoint.')
        if checkpoint_interval is not None and (type(checkpoint_interval) is not int or checkpoint_interval < 1):
            raise ValueError('checkpoint_interval must be a positive number of steps.')
        if not isinstance(fused_ade, bool):
            raise TypeError('fused_ade must be a boolean.')
        if not isinstance(monitors_only, bool):
            raise TypeError('monitors_only must be a boolean.')
        self._check_project()
        if self.execution != "resident":
            if (monitors_only or fused_ade or cuda_graph is not True
                    or type(cuda_graph_steps) is not int or cuda_graph_steps != 1 or steps_per_launch not in ('auto', 1) or checkpoint is not None):
                raise ValueError("monitors_only, fused_ade, cuda_graph, cuda_graph_steps, steps_per_launch and checkpoint overrides require resident execution.")
            # Each tiled subproblem acquires ENGINE_LOCK for its own resident
            # solve. The composite job must never hold that lock.
            from .execution_modes import _forward_resources, _run_forward_job
            health = _forward_resources(self.project, self.execution)
            self._bind_project()
            result = _run_forward_job(self.project, self.execution, health, scratch=self.scratch,
                                      progress=progress, cancel=cancel)
            if progress is not None:
                self._check_project()
            return result
        if monitors_only:
            if progress is not None:
                raise ValueError('Frame progress callbacks require monitors_only=False.')
            if not any(m.enabled for m in self.project.monitors):
                raise ValueError('monitors_only requires an enabled point or field monitor.')
        with ENGINE_LOCK:
            self._bind_project()
            old_dtype = torch.get_default_dtype()
            try:
                with nullcontext() if self._device is None else torch.cuda.device(self._device):
                    result = self._run(progress, cancel, cuda_graph, cuda_graph_steps, monitors_only, fused_ade, steps_per_launch,
                                       checkpoint, checkpoint_interval, deadline)
                if progress is not None:
                    self._check_project()
                return result
            finally:
                fdtd.set_backend('numpy')
                fdtd.backend.float = np.float64
                torch.set_default_dtype(old_dtype)

    def _run(self, progress, cancel, cuda_graph, cuda_graph_steps, monitors_only, fused_ade, steps_per_launch,
             checkpoint=None, checkpoint_interval=None, deadline=None):
        if self._material == "tensor":
            if monitors_only or fused_ade or steps_per_launch not in ('auto', 1) or checkpoint is not None:
                raise ValueError('monitors_only, fused_ade, steps_per_launch and checkpoint do not support tensor materials.')
            from .tensor_native import run_tensor
            return run_tensor(self.project, progress, cancel)
        from .endpoint_native import uses_endpoint, run_endpoint
        if uses_endpoint(self.project.region) and not self._filtered:
            if monitors_only or fused_ade or steps_per_launch not in ('auto', 1) or checkpoint is not None:
                raise ValueError('monitors_only, fused_ade, steps_per_launch and checkpoint do not support endpoint storage.')
            return run_endpoint(self.project,progress,cancel)
        if self._filtered and checkpoint is not None:         # the plan hash does not cover its fit, metric and poles
            raise ValueError('checkpoint does not support nonlocal operators.')
        from .cuda_graph import CudaStepGraphs, observation_schedule, validate_graph_steps
        p, r = self.project, self.project.region
        use_cuda = r.backend == 'cuda' or (r.backend == 'auto' and torch.cuda.is_available())
        from .cuda_multistep import supported
        r.require_resident(several_steps=use_cuda and steps_per_launch != 1 and not fused_ade and not self._filtered and supported(p),
                           devices=len(self._devices or (0,)))
        validate_graph_steps(cuda_graph_steps, use_cuda and cuda_graph)
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable. Install a CUDA-enabled PyTorch build or choose CPU.')
        from .cuda_kernels import configure_cuda_kernel, resolve_bloch_kernel, resolve_cuda_kernel
        if self._devices is not None:
            if fused_ade or not use_cuda:
                raise ValueError('devices requires CUDA and does not support fused_ade.')
        bloch = use_cuda and r.complex_fields and not self._filtered
        cuda_kernel = resolve_bloch_kernel(p) if bloch else resolve_cuda_kernel(r)
        if use_cuda and r.complex_fields:
            if cuda_kernel == 'fused' and not bloch:
                raise ValueError('The fused CUDA kernels of nonlocal operators require real fields. Select cuda_kernel="torch" for Bloch fields.')
            if r.cuda_monitor_kernel == 'fused' and any(m.enabled and m.kind == 'field' for m in p.monitors):
                raise ValueError('Fused frequency monitors require real CUDA fields. Use cuda_monitor_kernel="auto" or "torch" for Bloch fields.')
        from .plan import resources_copy
        plan = self._resolved_plan()
        stats = resources_copy(plan)
        from .memory_profile import host_memory
        available = host_memory()['available_bytes']          # before a saved state is loaded, whose memory is free again when the results need theirs
        saved = None
        if checkpoint is not None:
            from .run_state import RunState
            from .streamed_restart import runtime_sources
            held = isinstance(checkpoint, RunState)
            if not held:
                Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
            saved = checkpoint if held else RunState.load(checkpoint) if Path(checkpoint).exists() else RunState()
            # What the plan hash leaves out although the state or the result depends on it.
            settings = dict(sources=runtime_sources(), plan_hash=plan.plan_hash, device='cuda' if use_cuda else 'cpu', cuda_kernel=cuda_kernel,
                            cuda_monitor_kernel=resolve_cuda_kernel(r, 'cuda_monitor_kernel'),
                            **r.model_dump(include={'precision', 'field', 'slice_axis', 'slice_position', 'complex_display', 'snapshot_interval', 'run_control'}),
                            monitors_only=monitors_only, fused_ade=fused_ade, steps_per_launch=steps_per_launch,
                            **({} if self._devices is None else {'devices': len(self._devices)}))
            if saved.data:
                saved.check(settings)
                steps_per_launch = saved.data['settings']['steps_per_launch']
        # Admission by the resident estimate: 75% of the free device memory and 80% of the
        # available host memory for the run's host arrays, or 80% of the available host memory
        # on the CPU, the margins of the Auto policy.
        host_required = stats.get('host_estimated_mb' if use_cuda else 'estimated_memory_mb')
        if use_cuda and self._devices is None:                # several devices: multi_gpu.admit
            from .cuda_memory import cuda_mem_info
            required = stats['estimated_memory_mb']*2**20
            if required > cuda_mem_info()[0]*.75:
                torch.cuda.empty_cache()                      # the arrays of earlier runs stay in Torch's cache and count as used
                if required > cuda_mem_info()[0]*.75:
                    raise ValueError('Insufficient free GPU memory. Increase mesh spacing or reduce the domain.')
        if available is not None and host_required is not None and host_required*2**20 > available*.8:
            raise ValueError('Insufficient available host memory. Increase mesh spacing or reduce the domain.')
        dtype = torch.float64 if r.precision == 'float64' else torch.float32
        fdtd.set_backend(f'torch.cuda.{r.precision}' if use_cuda else 'numpy')
        # Upstream 0.2.2 leaves a dtype class attribute behind on backend switches.
        fdtd.backend.float = dtype if use_cuda else (np.float64 if r.precision == 'float64' else np.float32)
        if not use_cuda:
            cpu_dtype = np.float64 if r.precision == 'float64' else np.float32
            class PrecisionNumpyBackend(NumpyBackend):
                @staticmethod
                def zeros(shape, dtype=None):
                    return np.zeros(shape, dtype=dtype or cpu_dtype)

                @staticmethod
                def ones(shape, dtype=None):
                    return np.ones(shape, dtype=dtype or cpu_dtype)
            fdtd.backend.__class__ = PrecisionNumpyBackend
        started = time.perf_counter()
        from .subpixel import configure_interfaces
        material=plan.material
        interface_plan=material.interface
        if interface_plan is not None:stats['subpixel']=interface_plan.metadata
        eps, counts, ownership = material.epsilon, material.counts, material.ownership
        if self._filtered:
            from .hodge.resident import validate_ade
            validate_ade(p, self.fit, ownership)
        from .injection import validate_oneway_materials
        validate_oneway_materials(p, eps, ownership)
        if interface_plan is not None and interface_plan.dispersive is not None:
            from .subpixel_dispersive import refuse_driven_writers
            refuse_driven_writers(interface_plan.dispersive, p, plan.source_terms, eps, ownership)
        for obj in p.structures:
            if obj.enabled and counts.get(obj.id) == 0:
                message='no Yee component centers intersect this object; subpixel integration may still include it. Check quadrature and mesh convergence.' if interface_plan is not None else 'no cells intersect this object. Refine mesh or reposition it.'
                stats['warnings'].append(f'{obj.name}: {message}')
        from .boundaries import absorber_faces
        faces = absorber_faces(p)
        if faces or r.pml_dispersion == 'absorber':
            stats['absorber_faces'] = ['xyz'[a]+('_max' if s else '_min') for a, s in faces]
        if self._devices is not None:
            from .multi_gpu import WholeGrid
            g = WholeGrid(r, faces, self._devices)
        else:
            g = YeeGrid(r, faces)
        if g.pmc_upper:
            from .boundaries import face_slices
            slices = face_slices(r.shape, g.pmc_blocks["E"])
            for dst, loc, (comp, _, _) in zip(g.face_inverse_permittivity, slices, g.pmc_blocks["E"]):
                dst[:] = g._coefficient(1 / eps[loc + (comp,)])
            eps = eps[tuple(slice(n) for n in r.shape)]
        if self._devices is not None:
            pass                                              # every slab takes its part in prepare_slabs
        elif use_cuda:
            for start in range(0, len(eps), 64):              # in parts: their double precision takes twice the memory of the array
                part = eps[start:start+64]
                g.inverse_permittivity[start:start+64] = torch.tensor(part if eps.ndim == 4 else part[..., None], device='cuda').reciprocal_()
        else:
            g.inverse_permittivity[:] = 1/(eps if eps.ndim == 4 else eps[..., None])
        configure_materials(g, p, ownership)
        plan.verify_grid(g)
        configure_interfaces(g,interface_plan)
        if fused_ade:
            if not use_cuda or cuda_kernel != 'fused' or r.complex_fields:
                raise ValueError('fused_ade requires the real fused CUDA kernel.')
            stats['fused_ade'] = True
        if self._filtered:
            from .hodge.resident import Constitutive
            g.constitutive = Constitutive(g, self.fit, self.metric, self.poles, fused=cuda_kernel == 'fused')
            if use_cuda:
                # The fused tile selects its CPML bank from the same counter
                # used by the sources and monitors, even inside CUDA graphs.
                g.step_counter = torch.zeros(1, device=g.E.device, dtype=torch.long)
        if r.resident_refusal() is None and self._devices is None:   # else the grid is too large for them, see prepare_run
            configure_cuda_kernel(g, cuda_kernel, fused_ade=fused_ade)
        from .tfsf import prepare_tfsf,TfsfInjection
        prepare_tfsf(g,p,eps,ownership)
        from .run_control import StateDiagnostics, DecayDecision, source_end_time
        control = r.run_control
        source_end = source_end_time(p, live_oneway=self._filtered)
        decision = DecayDecision(control, source_end, g.time_step)
        if control.auto_shutoff and not math.isfinite(source_end):
            stats['warnings'].append('Automatic decay shutoff is inactive while a continuous source is enabled.')
        def field_location(name, loc):
            family, comp = name[0], 'xyz'.index(name[1].lower())
            if g.pmc_upper and any(i == n for i, n in zip(loc, r.shape)):
                from .boundaries import face_index
                block, index = face_index(g.pmc_blocks, r.shape, family, comp, loc)
                return g.faces[family][block].reshape(-1), index
            return (g.E if family == "E" else g.H), loc + (comp,)

        sources = {'E': [], 'H': []}
        for field, loc, values, profile in plan.source_terms:
            if isinstance(profile, np.ndarray):
                profile = torch.tensor(profile, device='cuda', dtype=g.E.dtype) if use_cuda else profile.astype(g.E.dtype)
            values = torch.tensor(values, device='cuda', dtype=dtype) if use_cuda else values.astype(g.E.real.dtype)
            sources[field[0]].append((values, *field_location(field, loc), profile))
        points = [(m.component, index_at(m.center, r, m.component)) for m in p.monitors if m.enabled and m.kind=='point']
        monitors = [field_location(*point) for point in points]
        frequency_monitors=[FrequencyPlane(g,p.resolved_monitor(m)) for m in p.monitors if m.enabled and m.kind=='field']
        plan.verify_planes(frequency_monitors)
        if use_cuda:
            counter = g.step_counter if self._filtered else torch.zeros(1, device='cuda', dtype=torch.long)
            traces = torch.zeros((r.steps, len(monitors)), device='cuda', dtype=g.E.dtype)
        else:
            counter = np.zeros(1, dtype=np.int64)
            traces = np.zeros((r.steps, len(monitors)), dtype=g.E.dtype)

        tfsf=TfsfInjection([g],counter,fused=use_cuda and cuda_kernel=='fused')

        def inject(family):
            for values, field, loc, profile in sources[family]:
                value = values.index_select(0, counter)[0] if use_cuda else values[counter[0]]
                field[loc] += value if profile is None else value*profile
            tfsf.inject(family)

        def step(index=None):
            g.update_E()
            inject('E')
            for advance in g.after_source_ade:
                advance(g.E)
            g.update_H()
            inject('H')
            frequency_updates.update(counter, index)
            if monitors:
                values = [field[loc] for field, loc in monitors]
                if use_cuda:
                    traces.index_copy_(0, counter, torch.stack(values).reshape(1, -1))
                else:
                    traces[counter[0]] = values
            counter.add_(1) if use_cuda else np.add(counter, 1, out=counter)

        # Completed steps at which the host reads the state of a run.
        interval = max(r.snapshot_interval, math.ceil(r.steps/100))
        barriers = set() if monitors_only else set(range(interval, r.steps+1, interval))
        if control.auto_shutoff or control.divergence_check:
            barriers.update(range(control.check_interval, r.steps+1, control.check_interval))
        if checkpoint_interval:
            barriers.update(range(checkpoint_interval, r.steps, checkpoint_interval))
        multistep = None
        if self._devices is not None:
            from .multi_gpu import prepare_slabs
            multistep = prepare_slabs(g, eps, steps_per_launch, r.steps, sources, points, frequency_monitors, traces,
                                      barriers=barriers, graph=cuda_graph, soft=monitors_only and not control.auto_shutoff)
        elif use_cuda or steps_per_launch not in ('auto', 1):
            from .cuda_multistep import prepare_run
            multistep = prepare_run(g, steps_per_launch, r.steps, sources, points, frequency_monitors, counter, traces,
                                    barriers=barriers, graph=cuda_graph, soft=monitors_only and not control.auto_shutoff)
        frequency_updates = FrequencyUpdates(frequency_monitors if multistep is None else ())
        diagnostics = None
        if control.auto_shutoff or control.divergence_check:
            if self._devices is not None:
                from .multi_gpu import SlabDiagnostics
                diagnostics = SlabDiagnostics(multistep)
            else:
                diagnostics = StateDiagnostics(g, stepper=multistep)
        graph = None
        setup_warnings = []
        if use_cuda and cuda_graph and multistep is None:
            # Capture a complete native Yee + CPML step, including tensor-time
            # sources and monitor recording. Coefficients stay fixed on device.
            states = [g.E, g.H, counter, traces]
            states += g.memory_states
            graph = CudaStepGraphs(step, states, r.steps, cuda_graph_steps)
        axis = 'xyz'.index(r.slice_axis)
        plane_index = index_at(tuple(r.slice_position if i == axis else 0 for i in range(3)), r, r.field)[axis]
        if g.pmc_upper:
            plane_index = min(plane_index, r.shape[axis] - 1)
        component = 'xyz'.index(r.field[1].lower())
        display_indices = None
        if not monitors_only and r.mesh_type != 'uniform':
            display_indices = []
            for i, coords in enumerate(field_axes(r,r.field)):
                if i == axis: continue
                count = min(256, r.base_shape[i])
                pixels = (np.arange(count)+.5)*r.actual_size[i]/count-r.actual_size[i]/2
                nearest = np.abs(coords[:r.shape[i],None]-pixels).argmin(axis=0)
                display_indices.append(torch.as_tensor(nearest,device='cuda') if use_cuda else nearest)
        def host(a):
            return a.detach().cpu().numpy() if use_cuda else np.asarray(a).copy()
        def plane(a):
            sl = [slice(None)]*3
            sl[axis] = plane_index
            return thinned(a[tuple(sl)])
        def thinned(data):
            if display_indices is not None:
                indices = display_indices if isinstance(data,torch.Tensor) else [v.cpu().numpy() if isinstance(v,torch.Tensor) else v for v in display_indices]
                return data[indices[0][:,None],indices[1][None,:]]
            return data[::max(1, math.ceil(data.shape[0]/256)), ::max(1, math.ceil(data.shape[1]/256))]
        if not monitors_only:
            eps_plane = np.array(plane(eps[...,component] if eps.ndim == 4 else eps))
        frames, frame_steps, device_frames = [], [], []
        def keep_frames(last=r.steps):
            """Check and store the frames up to step `last` that are still on the device."""
            ready = [item for item in device_frames if item[0] <= last]
            if not ready:
                return
            del device_frames[:len(ready)]
            fields = [field for _, field in ready]
            for (step, _), field in zip(ready, host(torch.stack(fields)) if use_cuda else map(host, fields)):
                if not np.isfinite(field).all():
                    raise FloatingPointError('Fields diverged. Check mesh, sources and precision.')
                frames.append({'real': np.real, 'imag': np.imag, 'magnitude': np.abs, 'phase': np.angle}[r.complex_display](field))
                frame_steps.append(step)
        completed, earlier_seconds = 0, 0.
        def arrays():
            return multistep.arrays() if multistep is not None else [g.E, g.H, *g.memory_states]
        if saved is not None and saved.data:
            data = saved.data
            saved.restore(arrays())
            completed, earlier_seconds = data['steps'], data['seconds']
            counter[...] = completed
            traces[:completed] = data['traces'] if use_cuda else data['traces'].numpy()
            decision.__dict__.update(data['decision'], history=list(data['decision']['history']))
            frames, frame_steps = [frame.numpy() for frame in data['frames']], list(data['frame_steps'])
            if multistep is not None:
                multistep.resume(completed)
            if not held:
                saved.data = None
        resumed = completed
        def save():
            if deferred is not None:
                deferred.flush()
            keep_frames()
            saved.capture(arrays(), dict(settings, steps_per_launch=multistep.T if multistep is not None else 1), steps=completed,
                          seconds=time.perf_counter()-compute_start, traces=torch.as_tensor(host(traces[:completed])),
                          decision=dict(peak=decision.peak, frozen_peak=decision.frozen_peak, below=decision.below, history=list(decision.history)),
                          frames=[torch.as_tensor(frame) for frame in frames], frame_steps=list(frame_steps))
            if not held:
                saved.save(checkpoint)
                saved.data = None
        if use_cuda:
            torch.cuda.synchronize()
        setup_seconds = time.perf_counter()-started
        frames_read = time.perf_counter()
        compute_start = frames_read-earlier_seconds
        checks, saves = completed//control.check_interval, completed//(checkpoint_interval or 1)
        queued = []
        termination_reason = 'max_steps'
        diagnostic_seconds = 0.
        deferred = None
        # Without a reader during the run, checks and frames are read back in batches instead of stopping the device.
        # Runs that return fields read them at least every second, so that a diverged run ends early.
        if (progress is None and diagnostics is not None and diagnostics.cuda is not None
                and not control.auto_shutoff and control.field_limit is None and cancel is None):
            from .cuda_diagnostics import DeferredChecks
            deferred = DeferredChecks(diagnostics.cuda, decision, math.ceil(r.steps/control.check_interval),
                                      math.inf if monitors_only else 1.)
        width = graph.width if graph is not None else 1
        graph_replays = 0
        schedule = observation_schedule(r.steps, width, barriers, completed) if multistep is None else multistep.schedule(r.steps, barriers, completed)
        with torch.no_grad():
            for target, advance in schedule:
                if cancel is not None and cancel.is_set():
                    termination_reason = 'cancelled'
                    break
                if multistep is not None:
                    multistep.advance(advance)
                elif graph is not None:
                    graph.replay(advance)
                    graph_replays += 1
                else:
                    step(completed)
                completed = target
                stop = False
                if diagnostics is not None and (completed//control.check_interval > checks or completed == r.steps):
                    checks = completed//control.check_interval
                    diagnostic_start = time.perf_counter()
                    try:
                        if deferred is None:
                            stop = decision.update(completed, *diagnostics.measure())
                        else:
                            deferred.record(completed, final=completed == r.steps)
                    except FloatingPointError as exc:
                        keep_frames(getattr(exc, 'step', completed)-1)
                        if deferred is not None:
                            raise
                        raise FloatingPointError(f'{exc} (diagnostic step {completed})') from exc
                    diagnostic_seconds += time.perf_counter()-diagnostic_start
                if stop:
                    termination_reason = 'decayed'
                if not monitors_only and (completed % interval == 0 or completed == r.steps or stop):
                    field = (plane((g.E if r.field[0] == 'E' else g.H)[..., component]) if multistep is None
                             else thinned(multistep.plane(r.field[0], component, axis, plane_index)))
                    device_frames.append((completed, field.clone() if use_cuda else field))
                    if (progress or not use_cuda or time.perf_counter()-frames_read > 1.
                            or len(device_frames)*field.numel()*field.element_size() > 2**24):
                        if deferred is not None:
                            try:
                                deferred.flush()              # first: a failed check names its step, a frame does not
                            except FloatingPointError as exc:
                                keep_frames(exc.step-1)
                                raise
                        keep_frames()
                        frames_read = time.perf_counter()
                    if progress:
                        progress({'step': completed, 'total': r.steps, 'frame': frames[-1].tolist(),
                                  'elapsed': time.perf_counter()-compute_start,
                                  'termination_reason': termination_reason if stop else None,
                                  'diagnostics': decision.history[-1] if decision.history else None})
                if stop:
                    break
                if completed < r.steps:
                    if deadline is not None and time.perf_counter() >= deadline:
                        termination_reason = 'paused'
                        break
                    if checkpoint_interval and completed//checkpoint_interval > saves:
                        saves = completed//checkpoint_interval
                        save()
                if use_cuda and (completed in barriers or deadline is not None):
                    # The device is at most two observations behind the host, whose clock decides when to read them.
                    queued.append(torch.cuda.current_stream().record_event())
                    if len(queued) > 2:
                        queued.pop(0).synchronize()
            if saved is not None and termination_reason in ('cancelled', 'paused') and completed > resumed:
                save()
            keep_frames()
            if multistep is not None:
                multistep.finish()
                width, graph_replays = multistep.width if cuda_graph else 1, multistep.replays
        if use_cuda:
            torch.cuda.synchronize()
        seconds = time.perf_counter()-compute_start
        if resumed:
            stats['resumed_from'] = resumed
        if monitors_only:
            stats['monitors_only'] = True
            stats['warnings'] = [w for w in stats['warnings'] if not w.startswith('Stored frames alias')]
            stats['snapshot'] = dict(stats['snapshot'], frames=0, aliased=False)
            stats['diagnostic_readbacks'] = (deferred.readbacks if deferred is not None
                                             else len(decision.history) if use_cuda else 0)
            peak = _checked_field_peak(g.E, g.H) if self._devices is None else multistep.peak()
        else:
            on_device = use_cuda and not r.complex_fields
            if on_device:
                peak = _checked_field_peak(g.E, g.H) if self._devices is None else multistep.peak()
            e, h = (host(g.E), host(g.H)) if self._devices is None else multistep.fields()
            if not on_device:
                if not np.isfinite(e).all() or not np.isfinite(h).all():
                    raise FloatingPointError('Non-finite fields detected.')
                peak = float(np.max(np.abs(e)))
        stats.update(plan_hash=plan.plan_hash, backend='cuda' if use_cuda else 'cpu', precision=r.precision,
                     gpu=torch.cuda.get_device_name() if use_cuda else None,
                     cuda_graph=graph is not None or multistep is not None and cuda_graph,
                     cuda_graph_steps=width, cuda_graph_replays=graph_replays,
                     steps_per_launch=multistep.T if multistep is not None else 1,
                     cuda_kernel=cuda_kernel if use_cuda else None,
                     cuda_monitor_kernel=('fused' if multistep is not None and r.complex_fields else resolve_cuda_kernel(r, 'cuda_monitor_kernel')) if use_cuda else None,
                     steps=completed, requested_steps=r.steps, cancelled=termination_reason=='cancelled',
                     termination_reason=termination_reason, auto_shutoff=termination_reason=='decayed',
                      diagnostics=decision.history, diagnostic_seconds=diagnostic_seconds,
                      diagnostic_backend=diagnostics.backend if diagnostics is not None else None,
                     source_end_s=source_end if math.isfinite(source_end) else None,
                     seconds=seconds, setup_seconds=setup_seconds,
                     mcells_per_second=math.prod(r.shape)*completed/max(seconds, 1e-9)/1e6,
                     field_peak=peak, slice_index=plane_index,
                     slice_position=float(field_axes(r,r.field)[axis][plane_index]) if r.material_sampling=='yee' else (0 if r.dimension=='2d' else (plane_index+.5)*r.mesh-r.actual_size[axis]/2),
                     complex_fields=r.complex_fields, complex_display=r.complex_display,
                     material_update='trapezoidal ADE' if g.material_states else 'nondispersive',
                     dispersive_samples=sum(state.P.numel() if use_cuda else state.P.size for state in g.material_states),
                     material_sampling=r.material_sampling,
                     epsilon_definition=interface_plan.metadata['epsilon_image'] if interface_plan is not None else 'instantaneous relative permittivity (epsilon-infinity for dispersive cells)',
                     boundaries=r.boundaries.model_dump(), bloch_phase=r.bloch_phase,
                     units='geometry: um; time: s; E/H: reduced fields; Bloch phase: rad', engine='TorchFDTD Yee/CPML on fdtd grid')
        if self._devices is not None:
            stats['devices'] = [device.index for device in self._devices]
        if self._filtered:
            stats["engine"] = f"TorchFDTD resident {self.operator}/CPML"
            stats["operator_kernel"] = g.constitutive.kernel
            stats["operator_cpml_extra_bytes"] = g.constitutive.cpml_extra_bytes
            if self.metric is not None:
                stats["epsilon_definition"] = "Project background only. The external metric supplies the electric update."
            if self.poles is not None:
                stats["material_update"] = "lossless staggered Lorentz"
        frequency_results = [m.result(reduce_flux=monitors_only) for m in frequency_monitors]
        if frequency_results:
            signature=run_signature(p,completed)
            if self._filtered:
                from .plan import _digest
                signature = _digest((signature, self.operator, stats["fit"]))
            for m in frequency_results:m['run_signature']=signature
        if monitors_only:
            return MonitorResult(p, stats, host(traces[:completed]),
                                 np.arange(1, completed+1)*g.time_step, frequency_results)
        endpoints = None
        if g.pmc_upper or g.pmc_lower:
            endpoints = {f + "_upper": (np.concatenate([host(a).ravel() for a in blocks])
                                         if blocks else np.empty(0, dtype=e.dtype))
                         for f, blocks in g.faces.items()}
            if not all(np.isfinite(a).all() for a in endpoints.values()):
                raise FloatingPointError("Non-finite PMC endpoint fields detected.")
            stats["endpoint_view"] = "Volume fields and plots crop upper faces. endpoint_fields retains them."
            stats["endpoint_blocks"] = g.pmc_blocks
        return Result(p, stats, np.array(frames), np.array(frame_steps), eps_plane,
                      host(traces[:completed]), np.arange(1,completed+1)*g.time_step, e,h,frequency_results, endpoints)
