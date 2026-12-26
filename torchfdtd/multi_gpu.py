"""One run on several CUDA devices of this process, by the kernels that take several time steps per launch.

The grid is cut along x into one slab per device. A slab also holds ghost planes of its neighbours, one more on each side
than a launch takes steps. A launch computes them too, but every step spoils one more plane from the cut inwards, as in the
tiles of a single device. After the launch the slabs exchange the planes next to the cuts: E, H and the CPML memory of the
other two axes. Every value that is kept comes from the expressions of the single-device kernels in the same order, so
fields, point traces and plane spectra are the same bit for bit. The diagnostics add the sums of the slabs and agree to
rounding, as do runs with a Bloch phase along x.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import itertools
import math
from types import SimpleNamespace

import numpy as np
import torch

from .boundaries import BoundaryDescription, _slice, absorber_faces
from .cuda_diagnostics import CudaStateDiagnostics
from .cuda_multistep import (ALL, FLAT_STEPS, MAX_STEPS, POLARIZATIONS, MultistepRun, PlaneSpectra, Unsupported, _best_steps, _check_support,
                             _select_pass, _shorten, material_codes)

_blocks = {}                       # planes per block chosen by trial passes and their seconds per step, by slab, steps per launch and tiles


def device_list(devices):
    """The torch devices of `devices`: a number of devices or their indices."""
    if type(devices) is int:
        devices = range(devices)
    devices = tuple(devices)
    if not devices or any(type(d) is not int or d < 0 for d in devices):
        raise ValueError('devices must be a positive number of CUDA devices or a sequence of their indices.')
    if max(devices) >= torch.cuda.device_count():
        raise ValueError(f'devices asks for CUDA device {max(devices)}, and {torch.cuda.device_count()} are visible.')
    return tuple(torch.device('cuda', d) for d in devices)


def check_project(project):
    """Refuse what the kernels of several steps, and with them several devices, do not support, before anything is allocated."""
    from .endpoint_native import uses_endpoint
    from .tensor_project import uses_tensor
    r, used = project.region, {s.material for s in project.structures if s.enabled}
    for reason, found in (('the CPU backend', r.backend == 'cpu'),
                          ('tensor materials', uses_tensor(project)),
                          ('PMC and symmetric faces', uses_endpoint(r)),
                          ('dispersive materials', any(m.oscillators for m in project.materials if m.name in used)),
                          ('subpixel interfaces', r.interface_method != 'staircase'),
                          ('TFSF sources', any(s.enabled and s.kind == 'tfsf' for s in project.sources)),
                          ('cuda_kernel="torch"', r.cuda_kernel == 'torch'),
                          ('cuda_monitor_kernel="torch"', r.cuda_monitor_kernel == 'torch' and any(m.enabled and m.kind == 'field' for m in project.monitors)),
                          ('absorber faces on more than one axis', len({axis for axis, _ in absorber_faces(project)}) > 1)):
        if found:
            raise ValueError(f'A run on several devices does not support {reason}. Leave out devices to run on one.')


class Slab:
    """Planes begin .. end-1 of the grid on one device, held with `low` and `high` ghost planes from plane `start` on."""

    def __init__(self, device, begin, end, low, high, nx, ring):
        self.device, self.begin, self.end, self.low, self.high, self.nx, self.ring = device, begin, end, low, high, nx, ring
        self.start, self.planes = begin-low, low+end-begin+high
        self.kept = slice(low, low+end-begin)
        self.places = np.arange(self.start, self.start+self.planes) % nx                  # the plane of the grid that each one holds

    def local(self, first, end):
        """[(first, end, period)] of the held planes among first .. end-1 of the grid. Ghosts beyond a seam lie in period -1 or 1."""
        parts = []
        for period in (-1, 0, 1) if self.ring else (0,):
            a, b = (max(0, min(self.planes, edge+period*self.nx-self.start)) for edge in (first, end))
            if a < b:
                parts.append((a, b, period))
        return parts


def cut(region, devices, steps):
    """The slabs of a region for launches of up to `steps` steps."""
    nx, count, ghosts = region.shape[0], len(devices), steps+1
    ring = region.boundaries.pair(0)[0].kind in ('periodic', 'bloch')
    out = []
    for k, device in enumerate(devices):
        begin, end = nx*k//count, nx*(k+1)//count
        # The ghosts of a neighbour must not reach into the layers of a face.
        least = ghosts+sum(region.pml_layers(0, side)+1 for side in (0, 1) if k == (count-1)*side and not ring)
        if end-begin < least or ring and end-begin+2*ghosts > nx:
            raise Unsupported(f'an x axis of {nx} cells on {count} devices: the slab of device {k} would keep {end-begin} planes, '
                              f'and {steps} steps per launch need {max(least, 2*ghosts) if ring else least}')
        out.append(Slab(device, begin, end, ghosts*(ring or k > 0), ghosts*(ring or k < count-1), nx, ring))
    return out


class WholeGrid(BoundaryDescription):
    """The grid of the run without arrays: its boundaries, and E and H that only tell shape, precision and first device."""
    is_torch, constitutive = True, None

    def __init__(self, region, faces, devices):
        super().__init__(region, faces)
        self.region, self.time_step, self.devices = region, region.time_step, devices
        self.memory_states, self.faces, self.inverse_permittivity = [], {'E': [], 'H': []}, None
        kind = {(False, False): torch.float32, (True, False): torch.float64, (False, True): torch.complex64,
                (True, True): torch.complex128}[region.precision == 'float64', region.complex_fields]
        self.E = self.H = torch.zeros(1, device=devices[0], dtype=kind).expand(*region.shape, 3)


class _SlabRegion:
    """The region of a slab: its own shape and mesh, and everything else of the whole one."""

    def __init__(self, region, slab):
        self._region = region
        widths = np.diff(region.mesh_nodes[0])[slab.places]
        self.mesh_nodes = (np.concatenate([[0.], np.cumsum(widths)]) if region.mesh_type != 'uniform' or region.mesh_steps is not None
                           else np.arange(slab.planes+1)*region.reference_step, *region.mesh_nodes[1:])
        self.shape = slab.planes, *region.shape[1:]

    def __getattr__(self, name):
        return getattr(self._region, name)


class SlabGrid:
    """What YeePass, MultistepRun and StateDiagnostics read of a grid, for one slab. The cuts are ends without a boundary."""
    is_torch, constitutive, subpixel = True, None, None

    def __init__(self, whole, slab):
        region = whole.region
        ends = {side for side, found in enumerate((slab.begin == 0, slab.end == slab.nx)) if found and not slab.ring}
        self.region, self.owned = _SlabRegion(region, slab), (slab.kept.start, slab.kept.stop)
        self.E = self.H = torch.zeros(1, device=slab.device, dtype=whole.E.dtype).expand(*self.region.shape, 3)
        self.courant_number, self.time_step = whole.courant_number, whole.time_step
        self.inverse_permeability = torch.ones(1, device=slab.device, dtype=self.E.real.dtype)
        self.material_states, self.incident_states, self.pmc_upper = [], [], {}
        self.wrap = {axis: phase for axis, phase in whole.wrap.items() if axis}
        self.pec_upper = {axis: value for axis, value in whole.pec_upper.items() if axis or 1 in ends}
        self.pmc_lower = {axis: value for axis, value in whole.pmc_lower.items() if axis or 0 in ends}
        self.cpml = {}
        for key, segments in whole.cpml.items():
            self.cpml[key] = [dict(segment, slice=_slice(0, slice(segment['slice'][0].start-slab.start, segment['slice'][0].stop-slab.start)) if key[1] == 0 else segment['slice'])
                              for segment in segments if key[1] or segment['side'] in ends]
        self.metric = {}
        for (forward, axis), (values, wall) in whole.metric.items():
            if axis == 0:                                     # the differences of all planes, those at the seam or wall at their place
                row = np.concatenate([values.ravel(), [wall]] if forward else [[wall], values.ravel()])[slab.places]
                values, wall = (row[:-1], row[-1]) if forward else (row[1:], row[0])
                values = values.reshape(-1, 1, 1)
            self.metric[forward, axis] = self._coefficient(values), float(wall)
        self.absorber_faces = tuple(face for face in getattr(whole, 'absorber_faces', ()) if face[0] or face[1] in ends)
        self.absorber = whole.absorber and {axis: tuple(v[slab.places] if axis == 0 else v for v in pair) for axis, pair in whole.absorber.items()}

    def _coefficient(self, array):
        return torch.as_tensor(np.asarray(array), device=self.E.device, dtype=self.E.real.dtype)

    def absorber_axes(self):
        return {axis: tuple(self._coefficient(v) for v in pair) for axis, pair in self.absorber.items()}

    def allocate(self, epsilon, slab, fields=True):
        """Zero fields and the inverse permittivity of the held planes. epsilon: of the whole grid, an array or tensor."""
        if fields:
            self.E, self.H = (torch.zeros(self.E.shape, device=slab.device, dtype=self.E.dtype) for _ in range(2))
        self.inverse_permittivity = torch.empty(self.E.shape, device=slab.device, dtype=self.E.real.dtype)
        for start in range(0, slab.planes, 64):               # in parts: a host array has double precision
            places = slab.places[start:start+64]
            part = torch.as_tensor(epsilon[places] if isinstance(epsilon, np.ndarray) else epsilon[torch.as_tensor(places, device=epsilon.device)], device=slab.device)
            self.inverse_permittivity[start:start+64] = (part if part.ndim == 4 else part[..., None]).reciprocal()


def _local_sources(slab, terms, region, dtype):
    """The part of the source terms (component, box, values, weight with complex fields) on the held planes, ghosts included."""
    out = []
    for component, ((first, end), *box), values, *weight in terms:
        for a, b, period in slab.local(first, end):
            part = component, ((a, b), *box), values.to(slab.device)
            if weight:                                        # the ghosts beyond a Bloch seam carry its phase
                w, at = weight[0], a+slab.start-period*slab.nx-first
                w = torch.ones(1, 1, 1, dtype=torch.complex128) if w is None else w
                w = (w[at:at+b-a] if len(w) > 1 else w).to(slab.device)
                part += ((w*np.exp(1j*region.bloch_phase[0]*period) if period else w).to(dtype),)
            out.append(part)
    return out


def split_points(maps, slabs, shape):
    """The slab that samples each point of a plane. maps: [(index [corner, point], weight)] of its components.

    The corners of a point span three planes at most. Its slab keeps the one before the last, or the last at a wall."""
    nx, area = shape[0], 3*shape[1]*shape[2]
    low, high, turned = [], [], []
    for index, _ in maps:
        x = index//area
        low.append(x.amin(dim=0))
        high.append(x.amax(dim=0))
        turned.append(torch.where(x < nx//2, x, -1).amax(dim=0))
    low, high, turned = torch.stack(low).amin(dim=0), torch.stack(high).amax(dim=0), torch.stack(turned).amax(dim=0)
    if slabs[0].ring:                                         # a point at the seam has corners at both ends of the axis
        high = torch.where(high-low > nx//2, turned+nx, high)
    x = (high-1) % nx if slabs[0].ring else (high-1).clamp_min(0)
    return [torch.nonzero((x >= slab.begin) & (x < slab.end))[:, 0] for slab in slabs]


def local_map(slab, index, weight, region):
    """An interpolation map in the cells of a slab."""
    area = 3*region.shape[1]*region.shape[2]
    x = index//area
    held = (x-slab.start) % slab.nx if slab.ring else x-slab.start
    if weight.is_complex() and region.bloch_phase[0]:
        period = (held+slab.start-x)//slab.nx
        weight = (weight*torch.exp(-1j*region.bloch_phase[0]*period.to(torch.float64))).to(weight.dtype)
    return (index+(held-x)*area).to(slab.device), weight.to(slab.device)


def _local_plane(plane, points, slab, grid):
    """The points `points` of a FrequencyPlane as a plane of its own on the grid of a slab."""
    points = points.to(plane.value.device)
    return SimpleNamespace(
        monitor=plane.monitor, components=plane.components, frequency=plane.frequency, grid=grid,
        maps=[local_map(slab, index[:, points], weight[:, points], grid.region) for index, weight in plane.maps],
        windows=[w.to(slab.device) for w in plane.windows], omega=plane.omega.to(slab.device), half_phase=plane.half_phase.to(slab.device),
        value=torch.zeros((len(plane.frequency), len(points), len(plane.components)), device=slab.device, dtype=plane.value.dtype))


class Ghosts:
    """The planes that a slab sends and receives, packed into one array for each side."""

    def __init__(self, slab, kernel):
        self.slab, self.kernel = slab, kernel
        # One pass moves the state from one bank to the other.
        self.sent, self.received = [{}, {}], [{}, {}]
        self.outgoing, self.incoming = {}, {}
        phase = kernel.grid.region.bloch_phase[0] if kernel.images == 2 and slab.ring else 0.
        self.turns = {}
        for side, count in ((0, slab.low), (1, slab.high)):
            if not count:
                continue
            for bank in (0, 1):
                self.sent[bank][side] = self._parts(bank, slab.kept.start if side == 0 else slab.kept.stop-count, count)
                self.received[bank][side] = self._parts(bank, 0 if side == 0 else slab.kept.stop, count)
            size = sum(part.numel() for pair in self.sent[0][side] for part in pair)
            self.outgoing[side], self.incoming[side] = kernel._zeros(size), kernel._zeros(size)
            crosses = slab.begin == 0 if side == 0 else slab.end == slab.nx
            if phase and crosses:
                self.turns[side] = math.cos(phase), math.sin(phase)*(2*side-1)

    def _parts(self, bank, first, count):
        """Views of planes first .. first+count-1 in a bank: the real and, with complex fields, the imaginary part of each array."""
        k = self.kernel
        parts = [tuple(k.view(name, bank, image)[:, first:first+count] for image in range(k.images)) for name in 'EH']
        halves = 1 if k.sets[0] is ALL else 2
        for axis, memory in k.memory.items():
            if axis:                                          # row p of the memory holds the E terms of plane p and the H terms of plane p-1
                array, terms = memory[bank], 2//halves
                array = array.view(k.images, halves, len(array)//k.images, *array.shape[1:-1], 2*terms)
                parts += [tuple(image[:, first:first+count, ..., :terms] for image in array),
                          tuple(image[:, first+1:first+count+1, ..., terms:] for image in array)]
        return parts

    @staticmethod
    def _slots(buffer, parts):
        """Views of a packed array in the shapes of the parts."""
        out, at = [], 0
        for pair in parts:
            out.append([])
            for part in pair:
                out[-1].append(buffer[at:at+part.numel()].view(part.shape))
                at += part.numel()
        return out

    def pack(self):
        for side, parts in self.sent[self.kernel.parity].items():
            for slots, pair in zip(self._slots(self.outgoing[side], parts), parts):
                for slot, part in zip(slots, pair):
                    slot.copy_(part)

    def unpack(self):
        for side, parts in self.received[self.kernel.parity].items():
            for slots, pair in zip(self._slots(self.incoming[side], parts), parts):
                if side in self.turns:                        # F(r+L) = exp(i*phase)*F(r)
                    c, s = self.turns[side]
                    pair[0].copy_(slots[0]*c-slots[1]*s)
                    pair[1].copy_(slots[0]*s+slots[1]*c)
                else:
                    for slot, part in zip(slots, pair):
                        part.copy_(slot)


class SlabRun(MultistepRun):
    """The run of one slab in passes, each between the unpacking and the packing of the ghost planes."""

    def __init__(self, slab, kernel, spectra, counter, traces, codes, **options):
        self.slab, self.traces = slab, traces
        super().__init__(kernel, spectra, counter, traces, codes, **options)
        self.width = self.T
        self.waiting = [group for group in self.spectra if group.slots*group.every > self.width]
        self.ghosts = Ghosts(slab, kernel)

    def _launch(self, count):
        self.ghosts.unpack()
        super()._launch(count)
        self.ghosts.pack()


def exchange(ghosts):
    """Copy the packed planes between neighbouring slabs. The devices wait for each other, the host does not."""
    for k, one in enumerate(ghosts):
        other = ghosts[(k+1) % len(ghosts)]
        if 1 in one.incoming:
            one.incoming[1].copy_(other.outgoing[0], non_blocking=True)
            other.incoming[0].copy_(one.outgoing[1], non_blocking=True)


def on_devices(slabs, work):
    """work(k) for every slab on its device, in threads: compiling a kernel leaves the interpreter to the others."""
    def call(k):
        with torch.no_grad(), torch.cuda.device(slabs[k].device):
            return work(k)
    with ThreadPoolExecutor(len(slabs)) as pool:
        futures = [pool.submit(call, k) for k in range(len(slabs))]
        errors = [future.exception() for future in futures]
    for error in errors:
        if error is not None:
            raise error
    return [future.result() for future in futures]


def tuned(kernel, slab, kind, steps):
    """Choose the block length by trial passes where the run is long enough, and return the seconds per step, or None."""
    region = kernel.grid.region
    key = repr((kind, region.shape, slab.begin == 0, slab.end == slab.nx, slab.ring, region.boundaries, region.pml_cells, kernel.dtype,
                torch.cuda.get_device_name(slab.device))), kernel.T, repr(kernel.sizes)
    if key not in _blocks:
        if steps < 250*kernel.T:                              # a shorter run does not repay the search
            return None
        seconds = kernel.tune(kernel.options())
        _blocks[key] = kernel.chunk, seconds
    planes, seconds = _blocks[key]
    kernel.divide(planes)
    return seconds


class SlabRuns:
    """The time loop of a run on several devices, in the place of a MultistepRun.

    monitors, traces: the planes and point traces of the whole run on the first device, which collect() fills."""
    stops, schedule = MultistepRun.stops, MultistepRun.schedule

    def __init__(self, whole, runs, soft, monitors, points, traces, owned):
        self.whole, self.runs, self.soft = whole, runs, soft
        self.monitors, self.points, self.traces, self.owned = monitors, points, traces, owned
        self.T = self.width = runs[0].T
        self.spectra = [group for run in runs for group in run.spectra]
        self.completed = 0

    @property
    def replays(self):
        return self.runs[0].replays

    def _each(self, method, *arguments):
        out = []
        for run in self.runs:
            with torch.cuda.device(run.slab.device):
                out.append(getattr(run, method)(*arguments))
        return out

    def advance(self, count):
        self._each('advance', count)
        exchange([run.ghosts for run in self.runs])
        self.completed += count

    def synchronize(self):
        for run in self.runs:
            torch.cuda.synchronize(run.slab.device)

    def collect(self):
        """Bring the spectra and traces of the slabs together."""
        self._each('_add')
        for run, planes, columns in zip(self.runs, self.owned, self.points):
            for monitor, points, part in planes:
                monitor.value[:, points] = part.value.to(monitor.value.device)
            if columns:
                self.traces[:, columns] = run.traces.to(self.traces.device)

    def arrays(self):
        """The state after the completed steps, slab after slab."""
        self.collect()
        return [array for arrays in self._each('arrays') for array in arrays]

    def resume(self, completed):
        """Continue from arrays() after `completed` steps."""
        self.completed = completed
        self._each('resume', completed)
        for run, columns in zip(self.runs, self.points):
            run.counter.fill_(completed)
            if columns:
                run.traces.copy_(self.traces[:, columns])
            run.ghosts.pack()
        exchange([run.ghosts for run in self.runs])

    def plane(self, family, component, axis, index):
        """One component of the current fields on a plane, along the other two axes."""
        if axis == 0:
            run = next(run for run in self.runs if run.slab.begin <= index < run.slab.end)
            return run.plane(family, component, 0, index-run.slab.start).to(self.whole.E.device)
        return torch.cat([run.plane(family, component, axis, index)[run.slab.kept].to(self.whole.E.device) for run in self.runs])

    def finish(self):
        self.collect()
        self._each('finish')
        self.synchronize()

    def peak(self):
        """The largest E, after a check that all fields are finite."""
        from .solver import _checked_field_peak
        return max(_checked_field_peak(run.grid.E[run.slab.kept], run.grid.H[run.slab.kept]) for run in self.runs)

    def fields(self):
        """E and H of the whole grid in host memory."""
        out = []
        for name in 'EH':
            parts = [getattr(run.grid, name)[run.slab.kept] for run in self.runs]
            whole = torch.empty(self.whole.E.shape, dtype=self.whole.E.dtype)
            for run, part in zip(self.runs, parts):
                whole[run.slab.begin:run.slab.end].copy_(part)
            out.append(whole.numpy())
        return out


class SlabDiagnostics:
    """The checks of the fields of all slabs, each over the planes that it keeps."""
    backend = 'fused_cuda'

    def __init__(self, stepper):
        from .run_control import StateDiagnostics
        self.parts = []
        for run in stepper.runs:
            with torch.cuda.device(run.slab.device):
                self.parts.append(StateDiagnostics(run.grid, stepper=run).cuda)
        self.cuda, self.output = self, torch.empty(3, device=stepper.whole.E.device, dtype=torch.float64)

    def _launch(self):
        for part in self.parts:
            with torch.cuda.device(part.device):
                part._launch()
        rows = torch.stack([part.output.to(self.output.device, non_blocking=True) for part in self.parts])
        self.output.copy_(torch.cat((rows[:, :1].sum(dim=0), rows[:, 1:].amax(dim=0))))

    measure = CudaStateDiagnostics.measure


def lay_out(whole, counts, terms, monitors=(), points=(), *, feeds=(), feed_steps=0, polarizations=(), soft=False):
    """The slabs of a run and their kernels, for the first of `counts` steps per launch that every slab supports.

    terms, feeds: the sources and feeds of YeePass on the whole grid, monitors: FrequencyPlanes, points: [(component name, cell)].
    A slab gets as `part` its grid, kernel and PlaneSpectra, its share of the planes [(monitor, points, plane)], the columns of its
    points and the columns of the whole feed that its own one takes."""
    region, shape = whole.region, whole.E.shape
    for count in counts:
        try:
            slabs = cut(region, whole.devices, count)
            shares = [split_points(monitor.maps, slabs, shape) for monitor in monitors]

            def layout(k):
                slab = slabs[k]
                grid = SlabGrid(whole, slab)
                _check_support(grid, monitors)
                planes = [(monitor, share[k], _local_plane(monitor, share[k], slab, grid)) for monitor, share in zip(monitors, shares) if len(share[k])]
                groups = {}
                for _, _, plane in planes:
                    groups.setdefault((plane.monitor.time_downsample, plane.value.dtype), []).append(plane)
                spectra = [PlaneSpectra(group) for group in groups.values()]
                columns = [j for j, (_, cell) in enumerate(points) if slab.begin <= cell[0] < slab.end]
                places = [(points[j][0][0], 'xyz'.index(points[j][0][1].lower()), (int(points[j][1][0])-slab.start, *map(int, points[j][1][1:]))) for j in columns]
                fed, taken, at = [], [], 0
                for family, component, ((first, end), *box) in feeds:
                    plane = math.prod(b-a for a, b in box)
                    for a, b, period in slab.local(first, end):
                        x = at+(a+slab.start-period*slab.nx-first)*plane
                        fed.append((family, component, ((a, b), *box)))
                        taken.append(slice(x, x+(b-a)*plane))
                    at += (end-first)*plane
                kernel = _select_pass(grid, (count,), sources={family: _local_sources(slab, terms[family], region, grid.E.dtype) for family in 'EH'},
                                      points=places, polarizations=polarizations, boxes=spectra, soft=soft, feeds=fed, feed_steps=feed_steps)
                for group in spectra:
                    group.last = soft and group.every % count == 0
                return SimpleNamespace(grid=grid, kernel=kernel, spectra=spectra, planes=planes, columns=columns, fed=taken)
            for slab, part in zip(slabs, on_devices(slabs, layout)):
                slab.part = part
            return slabs
        except Unsupported as exc:
            reason = str(exc)
    raise ValueError(f'A run on several devices does not support {reason}.')


def start_slabs(whole, slabs, epsilon, steps, monitors=(), traces=None, *, barriers=(), graph=True, soft=False, kind='run'):
    """The SlabRuns of slabs from lay_out(), on empty fields. The codes of the materials stay in slab.part.codes."""
    def start(k):
        slab = slabs[k]
        part, grid, kernel = slab.part, slab.part.grid, slab.part.kernel
        admit(slab, grid)
        grid.allocate(epsilon, slab)
        part.codes = material_codes(grid.inverse_permittivity)
        if part.codes is not None and grid.E.dtype == torch.float32:                      # the codes take its place, also in the diagnostics
            grid.inverse_permittivity = None
        counter = torch.zeros(1, dtype=torch.long, device=slab.device)
        local = torch.zeros((steps, len(part.columns)), dtype=grid.E.dtype, device=slab.device)
        try:
            run = SlabRun(slab, kernel, part.spectra, counter, local, part.codes, graph=graph, soft=soft)
        except Unsupported as exc:
            raise ValueError(f'The slab of {slab.device} does not fit: {exc}. Use more devices or a smaller grid.') from None
        seconds = tuned(kernel, slab, kind, steps)
        if seconds is not None:
            _shorten(kernel, steps, run.stops(steps, barriers), seconds)
        return run
    stepper = SlabRuns(whole, on_devices(slabs, start), soft, monitors, [slab.part.columns for slab in slabs], traces, [slab.part.planes for slab in slabs])
    stepper.synchronize()
    return stepper


def prepare_slabs(whole, epsilon, request, steps, sources, points, monitors, traces, *, barriers=(), graph=True, soft=False):
    """The SlabRuns of a resident run. The arguments are those of cuda_multistep.prepare_run, with the permittivity of the whole grid."""
    shape = whole.E.shape
    terms = {family: [(loc[3], tuple(i.indices(n)[:2] if isinstance(i, slice) else (int(i), int(i)+1) for i, n in zip(loc, shape[:3])), values, profile)[:3+whole.E.is_complex()]
                      for values, _, loc, profile in sources[family]] for family in 'EH'}
    polarizations = [n for n, fields in enumerate(POLARIZATIONS) if any(term[0] in getattr(fields, family) for family in 'EH' for term in terms[family])] if shape[2] == 1 else []
    if request != 'auto' and (request < 2 or request > MAX_STEPS and shape[2] > 1):
        raise ValueError(f'A run on several devices takes 2 to {MAX_STEPS} steps per launch, in 2D to {FLAT_STEPS}.')
    counts = (request,) if request != 'auto' else range(_best_steps(whole), 1, -1)
    slabs = lay_out(whole, counts, terms, monitors, points, polarizations=polarizations, soft=soft)
    return start_slabs(whole, slabs, epsilon, steps, monitors, traces, barriers=barriers, graph=graph, soft=soft)


class FedSlabs:
    """Passes of slabs with feeds, for the backward run of a spectral gradient. codes: the materials of each slab, or None."""

    def __init__(self, slabs, epsilon, codes):
        self.slabs, self.T = slabs, slabs[0].part.kernel.T

        def start(k):
            slab, part = slabs[k], slabs[k].part
            if codes[k] is None:
                part.grid.allocate(epsilon, slab, fields=False)
            part.kernel.allocate(codes=codes[k])
            part.grid.inverse_permittivity = None
            tuned(part.kernel, slab, 'adjoint', math.inf)
            part.ghosts = Ghosts(slab, part.kernel)
        on_devices(slabs, start)
        # Only the pass itself takes another argument at every launch. Of the copies there is a graph for each bank.
        # The captures follow each other: one must not run while another thread uses the device.
        for slab in slabs:
            part = slab.part
            with torch.cuda.device(slab.device):
                part.graphs, stream = [], torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                for bank, work in itertools.product((0, 1), (part.ghosts.unpack, part.ghosts.pack)):
                    part.kernel.parity = bank
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.stream(stream):
                        graph.capture_begin()
                        work()
                        graph.capture_end()
                    part.graphs.append(graph)
                part.kernel.parity = 0

    def launch(self, steps, shift):
        for slab in self.slabs:
            with torch.cuda.device(slab.device):
                kernel, graphs = slab.part.kernel, slab.part.graphs
                graphs[2*kernel.parity].replay()
                kernel.launch(steps, shift)
                graphs[2*kernel.parity+1].replay()
        exchange([slab.part.ghosts for slab in self.slabs])


def admit(slab, grid):
    """Refuse a slab whose fields and permittivity exceed the free memory of its device. The arrays of the kernel follow in MultistepRun."""
    from .cuda_memory import cuda_budget_limit
    needed = math.prod(grid.E.shape)*(2*grid.E.element_size()+grid.E.real.element_size())
    limit = cuda_budget_limit(slab.device, needed)
    if needed > limit:
        raise ValueError(f'Insufficient free memory on {slab.device}: its slab needs {needed/2**30:.2f} GiB for the fields and {limit/2**30:.2f} GiB '
                         'are available. Use more devices, a coarser mesh or a smaller domain.')
