"""Several Yee/CPML time steps per CUDA launch, bitwise equal to the per-step kernels.

The per-step kernels (cuda_kernels.FusedYeeCUDA) read and write 84 bytes per cell and step in FP32 and are limited by
the memory bandwidth. One launch of the kernel below reads the fields of step n and writes those of step n+T, about
49 bytes per cell for all T steps together.

The cross-section (y, z) is cut into overlapping tiles. A block owns one tile and marches it along x. At position i,
level t = 1..T computes E of step n+t on plane p = i-t+1 and then H on plane q = p-1; the planes of level t-1 that this
needs are still in the registers of the block. A thread owns a run of consecutive cells along the fast tile axis, and
shared memory only carries the two field components that the neighbouring threads need. The outer T cells of a tile are
computed from incomplete data: every cell is stored by the one tile that holds it at least T cells from a cut edge.

Every value is computed by the expressions of the per-step kernels in the same order. Inside a run the fields are kept
as F[x][component][y][z], with the fast axis padded to a multiple of four cells.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

from .boundaries import CURL_TERMS
from .cuda_kernels import _compile, _direct_cuda_view

TERMS = {axis: [term for term in CURL_TERMS if term[0] == axis] for axis in range(3)}
MAX_STEPS = 4
PALETTE = 255                      # material codes are one byte, one code is kept for the padding cells
EVENTS = 32                        # sources, and separately recorded points and boxes, of one kernel
CYCLES = {4: .3, 2: 1., 1: 1.25}   # estimated SM cycles per FP32 cell update, by the length of the runs
COMPILE_SECONDS = .2               # allowed per tile region and time step for compiling a kernel
_elapsed = {}                      # estimated time of the earlier runs that kept the per-step kernels, by kind of run


class Unsupported(ValueError):
    """A run that has to keep the per-step kernels."""


class Region(NamedTuple):
    """Tiles that run the same code: whether they touch a wall or CPML along each tile axis, and their extents."""
    slow_wall: bool
    fast_wall: bool
    run: int                       # cells per thread
    rows: int                      # cells along the slow axis
    cells: int                     # cells along the fast axis
    slow: list                     # (origin, first valid row, end of the valid rows)
    fast: list


def _cover(n, periodic, first, last, size, halo, step=1, low=0, high=None):
    """Tiles of `size` cells inside low..high that store first..last once; `halo` cells are lost at a cut edge."""
    high = n if high is None else high
    if size >= n and low == 0 and high == n:                  # one tile holds the whole axis
        return [(0, 0, n)]
    tiles, row = [], first
    while row < last:
        origin = row-halo
        if periodic:
            origin -= origin % step
            valid, end = origin+halo, origin+size-halo
        else:
            origin = max(low, origin-origin % step)
            if origin+size >= high:
                origin = high-size
            valid = 0 if origin == 0 else origin+halo
            end = n if origin+size == n else origin+size-halo
        if not (low <= origin or periodic) or not valid <= row < end:
            raise Unsupported('a cross-section too small for overlapping tiles')
        tiles.append((origin, row, min(end, last)))
        row = end
    return tiles


def tile_plan(steps, shape, periodic, walls, *, threads=256, interior=(32, 32, 4), frame=(32, 2)):
    """Regions of overlapping tiles for a (slow, fast) cross-section.

    walls: for each axis the rows at both ends that touch a wall or lie in CPML (0, 0 on a periodic axis). Those rows
    belong to frame tiles, whose code handles walls and CPML; the interior tiles never read them.
    """
    ns, nf = shape
    rows, cells, run = interior
    while run > 1 and nf % run:
        run //= 2
    frame_run = min(run, frame[1])
    rows, cells = min(rows, ns), min(cells, nf)
    step = (1, 4 if nf % 4 == 0 else run)

    def span(axis, size, halo):
        """(low, high) limits of the interior tiles and (first, last) of their valid rows, or None without interior."""
        n, (lo, hi) = shape[axis], walls[axis]
        if not lo and not hi:
            return 0, n, 0, n
        low, high = -(-lo//step[axis])*step[axis], (n-hi)//step[axis]*step[axis]
        first, last = low+halo, high-halo
        return (low, high, first, last) if high-low >= size and last > first else None

    halos = steps, -(-steps//run)*run
    spans = span(0, rows, halos[0]), span(1, cells, halos[1])
    walled = any(walls[0]), any(walls[1])

    def frame_size(axis, halo, cap):
        n = shape[axis]
        if spans[axis] is None:
            return min(n, cap)
        _, _, first, last = spans[axis]
        need = max(first, n-last)+halo
        return min(-(-need//step[axis])*step[axis], cap, n)

    def tiles(axis, wall, size, halo):
        n = shape[axis]
        if not wall:
            low, high, first, last = spans[axis]
            return _cover(n, not walled[axis], first, last, size, halo, step[axis], low, high)
        if spans[axis] is None:
            return _cover(n, False, 0, n, size, halo, step[axis])
        _, _, first, last = spans[axis]
        return (_cover(n, False, 0, first, size, halo, step[axis])
                + _cover(n, False, last, n, size, halo, step[axis]))

    regions = []
    for slow_wall in ((False, True) if walled[0] else (False,)):
        for fast_wall in ((False, True) if walled[1] else (False,)):
            if not slow_wall and spans[0] is None or not fast_wall and spans[1] is None:
                continue
            w = frame_run if slow_wall or fast_wall else run
            halo = steps, -(-steps//w)*w
            c = frame_size(1, halo[1], 64 if spans[1] else 32) if fast_wall else min(cells, frame[0]) if slow_wall else cells
            r = (frame_size(0, halo[0], max(1, threads*w//c)) if slow_wall else min(rows, max(1, threads*w//c)))
            regions.append(Region(slow_wall, fast_wall, w, r, c, tiles(0, slow_wall, r, halo[0]), tiles(1, fast_wall, c, halo[1])))
    return regions


def _literal(value, real):
    return f'({float(value):.17g})' if real == 'double' else f'((float){float(value):.17g})'


def _traffic(attributes, size):
    """Seconds to move `size` bytes at 80 % of the memory bandwidth of a device."""
    return size/(.8*attributes['MemoryClockRate']*1e3*2*attributes['GlobalMemoryBusWidth']/8)


def _table(name, rows):
    return f'__constant__ int {name}[{len(rows)}][{len(rows[0])}] = {{'+', '.join('{'+','.join(map(str, row))+'}' for row in rows)+'};'


class YeePass:
    """The kernel that advances the fields of a grid by up to T steps, with its field, CPML and material arrays.

    The constructor lays out the tiles and raises Unsupported where a pass is not possible; allocate() creates the
    arrays and compiles the kernel.
    sources: {'E': [...], 'H': [...]} of (component, box, values per step)
    points:  [(family, component, cell)], recorded into traces[step, point]
    boxes:   [(family, components, box)], recorded into ring[slot] as one component after the other
    """
    def __init__(self, grid, steps, *, sources=None, points=(), boxes=(), chunk=None, threads=None, interior=None,
                 frame=(32, 2), pace=1):
        import cupy
        flat = grid.E.shape[2] == 1
        interior = interior or ((1, 128, 4) if flat else (32, 32, 4))
        self.threads = threads or (32 if flat else 256)
        self.grid, self.T, self.pace, self.cp = grid, steps, pace, cupy
        self.shape = nx, ny, nz = tuple(grid.E.shape[:3])
        self.dtype, self.tensor_device, self.device = grid.E.dtype, grid.E.device, grid.E.device.index
        self.real = 'double' if self.dtype == torch.float64 else 'float'
        # Tile axes: rows along `slow`, runs of cells along `fast`. A 2D grid has one row.
        self.slow, self.fast = (2, 1) if nz == 1 else (1, 2)
        self.ns, self.nf = self.shape[self.slow], self.shape[self.fast]
        self.periodic = [axis in grid.wrap for axis in range(3)]
        self.width = self.nf if self.periodic[self.fast] else -(-self.nf//4)*4
        self.plane = self.ns*self.width
        self.sources = sources or {'E': [], 'H': []}
        self.points, self.boxes = list(points), list(boxes)
        if len(self.sources['E'])+len(self.sources['H']) > EVENTS or len(self.points)+len(self.boxes) > EVENTS:
            raise Unsupported(f'more than {EVENTS} sources or {EVENTS} recorded points and planes')
        if 3*nx*self.plane >= 2**31:
            raise Unsupported('grids of more than 2^31/3 cells')
        if self.periodic[0] and nx <= steps:
            raise Unsupported(f'a periodic x axis of {nx} cells')
        self._layers()
        self.regions = tile_plan(steps, (self.ns, self.width), (self.periodic[self.slow], self.periodic[self.fast]),
                                 (self._walls(self.slow), self._walls(self.fast)), threads=self.threads, interior=interior, frame=frame)
        self.tiles = sum(len(r.slow)*len(r.fast) for r in self.regions)
        self.margin = max(len(r.fast) for r in self.regions)
        self.attributes = cupy.cuda.Device(self.device).attributes
        self.chunk = min(chunk or self._extent(self.attributes['MultiProcessorCount']*(4 if flat else 1)), nx)
        self.chunks = -(-nx//self.chunk)
        # The table of the material codes is reserved in any case, so that the text does not depend on the materials.
        self.words = 0
        self.layouts = [_RegionSource(self, k, region) for k, region in enumerate(self.regions)]
        self.shared = (self.words+8)*self.dtype.itemsize
        limit = self.attributes['MaxSharedMemoryPerBlockOptin']
        if self.shared > limit:
            raise Unsupported(f'{steps} steps per launch in {limit//1024} KiB of shared memory')

    def seconds(self):
        """Estimated time per step: the memory traffic of a pass, and the arithmetic of all tiles with their overlaps."""
        double = self.dtype == torch.float64
        cycles = 0.
        for r in self.regions:
            cost = max(2*CYCLES[r.run], .28*self.attributes['SingleToDoublePrecisionPerfRatio']) if double else CYCLES[r.run]
            cycles += cost*len(r.slow)*len(r.fast)*r.rows*r.cells
        planes = self.shape[0]+2*self.T*self.chunks
        return (_traffic(self.attributes, 12.25*self.dtype.itemsize*self.shape[0]*self.plane)/self.T
                + cycles*planes/(self.attributes['MultiProcessorCount']*self.attributes['ClockRate']*1e3))

    def allocate(self, *, counter=None, traces=None, slots=0, codes=None, buffers=None):
        """codes: result of material_codes(), None keeps the full array. buffers: two banks for E and for H."""
        self.parameters, self.fixed, self.pairs = [], {}, {}
        self._fields(buffers)
        self._materials(codes)
        self._memory()
        self._events(counter, traces, slots)
        self._argument('progress', torch.zeros(self.chunks*(self.tiles+2*self.margin), dtype=torch.int32, device=self.tensor_device), 'volatile int')
        self.source = self._source(self.layouts)
        self.parity = 0
        self._build()
        return self

    def _extent(self, blocks):
        """Planes along x of one block: enough blocks to keep the device busy, but at least 16 planes each."""
        parts = 1
        while self.tiles*parts < 1.5*blocks and self.shape[0] >= 16*(parts+1):
            parts += 1
        return -(-self.shape[0]//parts)

    # Arrays

    def _argument(self, name, tensor, ctype=None, write=False):
        ctype = ctype or self.real
        self.parameters.append(f'{"" if write or ctype.startswith("volatile") else "const "}{ctype}* __restrict__ {name}')
        self.fixed[name] = tensor

    def _pair(self, name, tensors, ctype=None):
        """Two banks: a pass reads one and writes the other."""
        ctype = ctype or self.real
        self.parameters += [f'const {ctype}* __restrict__ {name}i', f'{ctype}* __restrict__ {name}o']
        self.pairs[name] = tensors

    def _zeros(self, *shape, dtype=None):
        return torch.zeros(shape, device=self.tensor_device, dtype=dtype or self.dtype)

    def _fields(self, buffers):
        size = self.shape[0]*3*self.plane
        self.fields = buffers or {name: [self._zeros(size), self._zeros(size)] for name in 'EH'}
        for name in 'EH':
            self._pair(name, self.fields[name])

    def view(self, name, bank=None):
        """The current (or a given) bank as [x][component][slow][fast], without the padding cells."""
        data = self.fields[name][self.parity if bank is None else bank]
        return data.view(self.shape[0], 3, self.ns, self.width)[..., :self.nf]

    def _materials(self, codes):
        """E gain = Courant number x inverse permittivity: one byte per cell and a table, or the full array."""
        g, courant = self.grid, torch.tensor(self.grid.courant_number, dtype=self.dtype, device=self.tensor_device)
        shape = self.shape[0], self.ns, self.width
        self.palette = codes is not None
        if self.palette:
            index, values = codes
            table = self._zeros(PALETTE+1, 4)
            table[:len(values), :3] = courant*values
            packed = torch.full(shape, PALETTE, dtype=torch.uint8, device=self.tensor_device)
            packed[..., :self.nf] = index.view(shape[0], self.ns, self.nf)
            self._argument('codes', packed, 'unsigned char')
            self._argument('table', table, self.real+'4')
        else:
            gain = self._zeros(shape[0], 3, self.ns, self.width)
            for x in range(shape[0]):
                gain[x, ..., :self.nf] = (courant*g.inverse_permittivity[x]).view(self.ns, self.nf, 3).permute(2, 0, 1)
            self._argument('gain', gain)
        self.magnetic = _literal((courant*g.inverse_permeability.reshape(-1)[0]).item(), self.real)
        for (forward, axis), (values, _) in g.metric.items():
            self._argument(f'metric{int(forward)}{axis}', values.contiguous())

    def _layers(self):
        """CPML rows of each axis: (rows at the lower and upper side, total, whether kappa differs from 1).

        profiles: for each axis the segments as (forward, first cell, (b, c, 1/kappa) of its cells)."""
        segments = [(axis, forward, s) for axis in range(3) for forward in (False, True)
                    for s in self.grid.cpml.get((forward, axis, TERMS[axis][0][1]), [])]
        self.pml, self.profiles, layers = {}, {}, {}
        if segments:                                          # one copy to the host for all of them
            values = torch.cat([s[key].double().flatten() for _, _, s in segments for key in ('b', 'c', 'inv_k')]).cpu().numpy()
        for axis, forward, s in segments:
            count = s['b'].numel()
            self.profiles.setdefault(axis, []).append((forward, s['slice'][axis].start, values[:3*count].reshape(3, count).T))
            values = values[3*count:]
            layers.setdefault(axis, [0, 0])[s['side']] = self.grid.region.pml_layers(axis, s['side'])
        for axis, (low, high) in layers.items():
            # Along x the H terms of plane q are kept with plane q+1, which adds one row at the lower side.
            low += int(axis == 0 and low > 0)
            self.pml[axis] = low, high, low+high, any(bool((rows[:, 2] != 1).any()) for _, _, rows in self.profiles[axis])

    def _memory(self):
        """CPML memory: one real4 per cell and axis, (two E terms of plane p, two H terms of plane p-1)."""
        nx, self.memory = self.shape[0], {}
        for axis, (low, _, rows, _) in self.pml.items():
            n = self.shape[axis]
            coefficients = np.zeros((rows+1, 6))       # b, c, 1/kappa for E and for H; the last row leaves d unchanged
            coefficients[:, [2, 5]] = 1
            for forward, start, profile in self.profiles[axis]:
                for j, values in enumerate(profile):
                    row = start+j+(int(axis == 0) if forward else 1)
                    if row < n:
                        coefficients[row if row < low else row-(n-rows), 3*forward:3*forward+3] = values
            self._argument(f'coefficient{axis}', torch.as_tensor(coefficients, device=self.tensor_device, dtype=self.dtype).contiguous())
            shape = {0: (rows, self.plane), self.slow: (nx+(not self.periodic[0]), rows, self.width),
                     self.fast: (nx+(not self.periodic[0]), self.ns, rows)}[axis]
            self.memory[axis] = [self._zeros(*shape, 4) for _ in range(2)]
            self._pair(f'psi{axis}', self.memory[axis], self.real+'4')

    def _walls(self, axis):
        if self.periodic[axis] or self.shape[axis] == 1:
            return 0, 0
        low, high = self.pml[axis][:2] if axis in self.pml else (0, 0)
        return max(low, 1), max(high, 1)+(self.width-self.nf if axis == self.fast else 0)

    def _events(self, counter, traces, slots):
        """Tables of the sources and recorders, with boxes as (x, slow, fast) ranges."""
        order = 0, self.slow, self.fast
        waves, self.tables = [], {}
        for family in 'EH':
            rows = []
            for component, box, values in self.sources[family]:
                rows.append([*(edge for axis in order for edge in box[axis]), component, sum(map(len, waves))])
                waves.append(values.reshape(-1))
            self.tables[f'source{family}'] = rows
        for family in 'EH':
            self.tables[f'point{family}'] = [[*(cell[axis] for axis in order), component, k]
                                            for k, (fam, component, cell) in enumerate(self.points) if fam == family]
        self.stride, self.offsets = 0, []
        for family in 'EH':
            self.tables[f'box{family}'] = []
        for family, components, box in self.boxes:
            size = math.prod(b-a for a, b in box)
            places = [-1, -1, -1]
            for k, component in enumerate(components):
                places[component] = self.stride+k*size
            self.offsets.append((self.stride, size))
            self.tables[f'box{family}'].append([*(edge for axis in order for edge in box[axis]), *places])
            self.stride += size*len(components)
        self.recorded = {family: len(self.tables[f'point{family}'])+len(self.tables[f'box{family}']) for family in 'EH'}
        self.driven = {family: len(self.tables[f'source{family}']) for family in 'EH'}
        self.ring = None
        if any(self.recorded.values()) or any(self.driven.values()):
            self._argument('counter', counter, 'long long')
        if waves:
            self._argument('wave', torch.cat(waves))
        if self.points:
            self._argument('traces', traces, write=True)
        if self.boxes:
            self.ring = self._zeros(slots, self.stride)
            self._argument('ring', self.ring, write=True)

    # Kernel text

    def _source(self, layouts):
        nx = self.shape[0]
        tables, bodies = [], []
        for name, rows in self.tables.items():
            if rows:
                tables.append(_table(name, rows))
        for k, region in enumerate(self.regions):
            tables += [_table(f'slow{k}', region.slow), _table(f'fast{k}', region.fast)]
            count = len(region.slow)*len(region.fast)
            bodies += [f'if (b < {count}) {{', *layouts[k].lines(), 'return; }', f'b -= {count};']
        head = [f'extern __shared__ {self.real}4 shared_memory[];', f'#define S (({self.real}*)shared_memory)', *tables,
                f'__device__ __forceinline__ int around(int x) {{ return x < 0 ? x+{nx} : (x >= {nx} ? x-{nx} : x); }}',
                f'extern "C" __global__ void __launch_bounds__({self.threads}) yee_update('+', '.join(self.parameters)
                + ', const int chunk, const int steps, const int shift, const int slot) {',
                'const int tid = threadIdx.x; int b = blockIdx.x;',
                f'const int x0 = blockIdx.y*chunk, x1 = x0+chunk < {nx} ? x0+chunk : {nx};',
                f'const {self.real} cm = {self.magnetic};']
        if any(self.recorded.values()) or any(self.driven.values()):
            head.append('const int step0 = (int)counter[0]+shift;')
        return '\n'.join([*head, *bodies, '}'])

    # Execution

    def _build(self):
        from cupy_backends.cuda.api import driver
        cupy = self.cp
        with cupy.cuda.Device(self.device), self._stream():
            self.kernel, self.module = _compile(self.source, self.device, cupy.cuda.Device(self.device).compute_capability)
            self.registers, self.spilled = driver.funcGetAttribute(4, self.kernel.ptr), driver.funcGetAttribute(3, self.kernel.ptr)
            if self.shared > 48*1024:
                driver.funcSetAttribute(self.kernel.ptr, 8, self.shared)

            def view(tensor):
                if tensor.dtype in (torch.uint8, torch.int32):
                    return cupy.from_dlpack(tensor)
                return _direct_cuda_view(cupy, tensor)
            banks = {name: [view(t) for t in tensors] for name, tensors in self.pairs.items()}
            fixed = {name: view(t) for name, t in self.fixed.items()}
            names = [p.split()[-1] for p in self.parameters]
            self.arguments = [tuple(fixed[n] if n in fixed else banks[n[:-1]][bank ^ (n[-1] == 'o')] for n in names) for bank in (0, 1)]

    def _stream(self):
        return self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream, device_id=self.device)

    def launch(self, steps=None, shift=0, slot=0):
        """Advance by `steps` <= T steps: step index counter+shift, recorded boxes from ring slot `slot` on."""
        i32 = np.int32
        with self.cp.cuda.Device(self.device), self._stream():
            self.kernel((self.tiles, self.chunks), (self.threads,),
                        self.arguments[self.parity]+(i32(self.chunk), i32(self.T if steps is None else steps), i32(shift), i32(slot)),
                        shared_mem=self.shared)
        self.parity ^= 1


class _RegionSource:
    """Kernel text of one tile region."""

    def __init__(self, kernel, index, region):
        self.k, self.index, self.region = kernel, index, region
        k, W = kernel, region.run
        self.T, self.W, self.real, self.real2, self.real4 = k.T, W, k.real, k.real+'2', k.real+'4'
        self.lanes = range(W)
        self.runs = region.cells//W
        self.used = region.rows*self.runs
        if self.used > k.threads or region.cells % W:
            raise ValueError('A tile has more runs than threads.')
        self.wall = {k.slow: region.slow_wall, k.fast: region.fast_wall}
        self.pml = [axis for axis in k.pml if axis == 0 or self.wall[axis]]          # axes whose CPML these tiles hold
        self.side_pml = [axis for axis in self.pml if axis]
        self.vector = 4 if W == 4 and k.width % 4 == 0 else 2 if W >= 2 and k.width % 2 == 0 else 1
        # The slow neighbour needs the two components tangential to that axis, the fast neighbour likewise.
        self.cross = {k.slow: tuple(c for c in range(3) if c != k.slow), k.fast: tuple(c for c in range(3) if c != k.fast)}
        self._shared_layout()

    def _shared_layout(self):
        """Word offsets: arrays of real4 (two components of a run) and real2 (its end cell), CPML delay, table."""
        k, T, W, used = self.k, self.T, self.W, self.used
        pad = 4*self.runs
        self.slow_words = 2*W if k.ns > 1 else 0
        self.slow_at = pad
        fast_at = self.slow_at+4*used*self.slow_words+pad
        self.fast_at = fast_at+fast_at % 2+2
        end = self.fast_at+4*used*2+2
        self.delay_at = end+-end % 4
        self.table_at = self.delay_at+(4*(T-1)*used*W if 0 in k.pml else 0)
        k.words = max(k.words, self.table_at+4*(PALETTE+1))

    # Shared memory places

    def place(self, level, electric):
        """Arrays with the H or the E that a level reads. The level before it writes them, so two sets take turns."""
        return level % 2+2*electric

    def slow_slot(self, level, offset, j):
        kind = self.real4 if self.W > 1 else self.real2
        return f'(({kind}*)(S+{self.slow_at+(level*self.slow_words+4*j)*self.used}))[tid{offset}]'

    def fast_slot(self, level, offset):
        return f'(({self.real2}*)(S+{self.fast_at+level*self.used*2}))[tid{offset}]'

    def delay_slot(self, level, lane):
        return f'(({self.real4}*)(S+{self.delay_at+4*(level-2)*self.used*self.W}))[tid+{lane*self.used}]'

    def entry(self, code):
        return f'(({self.real4}*)(S+{self.table_at}))[{code}]'

    def declare(self, name, count=3):
        return f'{self.real} '+', '.join(f'{name}{c} = 0' for c in range(count))+';'

    def lane_of(self, axis, lane):
        return lane if axis == self.k.fast else 0

    def memory_at(self, axis, x, lane, row=None):
        """Index into the CPML memory of an axis."""
        k = self.k
        if axis == 0:
            return f'{row}*{k.plane}+row+{lane}'
        rows = k.pml[axis][2]
        if axis == k.fast:
            return f'(({x})*{k.ns}+s)*{rows}+r{axis}{lane}'
        return f'(({x})*{rows}+r{axis}0)*{k.width}+f0+{lane}'

    # Setup of a thread

    def setup(self):
        k, r, W = self.k, self.region, self.W
        ns, width = k.ns, k.width
        out = [f'if (tid >= {self.used}) return;', f'const int tf = tid % {self.runs}, ts = tid/{self.runs};',
               f'const int* us = slow{self.index}[b/{len(r.fast)}]; const int* uf = fast{self.index}[b % {len(r.fast)}];',
               f'int s = us[0]+ts, f0 = uf[0]+tf*{W};',
               'const bool own = s >= us[1] && s < us[2] && f0 >= uf[1] && f0 < uf[2];']
        if k.periodic[k.slow]:
            out.append(f's = ((s % {ns})+{ns}) % {ns};')
        if k.periodic[k.fast]:
            out.append(f'f0 = ((f0 % {width})+{width}) % {width};')
        out.append(f'const int row = s*{width}+f0;')
        # A tile that holds a whole periodic axis closes on itself.
        self.next_s, self.last_s, self.next_f, self.last_f = f'+{self.runs}', f'-{self.runs}', '+1', '-1'
        if r.rows == ns and k.periodic[k.slow]:
            out.append(f'const int up_s = ts < {r.rows-1} ? {self.runs} : {(1-r.rows)*self.runs}, down_s = ts ? {-self.runs} : {(r.rows-1)*self.runs};')
            self.next_s, self.last_s = '+up_s', '+down_s'
        if r.cells == width and k.periodic[k.fast]:
            out.append(f'const int up_f = tf < {self.runs-1} ? 1 : {1-self.runs}, down_f = tf ? -1 : {self.runs-1};')
            self.next_f, self.last_f = '+up_f', '+down_f'
        for forward in (0, 1):
            for axis in (k.slow, k.fast):
                if (bool(forward), axis) not in k.grid.metric:
                    continue
                n, wall = k.shape[axis], _literal(k.grid.metric[bool(forward), axis][1], self.real)
                for lane in self.lanes if axis == k.fast else (0,):
                    u = f'(f0+{lane})' if axis == k.fast else 's'
                    value = (f'{u} < {n-1} ? metric1{axis}[{u}] : {wall}' if forward
                             else f'{u} > 0 && {u} < {n} ? metric0{axis}[{u}-1] : {wall}')
                    out.append(f'const {self.real} m{axis}{forward}{lane} = {value};')
        for axis in self.side_pml:
            low, high, rows, kappa = k.pml[axis]
            n = k.shape[axis]
            for lane in self.lanes if axis == k.fast else (0,):
                u = f'(f0+{lane})' if axis == k.fast else 's'
                out += [f'const bool in{axis}{lane} = {u} < {low} || ({u} >= {n-high} && {u} < {n});',
                        f'const int r{axis}{lane} = !in{axis}{lane} ? {rows} : ({u} < {low} ? {u} : {u}-{n-rows});']
                out += [f'const {self.real} c{axis}{lane}{j} = coefficient{axis}[6*r{axis}{lane}+{j}];' for j in self.coefficient_set(axis)]
        return out+self.event_masks()+self.state()

    def coefficient_set(self, axis):
        return (0, 1, 2, 3, 4, 5) if self.k.pml[axis][3] else (0, 1, 3, 4)

    def state(self):
        """Registers of a run: H of level t on plane q (hp), E on plane q (ep), the entering plane (h_, e_)."""
        T, out = self.T, []
        for lane in self.lanes:
            out += [self.declare(f'hp{t}{lane}_') for t in range(T)]+[self.declare(f'ep{t}{lane}_') for t in range(1, T+1)]
            out += [self.declare(f'h_{lane}_'), self.declare(f'e_{lane}_')]
            out += [f'{self.real4} g{axis}{lane} = {self.zero};' for axis in self.side_pml]
            out += [f'{self.real4} u{axis}{t}{lane} = {self.zero};' for axis in self.side_pml for t in range(1, T)]
        if self.k.palette:
            out.append('unsigned int code = 0, '+', '.join(f'code{t} = 0' for t in range(T))+';')
        else:
            out += [self.declare(f'k{lane}_') for lane in self.lanes]
            out += [self.declare(f'k{t}{lane}_') for t in range(T) for lane in self.lanes]
        return out

    @property
    def zero(self):
        return f'make_{self.real4}(0, 0, 0, 0)'

    # Sources and recorders

    def event_masks(self):
        """One bit per source and per recorder that touches the run of this thread."""
        k, out = self.k, []
        near = f's >= {{t}}[m][2] && s < {{t}}[m][3] && f0+{self.W-1} >= {{t}}[m][4] && f0 < {{t}}[m][5]'
        if any(k.driven.values()):
            out.append('unsigned int driven = 0;')
        if any(k.recorded.values()):
            out.append('unsigned int recorded = 0;')
        self.bits, bit = {}, 0
        for family in 'EH':
            if k.driven[family]:
                self.bits[f'source{family}'] = bit
                out.append(f'for (int m = 0; m < {k.driven[family]}; ++m) if ({near.format(t="source"+family)}) driven |= 1u << (m+{bit});')
                bit += k.driven[family]
        bit = 0
        for family in 'EH':
            points, boxes = len(k.tables[f'point{family}']), len(k.tables[f'box{family}'])
            if points:
                self.bits[f'point{family}'] = bit
                table = f'point{family}'
                out.append(f'for (int m = 0; m < {points}; ++m) if (own && s == {table}[m][1] && {table}[m][2] >= f0 && {table}[m][2] < f0+{self.W}) recorded |= 1u << (m+{bit});')
                bit += points
            if boxes:
                self.bits[f'box{family}'] = bit
                out.append(f'for (int m = 0; m < {boxes}; ++m) if (own && {near.format(t="box"+family)}) recorded |= 1u << (m+{bit});')
                bit += boxes
        return out

    def _planes(self, table, x, width=2):
        """Quick test of the x range that a table covers."""
        rows = self.k.tables[table]
        low, high = min(r[0] for r in rows), max(r[1] if width == 2 else r[0]+1 for r in rows)
        return f'(unsigned int)({x}-{low}) < {high-low}u'

    def inject(self, family, name, level, x):
        k, table = self.k, f'source{family}'
        count = k.driven[family]
        if not count:
            return []
        bit, d = self.bits[table], f'{table}[m]'
        out = [f'if ((driven & {((1 << count)-1) << bit}u) && {self._planes(table, x)}) for (int m = 0; m < {count}; ++m)',
               f'if ((driven >> (m+{bit}) & 1u) && {x} >= {d}[0] && {x} < {d}[1]) {{',
               f'const {self.real} value = wave[{d}[7]+step0+{level-1}];']
        for lane in self.lanes:
            out.append(f'if (f0+{lane} >= {d}[4] && f0+{lane} < {d}[5]) {{ if ({d}[6] == 0) {name}{lane}_0 += value; '
                       f'else if ({d}[6] == 1) {name}{lane}_1 += value; else {name}{lane}_2 += value; }}')
        return out+['}']

    def record(self, family, name, level, x, plane):
        k, out = self.k, []
        if not k.recorded[family]:
            return []
        points, boxes = f'point{family}', f'box{family}'
        first = min(self.bits[t] for t in (points, boxes) if k.tables[t])
        mask = ((1 << k.recorded[family])-1) << first
        out.append(f'if ((recorded & {mask}u) && {plane} >= x0 && {plane} < x1) {{')
        if k.tables[points]:
            d, bit = f'{points}[m]', self.bits[points]
            out.append(f'if ({self._planes(points, x, 1)}) for (int m = 0; m < {len(k.tables[points])}; ++m) if ((recorded >> (m+{bit}) & 1u) && {x} == {d}[0]) {{')
            for lane in self.lanes:
                out.append(f'if (f0+{lane} == {d}[2]) traces[(long long)(step0+{level-1})*{len(k.points)}+{d}[4]] = '
                           f'{d}[3] == 0 ? {name}{lane}_0 : ({d}[3] == 1 ? {name}{lane}_1 : {name}{lane}_2);')
            out.append('}')
        if k.tables[boxes]:
            d, bit = f'{boxes}[m]', self.bits[boxes]
            out += [f'if ({self._planes(boxes, x)}) for (int m = 0; m < {len(k.tables[boxes])}; ++m) if ((recorded >> (m+{bit}) & 1u) && {x} >= {d}[0] && {x} < {d}[1]) {{',
                    f'{self.real}* to = ring+(long long)(slot+{level-1})*{k.stride}+(({x}-{d}[0])*({d}[3]-{d}[2])+(s-{d}[2]))*({d}[5]-{d}[4])+(f0-{d}[4]);']
            used = [c for c in range(3) if any(row[6+c] >= 0 for row in k.tables[boxes])]
            for lane in self.lanes:
                stores = ' '.join(f'if ({d}[{6+c}] >= 0) to[{d}[{6+c}]+{lane}] = {name}{lane}_{c};' for c in used)
                out.append(f'if (f0+{lane} >= {d}[4] && f0+{lane} < {d}[5]) {{ {stores} }}')
            out.append('}')
        return out+['}']

    # Memory traffic

    def load_fields(self, x, steady):
        """Plane x of H, the material codes and E into the entering registers."""
        k, W, v = self.k, self.W, self.vector
        at = f'({x})' if steady or not k.periodic[0] else f'around({x})'
        out = [f'{{ const int xx = {at};']

        def plane(array, name):
            kind = {4: self.real4, 2: self.real2}.get(v)
            lines = [f'{{ const {self.real}* a = {array}+xx*{3*k.plane}+row;']
            for c in range(3):
                if v == 1:
                    lines += [f'{name}{lane}_{c} = a[{c*k.plane+lane}];' for lane in self.lanes]
                    continue
                for j in range(W//v):
                    lines.append(f'{{ const {kind} v = *(const {kind}*)(a+{c*k.plane+j*v}); '
                                 + ' '.join(f'{name}{j*v+m}_{c} = v.{"xyzw"[m]};' for m in range(v))+' }')
            return lines+['}']
        out += plane('Hi', 'h_')
        if not k.palette:
            out += plane('gain', 'k')
        elif W == 4 and v == 4:
            out.append(f'code = *(const unsigned int*)(codes+xx*{k.plane}+row);')
        else:
            out.append('code = '+' | '.join(f'((unsigned int)codes[xx*{k.plane}+row+{lane}] << {8*lane})' for lane in self.lanes)+';')
        return out+plane('Ei', 'e_')+['}']

    def load_memory(self, x, steady):
        """CPML memory of the tile axes for plane x (H terms: plane x-1)."""
        at = f'({x})' if steady or not self.k.periodic[0] else f'around({x})'
        return [f'if (in{axis}{self.lane_of(axis, lane)}) g{axis}{lane} = psi{axis}i[{self.memory_at(axis, at, lane)}];'
                for axis in self.side_pml for lane in self.lanes]

    def store_fields(self, array, name, x, plane, steady):
        k, W, v = self.k, self.W, self.vector
        out = [f'if ({"own" if steady else f"own && {plane} >= x0 && {plane} < x1"}) {{', f'{self.real}* a = {array}+({x})*{3*k.plane}+row;']
        for c in range(3):
            if v == 1:
                out += [f'a[{c*k.plane+lane}] = {name}{lane}_{c};' for lane in self.lanes]
            else:
                kind = {4: self.real4, 2: self.real2}[v]
                out += [f'*({kind}*)(a+{c*k.plane+j*v}) = make_{kind}('+', '.join(f'{name}{j*v+m}_{c}' for m in range(v))+');' for j in range(W//v)]
        return out+['}']

    def share(self, level, name, last):
        """Publish one field of the run for the neighbours: E for the lower ones, H (last cell) for the upper ones."""
        k, W, out = self.k, self.W, []
        if k.ns > 1:
            a, b = self.cross[k.slow]
            words = [f'{name}{lane}_{a}' for lane in self.lanes]+[f'{name}{lane}_{b}' for lane in self.lanes]
            if W == 1:
                out.append(f'{self.slow_slot(level, "", 0)} = make_{self.real2}({words[0]}, {words[1]});')
            else:
                out += [f'{self.slow_slot(level, "", j)} = make_{self.real4}({", ".join(words[4*j:4*j+4])});' for j in range(W//2)]
        a, b = self.cross[k.fast]
        end = W-1 if last else 0
        return out+[f'{self.fast_slot(level, "")} = make_{self.real2}({name}{end}_{a}, {name}{end}_{b});']

    # Arithmetic

    def curl(self, t, forward, steady):
        """(loads from the neighbours, curl statements c{lane}_{component}) of E (forward: H) at level t."""
        k, W, real, g = self.k, self.W, self.real, self.k.grid
        tag, x = ('b', 'xq') if forward else ('a', 'xp')
        level = self.place(t, forward)
        here = f'ep{t}' if forward else ('h_' if t == 1 else f'hn{t-1}')
        beside = f'en{t}' if forward else f'hp{t-1}'                      # the neighbouring plane along x
        loads, out = [], []
        if k.ns > 1:
            offset = self.next_s if forward else self.last_s
            if W == 1:
                loads.append(f'const {self.real2} v{tag}0 = {self.slow_slot(level, offset, 0)};')
            else:
                loads += [f'const {self.real4} v{tag}{j} = {self.slow_slot(level, offset, j)};' for j in range(W//2)]
        loads.append(f'const {self.real2} v{tag}f = {self.fast_slot(level, self.next_f if forward else self.last_f)};')

        def neighbour(axis, lane, component):
            if axis == 0:
                return f'{beside}{lane}_{component}'
            if axis == k.slow:
                word = self.cross[axis].index(component)*W+lane
                return f'v{tag}{word//4}.{"xyzw"[word % 4]}'
            j = lane+1 if forward else lane-1
            if 0 <= j < W:
                return f'{here}{j}_{component}'
            return f'v{tag}f.{"xy"[self.cross[axis].index(component)]}'

        for lane in self.lanes:
            sums = {0: [], 1: [], 2: []}
            for axis, component, output, sign in CURL_TERMS:
                n = k.shape[axis]
                if n == 1:
                    continue
                name = f'd{axis}{component}{lane}'
                position = {0: x, k.slow: 's', k.fast: f'(f0+{lane})'}[axis]
                value = f'{here}{lane}_{component}'
                difference = (f'{neighbour(axis, lane, component)} - {value}' if forward else f'{value} - {neighbour(axis, lane, component)}')
                inside = f'{position} < {n-1}' if forward else f'{position} > 0'
                guarded = not k.periodic[axis] and (not steady if axis == 0 else self.wall[axis])
                metric = g.metric.get((forward, axis))
                if metric and axis == 0:
                    scale = f'metric{int(forward)}0[{position}{"" if forward else "-1"}]'
                    if not steady and not guarded:
                        scale = f'({inside} ? {scale} : {_literal(metric[1], real)})'
                    difference = f'({difference})*{scale}'
                elif metric:
                    difference = f'({difference})*m{axis}{int(forward)}{self.lane_of(axis, lane)}'
                if guarded:
                    outside = f'({real})0'
                    if forward and axis in g.pec_upper:
                        outside = f'-{_literal(g.pec_upper[axis], real)}*{value}'
                    if not forward and axis in g.pmc_lower:
                        outside = f'2*{_literal(g.pmc_lower[axis], real)}*{value}'
                    difference = f'{inside} ? {difference} : {outside}'
                out.append(f'{real} {name} = {difference};')
                if axis in self.pml and not (axis == 0 and steady):
                    out.append(self.stretch(t, forward, axis, lane, name, TERMS[axis].index((axis, component, output, sign)), steady))
                sums[output].append((sign, name))
            for output, terms in sums.items():
                # First the added difference, then the subtracted one, as c += d and c -= d on c = 0 give.
                terms = sorted(terms, key=lambda term: -term[0])
                total = ''.join(('' if j == 0 and sign > 0 else ' + ' if sign > 0 else '-' if j == 0 else ' - ')+name for j, (sign, name) in enumerate(terms))
                out.append(f'const {real} c{lane}_{output} = {total or 0};')
        return loads, out

    def stretch(self, t, forward, axis, lane, name, term, steady):
        """One CPML derivative: memory = b*memory + c*d, d = d/kappa + memory."""
        word = 'xyzw'[term+2*forward]
        old = f'{"g" if t == 1 else "o"}{axis}{lane}.{word}'
        b, c, scale = ((f'cx{t}{3*forward+j}' if axis == 0 else f'c{axis}{self.lane_of(axis, lane)}{3*forward+j}') for j in range(3))
        # The planes q = -1 and p = nx beyond the walls keep their zero memory.
        exists = '' if self.k.periodic[0] else ' && q >= 0' if forward else f' && p < {self.k.shape[0]}'
        kept = 'memory' if steady else f'on{exists} ? memory : {old}'
        scaled = f'{name}*{scale}' if self.k.pml[axis][3] else name
        return f'{{ const {self.real} memory = {old}*{b} + {c}*{name}; n{axis}{t}{lane}.{word} = {kept}; {name} = {scaled} + memory; }}'

    def iteration(self, steady):
        """All levels at position i. `steady`: no wall, CPML, wrap or chunk end along x, and a full pass."""
        k, T, real = self.k, self.T, self.real
        nx, out = k.shape[0], []
        axes = self.side_pml if steady else self.pml
        wrap = (lambda e: f'around({e})') if k.periodic[0] and not steady else (lambda e: f'({e})')
        if steady and k.pace:
            out += ['if (tid == 0) {', 'progress[me] = i+1;']
            for j, beside in enumerate(('me-1', 'me+1', f'me-{len(self.region.fast)}', f'me+{len(self.region.fast)}')):
                out.append(f'while (seen{j} && i-seen{j} >= {k.pace}) seen{j} = progress[{beside}];')
            for j, beside in enumerate(('me-1', 'me+1', f'me-{len(self.region.fast)}', f'me+{len(self.region.fast)}')):
                out.append(f'seen{j} = progress[{beside}];')
            out.append('}')
        if k.palette:
            out.append('code0 = code;')
        else:
            out += [f'k0{lane}_{c} = k{lane}_{c};' for lane in self.lanes for c in range(3)]
        for t in range(1, T+1):
            out += [f'// level {t}', '__syncthreads();']
            out += [self.declare(f'en{t}{lane}_') for lane in self.lanes]+[self.declare(f'hn{t}{lane}_') for lane in self.lanes]
            out += [f'{self.real4} n{axis}{t}{lane} = {self.zero};' for axis in axes for lane in self.lanes]
            out.append(f'const int p{t} = i-{t-1};')
            if 0 in axes:
                low, high, rows, _ = k.pml[0]
                out.append(f'const bool inx{t} = p{t} >= 0 && (p{t} < {low} || (p{t} >= {nx-high} && p{t} < {nx})); '
                           f'const int rx{t} = inx{t} ? (p{t} < {low} ? p{t} : p{t}-{nx-rows}) : {rows};')
            out.append(f'{{ const int p = p{t}, q = p-1, xp = {wrap("p")}, xq = {wrap("q")};')
            if not steady:
                out.append(f'const bool on = {t} <= steps;')
            if 0 in axes:
                out += [f'const {real} cx{t}{j} = coefficient0[6*rx{t}+{j}];' for j in self.coefficient_set(0)]
                for lane in self.lanes:
                    place = f'psi0i[{self.memory_at(0, None, lane, "rx1")}]' if t == 1 else self.delay_slot(t, lane)
                    out.append(f'{self.real4} {"g" if t == 1 else "o"}0{lane} = {self.zero}; if (inx{t}) {"g" if t == 1 else "o"}0{lane} = {place};')
            if t > 1:
                out += [f'const {self.real4} o{axis}{lane} = u{axis}{t-1}{lane};' for axis in self.side_pml for lane in self.lanes]
            electric, curl_h = self.curl(t, False, steady)
            magnetic, curl_e = self.curl(t, True, steady)
            out += electric
            if k.palette:
                out += [f'const {self.real4} gain{lane} = {self.entry(f"(code{t-1} >> {8*lane}) & 255u")};' for lane in self.lanes]
            out += magnetic+curl_h
            for lane in self.lanes:
                for c in range(3):
                    old = f'e_{lane}_{c}' if t == 1 else f'eo{t-1}{lane}_{c}'
                    gain = f'gain{lane}.{"xyz"[c]}' if k.palette else f'k{t-1}{lane}_{c}'
                    new = f'{old} + {gain}*c{lane}_{c}'
                    out.append(f'en{t}{lane}_{c} = {new if steady else f"on ? {new} : {old}"};')
            out += self.when(steady, self.inject('E', f'en{t}', t, 'xp')+self.record('E', f'en{t}', t, 'xp', 'p'))
            out += ['{', *curl_e]
            for lane in self.lanes:
                for c in range(3):
                    old = f'hp{t-1}{lane}_{c}'
                    new = f'{old} - cm*c{lane}_{c}'
                    out.append(f'hn{t}{lane}_{c} = {new if steady else f"on ? {new} : {old}"};')
            out += self.when(steady, self.inject('H', f'hn{t}', t, 'xq')+self.record('H', f'hn{t}', t, 'xq', 'q'))+['}']
            if t == 1:
                # The next plane arrives while the other levels are computed.
                out += [f'hp0{lane}_{c} = h_{lane}_{c};' for lane in self.lanes for c in range(3)]
                load = self.load_fields('i+1', steady)
                memory = self.load_memory('i+1', steady)
                if not steady:
                    # The H terms of the last plane are kept one plane further.
                    load = [f'if (i+1 < i1{"" if k.periodic[0] else f" && i+1 < {nx}"}) {{', *load, '}']
                    memory = [f'if (i+1 < i1{"" if k.periodic[0] else f" && i+1 <= {nx}"}) {{', *memory, '}'] if memory else []
                out += load+memory
            if t == T:
                out += self.store_fields('Eo', f'en{t}', 'xp', 'p', steady)+self.store_fields('Ho', f'hn{t}', 'xq', 'q', steady)
                mine = 'own' if steady else 'own && p > x0 && p <= x1' if k.periodic[0] else 'own && ((p > x0 && p <= x1) || p == 0)'
                for axis in axes:
                    for lane in self.lanes:
                        inside = f'inx{t}' if axis == 0 else f'in{axis}{self.lane_of(axis, lane)}'
                        out.append(f'if ({mine} && {inside}) psi{axis}o[{self.memory_at(axis, "xp", lane, f"rx{t}")}] = n{axis}{t}{lane};')
            out.append('}')
            if t > 1:
                if 0 in axes:
                    out.append(f'if (inx{t-1}) {{ '+' '.join(f'{self.delay_slot(t, lane)} = n0{t-1}{lane};' for lane in self.lanes)+' }')
                out += [f'u{axis}{t-1}{lane} = n{axis}{t-1}{lane};' for axis in self.side_pml for lane in self.lanes]
                out += [f'hp{t-1}{lane}_{c} = hn{t-1}{lane}_{c};' for lane in self.lanes for c in range(3)]
            out += [f'const {real} eo{t}{lane}_{c} = ep{t}{lane}_{c}; ep{t}{lane}_{c} = en{t}{lane}_{c};' for lane in self.lanes for c in range(3)]
            following = t % T+1
            if (t-following) % 2 == 0:
                out.append('__syncthreads();')            # the last of an odd number of levels: both use the same set
            out += self.share(self.place(following, False), f'hn{t}' if t < T else 'h_', True)
            out += self.share(self.place(following, True), f'ep{following}', False)
        for t in range(T-1, 0, -1):
            out += [f'code{t} = code{t-1};'] if k.palette else [f'k{t}{lane}_{c} = k{t-1}{lane}_{c};' for lane in self.lanes for c in range(3)]
        return out

    @staticmethod
    def when(steady, lines):
        return lines if steady or not lines else ['if (on) {', *lines, '}']

    def lines(self):
        k, T = self.k, self.T
        nx, periodic = k.shape[0], k.periodic[0]
        low, high = k.pml[0][:2] if 0 in k.pml else (0, 0)
        out = self.setup()
        first = f'x0-{T-1}' if periodic else f'(x0 > {T-1} ? x0-{T-1} : 0)'
        out.append(f'const int i0 = {first}, i1 = x1+{T};')
        if k.palette:
            out += [f'for (int m = tid; m < {PALETTE+1}; m += {self.used}) {self.entry("m")} = table[m];', '__syncthreads();']
        start = 'around(i0-1)' if periodic else '(i0-1)'
        out.append(f'{"" if periodic else "if (i0 > 0) "}{{ const {self.real}* a = Hi+{start}*{3*k.plane}+row; '
                   + ' '.join(f'hp0{lane}_{c} = a[{c*k.plane+lane}];' for lane in self.lanes for c in range(3))+' }')
        out += self.load_fields('i0', False)+self.load_memory('i0', False)
        out += self.share(self.place(1, False), 'h_', True)+self.share(self.place(1, True), 'ep1', False)
        if k.pace:
            out.append(f'const int me = {k.margin}+blockIdx.x+blockIdx.y*(gridDim.x+{2*k.margin}); int seen0 = 0, seen1 = 0, seen2 = 0, seen3 = 0;')
        begin = max(low+T-1, T)
        out += [f'int s0 = x0+{T} > {begin} ? x0+{T} : {begin};', f'const int s1 = x1+{T-1} < {nx-high-1} ? x1+{T-1} : {nx-high-1};',
                f'if (steps < {T} || s1 <= s0) s0 = i1;', 'for (int i = i0; i < i1; ++i) {', 'if (i == s0) {', '#pragma unroll 1',
                'for (; i < s1; ++i) {', *self.iteration(True), '}', *(['if (tid == 0) progress[me] = 0;'] if k.pace else []), '}',
                *self.iteration(False), '}']
        return out


def material_codes(inverse, limit=PALETTE):
    """(uint8 code per cell, distinct triples) of an inverse permittivity (..., 3), or None above `limit` triples."""
    cells = inverse.reshape(-1, 3)
    words = cells.view(torch.int64 if inverse.dtype == torch.float64 else torch.int32)
    mix = torch.tensor([-7046029254386353131, 4354685564936845355, -8663945395140668459], device=inverse.device)
    size = 2**18                                              # cells per batch: the keys take about 80 bytes per cell

    def keys(start):
        return (words[start:start+size].to(torch.int64)*mix).sum(dim=1)
    table = torch.empty(0, dtype=torch.int64, device=inverse.device)
    for start in range(0, len(cells), size):
        batch = keys(start)
        if len(table):
            place = torch.searchsorted(table, batch).clamp_(max=len(table)-1)
            batch = batch[table[place] != batch]
        if len(batch):
            table = torch.unique(torch.cat((table, torch.unique(batch))))
            if len(table) > limit:
                return None
    codes = torch.empty(len(cells), dtype=torch.uint8, device=inverse.device)
    values = torch.zeros((len(table), 3), dtype=inverse.dtype, device=inverse.device)
    for start in range(0, len(cells), size):
        place = torch.searchsorted(table, keys(start))
        values[place] = cells[start:start+size]
        codes[start:start+size] = place
    for start in range(0, len(cells), size):
        if not torch.equal(values[codes[start:start+size].long()], cells[start:start+size]):
            return None                                       # two triples share a key
    return codes, values


class PlaneSpectra:
    """Online DFT of the frequency planes from the recorded field boxes, several time steps per launch.

    The terms, their precision and their order are those of cuda_monitors.FusedFrequencyPlanes.
    """
    def __init__(self, monitors, first=0):
        self.monitors, self.first = list(monitors), first     # first: its first box in the kernel
        self.boxes, self.places = [], []
        for m in self.monitors:
            self.places.append(self._support(m))

    def _support(self, monitor):
        """Boxes that hold every interpolation corner of a plane; per component the box and the corner cells."""
        shape = monitor.grid.E.shape[:3]
        normal, places = 'xyz'.index(monitor.monitor.normal), [None]*len(monitor.components)
        for family in 'EH':
            columns = [k for k, name in enumerate(monitor.components) if name[0] == family]
            if not columns:
                continue
            cells = {k: self._cells(monitor.maps[k][0], shape) for k in columns}
            ends = []
            for axis in range(3):
                used = torch.unique(torch.cat([torch.unique(cells[k][axis]) for k in columns])).tolist()
                groups = [[used[0], used[0]+1]]
                for v in used[1:]:
                    # Planes on both sides of a periodic seam would span the whole axis.
                    if axis == normal and v > groups[-1][1]:
                        groups.append([v, v+1])
                    else:
                        groups[-1][1] = v+1
                ends.append(groups)
            first = len(self.boxes)
            for group in ends[normal]:
                box = [tuple(ends[axis][0]) for axis in range(3)]
                box[normal] = tuple(group)
                self.boxes.append((family, [('XYZ'.index(monitor.components[k][1].upper())) for k in columns], tuple(box)))
            for order, k in enumerate(columns):
                places[k] = first, len(ends[normal]), order, cells[k]
        return places

    @staticmethod
    def _cells(index, shape):
        cell = index//3
        return cell//(shape[1]*shape[2]), (cell//shape[2]) % shape[1], cell % shape[2]

    def bind(self, kernel, counter, batch):
        """Compile for the ring of a YeePass with `batch` slots and create the index tables."""
        import cupy
        self.cp, self.kernel, self.device, self.batch = cupy, kernel, kernel.device, batch
        first = self.monitors[0]
        real, spectral = kernel.real, 'double' if first.value.dtype == torch.complex128 else 'float'
        rows, sizes, groups, self.owners = [], [], {}, []
        for m, places in zip(self.monitors, self.places):
            key = m.frequency.tobytes(), m.grid.time_step
            if key not in groups:
                phase = torch.zeros((self.batch, len(m.frequency), 4), device=counter.device, dtype=first.value.real.dtype)
                groups[key] = m.omega, m.half_phase, phase
            index = torch.cat([self._offsets(place) for place in places]).to(torch.int32).contiguous()
            weight = torch.cat([w for _, w in m.maps]).contiguous()
            arrays = [index, weight, m.value, *m.windows, groups[key][2]]
            self.owners += arrays
            rows.append([a.data_ptr() for a in arrays])
            sizes.append([m.value.shape[1], len(m.frequency), m.maps[0][0].shape[0], len(m.components),
                          sum(c[0] == 'E' for c in m.components), m.monitor.time_downsample])
        phases = [[w.data_ptr(), h.data_ptr(), phase.data_ptr(), phase.shape[1]] for w, h, phase in groups.values()]
        self.owners += [t for group in groups.values() for t in group]
        table, sizes_, phases_ = (torch.tensor(v, device=counter.device, dtype=torch.int64) for v in (rows, sizes, phases))
        self.owners += [table, sizes_, phases_]
        self.samples = max(n*nc for n, _, _, nc, _, _ in sizes)
        self.frequencies = max(phase.shape[1] for _, _, phase in groups.values())
        self.groups = len(groups)
        source = SPECTRA.replace('REAL', real).replace('SPECTRAL_', spectral).replace('BATCH', str(self.batch)).replace('STRIDE', f'{kernel.stride}LL')
        with cupy.cuda.Device(self.device), kernel._stream():
            self.accumulate, self.module = _compile(source, self.device, cupy.cuda.Device(self.device).compute_capability, 'accumulate_planes')
            self.phase = self.module.get_function('spectral_phases')
            self.table, self.sizes, self.phase_table, self.counter = (cupy.from_dlpack(t) for t in (table, sizes_, phases_, counter))
            self.ring = _direct_cuda_view(cupy, kernel.ring)

    def _offsets(self, place):
        first, count, order, (x, y, z) = place
        offset = torch.zeros_like(x)
        for b in range(first, first+count):
            (x0, x1), (y0, y1), (z0, z1) = self.boxes[b][2]
            start, size = self.kernel.offsets[self.first+b]
            here = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & (z >= z0) & (z < z1)
            offset = torch.where(here, start+order*size+((x-x0)*(y1-y0)+(y-y0))*(z1-z0)+(z-z0), offset)
        return offset

    def launch(self, shift, count):
        """Add the steps counter+shift .. counter+shift+count-1, recorded in the ring slots 0 .. count-1."""
        i32 = np.int32
        with self.cp.cuda.Device(self.device), self.kernel._stream():
            self.phase(((self.frequencies*count+127)//128, self.groups), (128,), (self.phase_table, self.counter, i32(shift), i32(count)))
            self.accumulate(((self.samples+255)//256, len(self.monitors)), (256,),
                            (self.table, self.sizes, self.counter, self.ring, i32(shift), i32(count)))


SPECTRA = r'''
typedef REAL real;
typedef SPECTRAL_ spectral;
extern "C" __global__ void spectral_phases(const long long* groups, const long long* counter, int shift, int count) {
    const long long* row = groups+4*blockIdx.y;
    const int nf = (int)row[3], i = blockIdx.x*blockDim.x+threadIdx.x, k = i/nf, f = i%nf;
    if (k >= count) return;
    const double* omega = (const double*)row[0];
    const spectral* half = (const spectral*)row[1];
    spectral* phase = (spectral*)row[2]+4*(long long)i;
    double si, co;
    sincos(omega[2*f+1]*(double)(counter[0]+shift+k+1), &si, &co);
    const spectral er = (spectral)co, ei = (spectral)si;
    phase[0] = er; phase[1] = ei;
    phase[2] = er*half[2*f]-ei*half[2*f+1];
    phase[3] = er*half[2*f+1]+ei*half[2*f];
}
extern "C" __global__ void accumulate_planes(const long long* table, const long long* sizes, const long long* counter,
                                             const real* __restrict__ ring, int shift, int count) {
    const long long* row = table+6*blockIdx.y;
    const long long* size = sizes+6*blockIdx.y;
    const long long n = size[0], i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    const int nf = (int)size[1], corners = (int)size[2], nc = (int)size[3], every = (int)size[5];
    if (i >= n*nc) return;
    const int c = (int)(i%nc), magnetic = c >= size[4];
    const long long p = i/nc, step = counter[0]+shift;
    const int* index = (const int*)row[0]+c*corners*n+p;
    const real* weight = (const real*)row[1]+c*corners*n+p;
    const real* window = (const real*)row[3+magnetic]+step;
    real value[BATCH];
#pragma unroll
    for (int k = 0; k < BATCH; ++k) value[k] = 0;
    for (int j = 0; j < corners; ++j) {
        const long long at = index[j*n];
        const real w = weight[j*n];
#pragma unroll
        for (int k = 0; k < BATCH; ++k) if (k < count) value[k] += ring[k*STRIDE+at]*w;
    }
#pragma unroll
    for (int k = 0; k < BATCH; ++k) if (k < count) value[k] = value[k]*window[k];
    const int first = (int)((every-step%every)%every);
    spectral* out = (spectral*)row[2]+2*i;
    const spectral* phase = (const spectral*)row[5]+2*magnetic;
    for (int f = 0; f < nf; ++f, out += 2*n*nc, phase += 4) {
        spectral re = out[0], im = out[1];
#pragma unroll
        for (int k = 0; k < BATCH; ++k) if (k < count && (every == 1 || k%every == first)) {
            re += phase[4*(long long)k*nf]*value[k];
            im += phase[4*(long long)k*nf+1]*value[k];
        }
        out[0] = re; out[1] = im;
    }
}
'''


class MultistepRun:
    """The time loop of a resident run in passes of up to T steps.

    The grid arrays E and H are valid after finish(); before that view() gives the current fields as [x][y][z].
    """
    def __init__(self, kernel, spectra, counter, traces, *, graph=True):
        self.kernel, self.spectra, self.counter = kernel, spectra, counter
        grid = self.grid = kernel.grid
        self.T = kernel.T
        # Without padding the grid arrays are one of the two banks. They are zero, which holds in either memory order.
        self.shared_bank = kernel.width == kernel.nf
        codes = material_codes(grid.inverse_permittivity)
        self.batch = self._admit(codes is not None)
        self.width = self.batch*(64//self.batch)              # steps of one captured graph at most
        buffers = None
        if self.shared_bank:
            buffers = {name: [field.view(-1), torch.zeros_like(field).view(-1)] for name, field in (('E', grid.E), ('H', grid.H))}
        kernel.allocate(counter=counter, traces=traces, slots=self.batch, codes=codes, buffers=buffers)
        for spectra in self.spectra:
            spectra.bind(kernel, counter, self.batch)
        self.graphs = {} if graph else None
        self.stream = torch.cuda.Stream() if graph else None
        self.replays = 0

    def _admit(self, palette):
        """Recorded steps per DFT launch that fit the free memory beside the second bank, the material and CPML arrays."""
        from .cuda_memory import cuda_budget_limit
        k = self.kernel
        nx, real = k.shape[0], k.dtype.itemsize
        cells = nx*k.plane
        rows = [k.pml[axis][2] if axis in k.pml else 0 for axis in range(3)]
        required = (real*6*cells*(1 if self.shared_bank else 2)+(2*cells if palette else 3*real*cells)
                    + 8*real*(rows[0]*k.plane+(nx+1)*(rows[k.slow]*k.width+rows[k.fast]*k.ns))+32*2**20)
        recorded = sum(len(components)*math.prod(b-a for a, b in box) for _, components, box in k.boxes)
        for count in range(max(1, 16//k.T), 0, -1):
            size = required+count*k.T*recorded*real
            if size <= cuda_budget_limit(k.tensor_device, size):
                return count*k.T
        raise Unsupported(f'this grid within the free GPU memory: it needs {required/2**30:.2f} GiB more')

    def schedule(self, steps, barriers=()):
        """(completed steps, steps to advance), stopping at every host barrier."""
        completed = 0
        for end in sorted(set(barriers) | {steps}):
            if not 0 < end <= steps:
                raise ValueError('Observation barriers must lie within the run.')
            while completed < end:
                advance = min(self.width, end-completed)
                completed += advance
                yield completed, advance

    def _launch(self, count):
        done = filled = 0
        while done < count:
            steps = min(self.T, count-done)
            self.kernel.launch(steps, done, filled)
            done, filled = done+steps, filled+steps
            if done == count or filled+min(self.T, count-done) > self.batch:
                for spectra in self.spectra:
                    spectra.launch(done-filled, filled)
                filled = 0
        self.counter.add_(count)

    def advance(self, count):
        if self.graphs is None:
            return self._launch(count)
        key = count, self.kernel.parity
        if key not in self.graphs:
            self.stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(self.stream):
                graph.capture_begin()
                self._launch(count)
                graph.capture_end()
            self.graphs[key] = graph, self.kernel.parity
        graph, self.kernel.parity = self.graphs[key]
        graph.replay()
        self.replays += 1

    def banks(self):
        """(E, H, CPML memory) of both banks, for the state diagnostics."""
        k = self.kernel
        return [(k.fields['E'][bank], k.fields['H'][bank], [memory[bank] for memory in k.memory.values()]) for bank in (0, 1)]

    def view(self, family, component):
        """One component of the current fields as [x][y][z]."""
        field = self.kernel.view(family)[:, component]
        return field if self.kernel.slow == 1 else field.transpose(1, 2)

    def finish(self):
        """Write the current fields to the grid arrays."""
        for family, field in (('E', self.grid.E), ('H', self.grid.H)):
            order = (0, 2, 3, 1) if self.kernel.slow == 1 else (0, 3, 2, 1)
            current = self.kernel.view(family).permute(*order)
            if self.shared_bank and self.kernel.parity == 0:
                # The state lies in the memory of the grid array itself.
                spare = self.kernel.fields[family][1].view(field.shape)
                spare.copy_(current)
                current = spare
            field.copy_(current)


def validate_steps(value):
    if value != 'auto' and (isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_STEPS):
        raise ValueError(f"steps_per_launch must be 'auto' or an integer from 1 to {MAX_STEPS}.")
    return value


def _check_support(grid, monitors):
    from .cuda_kernels import resolve_cuda_kernel
    if not grid.is_torch or not grid.E.is_cuda:
        raise Unsupported('CPU runs')
    region = grid.region
    for reason, found in (
            ('the Torch kernels', resolve_cuda_kernel(region) != 'fused'),
            ('Bloch fields', grid.E.is_complex()),
            ('the Torch monitor kernels', monitors and resolve_cuda_kernel(region, 'cuda_monitor_kernel') != 'fused'),
            ('nonlocal operators', grid.constitutive is not None),
            ('dispersive materials', bool(grid.material_states)),
            ('subpixel interfaces', getattr(grid, 'subpixel', None) is not None),
            ('absorber faces', grid.absorber is not None),
            ('TFSF sources', bool(grid.incident_states)),
            ('stored upper PMC faces', bool(grid.pmc_upper))):
        if found:
            raise Unsupported(reason)


def prepare_run(grid, request, steps, sources, points, monitors, counter, traces, *, graph=True):
    """The MultistepRun of a resident run, or None where the per-step kernels stay.

    sources: {'E': [...], 'H': [...]} of (values, field, location, Bloch profile), points: [(component name, cell)].
    """
    if request == 1:
        return None
    try:
        _check_support(grid, monitors)
        if request == 'auto' and not _worthwhile(grid, steps, len(points)+len(monitors)):
            return None
        shape = grid.E.shape
        terms = {family: [(loc[3], tuple(i.indices(n)[:2] if isinstance(i, slice) else (int(i), int(i)+1) for i, n in zip(loc, shape[:3])), values)
                          for values, _, loc, _ in sources[family]] for family in 'EH'}
        places = [(name[0], 'xyz'.index(name[1].lower()), tuple(map(int, cell))) for name, cell in points]
        groups, spectra, boxes = {}, [], []
        for m in monitors:
            groups.setdefault(m.value.dtype, []).append(m)
        for group in groups.values():
            spectra.append(PlaneSpectra(group, len(boxes)))
            boxes += spectra[-1].boxes
        kernels, reason = [], None
        for count in range(2, MAX_STEPS+1) if request == 'auto' else (request,):
            try:
                kernels.append(YeePass(grid, count, sources=terms, points=places, boxes=boxes))
            except Unsupported as exc:
                reason = exc
        if not kernels:
            raise reason
        kernel = min(kernels, key=YeePass.seconds)
        if request == 'auto' and not _worthwhile(grid, 0, len(points)+len(monitors), kernel):
            return None
        return MultistepRun(kernel, spectra, counter, traces, graph=graph)
    except Unsupported as reason:
        if request != 'auto':
            raise ValueError(f'steps_per_launch={request} does not support {reason}. Use steps_per_launch="auto" or 1.') from None
        return None


def _worthwhile(grid, steps, recorders, kernel=None):
    """Whether several steps per launch save more time than their kernel takes to compile, summed over equal runs.

    Without a kernel: whether any kernel could."""
    import cupy
    region, attributes = grid.region, cupy.cuda.Device(grid.E.device.index).attributes
    per_step = _traffic(attributes, 21*grid.E.element_size()*math.prod(region.shape))
    faces = tuple(face.kind for axis in range(3) for face in region.boundaries.pair(axis))
    run = region.shape, faces, region.pml_cells, grid.E.dtype, recorders
    _elapsed[run] = _elapsed.get(run, 0.)+steps*per_step
    saved = _elapsed[run]*(1-(kernel.seconds()/per_step if kernel else 1/MAX_STEPS))
    return saved > COMPILE_SECONDS*(kernel.T*len(kernel.regions) if kernel else 2)
