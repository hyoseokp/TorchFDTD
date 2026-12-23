"""Several Yee/CPML time steps per CUDA launch, bitwise equal to the per-step kernels.

The per-step kernels (cuda_kernels.FusedYeeCUDA) read and write 84 bytes per cell and step in FP32 and are limited by
the memory bandwidth. One launch of the kernel below reads the fields of step n and writes those of step n+T, about
49 bytes per cell for all T steps together.

The cross-section (y, z) is cut into overlapping tiles. A block owns one tile and marches it along x. At position i,
level t = 1..T computes E of step n+t on plane p = i-t+1 and then H on plane q = p-1; the planes of level t-1 that this
needs are still in the registers of the block. A thread owns a run of consecutive cells along the fast tile axis. The
two field components that its neighbours need go through shared memory, or by shuffles along the fast axis, where the
neighbours are in the same warp. The outer T cells of a tile are computed from incomplete data: every cell is stored by
the one tile that holds it at least T cells from a cut edge.

In 2D, Ez with Hx and Hy and Hz with Ex and Ey do not act on each other. Each of these polarizations has blocks of its
own, which hold half as much per step in their registers. One without a source stays zero and is not computed. The loops
of these blocks take two positions per round, in which the planes change their registers without moves, and a tile in one
warp needs no barriers.

Every value is computed by the expressions of the per-step kernels in the same order. Inside a run the fast axis is
padded to a multiple of four cells and cut into strips of about 16 cells: the fields lie as F[strip][x][component][y][z].
A block then reads from the same few memory pages on its whole way along x. In the order of the grid every plane of a
large cross-section lies in pages of its own.
"""
from __future__ import annotations

import collections
import copy
import math
from functools import lru_cache
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch

from .boundaries import CURL_TERMS, absorber_faces
from .cuda_kernels import _compile, _direct_cuda_view
from .cuda_monitors import plane_blocks

TERMS = {axis: [term for term in CURL_TERMS if term[0] == axis] for axis in range(3)}
MAX_STEPS, FLAT_STEPS = 4, 8       # per launch, in 3D and in 2D
TABLE_BYTES = 3072                 # material table: a kernel argument, all of which take 4096 bytes at most before CUDA 12.1
EVENTS = 32                        # source terms, and separately recorded points, of one kernel
SLOTS = 64                         # samples of a plane that wait for one launch of its DFT at most
PLANES = 134, 100, 67, 50, 40, 32, 24, 17, 12, 8, 6, 4      # block lengths; the neighbouring blocks of a large grid share more of the L2 cache if they are short
COMPILE_SECONDS = .2               # allowed per tile region and time step for compiling a kernel
LARGE = 2**25                      # FP32 grids from here on need no trial against the per-step kernels, which are several times slower
_elapsed = {}                      # estimated seconds of the runs so far under 'auto', by what their kernel text depends on
_blocks = {}                       # planes per block chosen by trial passes and their seconds per step, by grid and steps per launch
_slower = set()                    # grids whose per-step kernels were faster in the trial


class Unsupported(ValueError):
    """A run that has to keep the per-step kernels."""


class Tile(NamedTuple):
    """Cells origin .. origin+size-1 along one tile axis. The tile stores the cells first .. end-1."""
    origin: int
    size: int
    first: int
    end: int
    wall: bool                     # holds a wall or layers


class Fields(NamedTuple):
    """The components of E and H that a block advances, and which half of a 2D array of CPML memory is theirs."""
    E: tuple
    H: tuple
    half: int = 0


ALL = Fields((0, 1, 2), (0, 1, 2))
POLARIZATIONS = Fields((2,), (0, 1)), Fields((0, 1), (2,), 1)


class Region(NamedTuple):
    """Tiles that run the same code: with or without walls and layers along each tile axis, and their extents."""
    slow_wall: bool
    fast_wall: bool
    run: int                       # cells per thread
    rows: int                      # cells along the slow axis
    cells: int                     # cells along the fast axis


def tile_axis(n, periodic, walls, size, frame, halo, step=1):
    """Overlapping tiles along an axis of n cells: `halo` cells are lost at a cut edge.

    walls: cells at both ends that touch a wall or lie in layers. They belong to tiles of `frame` cells, whose code
    handles walls and layers; the other tiles never read them."""
    if n == 1 or periodic and n <= size:                      # one tile holds the whole axis
        return [Tile(0, n, 0, n, False)]
    low, high = (0, n+2*size) if periodic else (-(-walls[0]//step)*step, (n-walls[1])//step*step)
    tiles, row = [], 0
    while row < n:
        start = row-halo if row or periodic else 0            # first cell the tile needs
        if (periodic or start >= low) and high-start > frame and high-low >= size:
            origin, extent, wall = min(start, high-size), size, False
        else:
            origin, extent, wall = min(start, n-min(frame, n)), min(frame, n), True
        end = n if wall and origin+extent == n else origin+extent-halo
        if end <= row or tiles and origin <= tiles[-1].origin:
            raise Unsupported(f'tiles of {extent} cells along an axis of {n} cells')
        tiles.append(Tile(origin, extent, row, min(end, n), wall))
        row = end
    return tiles


def tile_plan(steps, shape, periodic, walls, *, threads=256, interior=(32, 4), frame=(16, 2), narrow=(True, True)):
    """(tiles along the slow axis, tiles along the fast axis, regions) of a (slow, fast) cross-section.

    walls: for each axis the cells at both ends that touch a wall or lie in its layers (0, 0 on a periodic axis).
    narrow: for each axis whether the tiles at its walls are of frame[0] cells with frame[1] cells per thread, which leaves
    registers for CPML. Otherwise they are as large as the others."""
    rows, run = interior
    while run > 1 and shape[1] % run:
        run //= 2
    if run == 1:
        rows = -(-rows//2)
    cells = threads*run//rows
    slow = tile_axis(shape[0], periodic[0], walls[0], rows, frame[0] if narrow[0] else rows, steps)
    fast = tile_axis(shape[1], periodic[1], walls[1], cells, frame[0] if narrow[1] else cells, -(-steps//run)*run, 4 if shape[1] % 4 == 0 else run)
    regions = {(s.wall, f.wall): Region(s.wall, f.wall, min(run, frame[1]) if s.wall and narrow[0] or f.wall and narrow[1] else run, s.size, f.size)
               for s in slow for f in fast}
    return slow, fast, list(regions.values())


def _literal(value, real):
    return f'({float(value):.17g})' if real == 'double' else f'((float){float(value):.17g})'


def _select(index, values, first=0):
    """values[index-first] for an index that is only known in the kernel."""
    half = len(values)//2
    return f'({index} < {first+half} ? {_select(index, values[:half], first)} : {_select(index, values[half:], first+half)})' if half else values[0]


def _component(c, names):
    """The name of component c, which is only known in the kernel, among {component: name}."""
    first, *others = names
    if not others:
        return names[first]
    rest = _component(c, {other: names[other] for other in others})
    return f'{c} == {first} ? {names[first]} : '+(f'({rest})' if len(others) > 1 else rest)


def _table(name, rows):
    place = '__constant__' if len(rows) <= 2**10 else '__device__ const'               # the constant memory of all tables ends at 64 KiB
    return f'{place} int {name}[{len(rows)}][{len(rows[0])}] = {{'+', '.join('{'+','.join(map(str, row))+'}' for row in rows)+'};'


class YeePass:
    """The kernel that advances the fields of a grid by up to T steps, with its field, CPML and material arrays.

    The constructor lays out the tiles and raises Unsupported where a pass is not possible; allocate() creates the
    arrays and compiles the kernel.
    sources: {'E': [...], 'H': [...]} of (component, box, values per step)
    points:  [(family, component, cell)], recorded into traces[step, point]
    boxes:   [PlaneSpectra], whose cells are recorded on the steps that they sample, each into its own ring
    polarizations: the places in POLARIZATIONS of those that a 2D grid advances, None for both. The others have to be zero.
    """
    def __init__(self, grid, steps, *, sources=None, points=(), boxes=(), chunk=None, threads=None, interior=None,
                 frame=None, narrow=None, pace=None, shared=None, polarizations=None):
        import cupy
        flat = grid.E.shape[2] == 1
        interior, frame = interior or ((1, 4) if flat else (32, 4)), frame or ((64, 2) if flat else (16, 2))
        self.threads = threads or (32 if flat else 256)
        self.sets = tuple(POLARIZATIONS[n] for n in polarizations or (0, 1)) if flat else (ALL,)
        self.grid, self.cp = grid, cupy
        self.shape = nx, ny, nz = tuple(grid.E.shape[:3])
        self.dtype, self.tensor_device, self.device = grid.E.dtype, grid.E.device, grid.E.device.index
        self.real = 'double' if self.dtype == torch.float64 else 'float'
        # Tile axes: rows along `slow`, runs of cells along `fast`. A 2D grid has one row.
        self.slow, self.fast = (2, 1) if nz == 1 else (1, 2)
        self.ns, self.nf = self.shape[self.slow], self.shape[self.fast]
        self.periodic = [axis in grid.wrap for axis in range(3)]
        self.width = self.nf if self.periodic[self.fast] else -(-self.nf//4)*4
        self.plane = self.ns*self.width
        self.wide = 3*nx*self.plane >= 2**31                  # the place of a value in the fields needs 64 bits, that in a strip 32
        # 16 cells of FP32 are 64 bytes, the least that a GPU reads from its memory. A 2D grid is one strip.
        whole = math.gcd(self.width, 4)                       # a run of cells never lies in two strips
        lengths = [n for n in (range(whole, self.width+1, whole) if self.wide else range(12, 33, 4)) if self.width % n == 0]
        self.strip = self.width if flat else min(lengths, key=lambda n: abs(n-16), default=self.width)
        self.strips, self.step = self.width//self.strip, self.ns*self.strip        # step: cells of a strip in one plane
        self.sources = sources or {'E': [], 'H': []}
        self.points, self.boxes = list(points), list(boxes)
        if len(self.sources['E'])+len(self.sources['H']) > EVENTS or len(self.points) > EVENTS:
            raise Unsupported(f'more than {EVENTS} source terms or {EVENTS} recorded points')
        if nx*self.plane >= 2**31 or 3*nx*self.step >= 2**31:
            raise Unsupported('grids of 2^31 cells, or in 2D a third of them')
        if self.periodic[0] and nx <= steps:
            raise Unsupported(f'a periodic x axis of {nx} cells')
        self._layers()
        self.attributes = cupy.cuda.Device(self.device).attributes
        # Where the L2 cache holds only a few planes of every running block, a block waits for its neighbours along the
        # tile axes: the cells that their tiles share are then still in the cache.
        cache = cupy.cuda.runtime.getDeviceProperties(self.device)['l2CacheSize']
        self.pace = cache < 2**18*self.attributes['MultiProcessorCount'] if pace is None else pace
        self.running = self.attributes['MultiProcessorCount']*(4 if flat else 1)         # blocks that run at the same time
        self.limit = shared or self.attributes['MaxSharedMemoryPerBlockOptin']           # bytes for a block
        self.parts = {}                                       # kernels for shorter passes
        self.palette, self.two = True, False                  # until allocate() knows the medium
        for walls in [narrow] if narrow else [(self.slow in self.pml, self.fast in self.pml), (True, True)]:
            self._plan(steps, dict(threads=self.threads, interior=interior, frame=frame, narrow=walls))
            if self.shared <= self.limit:                     # else with narrow tiles at every wall, which take less
                break
        if chunk:
            self.divide(chunk)
        if self.shared > self.limit:
            raise Unsupported(f'{steps} steps per launch in {self.limit//1024} KiB of shared memory')

    def _plan(self, steps, sizes):
        """Lay out the tiles for passes of up to `steps` steps."""
        self.T, self.sizes = steps, sizes
        self.slow_tiles, self.fast_tiles, self.regions = tile_plan(
            steps, (self.ns, self.width), (self.periodic[self.slow], self.periodic[self.fast]),
            (self._walls(self.slow), self._walls(self.fast)), **sizes)
        self.tiles = len(self.slow_tiles)*len(self.fast_tiles)
        self.blocks = self.tiles*len(self.sets)               # for each part of x
        # Without a trial: the least work for the busiest SM, whose blocks compute about 2T more positions than they have planes.
        self.divide(min((planes for planes in self.options() if planes <= PLANES[0]),
                        key=lambda planes: math.ceil(self.blocks*math.ceil(self.shape[0]/planes)/self.running)*(planes+2*steps)))
        for self.early in (True, False):                      # E for the neighbours is shared one position before its use where it fits
            self.shared = (max(_RegionSource(self, region, self.sets[0]).words for region in self.regions)+8)*self.dtype.itemsize
            if self.shared <= self.limit:
                break

    def shorten(self, steps):
        """Compile a kernel for passes of `steps` < T steps on the same arrays, which launch() then uses for them."""
        part = copy.copy(self)
        part.pace, part.parts = False, {}
        part._plan(steps, self.sizes)
        part.source = part._source()
        part._build()
        part.tune(part.options())
        self.parts[steps] = part

    def divide(self, planes):
        """Cut x into blocks of `planes` planes."""
        self.chunk = min(planes, self.shape[0])
        self.chunks = -(-self.shape[0]//self.chunk)

    def options(self):
        """Block lengths worth a trial: the blocks fill the SMs of the device once to four times, or have PLANES planes."""
        nx = self.shape[0]
        parts = [fill*self.running//self.blocks for fill in (1, 2, 3, 4)]
        parts += [math.ceil(nx/planes) for planes in (nx, 2*PLANES[0], *PLANES) if planes >= 40 or self.blocks*nx <= 4*self.running*planes]
        return sorted({math.ceil(nx/max(1, min(p, nx//4, 2**16-1))) for p in parts}, reverse=True)

    def tune(self, options):
        """Keep the block length of the fastest trial passes and return their seconds per step.

        The fields hold zeros before and after. The slower half of the options leaves after every round."""
        self.divide(self.shape[0])
        self.longest = self.warm()
        passes = max(2, math.ceil(2/self.longest))
        while options:
            self.occupy(passes*len(options))
            marks = [self.mark()]
            for planes in options:
                self.divide(planes)
                for _ in range(passes):
                    self.launch()
                marks.append(self.mark())
            marks[-1].synchronize()
            seconds = {planes: a.elapsed_time(b)*1e-3/(passes*self.T) for planes, a, b in zip(options, marks, marks[1:])}
            best = min(options, key=seconds.get)
            options = sorted(options, key=seconds.get)[:len(options)//2] if len(options) > 1 else []
        self.divide(best)
        self.clear()
        return seconds[best]

    def warm(self):
        """Launch passes until their time stays the same and return it in ms: the clocks of an idle device rise within its first milliseconds of work."""
        count, times = 1, []
        while len(times) < 4 or (len(times) < 40 and min(times[-3:]) < .98*min(times[:-3])):
            marks = [self.mark()]
            for _ in range(count):
                self.launch()
            marks.append(self.mark())
            marks[1].synchronize()
            times.append(marks[0].elapsed_time(marks[1])/count)
            count = max(1, math.ceil(5/times[-1]))
        return times[-1]

    def occupy(self, launches):
        """Queue passes with the longest blocks that keep the device busy while `launches` more launches are queued, 0.05 ms for each."""
        planes = self.chunk
        self.divide(self.shape[0])
        for _ in range(math.ceil(.05*launches/self.longest)):
            self.launch()
        self.divide(planes)

    def mark(self):
        return torch.cuda.current_stream(self.device).record_event(torch.cuda.Event(enable_timing=True))

    def clear(self):
        for tensors in self.pairs.values():
            for tensor in tensors:
                tensor.zero_()
        self.parity = 0

    def allocate(self, *, counter=None, traces=None, codes=None, buffers=None):
        """codes: result of material_codes(), None keeps the full array. buffers: two banks for E and for H."""
        self.parameters, self.fixed, self.pairs = [], {}, {}
        self._fields(buffers)
        self._absorber()
        self._materials(codes)
        self._memory()
        self._events(counter, traces)
        if self.pace:
            parts = -(-self.shape[0]//min(self.chunk, *self.options()))
            self._argument('progress', self._zeros(parts*(self.tiles+2*len(self.fast_tiles))*len(self.sets), dtype=torch.int32), 'volatile int')
        self.source = self._source()
        self.parity = 0
        self._build()
        return self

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
        """The current (or a given) bank as [strip][x][component][slow][cell]."""
        return self.fields[name][self.parity if bank is None else bank].view(self.strips, self.shape[0], 3, self.ns, self.strip)

    def matched(self, strips, cells):
        """Equal views of an array [strip][x]...[slow][cell] and of an array [x]...[slow][fast] without the padding cells."""
        full = self.nf//self.strip
        if full:
            yield strips[:full].movedim(0, -2), cells[..., :full*self.strip].unflatten(-1, (full, self.strip))
        if full < self.strips:
            yield strips[full][..., :self.nf-full*self.strip], cells[..., full*self.strip:]

    def fill(self, strips, cells):
        """Copy an array [x]...[slow][fast] into strips."""
        for target, values in self.matched(strips, cells):
            target.copy_(values)

    def _materials(self, codes):
        """E gain = Courant number x inverse permittivity: one byte per cell and a table, or the full array.

        The byte is a row of the table, or one bit per component where no component has more than two values."""
        g, courant = self.grid, torch.tensor(self.grid.courant_number, dtype=self.dtype, device=self.tensor_device)
        nx, real = self.shape[0], 'f8' if self.real == 'double' else 'f4'
        self.palette, self.two = codes is not None, False
        if self.palette:
            index, values = codes
            rows = table_rows(self.dtype)
            packed = torch.full((self.strips, nx, self.ns, self.strip), rows-1, dtype=torch.uint8, device=self.tensor_device)      # the padding cells
            self.fill(packed, index.view(nx, self.ns, self.nf))
            levels = [torch.unique(values[:, c]) for c in range(3)]
            # A 2D kernel has time to read its table from shared memory.
            self.two = self.ns > 1 and self.width == self.nf and all(len(level) <= 2 for level in levels)
            if self.two:                                      # bit c of a cell: component c has the higher of its two values
                bits = sum((values[:, c] == level[-1]).to(torch.uint8) << c for c, level in enumerate(levels))
                for strip in packed.view(-1, self.ns, self.strip).split(256):
                    strip.copy_(bits[strip.long()])
                values = torch.stack([level[[-1 if code >> c & 1 else 0 for code in range(8)]] for c, level in enumerate(levels)], dim=1).contiguous()
                table = np.zeros(1, [(name, real, 4) for name in ('low', 'high', *('low_inverse', 'high_inverse')*bool(self.loss))])
                for name, code in (('low', 0), ('high', 7)):
                    table[name][0, :3] = (courant*values[code]).cpu().numpy()
                    if self.loss:
                        table[name+'_inverse'][0, :3] = values[code].cpu().numpy()
            else:
                table = np.zeros(1, [('row', real, (rows, 4))])
                table['row'][0, :len(values), :3] = (courant*values).cpu().numpy()
                if self.loss:
                    inverse = self._zeros(rows, 4)
                    inverse[:len(values), :3] = values
                    self._argument('inverse_rows', inverse, self.real+'4')
            self.medium = packed, values                      # the inverse permittivity of a cell is the row of its code
            self._argument('codes', packed, 'unsigned char')
            self.parameters.append('const Table table')
            self.fixed['table'] = table
        else:
            gain = self._zeros(self.strips, nx, 3, self.ns, self.strip)
            self.fill(gain, g.inverse_permittivity.permute(0, 3, self.slow, self.fast))
            factor = courant
            for axis in self.loss:                            # Courant number/(1+s) of every component along the axis
                factor = self.fixed[f'absorber{axis}'][:, [2+(c == axis) for c in range(3)]]
                factor = (factor[:, :, None, None] if axis == 0 else factor.T[:, :, None] if axis == self.slow
                          else factor.view(self.strips, 1, self.strip, 3).movedim(3, 2)[:, :, :, None])
            self._argument('gain', gain.mul_(factor))
        permeability = g.inverse_permeability.reshape(-1)[0]
        self.magnetic, self.permeability = (_literal(value.item(), self.real) for value in (courant*permeability, permeability))
        for (forward, axis), (values, _) in g.metric.items():
            self._argument(f'metric{int(forward)}{axis}', values.contiguous())

    def _layers(self):
        """CPML rows of each axis: (rows at the lower and upper side, total, whether kappa differs from 1).

        profiles: for each axis the segments as (forward, first cell, (b, c, 1/kappa) of its cells)."""
        segments = [(axis, forward, s) for axis in range(3) for forward in (False, True)
                    for s in self.grid.cpml.get((forward, axis, TERMS[axis][0][1]), [])]
        self.pml, self.profiles, layers, self.loss = {}, {}, {}, {}
        for axis, forward, s in segments:
            rows = s['profile'].reshape(3, -1).T.astype(np.float64 if self.dtype == torch.float64 else np.float32)
            self.profiles.setdefault(axis, []).append((forward, s['slice'][axis].start, rows))
            layers.setdefault(axis, [0, 0])[s['side']] = self.grid.region.pml_layers(axis, s['side'])
        for axis, (low, high) in layers.items():
            # Along x the H terms of plane q are kept with plane q+1, which adds one row at the lower side.
            low += int(axis == 0 and low > 0)
            self.pml[axis] = low, high, low+high, any(bool((rows[:, 2] != 1).any()) for _, _, rows in self.profiles[axis])
        for axis, side in getattr(self.grid, 'absorber_faces', ()):
            self.loss.setdefault(axis, [0, 0])[side] = self.grid.region.pml_layers(axis, side)

    def _absorber(self):
        """Factors of the old field, (1-s)/(1+s), and of the curl, Courant number/(1+s), at the integer and the half nodes of
        the axis with absorber faces, computed as in the per-step kernels."""
        for axis in self.loss:
            courant, n = torch.tensor(self.grid.courant_number, dtype=self.dtype, device=self.tensor_device), self.shape[axis]
            nodes = self.grid.absorber_axes()[axis]
            rows = self._zeros(self.width if axis == self.fast else n, 4)
            rows[:n] = torch.stack([*((1-s)/(1+s) for s in nodes), *(courant*(1/(1+s)) for s in nodes)], dim=1)
            self._argument(f'absorber{axis}', rows, self.real+'4')

    def _memory(self):
        """CPML memory: one real4 per cell and axis, (two E terms of plane p, two H terms of plane p-1). In 2D a polarization has one
        term of each: a real2, those of the second behind those of the first."""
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
            self._pair(f'psi{axis}', self.memory[axis], self.real+('4' if self.sets[0] is ALL else '2'))

    def _walls(self, axis):
        if self.periodic[axis] or self.shape[axis] == 1:
            return 0, 0
        low, high = map(max, (1, 1), self.pml.get(axis, (0, 0))[:2], self.loss.get(axis, (0, 0)))
        return low, high+(self.width-self.nf if axis == self.fast else 0)

    def _events(self, counter, traces):
        """Tables of the sources, with boxes as (x, slow, fast) ranges, and of the recorded points; what is recorded for the planes."""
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
        places = {}
        self.groups = [spectra.layout(self, places) for spectra in self.boxes]
        self.driven = {family: len(self.tables[f'source{family}']) for family in 'EH'}
        if self.points or self.groups or any(self.driven.values()):
            self._argument('counter', counter, 'long long')
        if waves:
            self._argument('wave', torch.cat(waves))
        if self.points:
            self._argument('traces', traces, write=True)
        if places:
            self._argument('places', torch.tensor(np.frombuffer(b''.join(places), np.int32), device=self.tensor_device), 'int')
        for j, spectra in enumerate(self.boxes):
            spectra.ring = self._zeros(spectra.slots, spectra.stride)
            self._argument(f'ring{j}', spectra.ring, write=True)

    def _source(self):
        g = self.grid
        return _kernel_text(_TextInput(
            **{name: getattr(self, name) for name in _TextInput.NAMES},
            metric={key: wall for key, (_, wall) in g.metric.items()}, pec_upper=dict(g.pec_upper), pmc_lower=dict(g.pmc_lower)))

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
                if isinstance(tensor, np.ndarray):            # passed by value
                    return tensor
                if tensor.dtype in (torch.uint8, torch.int32):
                    return cupy.from_dlpack(tensor)
                return _direct_cuda_view(cupy, tensor)
            banks = {name: [view(t) for t in tensors] for name, tensors in self.pairs.items()}
            fixed = {name: view(t) for name, t in self.fixed.items()}
            names = [p.split()[-1] for p in self.parameters]
            self.arguments = [tuple(fixed[n] if n in fixed else banks[n[:-1]][bank ^ (n[-1] == 'o')] for n in names) for bank in (0, 1)]

    def _stream(self):
        return self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream, device_id=self.device)

    def launch(self, steps=None, shift=0):
        """Advance by `steps` <= T steps from step index counter+shift."""
        part, i32 = self.parts.get(steps, self), np.int32
        with self.cp.cuda.Device(self.device), self._stream():
            part.kernel((part.tiles, part.chunks, len(part.sets)), (part.threads,),
                        part.arguments[self.parity]+(i32(part.chunk), i32(self.T if steps is None else steps), i32(shift)),
                        shared_mem=part.shared)
        self.parity ^= 1


class _TextInput(SimpleNamespace):
    """Everything the kernel text depends on: the text is written from this object alone, which makes it the cache key."""
    NAMES = ('T', 'real', 'shape', 'slow', 'fast', 'ns', 'width', 'plane', 'strip', 'step', 'wide', 'periodic', 'threads', 'pace', 'slow_tiles', 'fast_tiles', 'regions', 'pml',
             'loss', 'palette', 'two', 'early', 'sets', 'magnetic', 'permeability', 'parameters', 'tables', 'points', 'groups', 'driven')

    def __hash__(self):
        return hash(repr(self))


@lru_cache(maxsize=64)
def _kernel_text(k):
    nx = k.shape[0]
    tables, bodies = [], []
    for name, rows in k.tables.items():
        if rows:
            tables.append(_table(name, rows))
    for name, tiles in (('slow', k.slow_tiles), ('fast', k.fast_tiles)):
        tables.append(_table(name+'_tile', [(t.origin, t.first, t.end, int(t.wall)) for t in tiles]))
    for n, fields in enumerate(k.sets):
        for region in k.regions:
            bodies += [f'if ({f"blockIdx.z == {n} && "*(len(k.sets) > 1)}{"" if region.slow_wall else "!"}us[3] && {"" if region.fast_wall else "!"}uf[3]) {{',
                       *_RegionSource(k, region, fields).lines(), 'return; }']
    rows = TABLE_BYTES//(16 if k.real == 'float' else 32)
    head = [*_loads(k.real), *(f'__device__ __forceinline__ {k.real} from_{name}({k.real} v{more}) {{ return __shfl_{call}sync(0xffffffffu, v, {lane}); }}'
                               for name, more, call, lane in (('next', '', 'down_', '1'), ('last', '', 'up_', '1'), ('lane', ', int lane', '', 'lane'))),
            f'struct Table {{ {k.real}4 {("low, high"+", low_inverse, high_inverse"*bool(k.loss)) if k.two else f"row[{rows}]"}; }};',
            f'extern __shared__ {k.real}4 shared_memory[];', f'#define S (({k.real}*)shared_memory)', *tables,
            f'__device__ __forceinline__ int around(int x) {{ return x < 0 ? x+{nx} : (x >= {nx} ? x-{nx} : x); }}',
            f'extern "C" __global__ void __launch_bounds__({k.threads}) yee_update('+', '.join(k.parameters)
            + ', const int chunk, const int steps, const int shift) {',
            f'const int tid = threadIdx.x; const int* us = slow_tile[blockIdx.x/{len(k.fast_tiles)}]; const int* uf = fast_tile[blockIdx.x % {len(k.fast_tiles)}];',
            f'const int x0 = blockIdx.y*chunk, x1 = x0+chunk < {nx} ? x0+chunk : {nx};',
            f'const {k.real} cm = {k.magnetic};', *["const float minus_zero = chunk > 0 ? -0.0f : 0.0f;"]*(k.real == 'float')]        # not known to the compiler
    if k.points or k.groups or any(k.driven.values()):
        head.append('const int step0 = (int)counter[0]+shift;')
    return '\n'.join([*head, *bodies, '}'])


def _loads(real):
    """Loads that stay where they are written. The compiler moves others down to the first use of their values."""
    word, constraint = ('f32', '=f') if real == 'float' else ('f64', '=d')
    out = []
    for n in (1, 2, 4) if real == 'float' else (1, 2):
        kind, parts = f'{real}{n if n > 1 else ""}', [f'v.{"xyzw"[m]}' for m in range(n)] if n > 1 else ['v']
        places = ', '.join(f'%{m}' for m in range(n))
        out.append(f'__device__ __forceinline__ {kind} load(const {kind}* p) {{ {kind} v; asm volatile("ld.global.{f"v{n}." if n > 1 else ""}{word} '
                   f'{{{places}}}, [%{n}];" : {", ".join(f"{chr(34)}{constraint}{chr(34)}({part})" for part in parts)} : "l"(p)); return v; }}')
    if real == 'double':
        out.append('__device__ __forceinline__ double4 load(const double4* p) { const double2 a = load((const double2*)p), b = load((const double2*)p+1); '
                   'return make_double4(a.x, a.y, b.x, b.y); }')
    return out+[f'__device__ __forceinline__ unsigned int load(const unsigned {kind}* p) {{ unsigned {kind} v; asm volatile("ld.global.{word} %0, [%1];" : "={letter}"(v) : "l"(p)); return v; }}'
                for kind, word, letter in (('int', 'u32', 'r'), ('short', 'u16', 'h'))]


class _RegionSource:
    """Kernel text of one tile region and set of fields. kernel: the YeePass or its _TextInput."""

    def __init__(self, kernel, region, fields):
        self.k, self.region = kernel, region
        self.fields, self.E, self.H = fields, fields.E, fields.H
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
        self.absorber = next((axis for axis in k.loss if axis == 0 or self.wall[axis]), None)        # its axis if these tiles hold one
        self.vector = 4 if W == 4 and k.width % 4 == 0 else 2 if W >= 2 and k.width % 2 == 0 else 1
        self.flat = fields is not ALL
        single = self.flat and len(self.E) == 1               # one gain per cell
        self.ahead = k.real == 'float' and (not self.flat or single or self.T <= 8)      # registers for one more plane of H, and a later store of E
        self.sooner = self.ahead and k.palette and W == self.vector and (W == 2 or W == 4 and self.flat)       # and for one more plane of all that enters
        self.code_ahead = self.ahead and k.palette and W == self.vector == 4 and not self.sooner               # or of the material only
        self.table = k.palette and (self.absorber is not None or not (single and self.T <= 10))      # every level looks its gains up. Otherwise they stay in registers
        self.shuffle = 32 % self.runs == 0                    # the runs of a row are in one warp
        self.alone = self.flat and self.shuffle               # and no other warp shares its memory
        self.unroll = 1+self.flat                             # positions per round of a loop
        # The neighbours need the components tangential to their axis: of E the lower one, of H the upper one.
        self.cross = {(axis, last): tuple(c for c in (self.H if last else self.E) if c != axis) for axis in (k.slow, k.fast) for last in (False, True)}
        self.terms = len(self.cross[k.fast, True])            # derivatives of E, and of H, along an axis
        self.psi = f'{self.real}{2*self.terms}'               # their CPML memory
        self._shared_layout()

    def _shared_layout(self):
        """Word offsets: arrays of real4 (two components of a run) and real2 (its end cell), material table, CPML delay."""
        k, T, W, used = self.k, self.T, self.W, self.used
        pad = 4*self.runs
        self.slow_words = 2*W if k.ns > 1 else 0
        self.slow_at = pad
        sets = 2+T if k.early else 4
        fast_at = self.slow_at+sets*used*self.slow_words+pad
        self.fast_at = fast_at+fast_at % 2+2
        end = self.fast_at+(0 if self.shuffle else sets*used*self.terms+2)
        self.table_at, self.table_rows = end+-end % 4, TABLE_BYTES//(16 if k.real == 'float' else 32)
        self.inverse_at = self.table_at+4*self.table_rows*(self.absorber == 0)           # beside a side wall no code is without loss
        self.delay_at = self.inverse_at+4*self.table_rows
        self.busy_at = self.delay_at+(2*self.terms*(T-1)*used*W if 0 in k.pml else 0)
        self.words = self.busy_at+(k.shape[0]+2*T)//32+1      # bits of the positions of a block with something to record

    # Shared memory places

    def place(self, level, electric):
        """Arrays with the H or the E that a level reads. The level before it writes them, so two sets take turns. With
        `early`, E of every level waits there from one position to the next."""
        return 1+level if electric and self.k.early else level % 2+2*electric

    def slow_slot(self, level, offset, j):
        kind = self.real4 if self.W > 1 else self.real2
        return f'(({kind}*)(S+{self.slow_at+(level*self.slow_words+4*j)*self.used}))[tid{offset}]'

    def fast_slot(self, level, offset):
        return f'(({self.real2 if self.terms == 2 else self.real}*)(S+{self.fast_at+level*self.used*self.terms}))[tid{offset}]'

    def delay_slot(self, level, lane):
        return f'(({self.psi}*)(S+{self.delay_at+2*self.terms*(level-2)*self.used*self.W}))[tid+{lane*self.used}]'

    def declare(self, name, components):
        return f'{self.real} '+', '.join(f'{name}{c} = 0' for c in components)+';'

    def pack(self, values):
        return f'make_{self.real}{len(values)}({", ".join(values)})' if len(values) > 1 else values[0]

    def lane_of(self, axis, lane):
        return lane if axis == self.k.fast else 0

    def memory_at(self, axis, x, lane, row=None):
        """Index into the CPML memory of an axis."""
        k, rows = self.k, self.k.pml[axis][2]
        half = f'+{(rows*k.plane if axis == 0 else (k.shape[0]+(not k.periodic[0]))*k.ns*rows)*self.fields.half}' if self.fields.half else ''
        if axis == 0:
            return f'{row}*{k.plane}+s*{k.width}+f0+{lane}{half}'
        if axis == k.fast:
            return f'(({x})*{k.ns}+s)*{rows}+r{axis}{lane}{half}'
        return f'(({x})*{rows}+r{axis}0)*{k.width}+f0+{lane}'

    # Setup of a thread

    def setup(self):
        k, r, W = self.k, self.region, self.W
        ns, width = k.ns, k.width
        out = [f'if (tid >= {self.used}) return;', f'const int tf = tid % {self.runs}, ts = tid/{self.runs};',
               f'int s = us[0]+ts, f0 = uf[0]+tf*{W};',
               'const bool own = s >= us[1] && s < us[2] && f0 >= uf[1] && f0 < uf[2];']
        if k.periodic[k.slow]:
            out.append(f's = ((s % {ns})+{ns}) % {ns};')
        if k.periodic[k.fast]:
            out.append(f'f0 = ((f0 % {width})+{width}) % {width};')
        nx = k.shape[0]
        out += [f'const int strip = f0/{k.strip}, within = s*{k.strip}+f0%{k.strip};',              # row: in the fields, cell: in the material codes
                f'const int row = strip*{3*nx*k.step}+within, cell = strip*{nx*k.step}+within;' if not k.wide else
                f'const long long row = strip*{3*nx*k.step}LL+within; const int cell = strip*{nx*k.step}+within;']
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
                if (bool(forward), axis) not in k.metric:
                    continue
                n, wall = k.shape[axis], _literal(k.metric[bool(forward), axis], self.real)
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
        if self.absorber == k.fast:
            out += [f'const {self.real4} loss{lane} = absorber{k.fast}[f0+{lane}];' for lane in self.lanes]
        elif self.absorber:
            out.append(f'const {self.real4} loss0 = absorber{k.slow}[s];')
        return out+self.event_masks()+self.state()

    def coefficient_set(self, axis):
        return (0, 1, 2, 3, 4, 5) if self.k.pml[axis][3] else (0, 1, 3, 4)

    def state(self):
        """Registers of a run: H of level t on plane q (hp), E on plane q (ep), the entering plane (h_, e_), H of the next (hh)."""
        T, out = self.T, []
        for lane in self.lanes:
            out += [self.declare(f'hp{t}{lane}_', self.H) for t in range(T)]+[self.declare(f'ep{t}{lane}_', self.E) for t in range(1, T+1)]
            out += [self.declare(f'{name}{lane}_', components) for name, components in (('h_', self.H), ('e_', self.E), *[('hh', self.H)]*self.ahead)]
            out += [f'{self.psi} g{axis}{lane} = {self.zero};' for axis in self.side_pml]
            out += [f'{self.psi} u{axis}{t}{lane} = {self.zero};' for axis in self.side_pml for t in range(1, T)]
        if self.sooner:
            out += [self.declare(f'ee{lane}_', self.E) for lane in self.lanes]+[f'{self.psi} gg{axis}{lane} = {self.zero};' for axis in self.side_pml for lane in self.lanes]
        if self.sooner or self.code_ahead:
            out.append('unsigned int next_code = 0;')
        if self.k.palette:
            out.append('unsigned int code = 0, '+', '.join(f'code{t} = 0' for t in range(T))+';')
        else:
            out += [self.declare(f'k{lane}_', self.E) for lane in self.lanes]
        if not self.table:
            out += [self.declare(f'k{t}{lane}_', self.E) for t in range(T) for lane in self.lanes]
        return out

    @property
    def zero(self):
        return f'make_{self.psi}({", ".join("0"*2*self.terms)})'

    def move(self, steady):
        """x + (-0) is x bit for bit, and a GPU issues twice as many additions per cycle as moves."""
        return ' + minus_zero' if steady and self.W == 4 and self.real == 'float' and self.unroll == 1 else ''

    # Sources and recorders

    def event_masks(self):
        """One bit per source and recorded point that touches the run of this thread, and per box that a level of this pass
        records cells of the run into."""
        k, out = self.k, []
        # The boxes of these fields, by group. Sources and points have to be of one of them.
        self.groups = {j: boxes for j, group in enumerate(k.groups) for boxes in [group._replace(boxes=tuple(b for b in group.boxes if b.component in getattr(self.fields, b.family)))] if boxes.boxes}
        mine = lambda family, component: '' if self.fields is ALL else f' && ({sum(1 << c for c in getattr(self.fields, family))}u >> {component} & 1u)'
        near = f's >= {{t}}[m][2] && s < {{t}}[m][3] && f0+{self.W-1} >= {{t}}[m][4] && f0 < {{t}}[m][5]'
        if any(k.driven.values()):
            out.append('unsigned int driven = 0;')
        if k.points:
            out.append('unsigned int recorded = 0;')
        self.bits, bit = {}, 0
        for family in 'EH':
            if k.driven[family]:
                self.bits[f'source{family}'] = bit
                out.append(f'for (int m = 0; m < {k.driven[family]}; ++m) if ({near.format(t="source"+family)}{mine(family, f"source{family}[m][6]")}) driven |= 1u << (m+{bit});')
                bit += k.driven[family]
        bit = 0
        for family in 'EH':
            table = f'point{family}'
            if k.tables[table]:
                self.bits[table] = bit
                out.append(f'for (int m = 0; m < {len(k.tables[table])}; ++m) if (own && {table}[m][0] >= x0 && {table}[m][0] < x1 && s == {table}[m][1] && '
                           f'{table}[m][2] >= f0 && {table}[m][2] < f0+{self.W}{mine(family, f"{table}[m][3]")}) recorded |= 1u << (m+{bit});')
                bit += len(k.tables[table])
        bit = 0
        for j, group in self.groups.items():
            self.bits[f'group{j}'] = bit
            bit += len(group.boxes)
        self.words = [f'sampled{word}' for word in range(-(-bit//32))]
        out += [f'unsigned int {word} = 0;' for word in self.words]
        for j, group in self.groups.items():
            out.append(f'if (own && {self.sampled_level(group)} < steps) {{')
            for bit, box in enumerate(group.boxes, self.bits[f'group{j}']):
                out.append(f'if (({self.held(box, 1, "s")} & 1u) && ({self.held(box, 2, "f0")} & {2**self.W-1}u)) {self.words[bit//32]} |= 1u << {bit % 32};')
            out.append('}')
        # Those that touch every position at every step have a loop of their own.
        self.dense_boxes, self.dense_sources = [], [(family, m, row, m+self.bits[f'source{family}']) for family in 'EH' for m, row in enumerate(k.tables[f'source{family}'])
                              if row[0] == 0 and row[1] == k.shape[0] and row[6] in getattr(self.fields, family)]
        for j, group in self.groups.items():                  # boxes that hold the same rows and cells share an address
            alike = {}
            for bit, box in enumerate(group.boxes, self.bits[f'group{j}']):
                if group.every == 1 and box.held[0] is None:
                    alike.setdefault((box.held, box.strides), []).append((bit, box))
            self.dense_boxes += [(j, boxes) for boxes in alike.values()]
        return out+self.event_planes()

    def event_planes(self):
        """The ranges along x in which sources and recorders lie, and a bit for each range that concerns this block."""
        k, ranges = self.k, {}
        dense = {('driven', bit) for _, _, _, bit in self.dense_sources}
        recorders = {(self.words[bit//32], bit % 32) for _, boxes in self.dense_boxes for bit, _ in boxes}
        for name, word in (('source', 'driven'), ('point', 'recorded')):
            for family in 'EH':
                for m, row in enumerate(k.tables[name+family]):
                    if (word, m+self.bits[name+family]) in dense:
                        continue
                    ranges.setdefault((row[0], row[1] if name == 'source' else row[0]+1, name == 'source'), []).append((word, m+self.bits[name+family]))
        for j, group in self.groups.items():
            for bit, box in enumerate(group.boxes, self.bits[f'group{j}']):
                if group.sparse:
                    break
                if (self.words[bit//32], bit % 32) in recorders:
                    continue
                x = box.held[0]
                ranges.setdefault((min(x), max(x)+1, False) if isinstance(x, tuple) else (0, k.shape[0], False), []).append((self.words[bit//32], bit % 32))
        if len(ranges) > 32:
            ranges = {(0, k.shape[0], True): sum(ranges.values(), [])}
        self.ranges, out = list(ranges), ['unsigned int events = 0;'] if ranges else []
        for n, marks in enumerate(ranges.values()):
            masks = {word: sum(1 << bit for other, bit in marks if other == word) for word, _ in marks}
            out.append(f'if (__syncthreads_or({" | ".join(f"({word} & {mask}u)" for word, mask in masks.items())})) events |= {1 << n}u;')
        for name, marks in (('recording', recorders), ('driving', dense)):
            if dense or recorders:
                masks = {word: sum(1 << bit for other, bit in marks if other == word) for word, _ in sorted(marks)}
                out.append(f'const bool {name} = {f"""__syncthreads_or({" | ".join(f"({word} & {mask}u)" for word, mask in masks.items())})""" if marks else "false"};')
        self.sparse = [j for j, group in self.groups.items() if group.sparse]
        for j in self.sparse:
            bits = range(self.bits[f'group{j}'], self.bits[f'group{j}']+len(self.groups[j].boxes))
            masks = {word: sum(1 << b % 32 for b in bits if b//32 == w) for w, word in enumerate(self.words)}
            out.append(f'const bool thinned{j} = __syncthreads_or({" | ".join(f"({word} & {mask}u)" for word, mask in masks.items() if mask)});')
        return out

    def busy_planes(self):
        """Mark the positions i0 .. i1 at which a level computes planes of this block that thinned planes sample."""
        out = []
        if not self.sparse:
            return out
        out += [f'unsigned int* const busy = (unsigned int*)(S+{self.busy_at});', f'const bool thinned = {" || ".join(f"thinned{j}" for j in self.sparse)};',
                f'if (thinned) {{ for (int m = tid; m <= (i1-i0)/32; m += {self.used}) {{ unsigned int bits = 0;', 'for (int b = 0; b < 32; ++b) {']
        for j in self.sparse:
            group = self.groups[j]
            out.append(f'if (thinned{j}) for (int t = {self.sampled_level(group)}; t < steps; t += {group.every}) {{')
            for family, x in (('E', 'i0+32*m+b-t'), ('H', 'i0+32*m+b-t-1')):
                words = dict.fromkeys(self.held(box, 0, 'x') for box in group.boxes if box.family == family)
                if words:
                    out.append(f'{{ const int x = {x}; if (x >= x0 && x < x1) bits |= (({" | ".join(words)}) & 1u) << b; }}')
            out.append('}')
        return out+['}', 'busy[m] = bits; }', '__syncthreads(); }']

    def sampled_level(self, group):
        """The first level that computes a step which the planes sample, counted from 0."""
        return f'({group.every-1}-(step0+{group.every-1}) % {group.every})'

    def held(self, box, axis, at):
        """Word of the position `at` along x, the slow or the fast axis: number of held positions before it << 4 | whether the
        box holds it and the next three."""
        positions = box.held[axis]
        if positions is None:
            return f'((unsigned int)({at})*16+15)'
        if isinstance(positions, int):
            return f'(unsigned int)places[{positions}+{at}]'
        size, word = self.W if axis == 2 else 1, '0u'                # a run starts at a multiple of its length
        for start in sorted({p//size*size for p in positions}):
            word = f'({at} == {start} ? {sum(p < start for p in positions) << 4 | sum(1 << p-start for p in positions if start <= p < start+size)}u : {word})'
        return word

    def _planes(self, table, x):
        """Quick test of the x range that a table covers."""
        rows = self.k.tables[table]
        low, high = min(r[0] for r in rows), max(r[1] for r in rows)
        return f'(unsigned int)({x}-{low}) < {high-low}u'

    def inject(self, family, name, level, x):
        k, table = self.k, f'source{family}'
        count = k.driven[family]
        if not count:
            return []
        bit, d = self.bits[table], f'{table}[m]'
        out = [f'if ((driven & {((1 << count)-1) << bit}u) && on && {self._planes(table, x)}) for (int m = 0; m < {count}; ++m)',
               f'if ((driven >> (m+{bit}) & 1u) && {x} >= {d}[0] && {x} < {d}[1]) {{',
               f'const {self.real} value = wave[{d}[7]+step0+{level-1}];']
        for lane in self.lanes:
            *others, last = getattr(self.fields, family)
            out.append(f'if (f0+{lane} >= {d}[4] && f0+{lane} < {d}[5]) {{ {"".join(f"if ({d}[6] == {c}) {name}{lane}_{c} += value; else " for c in others)}{name}{lane}_{last} += value; }}')
        return out+['}']

    def record(self, steady=False):
        """Store the recorded points and boxes of the planes at position i: E of level t on plane i-t+1, H on plane i-t.

        One test per position serves all levels, because most runs store nothing. steady: in a full pass."""
        k, T, out = self.k, self.T, []
        for family, name, back in (('E', 'en', 0), ('H', 'hn', 1)):
            points = f'point{family}'
            if k.tables[points]:
                count, d, bit = len(k.tables[points]), f'{points}[m]', self.bits[points]
                out.append(f'if (recorded & {((1 << count)-1) << bit}u) for (int m = 0; m < {count}; ++m) if (recorded >> (m+{bit}) & 1u) {{')
                for t in range(1, T+1):
                    out.append(f'if (p{t}-{back} == {d}[0]{"" if steady else f" && {t} <= steps"}) {{ {self.real}* to = traces+(long long)(step0+{t-1})*{len(k.points)}+{d}[4];')
                    out += [f'if (f0+{lane} == {d}[2]) *to = {_component(f"{d}[3]", {c: f"{name}{t}{lane}_{c}" for c in getattr(self.fields, family)})};' for lane in self.lanes]+['}']
                out.append('}')
        for j, group in self.groups.items():
            bits = range(self.bits[f'group{j}'], self.bits[f'group{j}']+len(group.boxes))
            out.append(f'if ({" || ".join(f"({word} & {mask}u)" for w, word in enumerate(self.words) for mask in [sum(1 << b % 32 for b in bits if b//32 == w)] if mask)}) {{')
            if group.every >= T:                                  # one level at most
                out.append(f'const int t = {self.sampled_level(group)}, p = i-t;')
                for family, c in sorted({(box.family, box.component) for box in group.boxes}):
                    out += [f'const {self.real} {family}{lane}_{c} = {_select("t", [f"{family.lower()}n{t}{lane}_{c}" for t in range(1, T+1)])};' for lane in self.lanes]
                out += self.record_boxes(j, group, 't', lambda box, lane: f'{box.family}{lane}_{box.component}')
            else:
                for t in range(1, T+1):
                    tests = [f'(step0+{t-1}) % {group.every} == 0']*(group.every > 1)+[f'{t} <= steps']*(not steady)
                    out += [f'if ({" && ".join(tests) or "true"}) {{ const int p = p{t};',
                            *self.record_boxes(j, group, t-1, lambda box, lane: f'{box.family.lower()}n{t}{lane}_{box.component}'), '}']
            out.append('}')
        tests = self.words+['recorded']*bool(k.points)
        return [f'if ({" | ".join(tests)}) {{', *out, '}'] if tests else []

    # Sources and recorders that touch every position: the parts that do not change along x are found before the loop.

    def dense_setup(self):
        out = []
        for family, m, row, bit in self.dense_sources:
            values = [f'wave{family}{m}_{t}' for t in range(1, self.T+1)]
            out += [f'{self.real} '+', '.join(f'{v} = 0' for v in values)+';', f'if (driven >> {bit} & 1u) {{']
            out += [f'{v} = wave[{row[7]}+step0+{t}];' for t, v in enumerate(values)]+['}']
        for n, (j, boxes) in enumerate(self.dense_boxes):
            out.append(f'const unsigned int us{n} = {self.held(boxes[0][1], 1, "s")}, uf{n} = {self.held(boxes[0][1], 2, "f0")};')
        return out

    def inject_dense(self, family, name, level):
        out = []
        for kind, m, row, bit in self.dense_sources:
            if kind == family:
                out += [f'if (driven >> {bit} & 1u) {{']
                out += [f'if (f0+{lane} >= {row[4]} && f0+{lane} < {row[5]}) {name}{lane}_{row[6]} += wave{family}{m}_{level};' for lane in self.lanes]+['}']
        return out

    def record_dense(self):
        """All levels at position i of the boxes that are recorded at every step on all planes: every plane lies in this block."""
        T, W, out = self.T, self.W, []
        for n, (j, boxes) in enumerate(self.dense_boxes):
            group, (a, b, c), bit = self.groups[j], boxes[0][1].strides, boxes[0][0]
            whole = boxes[0][1].held[2] is None and c == 1 and self.vector == W > 1
            out.append(f'if ({self.words[bit//32]} >> {bit % 32} & 1u) {{ {self.real}* const at = ring{j}+((long long)i*{a}+(int)(us{n} >> 4)*{b});')
            out += [f'{self.real}* const at{t} = at+(long long)((unsigned int)(step0+{t-1}) & {group.slots-1}u)*{group.stride};' for t in range(1, T+1)]
            stores = [(t, box, box.start-(t-(box.family == 'E'))*a) for t in range(1, T+1) for _, box in boxes]
            value = lambda t, box, lane: f'{box.family.lower()}n{t}{lane}_{box.component}'
            if whole:
                out.append(f'const int m = (int)(uf{n} >> 4);')
                out += [f'*({self.real}{W}*)(at{t}+(m+{offset})) = make_{self.real}{W}({", ".join(value(t, box, lane) for lane in self.lanes)});' for t, box, offset in stores]
            else:
                left, pairs = list(boxes), []
                while left:
                    _, box = left.pop(0)
                    pairs.append((box, self.beside(box, left)))
                for lane in self.lanes:
                    out.append(f'if (uf{n} >> {lane} & 1u) {{ const int m = ((int)(uf{n} >> 4)+__popc(uf{n} & {2**lane-1}u))*{c};')
                    for t in range(1, T+1):
                        for box, other in pairs:
                            offset = box.start-(t-(box.family == 'E'))*a
                            out.append(f'*({self.real2}*)(at{t}+(m+{offset})) = make_{self.real2}({value(t, box, lane)}, {value(t, other, lane)});' if other else
                                       f'at{t}[m+{offset}] = {value(t, box, lane)};')
                    out.append('}')
            out.append('}')
        return out

    def record_boxes(self, j, group, level, value):
        """Store E of plane p and H of plane p-1 into the boxes of a group. level: counted from 0, value(box, lane): what to store."""
        out = [f'{self.real}* const slot = ring{j}+(long long)((unsigned int)(step0+{level})/{group.every}u & {group.slots-1}u)*{group.stride};']
        for family, x in (('E', 'p'), ('H', 'p-1')):
            boxes = [(bit, box) for bit, box in enumerate(group.boxes, self.bits[f'group{j}']) if box.family == family]
            if not boxes:
                continue
            out.append(f'{{ const int x = {x}; if (x >= x0 && x < x1) {{')
            words = list(dict.fromkeys(self.held(box, 0, 'x') for _, box in boxes))
            out += [f'const unsigned int ux{m} = {word};' for m, word in enumerate(words)]
            while boxes:
                bit, box = boxes.pop(0)
                other = self.beside(box, boxes)
                ux = f'ux{words.index(self.held(box, 0, "x"))}'
                a, b, c = box.strides
                out += [f'if (({self.words[bit//32]} >> {bit % 32} & 1u) && ({ux} & 1u)) {{', f'const unsigned int us = {self.held(box, 1, "s")}, uf = {self.held(box, 2, "f0")};',
                        f'{self.real}* to = slot+({box.start}+(int)({ux} >> 4)*{a}+(int)(us >> 4)*{b}+(int)(uf >> 4)*{c});']
                if box.held[2] is None and c == 1 and self.vector == self.W > 1:
                    out.append(f'*({self.real}{self.W}*)to = make_{self.real}{self.W}({", ".join(value(box, lane) for lane in self.lanes)});')
                elif other:
                    out += [f'if (uf >> {lane} & 1u) {{ *({self.real2}*)to = make_{self.real2}({value(box, lane)}, {value(other, lane)}); to += {c}; }}' for lane in self.lanes]
                else:
                    out += [f'if (uf >> {lane} & 1u) {{ *to = {value(box, lane)}; to += {c}; }}' for lane in self.lanes]
                out.append('}')
            out.append('} }')
        return out

    @staticmethod
    def beside(box, boxes):
        """Take the box out of `boxes` whose values lie beside those of `box`, the same cells of another component, and return it."""
        other = next((item for item in boxes if item[1].start == box.start+1), None)
        if other:
            boxes.remove(other)
            return other[1]

    # Memory traffic

    def enter(self, x, steady):
        """Plane x of H, E, the material and the CPML memory of the tile axes (H terms: plane x-1) into the entering registers.

        In FP32, H is loaded one plane earlier: most of the wait for the memory then passes during the arithmetic. Runs of
        two cells leave the registers to load all of it one plane earlier."""
        k, W, v = self.k, self.W, self.vector
        place = (lambda e: f'({e})') if steady or not k.periodic[0] else (lambda e: f'around({e})')

        def inside(x, lines, last=k.shape[0]-1):
            return lines if steady or not lines else [f'if ({x} < i1{"" if k.periodic[0] else f" && {x} <= {last}"}) {{', *lines, '}']

        def plane(array, name, x):
            kind = {4: self.real4, 2: self.real2, 1: self.real}[v]
            lines = [f'{{ const {self.real}* a = {array}+{place(x)}*{3*k.step}+row;']
            for c in self.H if array == 'Hi' else self.E:
                for j in range(0, W, v):
                    lines.append(f'{{ const {kind} v = load((const {kind}*)(a+{c*k.step+j})); '
                                 + ' '.join(f'{name}{j+m}_{c} = v{"."+"xyzw"[m] if v > 1 else ""};' for m in range(v))+' }')
            return lines+['}']
        if self.sooner:
            out = [' '.join([f'h_{lane}_{c} = hh{lane}_{c};']*(c in self.H)+[f'e_{lane}_{c} = ee{lane}_{c};']*(c in self.E)) for lane in self.lanes for c in range(3)]
            out += [f'g{axis}{lane} = gg{axis}{lane};' for axis in self.side_pml for lane in self.lanes]+['code = next_code;']
            later = place(f'{x}+1')
            memory = [f'if (in{axis}{self.lane_of(axis, lane)}) gg{axis}{lane} = load(psi{axis}i+{self.memory_at(axis, later, lane)});'
                      for axis in self.side_pml for lane in self.lanes]
            code = f'next_code = load((const unsigned {"int" if W == 4 else "short"}*)(codes+{later}*{k.step}+cell));'
            return out+inside(f'{x}+1', plane('Hi', 'hh', f'{x}+1')+plane('Ei', 'ee', f'{x}+1')+[code])+inside(f'{x}+1', memory, k.shape[0])
        if self.ahead:
            out = [f'h_{lane}_{c} = hh{lane}_{c}{self.move(steady)};' for lane in self.lanes for c in self.H]+inside(f'{x}+1', plane('Hi', 'hh', f'{x}+1'))
        else:
            out = inside(x, plane('Hi', 'h_', x))
        if not k.palette:
            material = plane('gain', 'k', x)
        elif self.code_ahead:
            out += ['code = next_code;']+inside(f'{x}+1', [f'next_code = load((const unsigned int*)(codes+{place(f"{x}+1")}*{k.step}+cell));'])
            material = []
        elif W == v == 4:
            material = [f'code = *(const unsigned int*)(codes+{place(x)}*{k.step}+cell);']
        else:
            material = ['code = '+' | '.join(f'((unsigned int)codes[{place(x)}*{k.step}+cell+{lane}] << {8*lane})' for lane in self.lanes)+';']
        read = 'load(psi{}i+{})' if self.ahead else 'psi{}i[{}]'
        memory = [f'if (in{axis}{self.lane_of(axis, lane)}) g{axis}{lane} = {read.format(axis, self.memory_at(axis, place(x), lane))};'
                  for axis in self.side_pml for lane in self.lanes]
        return out+inside(x, material+plane('Ei', 'e_', x))+inside(x, memory, k.shape[0])

    def store_fields(self, array, name, x, when='keep'):
        k, W, v = self.k, self.W, self.vector
        out = [f'if ({when}) {{', f'{self.real}* a = {array}+({x})*{3*k.step}+row;']
        for c in self.H if array == 'Ho' else self.E:
            if v == 1:
                out += [f'a[{c*k.step+lane}] = {name}{lane}_{c};' for lane in self.lanes]
            else:
                kind = {4: self.real4, 2: self.real2}[v]
                out += [f'*({kind}*)(a+{c*k.step+j*v}) = make_{kind}('+', '.join(f'{name}{j*v+m}_{c}' for m in range(v))+');' for j in range(W//v)]
        return out+['}']

    def share(self, level, name, last):
        """Publish one field of the run for the neighbours: E for the lower ones, H (last cell) for the upper ones."""
        k, W, out = self.k, self.W, []
        if k.ns > 1:
            a, b = self.cross[k.slow, last]
            words = [f'{name}{lane}_{a}' for lane in self.lanes]+[f'{name}{lane}_{b}' for lane in self.lanes]
            if W == 1:
                out.append(f'{self.slow_slot(level, "", 0)} = make_{self.real2}({words[0]}, {words[1]});')
            else:
                out += [f'{self.slow_slot(level, "", j)} = make_{self.real4}({", ".join(words[4*j:4*j+4])});' for j in range(W//2)]
        if self.shuffle:
            return out
        end = W-1 if last else 0
        return out+[f'{self.fast_slot(level, "")} = {self.pack([f"{name}{end}_{c}" for c in self.cross[k.fast, last]])};']

    # Arithmetic

    def curl(self, t, forward, steady):
        """(loads from the neighbours, curl statements c{lane}_{component}) of E (forward: H) at level t."""
        k, W, real = self.k, self.W, self.real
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
        offset, end = (self.next_f, 0) if forward else (self.last_f, W-1)
        crossing = self.cross[k.fast, not forward]
        if self.shuffle:
            move = {'+1': 'from_next(%s)', '-1': 'from_last(%s)'}.get(offset, f'from_lane(%s, tid{offset} & 31)')
            beyond = self.pack([move % f'{here}{end}_{c}' for c in crossing])
        else:
            beyond = self.fast_slot(level, offset)
        loads.append(f'const {self.real2 if self.terms == 2 else real} v{tag}f = {beyond};')

        def neighbour(axis, lane, component):
            if axis == 0:
                return f'{beside}{lane}_{component}'
            if axis == k.slow:
                word = self.cross[axis, not forward].index(component)*W+lane
                return f'v{tag}{word//4}.{"xyzw"[word % 4]}'
            j = lane+1 if forward else lane-1
            if 0 <= j < W:
                return f'{here}{j}_{component}'
            return f'v{tag}f'+(f'.{"xy"[crossing.index(component)]}' if self.terms == 2 else '')

        for lane in self.lanes:
            sums = {c: [] for c in (self.H if forward else self.E)}
            for axis, component, output, sign in CURL_TERMS:
                n = k.shape[axis]
                if n == 1 or output not in sums:
                    continue
                name = f'd{axis}{component}{lane}'
                position = {0: x, k.slow: 's', k.fast: f'(f0+{lane})'}[axis]
                value = f'{here}{lane}_{component}'
                difference = (f'{neighbour(axis, lane, component)} - {value}' if forward else f'{value} - {neighbour(axis, lane, component)}')
                inside = f'{position} < {n-1}' if forward else f'{position} > 0'
                guarded = not k.periodic[axis] and (not steady if axis == 0 else self.wall[axis])
                if axis == k.fast and k.width == n:           # only the last (first) cell of a run can lie at the wall
                    guarded = guarded and lane == (W-1 if forward else 0)
                metric = k.metric.get((forward, axis))
                if metric and axis == 0 and not steady:       # also computed on planes beyond the ends of the grid
                    inside += f' && {position} >= 0' if forward else f' && {position} < {n}'
                if metric and axis == 0:
                    scale = f'metric{int(forward)}0[{position}{"" if forward else "-1"}]'
                    if not steady and not guarded:
                        scale = f'({inside} ? {scale} : {_literal(metric, real)})'
                    difference = f'({difference})*{scale}'
                elif metric:
                    difference = f'({difference})*m{axis}{int(forward)}{self.lane_of(axis, lane)}'
                if guarded:
                    outside = f'({real})0'
                    if forward and axis in k.pec_upper:
                        outside = f'-{_literal(k.pec_upper[axis], real)}*{value}'
                    if not forward and axis in k.pmc_lower:
                        outside = f'2*{_literal(k.pmc_lower[axis], real)}*{value}'
                    difference = f'{inside} ? {difference} : {outside}'
                out.append(f'{real} {name} = {difference};')
                if axis in self.pml and not (axis == 0 and steady):
                    term = [term for term in TERMS[axis] if term[2] in sums].index((axis, component, output, sign))
                    out.append(self.stretch(t, forward, axis, lane, name, term, steady))
                sums[output].append((sign, name))
            for output, terms in sums.items():
                # First the added difference, then the subtracted one, as c += d and c -= d on c = 0 give.
                terms = sorted(terms, key=lambda term: -term[0])
                total = ''.join(('' if j == 0 and sign > 0 else ' + ' if sign > 0 else '-' if j == 0 else ' - ')+name for j, (sign, name) in enumerate(terms))
                out.append(f'const {real} c{lane}_{output} = {total or 0};')
        return loads, out

    def stretch(self, t, forward, axis, lane, name, term, steady):
        """One CPML derivative: memory = b*memory + c*d, d = d/kappa + memory."""
        word = 'xyzw'[term+self.terms*forward]
        old = f'{"g" if t == 1 else "o"}{axis}{lane}.{word}'
        b, c, scale = ((f'cx{t}{3*forward+j}' if axis == 0 else f'c{axis}{self.lane_of(axis, lane)}{3*forward+j}') for j in range(3))
        # The planes q = -1 and p = nx beyond the walls keep their zero memory.
        exists = '' if self.k.periodic[0] else ' && q >= 0' if forward else f' && p < {self.k.shape[0]}'
        kept = 'memory' if steady else f'on{exists} ? memory : {old}'
        scaled = f'{name}*{scale}' if self.k.pml[axis][3] else name
        return f'{{ const {self.real} memory = {old}*{b} + {c}*{name}; n{axis}{t}{lane}.{word} = {kept}; {name} = {scaled} + memory; }}'

    def update(self, family, old, gain, curl, lane, c, lossy):
        """The new value of a component. lossy: in the absorber, where `gain` lacks the Courant number and the loss.

        The per-step kernels add the differences to 0, which turns -0 into 0. It matters where the old field can be -0: the
        factor of the old field is negative in cells of strong loss."""
        sign = '+' if family == 'E' else '-'
        if not lossy:
            return f'{old} {sign} {gain}*{curl}'
        axis = self.absorber
        name = f'loss{family if axis == 0 else self.lane_of(axis, lane)}'
        half = (c == axis) == (family == 'E')                 # E_c lies at the half nodes of its own axis, H_c at those of the others
        factor = gain if family == 'E' and not self.k.palette else f'({name}.{"zw"[half]}*{gain})'
        return f'{name}.{"xy"[half]}*{old} {sign} {factor}*({curl} + 0)'

    def iteration(self, steady, dense=False, record=False, lossless=False):
        """All levels at position i. `steady`: no wall, CPML or wrap along x, no source, nothing to record, and a full pass.

        dense: with the sources and recorders that touch every position. record: with all recorders. lossless: no absorber along x."""
        k, T, real = self.k, self.T, self.real
        lossy = self.absorber is not None and not lossless
        nx, out = k.shape[0], []
        axes = self.side_pml if steady else self.pml
        wrap = (lambda e: f'around({e})') if k.periodic[0] and not steady else (lambda e: f'({e})')
        if steady and k.pace:
            beside = 'me-1', 'me+1', f'me-{len(k.fast_tiles)}', f'me+{len(k.fast_tiles)}'
            out += ['if (tid == 0) {', 'progress[me] = i+1;']
            out += [f'while (seen{j} && i > seen{j}) seen{j} = progress[{at}];' for j, at in enumerate(beside)]
            out += [f'seen{j} = progress[{at}];' for j, at in enumerate(beside)]+['}']
        out.append(f'const bool keep = own && i >= x0+{T};')  # planes q of level T from x0 on
        if self.table:
            out.append('code0 = code;')
        elif k.palette:
            out += [f'k0{lane}_{c} = rows[code >> {8*lane} & 255u].{"xyz"[c]};' for lane in self.lanes for c in self.E]
        else:
            out += [f'k0{lane}_{c} = k{lane}_{c};' for lane in self.lanes for c in self.E]
        for t in range(1, T+1):
            out += [f'// level {t}', *['__syncthreads();']*(not self.alone)]
            out += [self.declare(f'en{t}{lane}_', self.E) for lane in self.lanes]+[self.declare(f'hn{t}{lane}_', self.H) for lane in self.lanes]
            out += [f'{self.psi} n{axis}{t}{lane} = {self.zero};' for axis in axes for lane in self.lanes]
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
                    out.append(f'{self.psi} {"g" if t == 1 else "o"}0{lane} = {self.zero}; if (inx{t}) {"g" if t == 1 else "o"}0{lane} = {place};')
            if t > 1:
                out += [f'const {self.psi} o{axis}{lane} = u{axis}{t-1}{lane};' for axis in self.side_pml for lane in self.lanes]
            electric, curl_h = self.curl(t, False, steady)
            magnetic, curl_e = self.curl(t, True, steady)
            out += electric
            if k.early:                                       # for the next position
                level = t-1 or T
                out += self.share(self.place(level, True), f'ep{level}', False)
            if self.ahead and t == T:                         # E as this level left it at i-1: its registers still hold it
                out += self.store_fields('Eo', f'ep{T}', wrap(f'i-{T}'))
            if k.two:
                high, low = ('table.high_inverse', 'table.low_inverse') if lossy else ('table.high', 'table.low')
                out += [f'const {self.real4} gain{lane} = make_{self.real4}('+', '.join(f'(code{t-1} & {1 << 8*lane+c}u) ? {high}.{w} : {low}.{w}' for c, w in enumerate('xyz'))+', 0);'
                        for lane in self.lanes]
            elif self.table:
                out += [f'const {self.real4} gain{lane} = {"inverse" if lossy else "rows"}[code{t-1} >> {8*lane} & 255u];' for lane in self.lanes]
            if lossy and self.absorber == 0:                  # beyond the walls any factors do
                at = '{}' if steady else f'({{0}} < 0 ? 0 : {{0}} < {nx} ? {{0}} : {nx-1})'
                out += [f'const {self.real4} loss{family} = absorber0[{at.format(x)}];' for family, x in (('E', 'p'), ('H', 'q'))]
            out += magnetic+curl_h
            for lane in self.lanes:
                for c in self.E:
                    old = f'e_{lane}_{c}' if t == 1 else f'eo{t-1}{lane}_{c}'
                    gain = f'gain{lane}.{"xyz"[c]}' if self.table else f'k{t-1}{lane}_{c}'
                    new = self.update('E', old, gain, f'c{lane}_{c}', lane, c, lossy)
                    out.append(f'en{t}{lane}_{c} = {new if steady else f"on ? {new} : {old}"};')
            out += self.inject_dense('E', f'en{t}', t) if dense else [] if steady else self.inject('E', f'en{t}', t, 'xp')
            out += ['{', *curl_e]
            for lane in self.lanes:
                for c in self.H:
                    old = f'hp{t-1}{lane}_{c}'
                    new = self.update('H', old, k.permeability if lossy else 'cm', f'c{lane}_{c}', lane, c, lossy)
                    out.append(f'hn{t}{lane}_{c} = {new if steady else f"on ? {new} : {old}"};')
            out += self.inject_dense('H', f'hn{t}', t) if dense else [] if steady else self.inject('H', f'hn{t}', t, 'xq')
            if t == T:
                out += self.record_dense() if dense else self.record(steady) if record or not steady else []
            out.append('}')
            if t == 1:
                out += [f'hp0{lane}_{c} = h_{lane}_{c}{self.move(steady)};' for lane in self.lanes for c in self.H]
                out += self.enter('i+1', steady)              # behind level 1: the first use of a loaded value waits for all loads before it
                if self.code_ahead and steady:                # the compiler moves loads down to the barrier, but not across this
                    out.append('asm volatile("pmevent 0;");')
            if t == T:
                if not self.ahead:
                    out += self.store_fields('Eo', f'en{t}', 'xp', 'own && p >= x0 && p < x1')
                out += self.store_fields('Ho', f'hn{t}', 'xq')
                mine = 'keep' if steady or k.periodic[0] else '(keep || (own && p == 0 && x0 == 0))'
                for axis in axes:
                    for lane in self.lanes:
                        inside = f'inx{t}' if axis == 0 else f'in{axis}{self.lane_of(axis, lane)}'
                        out.append(f'if ({mine} && {inside}) psi{axis}o[{self.memory_at(axis, "xp", lane, f"rx{t}")}] = n{axis}{t}{lane};')
            out.append('}')
            if t > 1:
                if 0 in axes:
                    out.append(f'if (inx{t-1}) {{ '+' '.join(f'{self.delay_slot(t, lane)} = n0{t-1}{lane};' for lane in self.lanes)+' }')
                out += [f'u{axis}{t-1}{lane} = n{axis}{t-1}{lane};' for axis in self.side_pml for lane in self.lanes]
                out += [f'hp{t-1}{lane}_{c} = hn{t-1}{lane}_{c}{self.move(steady)};' for lane in self.lanes for c in self.H]
            out += [f'const {real} eo{t}{lane}_{c} = ep{t}{lane}_{c}; ep{t}{lane}_{c} = en{t}{lane}_{c}{self.move(steady)};' for lane in self.lanes for c in self.E]
            following = t % T+1
            if (t-following) % 2 == 0 and not self.alone:
                out.append('__syncthreads();')            # the last of an odd number of levels: both use the same set
            out += self.share(self.place(following, False), f'hn{t}' if t < T else 'h_', True)
            if not k.early:
                out += self.share(self.place(following, True), f'ep{following}', False)
        for t in range(T-1, 0, -1):
            out += [f'code{t} = code{t-1};'] if self.table else [f'k{t}{lane}_{c} = k{t-1}{lane}_{c};' for lane in self.lanes for c in self.E]
        return out

    def lines(self):
        k, T = self.k, self.T
        nx, periodic = k.shape[0], k.periodic[0]
        low, high = k.pml[0][:2] if 0 in k.pml else (0, 0)
        out = self.setup()
        first = f'x0-{T-1}' if periodic else f'(x0 > {T-1} ? x0-{T-1} : 0)'
        out.append(f'const int i0 = {first}, i1 = x1+{T};')
        start = 'around(i0-1)' if periodic else '(i0-1)'
        out.append(f'{"" if periodic else "if (i0 > 0) "}{{ const {self.real}* a = Hi+{start}*{3*k.step}+row; '
                   + ' '.join(f'hp0{lane}_{c} = a[{c*k.step+lane}];' for lane in self.lanes for c in self.H)+' }')
        if self.ahead:
            out += [f'hh{lane}_{c} = Hi[{"around(i0)" if periodic else "i0"}*{3*k.step}+row+{c*k.step+lane}];' for lane in self.lanes for c in self.H]
        at = 'around(i0)' if periodic else 'i0'
        if self.sooner:
            out += [f'ee{lane}_{c} = Ei[{at}*{3*k.step}+row+{c*k.step+lane}];' for lane in self.lanes for c in self.E]
            out += [f'if (in{axis}{self.lane_of(axis, lane)}) gg{axis}{lane} = psi{axis}i[{self.memory_at(axis, at, lane)}];' for axis in self.side_pml for lane in self.lanes]
        if self.sooner or self.code_ahead:
            out.append(f'next_code = *(const unsigned {"int" if self.W == 4 else "short"}*)(codes+{at}*{k.step}+cell);')
        out += self.enter('i0', False)+self.share(self.place(1, False), 'h_', True)
        for t in range(1, T+1):                               # E = 0
            out += self.share(self.place(t, True), f'ep{t}', False)
        if k.pace:
            row = f'(gridDim.x+{2*len(k.fast_tiles)})'
            out.append(f'const int me = {len(k.fast_tiles)}+blockIdx.x+blockIdx.y*{row}{f"+blockIdx.z*gridDim.y*{row}"*(len(k.sets) > 1)}; int seen0 = 0, seen1 = 0, seen2 = 0, seen3 = 0;')
        if k.palette and not k.two:                           # constant memory serves the rows that a warp reads one after the other
            for name, values, at in (('rows', 'table.row', self.table_at),)*(self.absorber in (None, 0))+(('inverse', 'inverse_rows', self.inverse_at),)*(self.absorber is not None):
                out += [f'{self.real4}* const {name} = ({self.real4}*)(S+{at});',
                        f'for (int n = tid; n < {self.table_rows}; n += {self.used}) {name}[n] = {values}[n];']
            out += ['__syncthreads();']*self.flat             # its first plane looks the table up
        out += self.busy_planes()
        begin, last = max(low+T-1, T), nx-max(high, self.ahead)-1
        dense = bool(self.dense_sources or self.dense_boxes)
        # Every position runs in the first loop that can take it: up to `stop` no level computes a plane with a wall, CPML or
        # a source, up to `quiet` none that is recorded either.
        out += ['for (int i = i0; i < i1;) {', f'int stop = i < {begin} || steps < {T} ? i : (i1 < {last} ? i1 : {last});']

        def limit(name, source):
            return [f'if (events & {1 << n}u) {name} = i < {first} ? ({name} < {first} ? {name} : {first}) : (i < {end+T} ? i : {name});'
                    for n, (first, end, driven) in enumerate(self.ranges) if driven == source]
        out += limit('stop', True)+['int quiet = stop;']+limit('quiet', False)
        if self.absorber == 0:                                # the main loop runs where every plane of the levels lies between the layers
            first, end = k.loss[0][0]+T, nx-k.loss[0][1]
            out += [f'const bool lossless = i >= {first} && i < {end};', f'if (i < {end} && quiet > (lossless ? {end} : {first})) quiet = lossless ? {end} : {first};']
        if self.sparse:
            out += ['if (thinned && i < quiet) {', 'int next = i-i0; unsigned int bits = busy[next >> 5] >> (next & 31);',
                    'if (!bits) for (next = (next | 31)+1; next < i1-i0 && !(bits = busy[next >> 5]); next += 32);',
                    'next += i0+(bits ? __ffs(bits)-1 : 0);', 'if (next < quiet) quiet = next;', '}']

        def loop(test, end, before=(), **options):
            return [f'if ({test}) {{', *before, f'#pragma unroll {1 if options.get("record") else self.unroll}', f'for (; i < {end}; ++i) {{', *self.iteration(True, **options), '}',
                    *(['if (tid == 0) progress[me] = 0;'] if k.pace else []), 'continue;', '}']
        if dense:                                             # its recorders only while every level computes planes of this block
            out += loop(f'(recording || driving) && i < quiet && (!recording || (i >= x0+{T} && i < x1))', 'end',
                        ['const int end = recording && quiet > x1 ? x1 : quiet;', *self.dense_setup()], dense=True)
        calm = f'i < quiet{" && !recording && !driving" if dense else ""}'
        if self.absorber == 0:
            out += loop(calm+' && lossless', 'quiet', lossless=True)
        out += loop(calm, 'quiet')
        if k.points or self.groups:                           # up to `loud` some level computes a plane of these recorders
            loud = ['int loud = i+1;', *(f'if ((events & {1 << n}u) && i >= {first} && loud < {end+T}) loud = {end+T};'
                                         for n, (first, end, driven) in enumerate(self.ranges) if not driven)]
            if dense:
                loud.append(f'if (recording) loud = i < x0+{T} ? (loud > x0+{T} ? loud : x0+{T}) : i >= x1 ? i1 : loud;')
            out += loop(f'i < stop{" && !driving" if dense else ""}', 'loud', [*loud, 'if (loud > stop) loud = stop;'], record=True)
        return out+[*self.iteration(False), '++i;', '}']


def table_rows(dtype):
    """Entries of the material table. The last one belongs to the padding cells."""
    return TABLE_BYTES//(4*dtype.itemsize)


def material_codes(inverse, limit=None):
    """(uint8 code per cell, distinct triples) of an inverse permittivity (..., 3), or None above `limit` triples."""
    limit = limit or table_rows(inverse.dtype)-1
    cells = inverse.reshape(-1, 3)
    words = cells.view(torch.int64 if inverse.dtype == torch.float64 else torch.int32)
    mix = torch.tensor([-7046029254386353131, 4354685564936845355, -8663945395140668459], device=inverse.device)
    size = max(2**18, len(cells)//256)                        # cells per batch: the keys take about 80 bytes per cell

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


class Box(NamedTuple):
    """Recorded cells of one field component: every combination of its positions along x, the slow and the fast axis."""
    family: str
    component: int
    start: int                     # place of its values in a slot
    strides: tuple                 # distance between the values of neighbouring positions
    held: tuple                    # the positions along each axis: None if all, a tuple if few, or else the place of their table


class Group(NamedTuple):
    """Boxes that are recorded on the same steps: the multiples n*every, each into slot n % slots of `stride` values."""
    every: int
    slots: int
    stride: int
    boxes: tuple
    sparse: bool                   # thinned planes: they leave most positions along x free


class PlaneSpectra:
    """Online DFT of the frequency planes that sample the same steps, up to SLOTS samples per launch.

    The terms, their precision and their order are those of cuda_monitors.FusedFrequencyPlanes.
    """
    def __init__(self, monitors):
        self.monitors = list(monitors)
        self.every, self.shape = self.monitors[0].monitor.time_downsample, tuple(self.monitors[0].grid.E.shape[:3])
        self.since = 0                                        # the first step whose sample is not added yet
        self.last = False                                     # whether only last steps of passes are sampled: they are copied from the bank
        axis = np.repeat(range(3), self.shape)
        self.maps = [self._corners(m.maps) for m in self.monitors]
        held = torch.stack([self._held(index) for maps in self.maps for index, _ in maps]).cpu().numpy()
        parts = [(name, 'xyz'.index(m.monitor.normal)) for m in self.monitors for name in m.components]
        for alike in (True, False):
            # The planes of a stack share a box per component: they only differ along their normal. Where the planes
            # differ in many ways, all with the same normal share it, because every box adds to the kernel.
            boxes = {}
            keys = [(name, normal, cells[axis != normal].tobytes() if alike else None) for (name, normal), cells in zip(parts, held)]
            for key, cells in zip(keys, held):
                boxes[key] = boxes.get(key, False) | cells
            if len(boxes) <= 16:
                break
        self.stride, single = 0, {}
        for key, held in boxes.items():
            name, normal, _ = key
            cells = [np.flatnonzero(held[axis == a]) for a in range(3)]
            # Two components with the same cells lie side by side where no run of cells is stored at once: a thread stores both.
            other = single.pop((name[0], held.tobytes()), None) if normal == 2 else None
            if other:
                start, strides = other.start+1, other.strides
            else:
                size, strides = 1+(normal == 2), [0, 0, 0]
                for a in sorted(range(3), key=lambda a: (a == normal, -a)):   # the points of a plane are neighbours
                    strides[a], size = size, size*len(cells[a])
                start, self.stride = self.stride, self.stride-(-size//4)*4    # whole rows are stored as vectors
            boxes[key] = SimpleNamespace(family=name[0], component='xyz'.index(name[1].lower()), start=start, strides=strides, cells=cells)
            if normal == 2 and not other:
                single[name[0], held.tobytes()] = boxes[key]
        self.boxes, boxed = list(boxes.values()), iter(keys)
        self.places = [[boxes[next(boxed)] for _ in maps] for maps in self.maps]           # the box of every component
        if self.stride >= 2**31:
            raise Unsupported('more than 2^31 recorded values per step')

    @staticmethod
    def _corners(maps):
        """The interpolation corners (index, weight) of every component without those that weigh nothing at any point."""
        used = [torch.nonzero((weight != 0).any(dim=1))[:, 0] for _, weight in maps]
        most = max(1, *(len(corners) for corners in used))
        out = []
        for (index, weight), corners in zip(maps, used):      # a component with fewer corners repeats its first one without weight
            pad = corners.new_zeros(most-len(corners))+(corners[0] if len(corners) else 0)
            weight = weight[torch.cat([corners, pad])]
            weight[len(corners):] = 0
            out.append((index[torch.cat([corners, pad])], weight))
        return out

    def _cells(self, index):
        cell = index//3
        return cell//(self.shape[1]*self.shape[2]), (cell//self.shape[2]) % self.shape[1], cell % self.shape[2]

    def _held(self, index):
        """Whether an interpolation corner lies at each position along x, y and z, one axis after the other."""
        held = torch.zeros(sum(self.shape), dtype=torch.bool, device=index.device)
        for axis, cells in enumerate(self._cells(index)):
            held[cells+sum(self.shape[:axis])] = True
        return held

    def layout(self, kernel, places):
        """The Group for the text of a kernel. Its tables of positions are added to the keys of `places`: {table: place}."""
        axes, boxes = ((0, self.shape[0]), (kernel.slow, kernel.ns), (kernel.fast, kernel.width)), []
        for box in self.boxes:
            positions = []
            for a, n in axes:
                cells = box.cells[a]
                if len(cells) == n or len(cells) <= 4:
                    positions.append(None if len(cells) == n else tuple(map(int, cells)))
                    continue
                held = np.zeros(n+3, np.int32)
                held[cells] = 1
                words = (np.cumsum(held)-held << 4 | sum(np.roll(held, -j) << j for j in range(4)))[:n]
                positions.append(places.setdefault(words.astype(np.int32).tobytes(), sum(map(len, places))//4))
            boxes.append(Box(box.family, box.component, box.start, tuple(box.strides[a] for a, _ in axes), tuple(positions)))
        held = len(np.unique(np.concatenate([box.cells[0] for box in self.boxes])))
        sparse = 2*held <= self.shape[0] and all(isinstance(box.held[0], int) for box in boxes)
        return Group(self.every, self.slots, self.stride, tuple(boxes), sparse)

    def bind(self, kernel, counter):
        """Compile for the ring of a YeePass and create the index tables."""
        import cupy
        self.cp, self.device = cupy, kernel.device
        first = self.monitors[0]
        if self.last:
            self.ring = kernel._zeros(self.slots, self.stride)
        rows, groups, self.owners = [], {}, []
        for m, maps, places in zip(self.monitors, self.maps, self.places):
            key = m.frequency.tobytes(), m.grid.time_step
            if key not in groups:
                groups[key] = m.omega, m.half_phase, torch.zeros((2, len(m.frequency), self.slots, 2), device=counter.device, dtype=first.value.real.dtype)
            index = torch.cat([self._offsets(box, index) for box, (index, _) in zip(places, maps)]).to(torch.int32).contiguous()
            weight = torch.cat([w for _, w in maps]).contiguous()
            arrays = [index, weight, m.value, *m.windows, groups[key][2]]
            self.owners += arrays
            corners, points = maps[0][0].shape
            rows.append([*(a.data_ptr() for a in arrays), points, len(m.frequency), corners, len(m.components), sum(c[0] == 'E' for c in m.components)])
        blocks = plane_blocks([(j, m.value[0].numel(), len(m.frequency)) for j, m in enumerate(self.monitors)])
        phases = [[w.data_ptr(), h.data_ptr(), phase.data_ptr(), phase.shape[1]] for w, h, phase in groups.values()]
        self.owners += [t for group in groups.values() for t in group]
        self.frequencies, self.groups, self.blocks = max(row[3] for row in phases), len(phases), len(blocks)
        tables = [torch.tensor(v, device=counter.device, dtype=torch.int64) for v in (rows, blocks, phases)]
        self.owners += tables
        source = SPECTRA.replace('REAL', kernel.real).replace('SPECTRAL_', 'double' if first.value.dtype == torch.complex128 else 'float').replace('SLOTS', str(self.slots)).replace('BATCH', str(min(8, self.slots)))
        if self.last:
            axes, cells = (0, kernel.slow, kernel.fast), [c for box in self.boxes for c in box.cells]
            at = np.cumsum([0, *map(len, cells)]).tolist()
            self.copied = [[int(box.family == 'H'), box.component, box.start, *(box.strides[a] for a in axes), *(len(box.cells[a]) for a in axes), *(at[3*j+a] for a in axes)]
                           for j, box in enumerate(self.boxes)]
            self.positions = [torch.tensor(np.asarray(v), device=counter.device, dtype=torch.int32).contiguous() for v in (self.copied, np.concatenate(cells))]
            self.owners += self.positions
            source += COPY.replace('REAL', kernel.real).replace('NX', str(kernel.shape[0])).replace('SLOW', str(kernel.ns)).replace('STRIP', str(kernel.strip)).replace('SLOTS', str(self.slots))
        with cupy.cuda.Device(self.device), self._stream():
            self.accumulate, self.module = _compile(source, self.device, cupy.cuda.Device(self.device).compute_capability, 'accumulate_planes')
            if self.last:
                self.copy = self.module.get_function('copy_planes')
                self.banks = [tuple(_direct_cuda_view(cupy, kernel.fields[name][bank]) for name in 'EH') for bank in (0, 1)]
                self.positions = [cupy.from_dlpack(t) for t in self.positions]
            self.phase = self.module.get_function('spectral_phases')
            self.table, self.block_table, self.phase_table, self.counter = (cupy.from_dlpack(t) for t in (*tables, counter))
            self.values = _direct_cuda_view(cupy, self.ring)

    def _stream(self):
        return self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream, device_id=self.device)

    def _offsets(self, box, index):
        """Place in a slot of every interpolation corner of one component."""
        offset = box.start
        for held, stride, cells in zip(box.cells, box.strides, self._cells(index)):
            offset = offset+stride*torch.searchsorted(torch.as_tensor(held, device=index.device), cells)
        return offset

    def samples(self, start, end):
        """Number of sampled steps among start .. end-1."""
        return -(-end//self.every)+(-start//self.every)

    def gather(self, bank, shift):
        """Copy the sample of step counter+shift from a bank."""
        with self.cp.cuda.Device(self.device), self._stream():
            self.copy((max(-(-row[6]*row[7]//256) for row in self.copied), len(self.copied)), (256,),
                      (*self.banks[bank], self.counter, *self.positions, self.values, np.int64(self.stride), np.int32(self.every), np.int32(shift)))

    def launch(self, shift, count):
        """Add the samples of the steps counter+shift .. counter+shift+count-1, at most `slots`."""
        i32 = np.int32
        with self.cp.cuda.Device(self.device), self._stream():
            self.phase(((self.frequencies*self.slots+127)//128, self.groups), (128,), (self.phase_table, self.counter, i32(self.every), i32(shift), i32(count)))
            self.accumulate((self.blocks,), (256,), (self.table, self.block_table, self.counter, self.values, np.int64(self.stride), i32(self.every), i32(shift), i32(count)))


SPECTRA = r'''
typedef REAL real;
typedef SPECTRAL_ spectral;
struct __align__(2*sizeof(spectral)) Phase { spectral re, im; };
// Sample k = 0, 1, ... is the k-th multiple of `every` among the steps counter+shift .. counter+shift+count-1.
extern "C" __global__ void spectral_phases(const long long* groups, const long long* counter, int every, int shift, int count) {
    const long long* row = groups+4*blockIdx.y;
    const int nf = (int)row[3], i = blockIdx.x*blockDim.x+threadIdx.x, f = i/SLOTS;
    const long long from = counter[0]+shift, step = ((from+every-1)/every+i%SLOTS)*every;
    if (f >= nf || step >= from+count) return;
    const double* omega = (const double*)row[0];
    const spectral* half = (const spectral*)row[1];
    Phase* phase = (Phase*)row[2]+i;
    double si, co;
    sincos(omega[2*f+1]*(double)(step+1), &si, &co);
    const spectral er = (spectral)co, ei = (spectral)si;
    phase[0].re = er; phase[0].im = ei;
    phase[nf*SLOTS].re = er*half[2*f]-ei*half[2*f+1];
    phase[nf*SLOTS].im = er*half[2*f+1]+ei*half[2*f];
}
// The compiler neither moves nor splits these.
__device__ __forceinline__ void load(const float* p, float& a, float& b) { asm volatile("ld.global.v2.f32 {%0, %1}, [%2];" : "=f"(a), "=f"(b) : "l"(p)); }
__device__ __forceinline__ void load(const float* p, float& a, float& b, float& c, float& d) { asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(a), "=f"(b), "=f"(c), "=f"(d) : "l"(p)); }
__device__ __forceinline__ void load(const double* p, double& a, double& b) { asm volatile("ld.global.v2.f64 {%0, %1}, [%2];" : "=d"(a), "=d"(b) : "l"(p)); }
__device__ __forceinline__ void load(const double* p, double& a, double& b, double& c, double& d) { load(p, a, b); load(p+2, c, d); }
__device__ __forceinline__ void store(float* p, float a, float b) { asm volatile("st.global.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b)); }
__device__ __forceinline__ void store(double* p, double a, double b) { asm volatile("st.global.v2.f64 [%0], {%1, %2};" :: "l"(p), "d"(a), "d"(b)); }
// A thread interpolates the waiting samples of one value of a plane and adds them to a range of its frequencies.
// The ring holds step n in slot n/every % SLOTS. Whole batches of samples need no test per sample.
extern "C" __global__ void __launch_bounds__(256, 2) accumulate_planes(const long long* table, const long long* blocks, const long long* counter,
                                             const real* __restrict__ ring, long long stride, int every, int shift, int count) {
    const long long* block = blocks+4*blockIdx.x;
    const long long* row = table+11*block[0];
    const long long n = row[6], i = block[1]+threadIdx.x, from = counter[0]+shift, first = (from+every-1)/every;
    const int nf = (int)row[7], corners = (int)row[8], nc = (int)row[9], samples = (int)((from+count+every-1)/every-first);
    if (i >= n*nc || samples <= 0) return;
    const int c = (int)(i%nc), magnetic = c >= row[10];
    const long long p = i/nc;
    const int* index = (const int*)row[0]+c*corners*n+p;
    const real* weight = (const real*)row[1]+c*corners*n+p;
    const real* window = (const real*)row[3+magnetic]+first*every;
    const int start = (int)block[2], end = (int)block[3];
    const long long step = 2*n*nc;                            // from one frequency to the next
    spectral* out = (spectral*)row[2]+start*step+2*i;
    const spectral* phase = (const spectral*)row[5]+2*(magnetic*nf+start)*SLOTS;
    spectral re1 = 0, im1 = 0, re2 = 0, im2 = 0;              // of the next two frequencies
    load(out, re1, im1);
    if (start+1 < end) load(out+step, re2, im2);
    real value[SLOTS];
#pragma unroll
    for (int k = 0; k < SLOTS; ++k) value[k] = 0;
#pragma unroll
    for (int b = 0; b < SLOTS; b += BATCH) {
        if (b < samples) {                                    // slots beyond the last sample are read but not used
            for (int j = 0; j < corners; ++j) {
                const long long at = index[j*n];
                const real w = weight[j*n];
#pragma unroll
                for (int k = b; k < b+BATCH; ++k) value[k] += ring[((first+k) & (SLOTS-1))*stride+at]*w;
            }
#pragma unroll
            for (int k = b; k < b+BATCH; ++k) if (k < samples) value[k] = value[k]*window[k*every];
        }
    }
    for (int f = start; f < end; ++f, out += step, phase += 2*SLOTS) {
        spectral re = re1, im = im1, a, b, c, d;
        re1 = re2; im1 = im2;
        if (f+2 < end) load(out+2*step, re2, im2);
#pragma unroll
        for (int j = 0; j < SLOTS; j += BATCH) {
            if (BATCH > 1 && j+BATCH <= samples) {
#pragma unroll
                for (int k = j; k < j+BATCH; k += 2) {
                    load(phase+2*k, a, b, c, d);
                    re += a*value[k]; im += b*value[k];
                    re += c*value[k+1]; im += d*value[k+1];
                }
            } else if (j < samples) {
#pragma unroll
                for (int k = j; k < j+BATCH; ++k) if (k < samples) { load(phase+2*k, a, b); re += a*value[k]; im += b*value[k]; }
            }
        }
        store(out, re, im);
    }
}
'''

COPY = r'''
// Copy the recorded cells of the state after step counter+shift from a bank: a block per 256 lines along the fast axis, a row of blocks per box.
extern "C" __global__ void copy_planes(const REAL* __restrict__ E, const REAL* __restrict__ H, const long long* counter, const int* __restrict__ boxes, const int* __restrict__ cells,
                                       REAL* __restrict__ ring, long long stride, int every, int shift) {
    const int* box = boxes+12*blockIdx.y;                     // H or E, component, start; strides, numbers and places of the positions along x, the slow and the fast axis
    const int line = blockIdx.x*256+threadIdx.x, ix = line/box[7], is = line%box[7], n = box[8];
    if (ix >= box[6]) return;
    const REAL* field = (box[0] ? H : E)+((long long)(3*cells[box[9]+ix]+box[1])*SLOW+cells[box[10]+is])*STRIP;
    REAL* to = ring+((counter[0]+shift)/every & (SLOTS-1))*stride+box[2]+(long long)ix*box[3]+(long long)is*box[4];
    const int* at = cells+box[11];
    for (int j = 0; j < n; j += 8) {
        REAL value[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) if (j+k < n) value[k] = field[(long long)(at[j+k]/STRIP)*(NX*3*SLOW*STRIP)+at[j+k]%STRIP];
#pragma unroll
        for (int k = 0; k < 8; ++k) if (j+k < n) to[(long long)(j+k)*box[5]] = value[k];
    }
}
'''


class MultistepRun:
    """The time loop of a resident run in passes of up to T steps.

    The grid arrays E and H are valid after finish(); before that plane() gives the current fields on a plane.
    """
    def __init__(self, kernel, spectra, counter, traces, codes, *, graph=True, soft=False):
        """codes: of the inverse permittivity. soft: the host may stop the run at the end of a pass that contains a barrier."""
        self.kernel, self.spectra, self.counter, self.soft = kernel, spectra, counter, soft
        grid = self.grid = kernel.grid
        self.T = kernel.T
        # Without padding the grid arrays are one of the two banks. They are zero, which holds in either memory order.
        self.shared_bank = kernel.width == kernel.nf
        self._admit(codes is not None)
        batch = self.T*(SLOTS//self.T)
        self.width = batch*(64//batch)                        # steps of one captured graph at most
        self.completed = 0
        # A graph also adds the samples that its passes recorded, unless the ring holds those of longer times.
        self.waiting = [spectra for spectra in self.spectra if spectra.slots*spectra.every > self.width]
        buffers = None
        if self.shared_bank:
            buffers = {name: [field.view(-1), torch.zeros_like(field).view(-1)] for name, field in (('E', grid.E), ('H', grid.H))}
        kernel.allocate(counter=counter, traces=traces, codes=codes, buffers=buffers)
        for spectra in self.spectra:
            spectra.bind(kernel, counter)
        self.graphs = {} if graph else None
        self.stream = torch.cuda.Stream() if graph else None
        self.replays = 0

    def _admit(self, palette):
        """Choose rings that fit the free memory beside the second bank, the material and CPML arrays."""
        from .cuda_memory import cuda_budget_limit
        k = self.kernel
        nx, real = k.shape[0], k.dtype.itemsize
        cells = nx*k.plane
        rows = [k.pml[axis][2] if axis in k.pml else 0 for axis in range(3)]
        required = (real*6*cells*(1 if self.shared_bank else 2)+(2*cells if palette else 3*real*cells)
                    + 8*real*(rows[0]*k.plane+(nx+1)*(rows[k.slow]*k.width+rows[k.fast]*k.ns))+32*2**20)
        corners = [weight.numel() for spectra in self.spectra for maps in spectra.maps for _, weight in maps]
        required += (4+real)*sum(corners)+64*max(corners, default=0)              # their index tables, and to make one of them
        least = {spectra: 2**math.ceil(math.log2(math.ceil(k.T/spectra.every))) for spectra in self.spectra}       # the samples of a pass
        for spectra in self.spectra:                          # the registers of two blocks hold half as many doubles
            spectra.slots = max(SLOTS >> (spectra.monitors[0].value.dtype == torch.complex128), least[spectra])
        while True:
            size = required+real*sum(spectra.slots*spectra.stride for spectra in self.spectra)
            if size <= cuda_budget_limit(k.tensor_device, size):
                return
            longer = [spectra for spectra in self.spectra if spectra.slots > least[spectra]]
            if not longer:
                raise Unsupported(f'this grid within the free GPU memory: it needs {size/2**30:.2f} GiB more')
            max(longer, key=lambda spectra: spectra.slots*spectra.stride).slots //= 2          # halve the largest ring

    def stops(self, steps, barriers=()):
        """The numbers of completed steps at which the host stops the run: the barriers, or the ends of their passes."""
        ends = {*barriers, steps}
        if not all(0 < end <= steps for end in ends):
            raise ValueError('Observation barriers must lie within the run.')
        if self.soft:
            single = int(any(spectra.last for spectra in self.spectra))       # every multiple of T is the last step of a pass
            ends = {min(end+(single-end) % self.T, steps) for end in ends} | ({1} if single else set())
        return sorted(ends)

    def schedule(self, steps, barriers=(), completed=0):
        """(completed steps, steps to advance), stopping at every host barrier, from `completed` steps on."""
        for end in self.stops(steps, barriers):
            while completed < end:
                advance = min(self.width, end-completed)
                completed += advance
                yield completed, advance

    def _launch(self, count):
        done, since = 0, {spectra: 0 for spectra in self.spectra if spectra not in self.waiting}
        while done < count:
            steps = min(self.T, count-done)
            self.kernel.launch(steps, done)
            done += steps
            for spectra in self.spectra:
                if spectra.last and (self.began+done-1) % spectra.every == 0:
                    spectra.gather(self.kernel.parity, done-1)
            for spectra, start in since.items():
                # The next pass may record one sample more than fits, wherever the multiples of `every` lie.
                if done == count or math.ceil((done+min(self.T, count-done)-start)/spectra.every) > spectra.slots:
                    spectra.launch(start, done-start)
                    since[spectra] = done
        self.counter.add_(count)

    def _add(self, ahead=0):
        """Add the samples that wait outside of the graphs, or only those of rings that cannot hold the next `ahead` steps."""
        for spectra in self.waiting:
            if spectra.samples(spectra.since, self.completed+ahead) > (spectra.slots if ahead else 0):
                spectra.launch(spectra.since-self.completed, self.completed-spectra.since)
                spectra.since = self.completed

    def advance(self, count):
        self._add(count)
        self.began = self.completed
        self.completed += count
        if self.graphs is None:
            return self._launch(count)
        key = count, self.kernel.parity, *(self.began % spectra.every for spectra in self.spectra if spectra.last)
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

    def arrays(self):
        """The state after the completed steps: E, H, the CPML memory and the spectra."""
        self._add()
        k = self.kernel
        return [*(pair[k.parity] for pair in (*k.fields.values(), *k.memory.values())), *(m.value for spectra in self.spectra for m in spectra.monitors)]

    def resume(self, completed):
        """Continue from arrays() after `completed` steps."""
        self.completed = completed
        for spectra in self.spectra:
            spectra.since = completed

    def plane(self, family, component, axis, index):
        """One component of the current fields on a plane, along the other two axes."""
        k = self.kernel
        field = k.view(family)[:, :, component]               # [strip][x][slow][cell]
        if axis == k.fast:
            return field[index//k.strip, :, :, index % k.strip]
        data = field.select(1 if axis == 0 else 2, index).transpose(0, 1).flatten(1)[:, :k.nf]
        return data.T if axis == 0 and k.slow == 2 else data

    def finish(self):
        """Add the waiting samples and write the current fields to the grid arrays."""
        self._add()
        k = self.kernel
        for family, field in (('E', self.grid.E), ('H', self.grid.H)):
            bank = k.parity
            if self.shared_bank and bank == 0:                # the state lies in the memory of the grid array itself
                k.fields[family][1].copy_(k.fields[family][0])
                bank = 1
            for values, target in k.matched(k.view(family, bank), field.permute(0, 3, k.slow, k.fast)):
                target.copy_(values)


def validate_steps(value):
    if value != 'auto' and (isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= FLAT_STEPS):
        raise ValueError(f"steps_per_launch must be 'auto' or an integer from 1 to {MAX_STEPS}, in 2D to {FLAT_STEPS}.")
    return value


def supported(project):
    """Whether the media, sources and faces of a project allow several steps per launch, as far as they tell before the grid exists."""
    region, used = project.region, {s.material for s in project.structures if s.enabled}
    return not (any(m.oscillators for m in project.materials if m.name in used) or any(s.enabled and s.kind == 'tfsf' for s in project.sources)
                or region.cuda_monitor_kernel == 'torch' and any(m.enabled and m.kind == 'field' for m in project.monitors)
                or len({axis for axis, _ in absorber_faces(project)}) > 1)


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
            ('absorber faces on more than one axis', len({axis for axis, _ in getattr(grid, 'absorber_faces', ())}) > 1),
            ('TFSF sources', bool(grid.incident_states)),
            ('stored upper PMC faces', bool(grid.pmc_upper))):
        if found:
            raise Unsupported(reason)


def prepare_run(grid, request, steps, sources, points, monitors, counter, traces, *, barriers=(), graph=True, soft=False):
    """The MultistepRun of a resident run, or None where the per-step kernels stay.

    sources: {'E': [...], 'H': [...]} of (values, field, location, Bloch profile), points: [(component name, cell)].
    barriers: the numbers of completed steps at which the host stops the run, or with `soft` up to T-1 steps later.
    On a large grid the codes of its materials take the place of grid.inverse_permittivity, which is then None.
    """
    if request == 1:
        return None
    region, shape, codes = grid.region, grid.E.shape, None
    cells = math.prod(shape[:3])
    wide, large = 3*cells >= 2**31, cells >= LARGE and grid.E.dtype == torch.float32         # wide: beyond the index of the per-step kernels
    try:
        _check_support(grid, monitors)
        if request != 'auto' and request > MAX_STEPS and shape[2] > 1:
            raise Unsupported(f'3D grids, which take at most {MAX_STEPS} steps per launch')
        terms = {family: [(loc[3], tuple(i.indices(n)[:2] if isinstance(i, slice) else (int(i), int(i)+1) for i, n in zip(loc, shape[:3])), values)
                          for values, _, loc, _ in sources[family]] for family in 'EH'}
        places = [(name[0], 'xyz'.index(name[1].lower()), tuple(map(int, cell))) for name, cell in points]
        # The fields of a run start at zero, and in 2D a polarization without a source keeps them there.
        polarizations = [n for n, fields in enumerate(POLARIZATIONS) if any(term[0] in getattr(fields, family) for family in 'EH' for term in terms[family])] if shape[2] == 1 else []
        kind = repr((region.shape, region.boundaries, region.pml_cells, grid.E.dtype, grid.E.device, polarizations))
        if request == 'auto' and not wide:
            driven = [term[:2] for family in 'EH' for term in terms[family]]
            contents = repr((kind, driven, steps if len(driven) > 1 else None, places, [m.monitor.model_dump(exclude={'id', 'name'}) for m in monitors],
                             grid.courant_number, [wall for _, wall in grid.metric.values()]))
            if kind in _slower or not _worthwhile(grid, steps, contents):
                return None
        groups = {}
        for m in monitors:
            groups.setdefault((m.monitor.time_downsample, m.value.dtype), []).append(m)
        spectra = [PlaneSpectra(group) for group in groups.values()]
        counts = (request,) if request != 'auto' else range(_best_steps(grid), 1, -1)
        for count in counts:
            for group in spectra:
                group.last = soft and group.every % count == 0
            try:
                kernel = YeePass(grid, count, sources=terms, points=places, boxes=[group for group in spectra if not group.last], polarizations=polarizations)
                break
            except Unsupported as exc:
                reason = str(exc)                             # not the exception, which would keep the grid alive
        else:
            raise Unsupported(reason)
        codes = material_codes(grid.inverse_permittivity)
        if large and codes is not None:
            grid.inverse_permittivity = None
        run = MultistepRun(kernel, spectra, counter, traces, codes, graph=graph, soft=soft)
        long = steps >= 250*count                             # a shorter run does not repay the search
        if (kind, count) in _blocks:
            planes, seconds = _blocks[kind, count]
            kernel.divide(planes)
        elif long or request == 'auto':
            seconds = kernel.tune(kernel.options() if long else [kernel.chunk])
            if request == 'auto' and not (large or wide) and _step_seconds(grid, kernel) < seconds:
                _slower.add(kind)
                return None
            if long:
                _blocks[kind, count] = kernel.chunk, seconds
        if long:
            _shorten(kernel, steps, run.stops(steps, barriers), seconds)
        return run
    except Unsupported as reason:
        if wide:
            raise ValueError(f'A grid of 2^31/3 cells or more needs several time steps per launch, which does not support {reason}.') from None
        if request != 'auto':
            raise ValueError(f'steps_per_launch={request} does not support {reason}. Use steps_per_launch="auto" or 1.') from None
    except RuntimeError:                                      # out of memory, or a kernel that does not compile
        if request != 'auto' or wide:
            raise
        grid.E.zero_(), grid.H.zero_()                        # trial passes may have ended with the field of a source
    kernel = run = None                                       # frees the second bank
    if grid.inverse_permittivity is None:                     # the per-step kernels need it again
        grid.inverse_permittivity = grid.E.new_empty(shape)
        for target, part in zip(grid.inverse_permittivity.view(-1, 3).split(2**24), codes[0].split(2**24)):
            target.copy_(codes[1][part.long()])
    return None


def _best_steps(grid):
    """The steps per launch that 'auto' takes where they fit. With more, the registers of a thread do not suffice, and the
    blocks of a small grid compute too many cells twice."""
    double, cells = grid.E.dtype == torch.float64, math.prod(grid.E.shape[:3])
    if grid.E.shape[2] > 1:
        return 2 if double else MAX_STEPS
    return 4 if double else FLAT_STEPS if cells >= 2**22 else 6


def _compile_seconds(grid, steps):
    """Typical time to compile a kernel of `steps` steps for this grid."""
    walls = sum(n > 1 and axis not in grid.wrap for axis, n in enumerate(grid.E.shape[:3]) if axis)
    return COMPILE_SECONDS*steps*2**walls


def _shorten(kernel, steps, barriers, seconds):
    """Compile a kernel for the most frequent rest of the steps between two barriers, if the shorter passes repay it."""
    ends = [0, *sorted({*barriers, steps})]
    rests = collections.Counter((b-a) % kernel.T for a, b in zip(ends, ends[1:]))
    rest = max(range(2, kernel.T), key=rests.__getitem__, default=0)
    # Such a pass takes more time than a full pass without a kernel of its own, and about half of it with one.
    if rest and rests[rest]*kernel.T*seconds/2 > 2*_compile_seconds(kernel.grid, rest):
        kernel.shorten(rest)


def _worthwhile(grid, steps, contents):
    """Whether half the time of the equal runs so far exceeds the time to compile a kernel for them."""
    import cupy
    attributes = cupy.cuda.Device(grid.E.device.index).attributes
    bandwidth = .8*attributes['MemoryClockRate']*1e3*2*attributes['GlobalMemoryBusWidth']/8
    if not bandwidth or steps < _best_steps(grid):
        return False
    # The per-step kernels move 21 values per cell, and their launches take 10 us or more per step.
    _elapsed[contents] = _elapsed.get(contents, 0.)+steps*(21*grid.E.element_size()*math.prod(grid.region.shape)/bandwidth+1e-5)
    return _elapsed[contents]/2 > _compile_seconds(grid, _best_steps(grid))


def _step_seconds(grid, kernel):
    """Seconds of one step of the per-step kernels on the empty fields."""
    grid.update_E(), grid.update_H()                          # compiles them
    kernel.occupy(40)
    marks = [kernel.mark()]
    for _ in range(4):
        grid.update_E(), grid.update_H()
        marks.append(kernel.mark())
    marks[-1].synchronize()
    kernel.clear()
    for tensor in (grid.E, grid.H, *grid.memory_states):
        tensor.zero_()
    return min(a.elapsed_time(b) for a, b in zip(marks, marks[1:]))*1e-3
