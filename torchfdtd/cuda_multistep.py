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

Every value is computed by the expressions of the per-step kernels in the same order. Inside a run the fast axis is cut
into strips of 16 cells: the fields lie as F[strip][x][component][y][z]. A block then reads from the same few memory pages
on its whole way along x. In the order of the grid every plane of a large cross-section lies in pages of its own.

Bloch fields F(r+L) = exp(i*phase)*F(r) are complex, but every coefficient is real: away from the seam their real and
imaginary parts do not act on each other. Each part is an image of its own with its own blocks. A tile that crosses a seam
continues the fields of its stored cells beyond it: what it loads from there is turned by the phase, which takes the
other image. No tile closes on itself. The per-step kernels turn the differences at the seam instead of the fields, so the
two agree to rounding and not bit for bit.
"""
from __future__ import annotations

import collections
import copy
import itertools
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
SMALL = 2**24                      # 3D grids below this size can be faster with fewer steps per launch,
TINY = 2**19                       # and FP32 ones below this size with the second of these
TILES = (32, 4), (16, 2)           # tiles of a 3D grid without walls: cells along the slow axis and cells per thread
_elapsed = {}                      # estimated seconds of the runs so far under 'auto', by what their kernel text depends on
_blocks = {}                       # planes per block chosen by trial passes and their seconds per step, by grid, steps per launch and tiles
_slower = set()                    # grids whose per-step kernels were faster in the trial


class Unsupported(ValueError):
    """A run that has to keep the per-step kernels."""


class Tile(NamedTuple):
    """Cells origin .. origin+size-1 along one tile axis. The tile stores the cells first .. end-1."""
    origin: int
    size: int
    first: int
    end: int
    wall: bool                     # holds a wall, layers or the seam of a periodic axis
    turn: int = 0                  # periods from the cells 0 .. n-1 down to those that the tile stores (Bloch axes)


class Fields(NamedTuple):
    """The components of E and H that a block advances, and which half of a 2D array of CPML memory is theirs."""
    E: tuple
    H: tuple
    half: int = 0


ALL = Fields((0, 1, 2), (0, 1, 2))
POLARIZATIONS = Fields((2,), (0, 1)), Fields((0, 1), (2,), 1)


class Region(NamedTuple):
    """Tiles that run the same code: with or without walls, layers or a seam along each tile axis, and their extents."""
    slow_wall: bool
    fast_wall: bool
    run: int                       # cells per thread
    rows: int                      # cells along the slow axis
    cells: int                     # cells along the fast axis


def tile_axis(n, periodic, walls, size, frame, halo, step=1, seam=False, bloch=False):
    """Overlapping tiles along an axis of n cells: `halo` cells are lost at a cut edge.

    walls: cells at both ends that touch a wall or lie in layers. They belong to tiles of `frame` cells, whose code
    handles walls and layers; the other tiles never read them.
    seam: whether up to three cells of the padding end a periodic axis. They lie in the middle of the first tile, whose code
    passes over them, and too far from the cells that the others store to matter there.
    bloch: whether the fields turn at the seam of the periodic axis. A tile then never closes on itself, and it stores cells of
    one period only."""
    if n == 1 or periodic and n <= size and not bloch:        # one tile holds the whole axis
        return [Tile(0, n, 0, n, seam)]
    if seam and bloch:
        margin = halo
        while margin-3*-(-margin//n) < halo:                  # each crossing passes over up to three cells of the padding
            margin += halo
        if n+2*margin <= size:
            return [Tile(-margin, size, 0, n, True)]
        if n <= size//2:
            raise Unsupported(f'a Bloch axis with {n} cells and padding')
    low, high = (0, n+2*size) if periodic else (-(-walls[0]//step)*step, (n-walls[1])//step*step)
    tiles, row = [], 0
    if seam:
        row, n, whole = size//2-halo, n-size//2+halo, n
        if bloch:                                             # the cells on the two sides of the seam lie in different periods
            n = max(n, row)
            tiles += [Tile(-size//2, size, 0, row, True), Tile(-size//2, size, n-whole, 0, True, 1)]
        else:
            tiles.append(Tile(-size//2, size, -row, row, True))
    while row < n:
        start = row-halo if row or periodic else 0            # first cell the tile needs
        if (periodic or start >= low) and high-start > frame and high-low >= size:
            origin, extent, wall = min(start, high-size), size, False
        else:
            origin, extent, wall = min(start, n-min(frame, n)), min(frame, n), True
        end = n if wall and origin+extent == n else origin+extent-halo
        if end <= row or tiles and origin <= tiles[-1].origin:
            raise Unsupported(f'tiles of {extent} cells along an axis of {n} cells')
        tiles.append(Tile(origin, extent, row, min(end, n), wall or bloch and not seam and (origin < 0 or origin+extent > n)))
        row = end
    return tiles


def tile_plan(steps, shape, periodic, walls, *, threads=256, interior=(32, 4), frame=(16, 2), narrow=(True, True), seam=False, bloch=(False, False)):
    """(tiles along the slow axis, tiles along the fast axis, regions) of a (slow, fast) cross-section.

    walls: for each axis the cells at both ends that touch a wall or lie in its layers (0, 0 on a periodic axis).
    narrow: for each axis whether the tiles at its walls are of frame[0] cells with frame[1] cells per thread, which leaves
    registers for CPML. Otherwise they are as large as the others.
    seam: whether the fast axis, whose length is a multiple of four, is periodic and ends with cells of the padding.
    bloch: for each axis whether the fields turn at its seam."""
    narrow = tuple(a and not b for a, b in zip(narrow, bloch))
    rows, run = interior
    cells = threads*run//rows
    slow = tile_axis(shape[0], periodic[0], walls[0], rows, frame[0] if narrow[0] else rows, steps, bloch=bloch[0])
    fast = tile_axis(shape[1], periodic[1], walls[1], cells, frame[0] if narrow[1] else cells, -(-steps//run)*run, 4, seam, bloch[1])
    regions = {(s.wall, f.wall): Region(s.wall, f.wall, min(run, frame[1]) if s.wall and narrow[0] or f.wall and narrow[1] and not seam else run, s.size, f.size)
               for s in slow for f in fast}
    return slow, fast, list(regions.values())


def _literal(value, real):
    return f'({float(value):.17g})' if real == 'double' else f'((float){float(value):.17g})'


def _table(name, rows):
    place = '__constant__' if len(rows) <= 2**10 else '__device__ const'               # the constant memory of all tables ends at 64 KiB
    return f'{place} int {name}[{len(rows)}][{len(rows[0])}] = {{'+', '.join('{'+','.join(map(str, row))+'}' for row in rows)+'};'


class YeePass:
    """The kernel that advances the fields of a grid by up to T steps, with its field, CPML and material arrays.

    The constructor lays out the tiles and raises Unsupported where a pass is not possible; allocate() creates the
    arrays and compiles the kernel.
    sources: {'E': [...], 'H': [...]} of (component, box, values per step), with complex fields and (complex weight per cell or None) at the end
    points:  [(family, component, cell)], recorded into traces[step, point]
    boxes:   [PlaneSpectra], whose cells are recorded on the steps that they sample, each into its own ring
    feeds:   [(family, component, box)], boxes of cells that each take a value of their own per step, added like a source.
             launch(shift=n) reads rows n .. n+T-1 of `feed`, which has `feed_steps` rows; with shift < 0 nothing is added.
    polarizations: the places in POLARIZATIONS of those that a 2D grid advances, None for both. The others have to be zero.
    """
    def __init__(self, grid, steps, *, sources=None, points=(), boxes=(), feeds=(), feed_steps=0, chunk=None, threads=None, interior=None,
                 frame=None, narrow=None, pace=None, shared=None, polarizations=None):
        import cupy
        flat = grid.E.shape[2] == 1
        interiors = (interior,) if interior else ((1, 4),) if flat else TILES
        frame = frame or ((64, 2) if flat else (16, 2))
        self.threads = threads or (32 if flat else 256)
        self.sets = tuple(POLARIZATIONS[n] for n in polarizations or (0, 1)) if flat else (ALL,)
        self.grid, self.cp = grid, cupy
        self.shape = nx, ny, nz = tuple(grid.E.shape[:3])
        self.dtype, self.tensor_device, self.device = grid.E.real.dtype, grid.E.device, grid.E.device.index
        self.images = 1+grid.E.is_complex()                   # the real part of the fields and the imaginary part
        self.real = 'double' if self.dtype == torch.float64 else 'float'
        # Tile axes: rows along `slow`, runs of cells along `fast`. A 2D grid has one row.
        self.slow, self.fast = (2, 1) if nz == 1 else (1, 2)
        self.ns, self.nf = self.shape[self.slow], self.shape[self.fast]
        self.periodic = [axis in grid.wrap for axis in range(3)]
        self.bloch = [self.images == 2 and axis in grid.wrap and grid.region.boundaries.pair(axis)[0].kind == 'bloch' for axis in range(3)]
        self.windings = 2+max([0]+[-(-self.threads*4//self.shape[axis]) for axis in (1, 2) if self.bloch[axis]])          # periods in a tile at most
        self.width = -(-self.nf//4)*4
        self.plane = self.ns*self.width
        # 16 cells of FP32 are 64 bytes, the least that a GPU reads from its memory. The last strip may be incomplete. A 2D grid is one strip.
        self.strip = self.width if flat else min(16, self.width)
        self.strips, self.step = -(-self.width//self.strip), self.ns*self.strip    # step: cells of a strip in one plane
        self.cells = nx*self.strips*self.step                 # of a component, with the padding cells
        self.image_cells = 3*self.cells                       # values of an image in E and in H
        self.wide = 3*self.cells >= 2**31                     # the place of a value in the fields needs 64 bits, that in a strip 32
        self.sources = sources or {'E': [], 'H': []}
        self.points, self.boxes, self.feeds, self.feed_steps = list(points), list(boxes), list(feeds), feed_steps
        self.asked = bool(self.points), sum(len(spectra.stacks) for spectra in self.boxes), len(self.boxes)
        if len(self.sources['E'])+len(self.sources['H']) > EVENTS or len(self.points) > EVENTS:
            raise Unsupported(f'more than {EVENTS} source terms or {EVENTS} recorded points')
        if self.cells >= 2**31 or 3*nx*self.step >= 2**31:
            raise Unsupported('grids of 2^31 cells, or a third of them in 2D and with few cells along the last axis')
        if self.periodic[0] and nx <= steps:
            raise Unsupported(f'a periodic x axis of {nx} cells')
        self._tables()
        self._layers()
        self.attributes = cupy.cuda.Device(self.device).attributes
        # Where the L2 cache holds only a few planes of every running block, a block waits for its neighbours along the
        # tile axes: the cells that their tiles share are then still in the cache.
        self.pace = _cache_bytes(self.device) < 2**18*self.attributes['MultiProcessorCount'] if pace is None else pace
        self.running = self.attributes['MultiProcessorCount']*(4 if flat else 1)         # blocks that run at the same time
        self.limit = shared or self.attributes['MaxSharedMemoryPerBlockOptin']           # bytes for a block
        self.parts = {}                                       # kernels for shorter passes
        self.palette, self.two = True, False                  # until allocate() knows the medium
        # Narrow the walls first, then try the smaller interior unless the caller fixed the layout.
        walls = [narrow] if narrow else [(self.slow in self.pml, self.fast in self.pml), (True, True)]
        for tile, edges in itertools.product(interiors, walls):
            try:
                self._plan(steps, dict(threads=self.threads, interior=tile, frame=frame, narrow=edges))
            except Unsupported as exc:
                reason = str(exc)
                continue
            if self.shared <= self.limit:
                break
            reason = f'{steps} steps per launch in {self.limit//1024} KiB of shared memory'
        else:
            raise Unsupported(reason)
        if chunk:
            self.divide(chunk)

    def _plan(self, steps, sizes):
        """Lay out the tiles for passes of up to `steps` steps."""
        self.T, self.sizes = steps, sizes
        self.slow_tiles, self.fast_tiles, self.regions = tile_plan(
            steps, (self.ns, self.width), (self.periodic[self.slow], self.periodic[self.fast]),
            (self._walls(self.slow), self._walls(self.fast)), seam=self.periodic[self.fast] and self.width > self.nf,
            bloch=(self.bloch[self.slow], self.bloch[self.fast]), **sizes)
        self.tiles = len(self.slow_tiles)*len(self.fast_tiles)
        self.blocks = self.tiles*len(self.sets)*self.images   # for each part of x
        # Without a trial: the least work for the busiest SM, whose blocks compute about 2T more positions than they have planes.
        self.divide(min((planes for planes in self.options() if planes <= PLANES[0]),
                        key=lambda planes: math.ceil(self.blocks*math.ceil(self.shape[0]/planes)/self.running)*(planes+2*steps)))
        for self.early in (True, False):                      # E for the neighbours is shared one position before its use where it fits
            self.shared = (max(_RegionSource(self, region, fields).words for region in self.regions for fields in self.sets)+8)*self.dtype.itemsize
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

    def effort(self):
        """Relative time per step on a small 3D grid: the positions of the busiest SM, where the 2T beyond the planes of a block count
        one and a half times. A position takes less time with two cells per thread and without a CPML along x. The numbers follow GH200
        timings of 93 grids of 40^3 to 256^3 cells."""
        two = all(region.run == 2 for region in self.regions)
        position = .55+.03*self.T**2 if two else (1+.026*self.T**2)*(1 if 0 in self.pml else .85)
        return math.ceil(self.blocks*self.chunks/self.running)*(self.chunk+3*self.T)*position/self.T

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
            self._argument('progress', self._zeros(parts*(self.tiles+2*len(self.fast_tiles))*len(self.sets)*self.images, dtype=torch.int32), 'volatile int')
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
        self.fields = buffers or {name: [self._zeros(self.images*3*self.cells), self._zeros(self.images*3*self.cells)] for name in 'EH'}
        for name in 'EH':
            self._pair(name, self.fields[name])

    def view(self, name, bank=None, image=0):
        """The current (or a given) bank as [strip][x][component][slow][cell]. image: 1 for the imaginary part of complex fields."""
        return self.fields[name][self.parity if bank is None else bank][image*self.image_cells:][:self.image_cells].view(self.strips, self.shape[0], 3, self.ns, self.strip)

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
            self.two = self.ns > 1 and all(len(level) <= 2 for level in levels)
            if self.two:                                      # bit c of a cell: component c has the higher of its two values
                bits = self._zeros(rows, dtype=torch.uint8)
                bits[:len(values)] = sum((values[:, c] == level[-1]).to(torch.uint8) << c for c, level in enumerate(levels))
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
            rows = self._zeros(self.strips*self.strip if axis == self.fast else n, 4)
            rows[:n] = torch.stack([*((1-s)/(1+s) for s in nodes), *(courant*(1/(1+s)) for s in nodes)], dim=1)
            self._argument(f'absorber{axis}', rows, self.real+'4')

    def _memory(self):
        """CPML memory: one real4 per cell and axis, (two E terms of plane p, two H terms of plane p-1). In 2D a polarization has one
        term of each: a real2, those of the second behind those of the first."""
        nx, self.memory, self.image_memory = self.shape[0], {}, {}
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
            self.memory[axis] = [self._zeros(self.images*shape[0], *shape[1:], 4) for _ in range(2)]
            self.image_memory[axis] = math.prod(shape)*(1 if self.sets[0] is ALL else 2)
            self._pair(f'psi{axis}', self.memory[axis], self.real+('4' if self.sets[0] is ALL else '2'))

    def _walls(self, axis):
        if self.periodic[axis] or self.shape[axis] == 1:
            return 0, 0
        low, high = map(max, (1, 1), self.pml.get(axis, (0, 0))[:2], self.loss.get(axis, (0, 0)))
        return low, high+(self.width-self.nf if axis == self.fast else 0)

    def _tables(self):
        """The sources, with boxes as (x, slow, fast) ranges and the places of their values, and the recorded points."""
        order, self.tables, start, self.weights = (0, self.slow, self.fast), {}, 0, []
        for family in 'EH':
            rows = self.tables[f'source{family}'] = []
            sheets = self.tables[f'sheet{family}'] = []       # with complex fields: every cell has a weight, first all the real parts
            for component, box, values, *weight in self.sources[family]:
                row = [*(edge for axis in order for edge in box[axis]), component, start]
                start += values.numel()
                if self.images == 1:
                    rows.append(row)
                    continue
                size = [end-first for first, end in box]
                weight = torch.ones(size, device=self.tensor_device, dtype=self.grid.E.dtype) if weight[0] is None else weight[0].expand(size)
                sheets.append([*row, sum(map(torch.numel, self.weights)), math.prod(size)])
                self.weights.append(torch.stack([weight.real, weight.imag]).permute(0, *(1+axis for axis in order)).reshape(-1))
        for family in 'EH':
            self.tables[f'point{family}'] = [[*(cell[axis] for axis in order), component, k]
                                            for k, (fam, component, cell) in enumerate(self.points) if fam == family]
        self.feed_stride = 0                                  # a row of `feed` holds box after box as [x][slow][fast]
        for family in 'EH':
            self.tables[f'feed{family}'] = []
        for family, component, box in self.feeds:
            self.tables[f'feed{family}'].append([*(edge for axis in order for edge in box[axis]), component, self.feed_stride])
            self.feed_stride += math.prod(end-first for first, end in box)

    def _events(self, counter, traces):
        """What the sources drive and what is recorded for the points and planes."""
        waves = [term[2].reshape(-1) for family in 'EH' for term in self.sources[family]]
        places = {}
        self.groups = [spectra.layout(self, places) for spectra in self.boxes]
        if self.points or self.groups or waves:
            self._argument('counter', counter, 'long long')
        if waves:
            self._argument('wave', torch.cat(waves))
        if self.weights:
            self._argument('weights', torch.cat(self.weights))
        if any(self.bloch):                                   # cos and sin of the phase over -windings .. windings periods, axis after axis
            angles = np.outer([self.grid.region.bloch_phase[axis] if self.bloch[axis] else 0. for axis in range(3)], range(-self.windings, self.windings+1))
            self._argument('turns', torch.as_tensor(np.stack([np.cos(angles), np.sin(angles)], axis=-1).reshape(-1, 2), device=self.tensor_device, dtype=self.dtype).contiguous(),
                           self.real+'2')
        if self.points:
            self._argument('traces', torch.view_as_real(traces) if self.images == 2 else traces, write=True)
        if places:
            self._argument('places', torch.tensor(np.frombuffer(b''.join(places), np.int32), device=self.tensor_device), 'int')
        for j, spectra in enumerate(self.boxes):
            spectra.ring = self._zeros(spectra.slots, spectra.stride)
            self._argument(f'ring{j}', spectra.ring, write=True)
        if self.feeds:
            self.feed = self._zeros(self.feed_steps, self.feed_stride)
            self._argument('feed', self.feed)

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
            part.kernel((part.tiles, part.chunks, len(part.sets)*part.images), (part.threads,),
                        part.arguments[self.parity]+(i32(part.chunk), i32(self.T if steps is None else steps), i32(shift)),
                        shared_mem=part.shared)
        self.parity ^= 1


class _TextInput(SimpleNamespace):
    """Everything the kernel text depends on: the text is written from this object alone, which makes it the cache key."""
    NAMES = ('T', 'real', 'shape', 'slow', 'fast', 'ns', 'width', 'plane', 'strip', 'step', 'wide', 'periodic', 'threads', 'pace', 'slow_tiles', 'fast_tiles', 'regions', 'pml',
             'loss', 'palette', 'two', 'early', 'sets', 'magnetic', 'permeability', 'parameters', 'tables', 'points', 'groups', 'asked', 'feed_stride', 'images', 'bloch', 'windings', 'image_cells', 'image_memory')

    def __hash__(self):
        return hash(repr(self))


@lru_cache(maxsize=64)
def _kernel_text(k):
    nx = k.shape[0]
    tables, bodies = [], []
    for name, tiles in (('slow', k.slow_tiles), ('fast', k.fast_tiles)):
        tables.append(_table(name+'_tile', [(t.origin, t.first, t.end, int(t.wall), t.turn) for t in tiles]))
    for n, fields in enumerate(k.sets):
        for region in k.regions:
            bodies += [f'if ({f"blockIdx.z/{k.images} == {n} && "*(len(k.sets) > 1)}{"" if region.slow_wall else "!"}us[3] && {"" if region.fast_wall else "!"}uf[3]) {{',
                       *_RegionSource(k, region, fields).lines(), 'return; }']
    rows = TABLE_BYTES//(16 if k.real == 'float' else 32)
    head = [*_loads(k.real), *(_turns(k.real) if k.images == 2 else []), *(f'__device__ __forceinline__ {k.real} from_{name}({k.real} v{more}) {{ return __shfl_{call}sync(0xffffffffu, v, {lane}); }}'
                               for name, more, call, lane in (('next', '', 'down_', '1'), ('last', '', 'up_', '1'), ('lane', ', int lane', '', 'lane'))),
            f'struct Table {{ {k.real}4 {("low, high"+", low_inverse, high_inverse"*bool(k.loss)) if k.two else f"row[{rows}]"}; }};',
            f'extern __shared__ {k.real}4 shared_memory[];', f'#define S (({k.real}*)shared_memory)', *tables,
            f'__device__ __forceinline__ int around(int x) {{ return x < 0 ? x+{nx} : (x >= {nx} ? x-{nx} : x); }}',
            f'extern "C" __global__ void __launch_bounds__({k.threads}) yee_update('+', '.join(k.parameters)
            + ', const int chunk, const int steps, const int shift) {',
            f'const int tid = threadIdx.x; const int* us = slow_tile[blockIdx.x/{len(k.fast_tiles)}]; const int* uf = fast_tile[blockIdx.x % {len(k.fast_tiles)}];',
            f'const int x0 = blockIdx.y*chunk, x1 = x0+chunk < {nx} ? x0+chunk : {nx};',
            f'const {k.real} cm = {k.magnetic};', *["const float minus_zero = chunk > 0 ? -0.0f : 0.0f;"]*(k.real == 'float')]        # not known to the compiler
    if k.images == 2:
        arrays = {'E': k.image_cells, 'H': k.image_cells, **{f'psi{axis}': count for axis, count in k.image_memory.items()}}
        head += ['const int image = blockIdx.z & 1;', *(f'const long long beside_{name} = image ? -{count}LL : {count}LL; if (image) {{ {name}i += {count}LL; {name}o += {count}LL; }}'
                                                       for name, count in arrays.items())]       # from an image to the other one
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
    for n in (1, 2, 4) if real == 'float' else (1, 2):        # to pointers of which the compiler does not know that they are global
        names = 'abcd'[:n]
        out.append(f'__device__ __forceinline__ void store({real}* p, {", ".join(f"{real} {name}" for name in names)}) {{ asm volatile("st.global.{f"v{n}." if n > 1 else ""}{word} [%0], '
                   f'{{{", ".join(f"%{m+1}" for m in range(n))}}};" :: "l"(p), {", ".join(f"{chr(34)}{constraint[1:]}{chr(34)}({name})" for name in names)}); }}')
    if real == 'double':
        out += ['__device__ __forceinline__ double4 load(const double4* p) { const double2 a = load((const double2*)p), b = load((const double2*)p+1); return make_double4(a.x, a.y, b.x, b.y); }',
                '__device__ __forceinline__ void store(double* p, double a, double b, double c, double d) { store(p, a, b); store(p+2, c, d); }']
    return out+[f'__device__ __forceinline__ unsigned int load(const unsigned {kind}* p) {{ unsigned {kind} v; asm volatile("ld.global.{word} %0, [%1];" : "={letter}"(v) : "l"(p)); return v; }}'
                for kind, word, letter in (('int', 'u32', 'r'), ('short', 'u16', 'h'))]


def _turns(real):
    """Loads of values that can lie beyond a seam: the phase turns them, which takes the same values of the other image."""
    out = []
    for n in (1, 2, 4):
        kind, parts = f'{real}{n if n > 1 else ""}', [f'.{"xyzw"[m]}' for m in range(n)] if n > 1 else ['']
        out.append(f'template<class P> __device__ __forceinline__ {kind} turned(const {kind}* p, const P* beside, {real}2 turn) {{ {kind} v = load(p); if (turn.x != 1 || turn.y != 0) '
                   f'{{ const {kind} u = load((const {kind}*)beside); {" ".join(f"v{m} = turn.x*v{m}+turn.y*u{m};" for m in parts)} }} return v; }}')
    return out


class _RegionSource:
    """Kernel text of one tile region and set of fields. kernel: the YeePass or its _TextInput."""

    def __init__(self, kernel, region, fields):
        self.k, self.region = kernel, region
        self.fields, self.E, self.H = fields, fields.E, fields.H
        k, W = kernel, region.run
        self.T, self.W, self.real, self.real2, self.real4 = k.T, W, k.real, k.real+'2', k.real+'4'
        self.lanes, self.last = range(W), (k.shape[k.fast]-1) % W            # the lane of the last cell of the fast axis
        self.runs = region.cells//W
        self.used = region.rows*self.runs
        if self.used > k.threads or region.cells % W:
            raise ValueError('A tile has more runs than threads.')
        self.wall = {k.slow: region.slow_wall, k.fast: region.fast_wall}
        self.seam = region.fast_wall and k.periodic[k.fast] and self.last < W-1          # the first cell does not follow the last lane but this one
        self.padded = {cell % W for cell in range(k.shape[k.fast], k.width)} if region.fast_wall else ()         # lanes with cells of the padding
        self.pml = [axis for axis in k.pml if axis == 0 or self.wall[axis]]          # axes whose CPML these tiles hold
        self.side_pml = [axis for axis in self.pml if axis]
        self.absorber = next((axis for axis in k.loss if axis == 0 or self.wall[axis]), None)        # its axis if these tiles hold one
        self.flat = fields is not ALL
        single = self.flat and len(self.E) == 1               # one gain per cell
        self.ahead = k.real == 'float' and (not self.flat or single or self.T <= 8)      # registers for one more plane of H, and a later store of E
        self.sooner = self.ahead and k.palette and (W == 2 or self.flat)       # and for one more plane of all that enters
        self.code_ahead = self.ahead and k.palette and not self.sooner         # or of the material only
        self.table = k.palette and (self.absorber is not None or not (single and self.T <= 10))      # every level looks its gains up. Otherwise they stay in registers
        self.shuffle = 32 % self.runs == 0                    # the runs of a row are in one warp
        self.alone = self.flat and self.shuffle               # and no other warp shares its memory
        self.wound = any(k.bloch[axis] and self.wall[axis] for axis in (k.slow, k.fast))            # whether threads can lie beyond a seam
        self.unroll = 1+self.flat                             # positions per round of a loop
        # The neighbours need the components tangential to their axis: of E the lower one, of H the upper one.
        self.cross = {(axis, last): tuple(c for c in (self.H if last else self.E) if c != axis) for axis in (k.slow, k.fast) for last in (False, True)}
        self.terms = len(self.cross[k.fast, True])            # derivatives of E, and of H, along an axis
        self.psi = f'{self.real}{2*self.terms}'               # their CPML memory
        self.channels = self._channels()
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
        self.wave_at = self.delay_at+(2*self.terms*(T-1)*used*W if 0 in k.pml else 0)
        points, stacks, groups = k.asked                      # what events() finds out: values of the sources, slots, words of the threads
        each, end = 1 if k.real == 'float' else 2, self.wave_at+T*sum(1+len(channel.drives) for channel in self.channels)
        self.slots_at = end+end % 2
        self.marks_at = self.slots_at+2*groups*T//each
        self.words = self.marks_at+-(-(len(self.channels)+points+stacks)*used//each)

    # Shared memory places

    def place(self, level, electric):
        """Arrays with the H or the E that a level reads. The level before it writes them, so two sets take turns. With
        `early`, E of every level waits there from one position to the next."""
        return 1+level if electric and self.k.early else level % 2+2*electric

    def slow_slot(self, level, offset, j):
        return f'(({self.real4}*)(S+{self.slow_at+(level*self.slow_words+4*j)*self.used}))[tid{offset}]'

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

    # Seams of Bloch fields

    def turn(self, x, edge):
        """The phase factor (cos, sin with the sign for this image) of what a thread reads on plane x, or None where it is 1.

        The CPML memory of plane x follows plane x-1: a pass stores that of the planes 1 .. nx, the last one in the place of plane 0."""
        if edge and self.k.bloch[0]:
            return f'turn_at({x})'
        return 'turn' if self.wound else None

    def fetch(self, name, at, kind, turn, plain='*({})'):
        """A load of `kind` from place `at` of the input array `name`, turned if it lies beyond a seam."""
        pointer = f'(const {kind}*)({name}i+{at})'
        return plain.format(pointer) if turn is None else f'turned({pointer}, {name}i+{at}+beside_{name}, {turn})'

    # Setup of a thread

    def setup(self):
        k, r, W = self.k, self.region, self.W
        ns, width = k.ns, k.width
        out = [f'if (tid >= {self.used}) return;', f'const int tf = tid % {self.runs}, ts = tid/{self.runs};',
               f'int s = us[0]+ts, f0 = uf[0]+tf*{W};',
               'const bool own = s >= us[1] && s < us[2] && f0 >= uf[1] && f0 < uf[2];']
        if any(k.bloch):
            middle, real = [k.windings+axis*(2*k.windings+1) for axis in range(3)], self.real
            for name, axis, place, n, table in (('s', k.slow, 's', ns, 'us'), ('f', k.fast, 'f0', width, 'uf')):
                wound = k.bloch[axis] and self.wall[axis]
                out.append(f'const {real}2 turn_{name} = '+(f'turns[{middle[axis]}+({place} < 0 ? -(({n}-1-{place})/{n}) : {place}/{n})+{table}[4]];' if wound else f'make_{real}2(1, 0);'))
            product = 'make_{0}2({1}.x*{2}.x-{1}.y*{2}.y, {1}.x*{2}.y+{1}.y*{2}.x)'
            out += [f'const {real}2 both = {product.format(real, "turn_s", "turn_f")};', f'const {real}2 turn = make_{real}2(both.x, image ? both.y : -both.y);']
            if k.bloch[0]:
                out.append(f'auto turn_at = [&](int x) -> {real}2 {{ if (x >= 0 && x < {k.shape[0]}) return turn; const {real}2 a = turns[x < 0 ? {middle[0]-1} : {middle[0]+1}], '
                           f'b = {product.format(real, "both", "a")}; return make_{real}2(b.x, image ? b.y : -b.y); }};')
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
        if r.rows == ns and k.periodic[k.slow] and not k.bloch[k.slow]:
            out.append(f'const int up_s = ts < {r.rows-1} ? {self.runs} : {(1-r.rows)*self.runs}, down_s = ts ? {-self.runs} : {(r.rows-1)*self.runs};')
            self.next_s, self.last_s = '+up_s', '+down_s'
        if k.periodic[k.fast]:
            whole, last = r.cells == width and not k.bloch[k.fast], k.shape[k.fast]-1-self.last           # the first cell of the run with the last cell
            jump = -(last//W) if whole else (width-last)//W                       # from this run to the one with cell 0
            if whole or r.fast_wall and jump > 1:
                out.append(f'const int up_f = f0 == {last} ? {jump} : 1, down_f = f0 ? -1 : {-jump};')
                self.next_f, self.last_f = '+up_f', '+down_f'
            if self.seam:
                out.append(f'const bool seam = f0 == {last};')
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
        return out+self.events()+self.state()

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
        if self.wound or self.k.bloch[0]:                     # the same values of the other image
            fields = (('hh', self.H), ('ee' if self.sooner else 'e_', self.E)) if self.ahead else (('h_', self.H), ('e_', self.E))
            out += [self.declare(self.other(f'{name}{lane}_'), components) for lane in self.lanes for name, components in fields]
            out += [f'{self.psi} {self.other("gg" if self.sooner else "g")}{axis}{lane} = {self.zero};' for axis in self.side_pml for lane in self.lanes]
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

    def move(self, partial):
        """x + (-0) is x bit for bit, and a GPU issues twice as many additions per cycle as moves."""
        return ' + minus_zero' if not partial and self.W == 4 and self.real == 'float' and self.unroll == 1 else ''

    # Sources and recorders

    def near(self, axis, low, high, owned=False):
        """Whether a tile of this region holds, or stores, one of the cells low .. high-1 along a tile axis."""
        k, n = self.k, self.k.ns if axis == self.k.slow else self.k.width
        for tile in k.slow_tiles if axis == k.slow else k.fast_tiles:
            first, end = (tile.first, tile.end) if owned else (tile.origin, tile.origin+tile.size)
            if tile.wall == self.wall[axis] and any(first < high+turn and low+turn < end for turn in (-n, 0, n)):
                return True
        return False

    def _channels(self):
        """The sources of these tiles in groups that add one value to the same lanes of a run: no two of a channel share a cell.

        A later source is never in an earlier channel than one whose cells it shares, so the additions keep their order."""
        k, W, out = self.k, self.W, []
        for m, (family, row) in enumerate((family, row) for family in 'EH' for row in k.tables[f'source{family}']):
            x, slow, fast, c, start = row[:2], row[2:4], row[4:6], *row[6:]
            if c not in getattr(self.fields, family) or not (self.near(k.slow, *slow) and self.near(k.fast, *fast)):
                continue
            parts = {}                                        # {the starts of the runs that hold a cell of the source in a lane: lanes}
            for lane in self.lanes:
                first, end = (-((lane-edge)//W)*W for edge in fast)
                if first < end:
                    parts.setdefault((first, end), []).append(lane)
            for runs, lanes in parts.items():
                item, least = Drive(x, slow, runs, start), 0
                for n, channel in enumerate(out):
                    if (channel.family, channel.component) == (family, c) and set(channel.lanes) & set(lanes) and any(
                            all(a[0] < b[1] and b[0] < a[1] for a, b in zip(item[:3], other[:3])) for other in channel.drives):
                        least = n+1
                new = next((n for n, channel in enumerate(out) if n >= least and channel[:3] == (family, c, lanes) and channel.fits(item)), None)
                if new is None:
                    out.append(Channel(family, c, lanes, [item]))
                else:
                    out[new].drives.append(item)
        return out

    def events(self):
        """Find out what the sources, recorded points and planes ask of a run, before its first position.

        The answers wait in shared memory, because the loop that neither injects nor records needs all registers. Of each thread:
        for every channel the source that drives the run on each stretch along x, a bit per recorded point, and for every stack
        of planes the place of the run in a slot, or -1. Of the block: the values of the sources and the slots at each level."""
        k, W, T = self.k, self.W, self.T
        out, keep, common, tests, value = [], [], [], {}, 0
        for n, channel in enumerate(self.channels):
            edges, bits = channel.stretches()
            parts = []
            for m, (x, slow, runs, start) in enumerate(channel.drives, 1):
                mask = sum(m << bits*j for j, edge in enumerate(edges[:-1]) if x[0] <= edge < x[1])
                parts.append(f'(s >= {slow[0]} && s < {slow[1]} && f0 >= {runs[0]} && f0 < {runs[1]} ? {mask}u : 0u)')
                common.append(f'{self.value(value+m, "n")} = n < steps ? wave[{start}+step0+n] : -({self.real})0;')
                tests.setdefault((*x, False), []).append(f'(drive{n} & {mask}u)')
            common.append(f'{self.value(value, "n")} = -({self.real})0;')               # where none drives it
            out.append(f'const unsigned int drive{n} = {" | ".join(parts)};')
            keep.append(f'drive{n}')
            value += 1+len(channel.drives)
        self.points, bit = [], 0
        for family in 'EH':
            for row in k.tables[f'point{family}']:
                if row[3] in getattr(self.fields, family) and self.near(k.slow, row[1], row[1]+1, True) and self.near(k.fast, row[2], row[2]+1, True):
                    self.points.append((family, row, bit))
                    tests.setdefault((row[0], row[0]+1, True), []).append(f'(recorded & {1 << bit}u)')
                bit += 1
        if self.points:
            out.append('unsigned int recorded = 0;')
            out += [f'if (own && {x} >= x0 && {x} < x1 && s == {row} && f0 == {cell//W*W}) recorded |= {1 << bit}u;' for _, (x, row, cell, *_), bit in self.points]
            keep.append('recorded')
        self.stacks, slots = [], []
        for j, group in enumerate(k.groups):
            for stack in group.stacks:
                stack = stack._replace(vectors=tuple(v for v in stack.vectors if v.component in getattr(self.fields, v.family)))
                (low, high, _), (first, end, _), (left, right, _) = stack.held
                if not stack.vectors or not self.near(k.slow, first, end, True) or not self.near(k.fast, 4*left, 4*right, True):
                    continue
                n, parts = len(self.stacks), [part for part in range(0, 4, W) if any(v.lane < part+W and part < v.lane+v.size for v in stack.vectors)]
                self.stacks.append((j, stack, parts))
                slots += [j]*(j not in slots)
                holds = f' && ({sum(1 << part for part in parts)}u >> (f0 & 3) & 1u)' if W < 4 else ''
                out += [f'int place{n} = -1;', f'if (own{holds} && x0 < {high} && x1 > {low}) {{',
                        f'const int us = {self.index(stack.held[1], "s")}, uf = {self.index(stack.held[2], "(f0 >> 2)")};',
                        f'if (us >= 0 && uf >= 0) place{n} = {stack.start}+us*{stack.strides[1]}+uf*{stack.strides[2]};', '}']
                keep.append(f'place{n}')
                for span in stack.spans:
                    tests.setdefault((*span, True), []).append(f'(place{n} >= 0)')
        for j in slots:                                       # null: a level that the planes do not sample
            group = k.groups[j]
            sampled = 'n < steps'+(f' && (step0+n) % {group.every} == 0')*(group.every > 1)
            common.append(f'{self.slot(j, "n")} = {sampled} ? ring{j}+(long long)((unsigned int)(step0+n)/{group.every}u & {group.slots-1}u)*{group.stride}{f"+image*{group.stride//2}"*(k.images == 2)} : 0;')
        for family in 'EH':
            for row in self.fed(family):
                x, slow, fast = row[:2], row[2:4], row[4:6]
                tests.setdefault((*x, False), []).append(f'(shift >= 0 && s >= {slow[0]} && s < {slow[1]} && f0+{W} > {fast[0]} && f0 < {fast[1]})')
        for family in 'EH':
            for row in self.fed(family, 'sheet'):
                x, slow, fast = row[:2], row[2:4], row[4:6]
                tests.setdefault((*x, False), []).append(f'(s >= {slow[0]} && s < {slow[1]} && f0+{W} > {fast[0]} && f0 < {fast[1]})')
        if len(tests) > 32:
            tests = {(0, k.shape[0], False): sum(tests.values(), [])}
        self.ranges = list(tests)
        if not tests:
            return []
        out += [f'{self.word(m)} = (int){name};' for m, name in enumerate(keep)]
        if common:
            out += ['const int step0 = (int)counter[0]+shift;', f'for (int n = tid; n < {T}; n += {self.used}) {{', *common, '}']
        return ['unsigned int events = 0;', '{', *out, *(f'if (__syncthreads_or({" || ".join(dict.fromkeys(test))})) events |= {1 << n}u;' for n, test in enumerate(tests.values())), '}']

    def word(self, m):
        """Word m of what events() found out for a thread."""
        return f'((int*)(S+{self.marks_at}))[{m*self.used}+tid]'

    def value(self, m, level):
        """The value of a source at a level, counted from 0."""
        return f'(({self.real}*)(S+{self.wave_at}))[({m})*{self.T}+{level}]'

    def slot(self, group, level):
        """The slot of a group of planes for a level, counted from 0."""
        return f'(({self.real}**)(S+{self.slots_at}))[{group*self.T}+{level}]'

    @staticmethod
    def index(held, at):
        """The number of held positions before `at`, or -1 if it is not held."""
        first, end, table = held
        return f'((unsigned int)({at}-{first}) < {end-first}u ? {at}-{first} : -1)' if table is None else f'places[{table}+{at}]'

    def fed(self, family, table='feed'):
        """The rows of the table of feeds, or of another one, that these tiles hold cells of."""
        k = self.k
        return [row for row in k.tables[f'{table}{family}'] if row[6] in getattr(self.fields, family)
                and self.near(k.slow, *row[2:4]) and self.near(k.fast, *row[4:6])]

    def inject(self, family, name, level, x, edge, partial):
        """(values, additions) of the sources and feeds at a level on plane x. x + (-0) is x bit for bit."""
        values, out, value = [], [], 0
        for n, channel in enumerate(self.channels):
            if channel.family == family:
                edges, bits = channel.stretches()
                shift = str(bits*(len(edges)-2))
                for j in range(len(edges)-3, -1, -1):
                    shift = f'({x} < {edges[j+1]} ? {bits*j} : {shift})'
                if edge or edges[0] > 0 or edges[-1] < self.k.shape[0]:
                    shift = f'((unsigned int)({x}-{edges[0]}) < {edges[-1]-edges[0]}u ? {shift} : {bits*(len(edges)-1)})'
                values.append(f'const {self.real} w{n} = {self.value(f"{value}+(int)(drive{n} >> {shift} & {2**bits-1}u)", level-1)};')
                out += [f'{name}{lane}_{channel.component} += w{n};' for lane in channel.lanes]
            value += 1+len(channel.drives)
        for x0, x1, s0, s1, f0, f1, component, start in self.fed(family):
            out += [f'if ({"on && "*partial}shift >= 0 && {x} >= {x0} && {x} < {x1} && s >= {s0} && s < {s1}) {{',
                    f'const {self.real}* const from = feed+(long long)(shift+{level-1})*{self.k.feed_stride}+{start}+(({x}-{x0})*{s1-s0}+s-{s0})*{f1-f0};',
                    *(f'if (f0+{lane} >= {f0} && f0+{lane} < {f1}) {name}{lane}_{component} += from[f0+{lane-f0}];' for lane in self.lanes), '}']
        turn = self.turn('p' if family == 'E' else 'q', edge) or f'make_{self.real}2(1, 0)'
        for x0, x1, s0, s1, f0, f1, component, start, weights, size in self.fed(family, 'sheet'):
            out += [f'if ({"on && "*partial}{x} >= {x0} && {x} < {x1} && s >= {s0} && s < {s1}) {{',
                    f'const {self.real} w = wave[{start}+(int)counter[0]+shift+{level-1}]; const {self.real}2 a = {turn};',
                    f'const {self.real}* const from = weights+{weights}+(({x}-{x0})*{s1-s0}+s-{s0})*{f1-f0};',
                    *(f'if (f0+{lane} >= {f0} && f0+{lane} < {f1}) {name}{lane}_{component} += w*(a.x*from[f0+{lane-f0}+image*{size}]+a.y*from[f0+{lane-f0}+(1-image)*{size}]);'
                      for lane in self.lanes), '}']
        return values, out

    def record(self, partial):
        """Store the recorded points and planes after position i: E of level t on plane i-t+1, H on plane i-t."""
        k, T, W, out, first = self.k, self.T, self.W, [], len(self.channels)
        held = {'E': lambda t, lane, c: f'ep{t}{lane}_{c}', 'H': lambda t, lane, c: f'h{"p" if t < T else "n"}{t}{lane}_{c}'}
        if self.points:
            out += [f'const unsigned int recorded = {self.word(first)};', 'if (recorded) {', f'{self.real}* const row = traces+(long long)((int)counter[0]+shift)*{k.images*len(k.points)}{"+image"*(k.images == 2)};']
            for family, (x, _, cell, c, column), bit in self.points:
                out.append(f'if (recorded & {1 << bit}u) {{')
                out += [f'if (i == {x+t-(family == "E")}{f" && {t} <= steps" if partial else ""}) row[{((t-1)*len(k.points)+column)*k.images}] = {held[family](t, cell % W, c)};' for t in range(1, T+1)]+['}']
            out.append('}')
        for n, (j, stack, parts) in enumerate(self.stacks):
            (low, high, table), stride = stack.held[0], stack.strides[0]
            sampled = not partial and k.groups[j].every == 1          # every level
            out += [f'{{ const int place = {self.word(first+bool(self.points)+n)};', 'if (place >= 0) {', *(f'{self.real}* const slot{t} = {self.slot(j, t-1)};' for t in range(1, T+1)),
                    f'const int from = x0 > {low} ? x0 : {low}, end = x1 < {high} ? x1 : {high}, at = place+(i-{low})*{stride};']
            for part in parts:
                out.append(f'if ((f0 & 3) == {part}) {{' if len(parts) > 1 else '{')

                def stores(family, t):                        # at `to`: the place of the run on plane i-t
                    beside = stride*(family == 'E')
                    return [f'store(to+{v.place+max(part-v.lane, 0)+beside}, {", ".join(held[family](t, lane-part, v.component) for lane in range(max(v.lane, part), min(v.lane+v.size, part+W)))});'
                            for v in stack.vectors if v.family == family and v.lane < part+W and part < v.lane+v.size]
                to = [f'if (slot{t}) '*(not sampled)+f'{{ {self.real}* const to = slot{t}+(at-{t*stride});' for t in range(1, T+1)]
                if table is None:
                    if high-low > T:                          # every level lies in this block
                        out += [f'if (i >= from+{T} && i < end) {{', *(line for t in range(1, T+1) for line in (to[t-1], *stores('E', t), *stores('H', t), '}')), '} else {']
                    for t in range(1, T+1):
                        inside = {family: f'if (i-{plane} >= from && i-{plane} < end) {{' for family, plane in (('E', t-1), ('H', t))}
                        out += [to[t-1], *(line for family in 'EH' if stores(family, t) for line in (inside[family], *stores(family, t), '}')), '}']
                    out += ['}']*(high-low > T)
                else:
                    for t in range(1, T+1):
                        for family, plane in (('E', t-1), ('H', t)):
                            lines = stores(family, t)
                            if lines:
                                out += [f'if (i-{plane} >= from && i-{plane} < end) {{', f'const int ux = places[{table}+i-{plane}];',
                                        f'if (ux >= 0{f" && slot{t}"*(not sampled)}) {{ {self.real}* const to = slot{t}+(place+(ux-{int(family == "E")})*{stride});', *lines, '} }']
                out.append('}')
            out.append('} }')
        return out

    # Memory traffic

    def enter(self, x, edge, partial=False):
        """Plane x of H, E, the material and the CPML memory of the tile axes (H terms: plane x-1) into the entering registers.

        In FP32, H is loaded one plane earlier: most of the wait for the memory then passes during the arithmetic. Runs of
        two cells leave the registers to load all of it one plane earlier."""
        k, W, kind = self.k, self.W, f'{self.real}{self.W}'
        place = (lambda e: f'around({e})') if edge and k.periodic[0] else (lambda e: f'({e})')

        def inside(x, lines, last=k.shape[0]-1):
            return lines if not (edge and lines) else [f'if ({x} < i1{"" if k.periodic[0] else f" && {x} <= {last}"}) {{', *lines, '}']

        def plane(array, name, x):
            """The loads of a plane, and what they add for values beyond a seam."""
            values = [(c*k.step, [f'{name}{lane}_{c}' for lane in self.lanes]) for c in (self.H if array == 'Hi' else self.E)]
            at = f'{array}+{place(x)}*{3*k.step}+row'
            lines = [f'{{ const {self.real}* a = {at};',
                     *(f'{{ const {kind} v = load((const {kind}*)(a+{start})); '+' '.join(f'{name} = v.{"xyzw"[lane]};' for lane, name in enumerate(names))+' }' for start, names in values), '}']
            turn = self.turn(x, edge) if array in ('Hi', 'Ei') else None
            return lines, [(turn, 'true', kind, f'{at}+{start}+beside_{array[0]}', names) for start, names in values if turn]

        def memory(name, x, read='load({})'):
            """The same for the CPML memory of the tile axes."""
            turn, lines, beyond = self.turn(f'{x}-1', edge), [], []
            for axis in self.side_pml:
                for lane in self.lanes:
                    inside, at = f'in{axis}{self.lane_of(axis, lane)}', f'psi{axis}i+{self.memory_at(axis, place(x), lane)}'
                    lines.append(f'if ({inside}) {name}{axis}{lane} = {read.format(at)};')
                    beyond += [(turn, inside, self.psi, f'{at}+beside_psi{axis}', [f'{name}{axis}{lane}.{part}' for part in 'xyzw'[:2*self.terms]])]*(turn is not None)
            return lines, beyond

        def load(x, *parts, last=k.shape[0]-1):
            lines, beyond = [line for part, _ in parts for line in part], [item for _, more in parts for item in more]
            return inside(x, lines+self.beside(beyond)+([] if self.ahead else self.turned(beyond)), last)
        if self.sooner:
            out = [' '.join([f'h_{lane}_{c} = hh{lane}_{c};']*(c in self.H)+[f'e_{lane}_{c} = ee{lane}_{c};']*(c in self.E)) for lane in self.lanes for c in range(3)]
            out += [f'g{axis}{lane} = gg{axis}{lane};' for axis in self.side_pml for lane in self.lanes]+['code = next_code;']
            later = f'{x}+1'
            code = f'next_code = load((const unsigned {"int" if W == 4 else "short"}*)(codes+{place(later)}*{k.step}+cell));'
            return out+load(later, plane('Hi', 'hh', later), plane('Ei', 'ee', later), ([code], []))+load(later, memory('gg', later), last=k.shape[0])
        if self.ahead:
            out = [f'h_{lane}_{c} = hh{lane}_{c}{self.move(partial)};' for lane in self.lanes for c in self.H]+load(f'{x}+1', plane('Hi', 'hh', f'{x}+1'))
        else:
            out = load(x, plane('Hi', 'h_', x))
        if not k.palette:
            material = plane('gain', 'k', x)
        elif self.code_ahead:
            out += ['code = next_code;']+inside(f'{x}+1', [f'next_code = load((const unsigned int*)(codes+{place(f"{x}+1")}*{k.step}+cell));'])
            material = [], []
        elif W == 4:
            material = [f'code = *(const unsigned int*)(codes+{place(x)}*{k.step}+cell);'], []
        else:
            material = ['code = '+' | '.join(f'((unsigned int)codes[{place(x)}*{k.step}+cell+{lane}] << {8*lane})' for lane in self.lanes)+';'], []
        return out+load(x, material, plane('Ei', 'e_', x))+load(x, memory('g', x, 'load({})' if self.ahead else '*({})'), last=k.shape[0])

    def beside(self, items):
        """Load the same values of the other image, if they lie beyond a seam. items: (turn, condition, kind, place, names)."""
        out = []
        for turn, group in itertools.groupby(items, key=lambda item: item[0]):
            out += [f'{{ const {self.real}2 turn_here = {turn}; if (turn_here.x != 1 || turn_here.y != 0) {{',
                    *(f'if ({inside}) {{ const {kind} v = load((const {kind}*)({at})); '+' '.join(f'{self.other(name)} = v.{"xyzw"[n]};' for n, name in enumerate(names))+' }'
                      for _, inside, kind, at, names in group), '} }']
        return out

    def turned(self, items):
        """Turn the loaded values with them. In FP32 this waits until the next position, by which they have arrived."""
        out = []
        for turn, group in itertools.groupby(items, key=lambda item: item[0]):
            out += [f'{{ const {self.real}2 turn_here = {turn}; if (turn_here.x != 1 || turn_here.y != 0) {{',
                    *(f'if ({inside}) {{ '+' '.join(f'{name} = turn_here.x*{name}+turn_here.y*{self.other(name)};' for name in names)+' }' for _, inside, _, _, names in group), '} }']
        return out

    @staticmethod
    def other(name):
        return 'b'+name

    def pending(self, edge):
        """What enter() left to turn: at position i the values loaded at i-1."""
        if not self.ahead:
            return []
        def fields(name, components, x):
            return [(self.turn(x, edge), 'true', None, None, [f'{name}{lane}_{c}' for lane in self.lanes for c in components])]
        def memory(name, x):
            return [(self.turn(x, edge), f'in{axis}{self.lane_of(axis, lane)}', None, None, [f'{name}{axis}{lane}.{part}' for part in 'xyzw'[:2*self.terms]])
                    for axis in self.side_pml for lane in self.lanes]
        items = (fields('hh', self.H, 'i+1')+fields('ee', self.E, 'i+1')+memory('gg', 'i') if self.sooner
                 else fields('hh', self.H, 'i+1')+fields('e_', self.E, 'i')+memory('g', 'i-1'))
        return self.turned([item for item in items if item[0]])

    def store_fields(self, array, name, x, when='keep'):
        kind = f'{self.real}{self.W}'
        return [f'if ({when}) {{', f'{self.real}* a = {array}+({x})*{3*self.k.step}+row;',
                *(f'*({kind}*)(a+{c*self.k.step}) = make_{kind}('+', '.join(f'{name}{lane}_{c}' for lane in self.lanes)+');' for c in (self.H if array == 'Ho' else self.E)), '}']

    def share(self, level, name, last):
        """Publish one field of the run for the neighbours: E for the lower ones, H (last cell) for the upper ones."""
        k, W, out = self.k, self.W, []
        if k.ns > 1:
            a, b = self.cross[k.slow, last]
            words = [f'{name}{lane}_{a}' for lane in self.lanes]+[f'{name}{lane}_{b}' for lane in self.lanes]
            out += [f'{self.slow_slot(level, "", j)} = make_{self.real4}({", ".join(words[4*j:4*j+4])});' for j in range(W//2)]
        return out if self.shuffle else out+[f'{self.fast_slot(level, "")} = {self.end_cell(name, last)};']

    def end_cell(self, name, last, move='%s'):
        """What a run gives to a neighbour along the fast axis: H of its last cell to the next one, E of its first cell to the one before."""
        def value(c):
            end = f'{name}{self.W-1 if last else 0}_{c}'
            return f'(seam ? {name}{self.last}_{c} : {end})' if last and self.seam else end
        return self.pack([move % value(c) for c in self.cross[self.k.fast, last]])

    # Arithmetic

    def curl(self, t, forward, edge, partial):
        """(loads from the neighbours, curl statements c{lane}_{component}) of E (forward: H) at level t."""
        k, W, real = self.k, self.W, self.real
        tag, x = ('b', 'xq') if forward else ('a', 'xp')
        level = self.place(t, forward)
        here = f'ep{t}' if forward else ('h_' if t == 1 else f'hn{t-1}')
        beside = f'en{t}' if forward else f'hp{t-1}'                      # the neighbouring plane along x
        loads, out = [], []
        if k.ns > 1:
            offset = self.next_s if forward else self.last_s
            loads += [f'const {self.real4} v{tag}{j} = {self.slow_slot(level, offset, j)};' for j in range(W//2)]
        offset, crossing = self.next_f if forward else self.last_f, self.cross[k.fast, not forward]
        if self.shuffle:
            beyond = self.end_cell(here, not forward, {'+1': 'from_next(%s)', '-1': 'from_last(%s)'}.get(offset, f'from_lane(%s, tid{offset} & 31)'))
        else:
            beyond = self.fast_slot(level, offset)
        loads.append(f'const {self.real2 if self.terms == 2 else real} v{tag}f = {beyond};')

        def neighbour(axis, lane, component):
            if axis == 0:
                return f'{beside}{lane}_{component}'
            if axis == k.slow:
                word = self.cross[axis, not forward].index(component)*W+lane
                return f'v{tag}{word//4}.{"xyzw"[word % 4]}'
            j, beyond = lane+1 if forward else lane-1, f'v{tag}f'+(f'.{"xy"[crossing.index(component)]}' if self.terms == 2 else '')
            if not 0 <= j < W:
                return beyond
            return f'(seam ? {beyond} : {here}{j}_{component})' if self.seam and forward and lane == self.last else f'{here}{j}_{component}'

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
                guarded = not k.periodic[axis] and (edge if axis == 0 else self.wall[axis])
                if axis == k.fast:                            # the lane that holds the last or the first cell
                    guarded = guarded and lane == (self.last if forward else 0)
                metric = k.metric.get((forward, axis))
                if metric and axis == 0 and edge:             # also computed on planes beyond the ends of the grid
                    inside += f' && {position} >= 0' if forward else f' && {position} < {n}'
                if metric and axis == 0:
                    scale = f'metric{int(forward)}0[{position}{"" if forward else "-1"}]'
                    if edge and not guarded:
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
                if axis == k.fast and lane in self.padded and not (forward and guarded):         # cells of the padding stay zero
                    difference = f'f0 < {n-lane} ? ({difference}) : ({real})0'
                out.append(f'{real} {name} = {difference};')
                if axis in self.pml and (axis or edge):
                    term = [term for term in TERMS[axis] if term[2] in sums].index((axis, component, output, sign))
                    out.append(self.stretch(t, forward, axis, lane, name, term, edge, partial))
                sums[output].append((sign, name))
            for output, terms in sums.items():
                # First the added difference, then the subtracted one, as c += d and c -= d on c = 0 give.
                terms = sorted(terms, key=lambda term: -term[0])
                total = ''.join(('' if j == 0 and sign > 0 else ' + ' if sign > 0 else '-' if j == 0 else ' - ')+name for j, (sign, name) in enumerate(terms))
                out.append(f'const {real} c{lane}_{output} = {total or 0};')
        return loads, out

    def stretch(self, t, forward, axis, lane, name, term, edge, partial):
        """One CPML derivative: memory = b*memory + c*d, d = d/kappa + memory."""
        word = 'xyzw'[term+self.terms*forward]
        old = f'{"g" if t == 1 else "o"}{axis}{lane}.{word}'
        b, c, scale = ((f'cx{t}{3*forward+j}' if axis == 0 else f'c{axis}{self.lane_of(axis, lane)}{3*forward+j}') for j in range(3))
        # The planes q = -1 and p = nx beyond the walls keep their zero memory.
        tests = ['on']*partial+['q >= 0' if forward else f'p < {self.k.shape[0]}']*(edge and not self.k.periodic[0])
        kept = f'{" && ".join(tests)} ? memory : {old}' if tests else 'memory'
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

    def iteration(self, edge=False, events=False, partial=False, lossless=False):
        """All levels at position i, where no level computes a plane with a wall, CPML or wrap along x.

        edge: anywhere along x. events: with the sources and recorders. partial: only the levels up to `steps`. lossless: no absorber along x."""
        k, T, real = self.k, self.T, self.real
        lossy = self.absorber is not None and not lossless
        nx, out = k.shape[0], []
        axes = self.pml if edge else self.side_pml
        wrap = (lambda e: f'around({e})') if edge and k.periodic[0] else (lambda e: f'({e})')
        new = (lambda value, old: f'on ? {value} : {old}') if partial else (lambda value, old: value)
        if k.pace and not edge:
            beside = 'me-1', 'me+1', f'me-{len(k.fast_tiles)}', f'me+{len(k.fast_tiles)}'
            out += ['if (tid == 0) {', 'progress[me] = i+1;']
            out += [f'while (seen{j} && i > seen{j}) seen{j} = progress[{at}];' for j, at in enumerate(beside)]
            out += [f'seen{j} = progress[{at}];' for j, at in enumerate(beside)]+['}']
        if events:
            out += [f'const unsigned int drive{n} = {self.word(n)};' for n in range(len(self.channels))]
        out += self.pending(edge)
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
            if partial:
                out.append(f'const bool on = {t} <= steps;')
            drives, driven = zip(*(self.inject(family, f'{name}n{t}', t, x, edge, partial) for family, name, x in (('E', 'e', 'xp'), ('H', 'h', 'xq')))) if events else ((), ([], []))
            out += sum(drives, [])
            if 0 in axes:
                out += [f'const {real} cx{t}{j} = coefficient0[6*rx{t}+{j}];' for j in self.coefficient_set(0)]
                for lane in self.lanes:
                    place = self.fetch('psi0', self.memory_at(0, None, lane, 'rx1'), self.psi, self.turn(None, False)) if t == 1 else self.delay_slot(t, lane)
                    out.append(f'{self.psi} {"g" if t == 1 else "o"}0{lane} = {self.zero}; if (inx{t}) {"g" if t == 1 else "o"}0{lane} = {place};')
            if t > 1:
                out += [f'const {self.psi} o{axis}{lane} = u{axis}{t-1}{lane};' for axis in self.side_pml for lane in self.lanes]
            electric, curl_h = self.curl(t, False, edge, partial)
            magnetic, curl_e = self.curl(t, True, edge, partial)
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
                at = f'({{0}} < 0 ? 0 : {{0}} < {nx} ? {{0}} : {nx-1})' if edge else '{}'
                out += [f'const {self.real4} loss{family} = absorber0[{at.format(x)}];' for family, x in (('E', 'p'), ('H', 'q'))]
            out += magnetic+curl_h
            for lane in self.lanes:
                for c in self.E:
                    old = f'e_{lane}_{c}' if t == 1 else f'eo{t-1}{lane}_{c}'
                    gain = f'gain{lane}.{"xyz"[c]}' if self.table else f'k{t-1}{lane}_{c}'
                    out.append(f'en{t}{lane}_{c} = {new(self.update("E", old, gain, f"c{lane}_{c}", lane, c, lossy), old)};')
            out += [*driven[0], '{', *curl_e]
            for lane in self.lanes:
                for c in self.H:
                    old = f'hp{t-1}{lane}_{c}'
                    out.append(f'hn{t}{lane}_{c} = {new(self.update("H", old, k.permeability if lossy else "cm", f"c{lane}_{c}", lane, c, lossy), old)};')
            out += [*driven[1], '}']
            if t == 1:
                out += [f'hp0{lane}_{c} = h_{lane}_{c}{self.move(partial)};' for lane in self.lanes for c in self.H]
                out += self.enter('i+1', edge, partial)       # behind level 1: the first use of a loaded value waits for all loads before it
                if self.code_ahead and not edge:              # the compiler moves loads down to the barrier, but not across this
                    out.append('asm volatile("pmevent 0;");')
            if t == T:
                if not self.ahead:
                    out += self.store_fields('Eo', f'en{t}', 'xp', 'own && p >= x0 && p < x1')
                out += self.store_fields('Ho', f'hn{t}', 'xq')
                mine = '(keep || (own && p == 0 && x0 == 0))' if edge and not k.periodic[0] else 'keep'
                for axis in axes:
                    for lane in self.lanes:
                        inside = f'inx{t}' if axis == 0 else f'in{axis}{self.lane_of(axis, lane)}'
                        out.append(f'if ({mine} && {inside}) psi{axis}o[{self.memory_at(axis, "xp", lane, f"rx{t}")}] = n{axis}{t}{lane};')
            out.append('}')
            if t > 1:
                if 0 in axes:
                    out.append(f'if (inx{t-1}) {{ '+' '.join(f'{self.delay_slot(t, lane)} = n0{t-1}{lane};' for lane in self.lanes)+' }')
                out += [f'u{axis}{t-1}{lane} = n{axis}{t-1}{lane};' for axis in self.side_pml for lane in self.lanes]
                out += [f'hp{t-1}{lane}_{c} = hn{t-1}{lane}_{c}{self.move(partial)};' for lane in self.lanes for c in self.H]
            out += [f'const {real} eo{t}{lane}_{c} = ep{t}{lane}_{c}; ep{t}{lane}_{c} = en{t}{lane}_{c}{self.move(partial)};' for lane in self.lanes for c in self.E]
            following = t % T+1
            if (t-following) % 2 == 0 and not self.alone:
                out.append('__syncthreads();')            # the last of an odd number of levels: both use the same set
            out += self.share(self.place(following, False), f'hn{t}' if t < T else 'h_', True)
            if not k.early:
                out += self.share(self.place(following, True), f'ep{following}', False)
        if events:
            out += self.record(partial)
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
        before, now = self.turn('i0-1', True), self.turn('i0', True)
        out.append(f'{"" if periodic else "if (i0 > 0) "}{{ '
                   + ' '.join(f'hp0{lane}_{c} = {self.fetch("H", f"{start}*{3*k.step}+row+{c*k.step+lane}", self.real, before)};' for lane in self.lanes for c in self.H)+' }')
        at = 'around(i0)' if periodic else 'i0'
        if self.ahead:
            out += [f'hh{lane}_{c} = {self.fetch("H", f"{at}*{3*k.step}+row+{c*k.step+lane}", self.real, now)};' for lane in self.lanes for c in self.H]
        if self.sooner:
            out += [f'ee{lane}_{c} = {self.fetch("E", f"{at}*{3*k.step}+row+{c*k.step+lane}", self.real, now)};' for lane in self.lanes for c in self.E]
            out += [f'if (in{axis}{self.lane_of(axis, lane)}) gg{axis}{lane} = {self.fetch(f"psi{axis}", self.memory_at(axis, at, lane), self.psi, before)};'
                    for axis in self.side_pml for lane in self.lanes]
        if self.sooner or self.code_ahead:
            out.append(f'next_code = *(const unsigned {"int" if self.W == 4 else "short"}*)(codes+{at}*{k.step}+cell);')
        out += self.enter('i0', True, True)+self.share(self.place(1, False), 'h_', True)
        for t in range(1, T+1):                               # E = 0
            out += self.share(self.place(t, True), f'ep{t}', False)
        if k.pace:
            row = f'(gridDim.x+{2*len(k.fast_tiles)})'
            out.append(f'const int me = {len(k.fast_tiles)}+blockIdx.x+blockIdx.y*{row}{f"+blockIdx.z*gridDim.y*{row}"*(len(k.sets)*k.images > 1)}; int seen0 = 0, seen1 = 0, seen2 = 0, seen3 = 0;')
        if k.palette and not k.two:                           # constant memory serves the rows that a warp reads one after the other
            for name, values, at in (('rows', 'table.row', self.table_at),)*(self.absorber in (None, 0))+(('inverse', 'inverse_rows', self.inverse_at),)*(self.absorber is not None):
                out += [f'{self.real4}* const {name} = ({self.real4}*)(S+{at});',
                        f'for (int n = tid; n < {self.table_rows}; n += {self.used}) {name}[n] = {values}[n];']
            out += ['__syncthreads();']*self.flat             # its first plane looks the table up
        begin, last = max(low+T-1, T), nx-max(high, self.ahead)-1

        def loop(end, unroll=1, **options):
            return [f'#pragma unroll {unroll}', f'for (; i < {end}; ++i) {{', *self.iteration(**options), '}']
        resting = ['if (tid == 0) progress[me] = 0;'] if k.pace else []
        out += ['int i = i0;', 'if (steps < %d) {' % T, *loop('i1', edge=True, events=bool(self.ranges), partial=True), 'return;', '}', 'while (i < i1) {',
                # Every position runs in the first loop that can take it: from `begin` to `last` no level computes a plane with a wall, CPML or wrap along x.
                f'int calm = i < {begin} ? i : (i1 < {last} ? i1 : {last});']
        if self.ranges:                                       # up to `calm` nothing is injected or recorded, up to `busy` something is
            out.append('const int inner = calm; int busy = i+1;')
            for n, (first, end, recorder) in enumerate(self.ranges):
                first, end = (f'(x0 > {first} ? x0 : {first})', f'(x1 < {end} ? x1 : {end})+{T}') if recorder else (first, end+T)
                out.append(f'if (events & {1 << n}u) {{ const int from = {first}, to = {end}; if (i < from) {{ if (from < calm) calm = from; }} else if (i < to) {{ calm = i; if (to > busy) busy = to; }} }}')
            out.append('if (busy > inner) busy = inner;')
        if self.absorber == 0:                                # the main loop runs where every plane of the levels lies between the layers
            first, end = k.loss[0][0]+T, nx-k.loss[0][1]
            out += [f'const bool lossless = i >= {first} && i < {end};', f'if (i < {end} && calm > (lossless ? {end} : {first})) calm = lossless ? {end} : {first};',
                    'if (i < calm && lossless) {', *loop('calm', self.unroll, lossless=True), *resting, 'continue;', '}']
        out += ['if (i < calm) {', *loop('calm', self.unroll), *resting, 'continue;', '}']
        if self.ranges:
            out += ['if (i < busy && i < inner) {', *loop('busy', events=True), *resting, 'continue;', '}']
        out += [f'const int end = i < {begin} && {begin} < i1 ? {begin} : i1;', *loop('end', edge=True, events=bool(self.ranges))]
        return out+['}']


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


class Drive(NamedTuple):
    """A source as (first, end) of its positions along x, of its rows and of the runs that hold it, and the place of its values."""
    x: tuple
    slow: tuple
    runs: tuple
    start: int


class Channel(NamedTuple):
    """Sources of one component that lie in the same lanes of a run, no two of them in the same cell."""
    family: str
    component: int
    lanes: list
    drives: list

    def stretches(self, more=()):
        """The positions along x at which a source starts or ends, and the bits that the number of a source takes."""
        drives = [*self.drives, *more]
        return sorted({edge for drive in drives for edge in drive.x}), len(drives).bit_length()

    def fits(self, drive):
        edges, bits = self.stretches([drive])
        return (len(edges)-1)*bits < 32


class Vector(NamedTuple):
    """Neighbouring cells lane .. lane+size-1 of a quad that are stored together, at the places `place` and following of the quad."""
    family: str
    component: int
    lane: int
    size: int
    place: int


class Stack(NamedTuple):
    """Recorded cells of parallel planes: the same ones of a quad (four cells along the fast axis, from a multiple of four on)
    at every combination of its positions along x, its rows and its quads."""
    vectors: tuple
    start: int                     # place of the first value in a slot
    strides: tuple                 # distance between the values of neighbouring positions, rows and quads
    held: tuple                    # for each of them (first, end, None) if it holds all from first to end-1, or else the place of their table
    spans: tuple                   # the stretches along x that hold positions


class Group(NamedTuple):
    """Stacks that are recorded on the same steps: the multiples n*every, each into slot n % slots of `stride` values."""
    every: int
    slots: int
    stride: int
    stacks: tuple


class PlaneSpectra:
    """Online DFT of the frequency planes that sample the same steps, up to SLOTS samples per launch.

    The terms, their precision and their order are those of cuda_monitors.FusedFrequencyPlanes. Of complex fields the
    interpolated real parts are added in one launch and the imaginary parts, times i, in a second one: a plane then has two
    rows in the tables, and each half of a slot of the ring holds the cells of one image.
    """
    def __init__(self, monitors):
        self.monitors = list(monitors)
        self.every, self.shape = self.monitors[0].monitor.time_downsample, tuple(self.monitors[0].grid.E.shape[:3])
        self.since = 0                                        # the first step whose sample is not added yet
        self.last = False                                     # whether only last steps of passes are sampled: they are copied from the bank
        self.order = (0, 2, 1) if self.shape[2] == 1 else (0, 1, 2)               # x, the slow and the fast axis of the kernels
        axis = np.repeat(range(3), self.shape)
        self.images = 1+self.monitors[0].grid.E.is_complex()
        self.rows = [(m, image) for image in range(self.images) for m in self.monitors]
        self.maps = [self._corners(m.maps if self.images == 1 else [self._image(*part, image) for part in m.maps]) for m, image in self.rows]
        parts = [torch.stack([self._held(index) for index, _ in maps]).cpu().numpy() for maps in self.maps]
        cells = [[[np.flatnonzero(held[axis == a]) for a in self.order] for held in part] for part in parts]
        for alike in (True, False):
            # Planes that only differ along their normal share a stack, if that is the fast axis those that hold the same cells of
            # their quads. Where the planes differ in many ways, all with the same normal share it, because every stack adds to the kernel.
            stacks, self.places = {}, []
            for (monitor, _), held in zip(self.rows, cells):
                x, rows, fast = (np.unique(np.concatenate(parts)) for parts in zip(*held))
                normal = self.order.index('xyz'.index(monitor.monitor.normal))
                names, found = [(name[0], 'xyz'.index(name[1].lower())) for name in monitor.components], {}
                for quad in np.unique(fast//4).tolist():
                    found.setdefault(frozenset((*name, lane) for name, (*_, part) in zip(names, held) for lane in range(4) if normal < 2 or 4*quad+lane in part), []).append(quad)
                self.places.append([])
                for values, quads in found.items():
                    common = {0: (rows, quads), 1: (x, quads), 2: (x, rows)}[normal] if alike else ()
                    key = normal, *(tuple(part) for part in common), values if alike and normal == 2 else None
                    old, new = stacks.get(key), [x, rows, np.array(quads), values]
                    stacks[key] = [*(np.union1d(a, b) for a, b in zip(old[:3], new)), old[3] | values] if old else new
                    self.places[-1].append(key)
            if len(stacks) <= 8:
                break
        self.stride = 0
        for key, (*parts, values) in stacks.items():
            vectors, size = [], 0
            for n in (4, 2, 1):                               # whole vectors of a component lie at multiples of their size
                for family, c in sorted({value[:2] for value in values}):
                    for lane in range(0, 4, n):
                        if all((family, c, lane+j) in values for j in range(n)):
                            vectors.append(Vector(family, c, lane, n, size))
                            values, size = values-{(family, c, lane+j) for j in range(n)}, size+n
            size += -size % 4
            stacks[key] = SimpleNamespace(vectors=tuple(vectors), start=self.stride, strides=(len(parts[1])*len(parts[2])*size, len(parts[2])*size, size), cells=parts)
            self.stride += len(parts[0])*len(parts[1])*len(parts[2])*size
        self.stacks, self.places = list(stacks.values()), [[stacks[key] for key in dict.fromkeys(keys)] for keys in self.places]
        self.stride *= self.images
        if self.stride >= 2**31:
            raise Unsupported('more than 2^31 recorded values per step')

    def _image(self, index, weight, image):
        """The interpolation of the real (image 0) or imaginary part of complex fields, whose cells are numbered on in the other image."""
        real, imaginary = (weight.real, weight.imag) if weight.is_complex() else (weight, torch.zeros_like(weight))
        beside = index+3*math.prod(self.shape)
        return torch.cat([index, beside]), torch.cat([imaginary, real] if image else [real, -imaginary])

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
        cell = index//3 % math.prod(self.shape)
        return cell//(self.shape[1]*self.shape[2]), (cell//self.shape[2]) % self.shape[1], cell % self.shape[2]

    def _held(self, index):
        """Whether an interpolation corner lies at each position along x, y and z, one axis after the other."""
        held = torch.zeros(sum(self.shape), dtype=torch.bool, device=index.device)
        for axis, cells in enumerate(self._cells(index)):
            held.index_fill_(0, cells.reshape(-1)+sum(self.shape[:axis]), True)
        return held

    def layout(self, kernel, places):
        """The Group for the text of a kernel. Its tables of positions are added to the keys of `places`: {table: place}."""
        def held(cells, n):
            first, end = int(cells[0]), int(cells[-1])+1
            if end-first == len(cells):
                return first, end, None
            table = np.full(n, -1, np.int32)                  # of every position: its number among the held ones
            table[cells] = np.arange(len(cells))
            return first, end, places.setdefault(table.tobytes(), sum(map(len, places))//4)
        stacks = []
        for stack in self.stacks:
            x = stack.cells[0]
            ends = np.flatnonzero(np.diff(x) > 2*kernel.T).tolist()
            ends = [-1, *ends, len(x)-1] if len(ends) < 8 else [-1, len(x)-1]
            stacks.append(Stack(stack.vectors, stack.start, stack.strides,
                                tuple(held(cells, n) for cells, n in zip(stack.cells, (kernel.shape[0], kernel.ns, -(-kernel.width//4)))),
                                tuple((int(x[a+1]), int(x[b])+1) for a, b in zip(ends, ends[1:]))))
        return Group(self.every, self.slots, self.stride, tuple(stacks))

    def bind(self, kernel, counter):
        """Compile for the ring of a YeePass and create the index tables."""
        import cupy
        self.cp, self.device = cupy, kernel.device
        first = self.monitors[0]
        if self.last:
            self.ring = kernel._zeros(self.slots, self.stride)
        rows, groups, self.owners = [], {}, []
        for stack in self.stacks:                             # for every position along an axis its share of a place in the ring
            stack.tables = []
            for cells, stride, n in zip(stack.cells, stack.strides, (kernel.shape[0], kernel.ns, -(-kernel.width//4))):
                table = np.full(n, -2**40)
                table[cells] = stride*np.arange(len(cells))
                stack.tables.append(torch.as_tensor(table, device=counter.device))
        for (m, image), maps, stacks in zip(self.rows, self.maps, self.places):
            key = m.frequency.tobytes(), m.grid.time_step, image
            if key not in groups:
                groups[key] = m.omega, m.half_phase, torch.zeros((2, len(m.frequency), self.slots, 2), device=counter.device, dtype=first.value.real.dtype)
            index = torch.cat([self._offsets(name, stacks, part) for name, (corners, _) in zip(m.components, maps)
                               for part in corners.split(max(1, 2**20//corners.shape[1]))]).contiguous()              # in parts, for the memory
            weight = torch.cat([w for _, w in maps]).to(kernel.dtype).contiguous()
            arrays = [index, weight, m.value, *m.windows, groups[key][2]]
            self.owners += arrays
            corners, points = maps[0][0].shape
            rows.append([*(a.data_ptr() for a in arrays), points, len(m.frequency), corners, len(m.components), sum(c[0] == 'E' for c in m.components)])
        self.maps = None                                      # the run needs only the tables made from them
        # Blocks of 32 tiles of four points; so many of 128 threads and up to 128 registers run at the same time that 1024 fill the largest GPUs twice.
        blocks = [plane_blocks([(j, -(-m.value.shape[1]//4)*len(m.components), len(m.frequency)) for j, (m, part) in enumerate(self.rows) if part == image], least=1024, each=32)
                  for image in range(self.images)]
        phases = [[w.data_ptr(), h.data_ptr(), phase.data_ptr(), phase.shape[1], key[2]] for key, (w, h, phase) in groups.items()]
        self.owners += [t for group in groups.values() for t in group]
        self.frequencies, self.groups, self.blocks = max(row[3] for row in phases), len(phases), [len(part) for part in blocks]
        tables = [torch.tensor(v, device=counter.device, dtype=torch.int64) for v in (rows, phases, *blocks)]
        self.owners += tables
        source, wide = SPECTRA, first.value.dtype == torch.complex128
        for name, value in dict(REAL=kernel.real, SPECTRAL_='double' if wide else 'float', SLOTS=self.slots, THREADS=128, PART=2 if wide else 4, GROUP=min(4, self.slots),
                                BATCH=min(8, self.slots), CORNERS=max(row[-3] for row in rows)).items():
            source = source.replace(name, str(value))
        self.shared = 128*self.slots*kernel.dtype.itemsize
        if self.last:
            cells, self.copied = [], []                       # a row for every cell of the quads of a stack
            for stack in self.stacks:
                x, rows, quads = stack.cells
                for v in stack.vectors:
                    for j in range(v.size):
                        parts = x, rows, np.minimum(4*quads+v.lane+j, kernel.nf-1)
                        at = np.cumsum([sum(map(len, cells)), *map(len, parts)]).tolist()
                        cells += parts
                        self.copied += [[int(v.family == 'H'), v.component, stack.start+v.place+j+image*(self.stride//self.images), *stack.strides, *map(len, parts), *at[:3], image]
                                        for image in range(self.images)]
            self.positions = [torch.tensor(np.asarray(v), device=counter.device, dtype=torch.int32).contiguous() for v in (self.copied, np.concatenate(cells))]
            self.owners += self.positions
            source += COPY.replace('REAL', kernel.real).replace('NX', str(kernel.shape[0])).replace('SLOW', str(kernel.ns)).replace('STRIP', str(kernel.strip)).replace('SLOTS', str(self.slots)).replace('IMAGE', str(kernel.image_cells))
        with cupy.cuda.Device(self.device), self._stream():
            self.accumulate, self.module = _compile(source, self.device, cupy.cuda.Device(self.device).compute_capability, 'accumulate_planes')
            if self.last:
                self.copy = self.module.get_function('copy_planes')
                self.banks = [tuple(_direct_cuda_view(cupy, kernel.fields[name][bank]) for name in 'EH') for bank in (0, 1)]
                self.positions = [cupy.from_dlpack(t) for t in self.positions]
            self.phase = self.module.get_function('spectral_phases')
            self.table, self.phase_table, *self.block_tables, self.counter = (cupy.from_dlpack(t) for t in (*tables, counter))
            self.values = _direct_cuda_view(cupy, self.ring)

    def _stream(self):
        return self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream, device_id=self.device)

    def _offsets(self, name, stacks, index):
        """Places in a slot of interpolation corners of a component at every point."""
        cells = self._cells(index)
        x, rows, fast = (cells[a] for a in self.order)
        places, lane = (x, rows, fast//4), fast % 4
        offset = torch.full_like(index, -1, dtype=torch.int32)
        beside = index//(3*math.prod(self.shape))*(self.stride//self.images)
        for stack in stacks:                                  # one of them holds the cell
            lanes = np.full(4, -2**40)
            for v in stack.vectors:
                if (v.family, 'xyz'[v.component]) == (name[0], name[1].lower()):
                    lanes[v.lane:v.lane+v.size] = stack.start+v.place+np.arange(v.size)
            place = torch.as_tensor(lanes, device=index.device)[lane]
            for table, at in zip(stack.tables, places):
                place += table[at]
            offset = torch.where(place >= 0, (place+beside).to(torch.int32), offset)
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
            for blocks, table in zip(self.blocks, self.block_tables):              # one image after the other: they add to the same spectra
                self.accumulate((blocks,), (128,), (self.table, table, self.counter, self.values, np.int64(self.stride), i32(self.every), i32(shift), i32(count)), shared_mem=self.shared)


SPECTRA = r'''
typedef REAL real;
typedef SPECTRAL_ spectral;
struct __align__(2*sizeof(spectral)) Phase { spectral re, im; };
// Sample k = 0, 1, ... is the k-th multiple of `every` among the steps counter+shift .. counter+shift+count-1.
extern "C" __global__ void spectral_phases(const long long* groups, const long long* counter, int every, int shift, int count) {
    const long long* row = groups+5*blockIdx.y;                // the last value: 1 for the phases times i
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
    if (row[4])
        for (int j = 0; j < 2; ++j) { Phase& p = phase[j*nf*SLOTS]; const spectral re = p.re; p.re = -p.im; p.im = re; }
}
// The compiler neither moves nor splits these.
__device__ __forceinline__ void load(const float* p, float& a, float& b) { asm volatile("ld.global.v2.f32 {%0, %1}, [%2];" : "=f"(a), "=f"(b) : "l"(p)); }
__device__ __forceinline__ void load(const float* p, float& a, float& b, float& c, float& d) { asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(a), "=f"(b), "=f"(c), "=f"(d) : "l"(p)); }
__device__ __forceinline__ void load(const double* p, double& a, double& b) { asm volatile("ld.global.v2.f64 {%0, %1}, [%2];" : "=d"(a), "=d"(b) : "l"(p)); }
__device__ __forceinline__ void load(const double* p, double& a, double& b, double& c, double& d) { load(p, a, b); load(p+2, c, d); }
__device__ __forceinline__ void store(float* p, float a, float b) { asm volatile("st.global.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b)); }
__device__ __forceinline__ void store(double* p, double a, double b) { asm volatile("st.global.v2.f64 [%0], {%1, %2};" :: "l"(p), "d"(a), "d"(b)); }
// A block of THREADS values, in tiles of four points of a component: tile t of a plane holds the points 4*(t/nc) .. +3 of component t % nc.
// First every thread interpolates the waiting samples of a value. The ring holds step n in slot n/every % SLOTS.
// Then every thread adds the samples of a tile to PART frequencies, tile after tile. The values of a sample lie side by side,
// so that the threads of a warp use different banks of the shared memory.
typedef REAL4 real4;
extern __shared__ real4 shared_memory[];
extern "C" __global__ void __launch_bounds__(THREADS, 4) accumulate_planes(const long long* table, const long long* blocks, const long long* counter,
                                             const real* __restrict__ ring, long long stride, int every, int shift, int count) {
    const long long* block = blocks+4*blockIdx.x;
    const long long* row = table+11*block[0];
    const long long n = row[6], from = counter[0]+shift, first = (from+every-1)/every;
    const int nf = (int)row[7], nc = (int)row[9], samples = (int)((from+count+every-1)/every-first), tid = threadIdx.x;
    if (samples <= 0) return;
    {
        const long long tile = block[1]+tid/4, p = tile/nc*4+tid%4;
        const int c = (int)(tile%nc), corners = (int)row[8];
        const bool inside = p < n;
        const int* index = (const int*)row[0]+c*corners*n+p;
        const real* weight = (const real*)row[1]+c*corners*n+p;
        const real* window = (const real*)row[3+(c >= row[10])]+first*every;
        const real* at[CORNERS];
        real w[CORNERS];
#pragma unroll
        for (int j = 0; j < CORNERS; ++j) { at[j] = ring; w[j] = 0; if (inside && j < corners) { at[j] = ring+index[j*n]; w[j] = weight[j*n]; } }
        for (int b = 0; b < SLOTS; b += BATCH) {
            real v[BATCH];
#pragma unroll
            for (int k = 0; k < BATCH; ++k) v[k] = 0;
            if (inside && b < samples) {                      // slots beyond the last sample are read but not used
                long long slot[BATCH];
#pragma unroll
                for (int k = 0; k < BATCH; ++k) slot[k] = ((first+b+k) & (SLOTS-1))*stride;
#pragma unroll
                for (int j = 0; j < CORNERS; ++j)
                    if (j < corners) {
#pragma unroll
                        for (int k = 0; k < BATCH; ++k) v[k] += at[j][slot[k]]*w[j];
                    }
#pragma unroll
                for (int k = 0; k < BATCH; ++k) v[k] = b+k < samples ? v[k]*window[(b+k)*every] : 0;
            }
#pragma unroll
            for (int k = 0; k < BATCH; ++k) ((real*)shared_memory)[(b+k)*THREADS+tid] = v[k];
        }
    }
    __syncthreads();
    // Whole groups of samples: those beyond the last one are 0, and x+0 is x because no sum is -0.
    const int start = (int)block[2], end = (int)block[3], tiles = THREADS/4;
    for (int work = tid; work < (end-start+PART-1)/PART*tiles; work += THREADS) {
        const long long tile = block[1]+work%tiles, p = tile/nc*4, step = 2*n*nc;              // step: from one frequency to the next
        const int c = (int)(tile%nc), f0 = start+work/tiles*PART;
        if (p >= n) continue;
        spectral* out = (spectral*)row[2]+f0*step+2*(p*nc+c);
        const spectral* phase = (const spectral*)row[5]+2*((c >= row[10] ? nf : 0)+f0)*SLOTS;
        const real4* value = shared_memory+work%tiles;
        spectral re[PART][4], im[PART][4];
#pragma unroll
        for (int f = 0; f < PART; ++f)
#pragma unroll
            for (int j = 0; j < 4; ++j) { re[f][j] = im[f][j] = 0; if (f0+f < end && p+j < n) load(out+f*step+2*j*nc, re[f][j], im[f][j]); }
        for (int k = 0; k < samples; k += GROUP) {
            real v[4][GROUP];
            spectral a[PART][GROUP], b[PART][GROUP];
#pragma unroll
            for (int g = 0; g < GROUP; ++g) { const real4 four = value[(k+g)*tiles]; v[0][g] = four.x; v[1][g] = four.y; v[2][g] = four.z; v[3][g] = four.w; }
#pragma unroll
            for (int f = 0; f < PART; ++f)
#pragma unroll
                for (int g = 0; g < GROUP; g += 2) {
                    a[f][g] = b[f][g] = 0;
                    if (GROUP > 1) { a[f][g+1] = b[f][g+1] = 0; if (f0+f < end) load(phase+2*(f*SLOTS+k+g), a[f][g], b[f][g], a[f][g+1], b[f][g+1]); }
                    else if (f0+f < end) load(phase+2*(f*SLOTS+k+g), a[f][g], b[f][g]);
                }
#pragma unroll
            for (int g = 0; g < GROUP; ++g)
#pragma unroll
                for (int f = 0; f < PART; ++f)
#pragma unroll
                    for (int j = 0; j < 4; ++j) { re[f][j] += a[f][g]*v[j][g]; im[f][j] += b[f][g]*v[j][g]; }
        }
#pragma unroll
        for (int f = 0; f < PART; ++f)
#pragma unroll
            for (int j = 0; j < 4; ++j) if (f0+f < end && p+j < n) store(out+f*step+2*j*nc, re[f][j], im[f][j]);
    }
}
'''

COPY = r'''
// Copy the recorded cells of the state after step counter+shift from a bank: a block per 256 lines along the fast axis, a row of blocks per box.
extern "C" __global__ void copy_planes(const REAL* __restrict__ E, const REAL* __restrict__ H, const long long* counter, const int* __restrict__ boxes, const int* __restrict__ cells,
                                       REAL* __restrict__ ring, long long stride, int every, int shift) {
    const int* box = boxes+13*blockIdx.y;                     // H or E, component, start; strides, numbers and places of the positions along x, the slow and the fast axis; image
    const int line = blockIdx.x*256+threadIdx.x, ix = line/box[7], is = line%box[7], n = box[8];
    if (ix >= box[6]) return;
    const REAL* field = (box[0] ? H : E)+box[12]*(long long)IMAGE+((long long)(3*cells[box[9]+ix]+box[1])*SLOW+cells[box[10]+is])*STRIP;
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
        self._admit(codes is not None)
        batch = self.T*(SLOTS//self.T)
        self.width = batch*(64//batch)                        # steps of one captured graph at most
        self.completed = 0
        # A graph also adds the samples that its passes recorded, unless the ring holds those of longer times.
        self.waiting = [spectra for spectra in self.spectra if spectra.slots*spectra.every > self.width]
        # The grid arrays are one of the two banks. They are zero, which holds in either memory order.
        banks = {name: self._padded(field) for name, field in (('E', grid.E), ('H', grid.H))}
        kernel.allocate(counter=counter, traces=traces, codes=codes, buffers={name: [bank, torch.zeros_like(bank)] for name, bank in banks.items()})
        for spectra in self.spectra:
            spectra.bind(kernel, counter)
        self.graphs = {} if graph else None
        self.stream = torch.cuda.Stream() if graph else None
        self.replays = 0

    def _padded(self, field):
        """The memory of a grid array, which grows by the padding cells. No kernel holds its address yet."""
        size = self.kernel.images*self.kernel.image_cells
        if field.is_complex():
            field = torch.view_as_real(field)
        if size > field.numel():
            with torch.cuda.device(field.device):
                field.untyped_storage().resize_(size*field.element_size())
        bank = field.as_strided((size,), (1,))
        bank[field.numel():] = 0
        return bank

    def _admit(self, palette):
        """Choose rings that fit the free memory beside the second bank, the padding cells of the first, the material and CPML arrays."""
        from .cuda_memory import cuda_budget_limit
        k = self.kernel
        nx, real = k.shape[0], k.dtype.itemsize
        rows = [k.pml[axis][2] if axis in k.pml else 0 for axis in range(3)]
        required = (real*6*k.images*(2*k.cells-math.prod(k.shape))+(2*k.cells if palette else 3*real*k.cells)
                    + 8*real*k.images*(rows[0]*k.plane+(nx+1)*(rows[k.slow]*k.width+rows[k.fast]*k.ns))+32*2**20)
        corners = [weight for spectra in self.spectra for maps in spectra.maps for _, weight in maps]
        required += (4+real)*sum(w.numel() for w in corners)                      # the tables of the interpolation
        required += 80*max((min(w.numel(), max(2**20, w.shape[1])) for w in corners), default=0)           # to make a part of them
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
        """(E, H, CPML memory) of both banks, for the state diagnostics, which take the memory of complex fields as pairs of values."""
        k = self.kernel
        pairs = (lambda t: torch.view_as_complex(t.unflatten(-1, (2, 2)))) if k.images == 2 else (lambda t: t)
        return [(k.fields['E'][bank], k.fields['H'][bank], [pairs(memory[bank]) for memory in k.memory.values()]) for bank in (0, 1)]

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
        if self.kernel.images == 2:
            return torch.complex(*(self._plane(family, component, axis, index, image).contiguous() for image in (0, 1)))
        return self._plane(family, component, axis, index)

    def _plane(self, family, component, axis, index, image=0):
        k = self.kernel
        field = k.view(family, image=image)[:, :, component]               # [strip][x][slow][cell]
        if axis == k.fast:
            return field[index//k.strip, :, :, index % k.strip]
        data = field.select(1 if axis == 0 else 2, index).transpose(0, 1).flatten(1)[:, :k.nf]
        return data.T if axis == 0 and k.slow == 2 else data

    def finish(self):
        """Add the waiting samples and write the current fields to the grid arrays."""
        self._add()
        k = self.kernel
        for family, field in (('E', self.grid.E), ('H', self.grid.H)):
            if k.parity == 0:                                 # the state lies in the memory of the grid array itself
                k.fields[family][1].copy_(k.fields[family][0])
            for image in range(k.images):
                part = torch.view_as_real(field)[..., image] if k.images == 2 else field
                for values, target in k.matched(k.view(family, 1, image), part.permute(0, 3, k.slow, k.fast)):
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
    from .cuda_kernels import fused_kernels_available, resolve_cuda_kernel
    if not grid.is_torch or not grid.E.is_cuda:
        raise Unsupported('CPU runs')
    region = grid.region
    for reason, found in (
            ('the Torch kernels', (region.cuda_kernel == 'torch' or not fused_kernels_available()) if grid.E.is_complex() else resolve_cuda_kernel(region) != 'fused'),
            ('the Torch monitor kernels', monitors and (region.cuda_monitor_kernel if grid.E.is_complex() else resolve_cuda_kernel(region, 'cuda_monitor_kernel')) == 'torch'),
            ('nonlocal operators', grid.constitutive is not None),
            ('dispersive materials', bool(grid.material_states)),
            ('subpixel interfaces', getattr(grid, 'subpixel', None) is not None),
            ('absorber faces on more than one axis', len({axis for axis, _ in getattr(grid, 'absorber_faces', ())}) > 1),
            ('TFSF sources', bool(grid.incident_states)),
            ('stored upper PMC faces', bool(grid.pmc_upper))):
        if found:
            raise Unsupported(reason)


def _select_pass(grid, counts, *, boxes=(), soft=False, **options):
    """Compare both tile sizes on small FP32 grids. Otherwise let YeePass choose the first that fits."""
    cells, flat = math.prod(grid.E.shape[:3]), grid.E.shape[2] == 1
    tiles = TILES if not flat and cells < TINY and grid.E.real.dtype == torch.float32 else (None,)
    kernels = []
    for count, interior in itertools.product(counts, tiles):
        try:
            recorded = [group for group in boxes if not soft or group.every % count]
            kernels.append(YeePass(grid, count, interior=interior, boxes=recorded, **options))
        except Unsupported as exc:
            reason = str(exc)                                 # not the exception, which would keep the grid alive
        if kernels and (cells >= SMALL or flat):
            break
    if not kernels:
        raise Unsupported(reason)
    return min(kernels, key=YeePass.effort)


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
        terms = {family: [(loc[3], tuple(i.indices(n)[:2] if isinstance(i, slice) else (int(i), int(i)+1) for i, n in zip(loc, shape[:3])), values, profile)[:3+grid.E.is_complex()]
                          for values, _, loc, profile in sources[family]] for family in 'EH'}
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
        kernel = _select_pass(grid, counts, sources=terms, points=places, polarizations=polarizations, boxes=spectra, soft=soft)
        count = kernel.T
        for group in spectra:
            group.last = soft and group.every % count == 0
        codes = material_codes(grid.inverse_permittivity)
        if large and codes is not None:
            grid.inverse_permittivity = None
        run = MultistepRun(kernel, spectra, counter, traces, codes, graph=graph, soft=soft)
        long = steps >= 250*count                             # a shorter run does not repay the search
        key = kind, count, repr(kernel.sizes)                 # sources and monitors take shared memory, which can change the tiles
        if key in _blocks:
            planes, seconds = _blocks[key]
            kernel.divide(planes)
        elif long or request == 'auto':
            seconds = kernel.tune(kernel.options() if long else [kernel.chunk])
            if request == 'auto' and not (large or wide) and _step_seconds(grid, kernel) < seconds:
                _slower.add(kind)
                return None
            if long:
                _blocks[key] = kernel.chunk, seconds
        if long:
            _shorten(kernel, steps, run.stops(steps, barriers), seconds)
        return run
    except Unsupported as reason:
        if wide:
            raise ValueError(f'A grid of 2^31/3 cells or more needs several time steps per launch, which does not support {reason}.') from None
        if request != 'auto':
            raise ValueError(f'steps_per_launch={request} does not support {reason}. Use steps_per_launch="auto" or 1. A saved run continues only with its own number.') from None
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


@lru_cache(maxsize=None)
def _cache_bytes(device):
    """Size of the L2 cache of a device. The query takes about a millisecond."""
    import cupy
    return cupy.cuda.runtime.getDeviceProperties(device)['l2CacheSize']


def _best_steps(grid):
    """The steps per launch that 'auto' takes where they fit, or on small 3D grids at most. With more, the registers of a thread
    do not suffice, and the blocks of a small grid compute too many cells twice."""
    double, cells = grid.E.real.dtype == torch.float64, math.prod(grid.E.shape[:3])
    if grid.E.shape[2] > 1:
        return 2 if double else MAX_STEPS
    return 3+(cells >= 2**20) if double else 4+2*((cells >= 2**20)+(cells >= 2**22))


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
