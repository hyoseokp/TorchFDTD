"""Fused nonlocal updates on the resident Yee grid."""

import math

import torch

from ..boundaries import extended_shape, is_nodal
from ..cuda_kernels import FusedYeeCUDA, _face_slot
from ._kernels import _STENCIL_SUM
from ._tile import _TILE, tile_shape
from .stencils import weights


def _filter_header(shape, wrap, real):
    """Use the same coordinate map and polynomial for the post-source ADE drive."""
    return (_STENCIL_SUM + _TILE + _cell_index(shape, wrap) + r"""
__device__ __forceinline__ REAL resident_filter(
        const REAL* field, const REAL* scale, const REAL* w, int i, int c) {
    const int px = i / (NY*NZ), py = (i / NZ) % NY, pz = i % NZ;
    auto sample = [&](int dx, int dy, int dz) -> REAL {
        int x = px + dx, y = py + dy, z = pz + dz;
        const int cell = cell_index(x, y, z);
        if (cell < 0) return (REAL)0;
        const int j = 3*cell + c;
        return scale ? scale[j] * field[j] : field[j];
    };
    const REAL value = tile_filter(c, sample, w);
    return scale ? value * scale[3*i+c] : value;
}
""").replace("REAL", real)


def _cell_index(shape, wrap, upper=()):
    """Map a tile sample to a resident cell and the coordinates used by incidence."""
    edges = []
    stored = extended_shape(shape, upper)
    for axis, (v, n) in enumerate(zip("xyz", stored)):
        if axis in wrap:
            edges.append(f"{v} = periodic({v}, {n});")
        else:
            edges.append(f"if ((unsigned){v} >= {n}) return -1;")
    nx, ny, nz = shape
    return f"""
constexpr int NX={nx}, NY={ny}, NZ={nz};
constexpr int EX={stored[0]}, EY={stored[1]}, EZ={stored[2]};
__device__ __forceinline__ int face_mask(int x, int y, int z) {{
    return (x == NX ? 1 : 0) | (y == NY ? 2 : 0) | (z == NZ ? 4 : 0);
}}
__device__ __forceinline__ int cell_index(int& x, int& y, int& z) {{
    {" ".join(edges)}
    return (x * NY + y) * NZ + z;
}}
"""


def _mirror_map(mirrors):
    """Map a filter tap at a mirror, using the parity of its staggered edge."""
    code = []
    for axis, low, high in mirrors:
        v = "xyz"[axis]
        n = "N" + v.upper()
        code.append(f"{{ const bool node = magnetic ? c == {axis} : c != {axis};")
        if low:
            code.append(f"if ({v} < 0) {{ {v} = -{v} - !node; sign *= node ? {low} : {-low}; }}")
        if high < 0:
            code.append(f"if ({v} >= {n}) {{ if (node && {v} == {n}) return 0; "
                        f"{v} = 2*{n} - {v} - !node; sign *= node ? {high} : {-high}; }}")
        elif high > 0:
            # A PMC's upper node at n is a stored value. Its outermost
            # half-cell is at n - 1/2, so reflect the next one already at n.
            code.append(f"if ({v} >= {n} + node) {{ {v} = 2*{n} - {v} - !node; sign *= node ? 1 : -1; }}")
        code.append("}")
    return """
__device__ __forceinline__ int reflect_tap(int& x, int& y, int& z, int c, bool magnetic) {
    int sign = 1;
    """ + "\n".join(code) + """
    return sign;
}
"""


# The resident z coordinate is the fastest varying one. Swap x and z
# only in block and shared-memory indexing, never in stencil arguments.
_TILE_START = r"""
    __shared__ FilterTile tile;
    constexpr int BZ = (EZ+TX-1)/TX, BY = (EY+TY-1)/TY;
    const int x0 = blockIdx.x/(BY*BZ)*TZ;
    const int y0 = (blockIdx.x/BZ)%BY*TY;
    const int z0 = blockIdx.x%BZ*TX;
    const int lane = tile_lane();
"""


# M has radius two. Its input therefore extends four samples beyond
# the output block when the corrected electric update also has radius two.
_CURRENT = r"""
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        for (int t = lane; t < OC; t += THREADS) {
            int x = x0 + t/(OX*OY)-4, y = y0 + (t/OX)%OY-4, z = z0 + t%OX-4;
            const int sign = reflect_tap(x, y, z, c, false);
            const int i = cell_index(x, y, z);
            tile.v[t] = i < 0 || !sign ? (REAL)0 : sign * current[3*i+c];
        }
        __syncthreads();
        for (int t = lane; t < IC; t += THREADS) {
            const int lx = t/(IX*IY)-2, ly = (t/IX)%IY-2, lz = t%IX-2;
            auto sample = [&](int dx, int dy, int dz) {
                return tile.v[outer(lz+dz, ly+dy, lx+dx)];
            };
            tile.g[c][t] = tile_filter(c, sample, wm);
        }
        __syncthreads();
    }
"""


_PAIR_TERMS = r"""
    REAL coupled[3] = {};
    if (valid) {
        auto field = [&](int c, int dx, int dy, int dz) {
            return tile.g[c][inner(tz+dz, ty+dy, tx+dx)];
        };
        auto coeff = [&](int channel, int dx, int dy, int dz) -> REAL {
            int a = x+dx, b = y+dy, d = z+dz;
            const int j = cell_index(a,b,d);
            return j < 0 ? (REAL)0 : pairs[(long long)channel*NX*NY*NZ+j];
        };
        tile_pairs(field, coeff, coupled[0], coupled[1], coupled[2]);
    }
    // O reads unscaled g. Only after the last such read can S overwrite it.
    __syncthreads();
    for (int t = lane; t < IC; t += THREADS) {
        int a = x0 + t/(IX*IY)-2, b = y0 + (t/IX)%IY-2, d = z0 + t%IX-2;
        const int j = cell_index(a,b,d);
        if (j >= 0) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) tile.g[c][t] *= scale[3*j+c];
        }
    }
    __syncthreads();
"""


class FilteredCUDA(FusedYeeCUDA):
    """One shared-memory curl and constitutive update per half step."""

    def __init__(self, grid):
        op = grid.constitutive
        op.kernel = "fused_tile"
        op.fused_current = op.ade is not None
        self.block = tile_shape(grid.E.dtype)
        shape = extended_shape(grid.E.shape[:3], grid.pmc_upper)
        self.blocks = (math.prod((n + b - 1) // b for n, b in zip(shape, reversed(self.block))),)
        # Each slab is already registered in memory_states for graph reset
        # and diagnostics. Keep that identity and reserve its second bank.
        for segments in grid.cpml.values():
            for segment in segments:
                psi = segment["psi"]
                psi.resize_((2, *segment["shape"]))
                psi[1].zero_()
                op.cpml_extra_bytes += psi[1].numel() * psi.element_size()
        super().__init__(grid)

    def _tile_source(self, forward, real, incidence, argument, parameters):
        g = self.grid
        op = g.constitutive
        ade = None if forward else op.ade
        pairs = not forward and op.pairs is not None
        use_m = ade is not None and any(ade.m)
        banked = any(v for (direction, _, _), v in g.cpml.items() if direction == forward)
        if banked:
            argument("counter", g.step_counter, counter=True)
        argument("w", g.E.new_tensor(weights(op.fit.n0 if forward else op.fit.k0)))
        if not forward:
            argument("scale", op.scales)
        if pairs:
            # Keep channels separate and contiguous along resident z.
            argument("pairs", op.pairs[0].permute(1, 3, 2, 0).contiguous())
        if ade is not None:
            argument("current", ade.current)
            if use_m:
                argument("wm", g.E.new_tensor(weights(ade.m)))

        faces = g.pmc_blocks["H" if forward else "E"]
        pieces = [_STENCIL_SUM, _TILE, _cell_index(g.E.shape[:3], g.wrap, g.pmc_upper), _mirror_map(op.mirrors),
                  'extern "C" __global__ void yee_update(' + ', '.join(parameters) + ') {',
                  _TILE_START]
        if banked:
            pieces.append("const int parity = counter[0] & 1;")
        if use_m:
            pieces.append(_CURRENT)
        pieces.append("""
    for (int t = lane; t < IC; t += THREADS) {
        const int lx = t/(IX*IY)-2, ly = (t/IX)%IY-2, lz = t%IX-2;
        int x = x0+lx, y = y0+ly, z = z0+lz;
        """)
        if banked:
            # Ownership precedes wrapping. Neither wrapped ghosts nor the
            # out-of-grid tail of the last block can update a CPML state.
            pieces.append("""
        const bool owner = (unsigned)lx < TZ && (unsigned)ly < TY && (unsigned)lz < TX
                        && x < EX && y < EY && z < EZ;
            """)
        pieces.append("""
        const int i = cell_index(x,y,z);
        if (i < 0) {
            tile.g[0][t] = tile.g[1][t] = tile.g[2][t] = 0;
            continue;
        }
        """)
        if faces:
            pieces.append("const int face = face_mask(x,y,z);")
        pieces.extend(incidence)
        if faces and not forward:
            # Apply S before the shared K filter. Each endpoint is loaded
            # directly from its disjoint Yee face/edge block.
            pieces.append("if (!face) {")
            pieces.extend(f"c{c} *= scale[3*i+{c}];" for c in range(3))
            pieces.append("} else {")
            for k, (c, upper, shape) in enumerate(faces):
                mask, offset = _face_slot(upper, shape, "xyz")
                pieces.append(f"if (face == {mask}) c{c} *= fscale{k}[{offset}];")
            pieces.append("}")
        walls = []
        for c in range(3):
            fixed = " || ".join(f"{'xyz'[axis]} == 0" for axis in op.pec
                                if is_nodal("H" if forward else "E", c, axis))
            if fixed:
                walls.append(f"(c == {c} && ({fixed}))")
            if ade is not None:
                drive = f"tile.g[{c}][t]" if use_m else f"current[3*i+{c}]"
                pieces.append(f"c{c} -= {drive};")
            if fixed:
                pieces.append(f"if ({fixed}) c{c} = 0;")
            factor = "" if forward or pairs or faces else f"scale[3*i+{c}] * "
            pieces.append(f"tile.g[{c}][t] = {factor}c{c};")
        pieces.append("""
    }
    __syncthreads();
    const int tx = threadIdx.z, ty = threadIdx.y, tz = threadIdx.x;
    const int x = x0+tx, y = y0+ty, z = z0+tz;
    const bool valid = x < EX && y < EY && z < EZ;
        """)
        if pairs:
            pieces.append(_PAIR_TERMS)
        pieces.append("""
    if (!valid) return;
    const int i = (x * NY + y) * NZ + z;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        """)
        if faces:
            # A half cell has no endpoint on its own axis. Discard those
            # components before sampling the stencil at a stored node.
            pieces.append("const int face = face_mask(x,y,z); REAL* target = nullptr;")
            if not forward:
                pieces.append("REAL s = 0;")
            pieces.append("if (!face) { target = dst + 3*i+c;")
            if not forward:
                pieces.append("s = scale[3*i+c];")
            pieces.append("}")
            for k, (c, upper, shape) in enumerate(faces):
                mask, offset = _face_slot(upper, shape, "xyz")
                pieces.append(f"else if (face == {mask} && c == {c}) {{ target = fout{k} + ({offset});")
                if not forward:
                    pieces.append(f"s = fscale{k}[{offset}];")
                pieces.append("}")
            pieces.append("else continue;")
        pieces.append("""
        auto sample = [&](int dx, int dy, int dz) -> REAL {
            int a = x+dx, b = y+dy, d = z+dz;
            const int sign = reflect_tap(a, b, d, c, MAGNETIC);
            return !sign ? (REAL)0 : sign * tile.g[c][inner(d-z0,b-y0,a-x0)];
        };
        REAL value = tile_filter(c, sample, w);
        """.replace("MAGNETIC", "true" if forward else "false"))
        if not forward:
            pieces.append("value *= s;" if faces else "value *= scale[3*i+c];")
        if pairs:
            pieces.append("value += coupled[c];")
        dt = -op.dt if forward else op.dt
        target = "*target" if faces else "dst[3*i+c]"
        pieces.append(f"{target} += (REAL)({dt:.17g}) * value;")
        if walls:
            pieces.append(f"if ({' || '.join(walls)}) {target} = 0;")
        pieces.append("}\n}")
        return "\n".join(pieces).replace("REAL", real)

    def update(self, forward):
        kernel, arrays, _ = self.launches[forward]
        with self.cp.cuda.Device(self.device), self._stream():
            kernel(self.blocks, self.block, arrays)
