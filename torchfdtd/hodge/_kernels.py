"""Fused Hodge CUDA kernels adapted from SPLG-FDTD (6a75cfc).

MIT License

Copyright (c) 2026 Hyoseok Park

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from functools import cache, partial
import sys
import tempfile

from ..cuda_bootstrap import prepare_cuda_kernels
from ..cuda_material import _WEIGHTED_ADE, _WEIGHTED_TRANSPOSE
from ._tile import _TILE, _PLANE_PAIRS
from ._forward_tile import _FORWARD_TILE
from ._backward_tile import _BACKWARD_TILE
import torch

# The tensor and resident CUDA layouts differ in strides and boundary conditions.
# Both use this unrolled polynomial with their own neighbour accessor.
_STENCIL_SUM = r"""
__device__ __forceinline__ bool center_only(const REAL* w) {
    return w[1] == 0 && w[2] == 0 && w[3] == 0 && w[4] == 0 && w[5] == 0 && w[6] == 0;
}
template <int AX, class Read> __device__ __forceinline__ REAL stencil_sum(REAL s, const Read& read, const REAL* w) {
    // unit (dk, dj, di) of the axis p and of the transverse a = p + 1, b = p + 2 (x, y, z cyclic)
    constexpr int pk = AX == 2, pj = AX == 1, pi = AX == 0;
    constexpr int ak = AX == 1, aj = AX == 0, ai = AX == 2;
    constexpr int bk = AX == 0, bj = AX == 2, bi = AX == 1;
    const REAL w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6];
    #pragma unroll
    for (int sg = -1; sg <= 1; sg += 2) {
        s += w1 * read(sg*pk, sg*pj, sg*pi);
        s += w2 * read(2*sg*pk, 2*sg*pj, 2*sg*pi);
        s += w3 * (read(sg*ak, sg*aj, sg*ai) + read(sg*bk, sg*bj, sg*bi));
        s += w4 * (read(2*sg*ak, 2*sg*aj, 2*sg*ai) + read(2*sg*bk, 2*sg*bj, 2*sg*bi));
        #pragma unroll
        for (int sh = -1; sh <= 1; sh += 2) {
            s += w5 * (read(sg*pk + sh*ak, sg*pj + sh*aj, sg*pi + sh*ai) + read(sg*pk + sh*bk, sg*pj + sh*bj, sg*pi + sh*bi));
            s += w6 * read(sg*ak + sh*bk, sg*aj + sh*bj, sg*ai + sh*bi);
        }
    }
    return s;
}
"""

_SRC = _STENCIL_SUM + _TILE + _PLANE_PAIRS + _WEIGHTED_ADE + _WEIGHTED_TRANSPOSE + r"""
#define IDX(b,k,j,i) ((((long long)(b)*Kp + (k))*NY + (j))*N + (i))
// Stencil accessors at a linear index (the centre plus an offset).
struct ArrA { const REAL* u;
    __device__ __forceinline__ REAL operator()(long long id) const { return u[id]; } };
struct ProdA {
    const REAL* u;
    const REAL* s;
    bool separate;
    __device__ __forceinline__ REAL operator()(long long id) const {
        return separate ? rounded_product(s[id],u[id]) : s[id]*u[id];
    }
};
// Point (dk, dj, di) of a stencil centred at c0 = (k, j, i): lateral offsets ox / oy wrapped once per call, zero
// outside the planes [0, Kp) (d* compile-time constants after unrolling).
template <class A> __device__ __forceinline__ REAL spt(const A& u, long long c0, int k, int Kp, int PS, const int* oy, const int* ox,
                                                       int dk, int dj, int di) {
    if (dk != 0 && (unsigned)(k + dk) >= (unsigned)Kp) return (REAL)0;
    return u(c0 + (dk * PS + oy[dj + 2] + ox[di + 2]));
}
// 25-point stencil along axis AX (0 x, 1 y, 2 z); a, b the transverse axes. w: c, p1, p2, t1, t2, pt, tt.
template <int AX, class A> __device__ __forceinline__ REAL stencil_t(const A& u, int b, int k, int j, int i, int Kp, int N, int NY, const REAL* w) {
    const long long c0 = IDX(b, k, j, i);
    // Keep the tensor kernel's original evaluation order for the paper fit.
    // A local filter needs neither the offsets nor the neighbouring reads.
    const REAL center = w[0] * u(c0);
    if (center_only(w)) return center;
    const int PS = NY * N;
    int ox[5], oy[5];
    #pragma unroll
    for (int d = -2; d <= 2; ++d) { ox[d + 2] = wrap(i + d, N) - i; oy[d + 2] = (wrap(j + d, NY) - j) * N; }
    auto read = [&](int dk, int dj, int di) { return spt(u, c0, k, Kp, PS, oy, ox, dk, dj, di); };
    return stencil_sum<AX>(center, read, w);
}
template <class A> __device__ __forceinline__ REAL stencil_a(const A& u, int b, int k, int j, int i, int Kp, int N, int NY, int p, const REAL* w) {
    return p == 0 ? stencil_t<0>(u, b, k, j, i, Kp, N, NY, w) : p == 1 ? stencil_t<1>(u, b, k, j, i, Kp, N, NY, w)
                                                                       : stencil_t<2>(u, b, k, j, i, Kp, N, NY, w);
}
__device__ __forceinline__ REAL stencil(const REAL* u, int b, int k, int j, int i, int Kp, int N, int NY, int p, const REAL* w) {
    return stencil_a(ArrA{u}, b, k, j, i, Kp, N, NY, p, w);
}
#define GRID_IDX_R int i = blockIdx.x * blockDim.x + threadIdx.x; int j = blockIdx.y * blockDim.y + threadIdx.y; \
    int kb = blockIdx.z * blockDim.z + threadIdx.z; int k = K0 + kb % NK; int b = kb / NK; if (i >= N || j >= NY || b >= B || k >= P) return;

// Packed node and half-edge addresses for the reciprocal pair gradient.
struct O3Idx { long long cP, cQ, cO; int PS, xm, ym; };
__device__ __forceinline__ O3Idx o3idx(int b, int k, int j, int i, int P, int N, int NY) {
    O3Idx o; o.PS = NY * N;
    o.cP = (((long long)b*P + k)*NY + j)*N + i; o.cQ = (((long long)b*(P-1) + k)*NY + j)*N + i;
    o.cO = (((long long)b*P + k)*12)*(long long)o.PS + (long long)j*N + i;
    o.xm = wrap(i - 1, N) - i; o.ym = (wrap(j - 1, NY) - j) * N;
    return o;
}
// Weighted poles use one field bank (B,Kp,NY,N) and pole banks (B,NQ,Kp,NY,N).
struct PoleEdge { long long id, base, stride; };
__device__ __forceinline__ PoleEdge pole_edge(int b, int k, int j, int i, int Kp, int N, int NY, int NQ) {
    const long long id = IDX(b,k,j,i), stride = (long long)Kp*NY*N;
    return PoleEdge{id, id + (long long)b*(NQ-1)*stride, stride};
}

// Drive by E or M E after the source. Inverse uses the same drive at the same time level.
extern "C" __global__ void adef(int B, int P, int N, int NY, int NQ, REAL dt,
        const REAL* __restrict__ coef, int inverse, const REAL* __restrict__ wm,
        const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez,
        const REAL* __restrict__ Wx, const REAL* __restrict__ Wy, const REAL* __restrict__ Wz,
        REAL* __restrict__ Px, REAL* __restrict__ Jx, REAL* __restrict__ Py, REAL* __restrict__ Jy,
        REAL* __restrict__ Pz, REAL* __restrict__ Jz, REAL* __restrict__ JSx, REAL* __restrict__ JSy,
        REAL* __restrict__ JSz, int K0, int NK) {
    GRID_IDX_R
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int Kp = c == 2 ? P - 1 : P;
        if (k >= Kp) break;
        const PoleEdge edge = pole_edge(b, k, j, i, Kp, N, NY, NQ);
        const REAL w = (c == 0 ? Wx : c == 1 ? Wy : Wz)[edge.id];
        if (wm && w == 0) continue;  // zero-initialized poles never see a drive here
        const REAL* E = c == 0 ? Ex : c == 1 ? Ey : Ez;
        const REAL e = wm ? stencil(E, b, k, j, i, Kp, N, NY, c, wm) : E[edge.id];
        REAL* p = c == 0 ? Px : c == 1 ? Py : Pz;
        REAL* current = c == 0 ? Jx : c == 1 ? Jy : Jz;
        REAL* sum = c == 0 ? JSx : c == 1 ? JSy : JSz;
        sum[edge.id] = ade_advance_edge(p + edge.base, current + edge.base, edge.stride,
                                         NQ, coef, dt, w, e, inverse, false);
    }
}

// With M, store the drive cotangent for halo exchange before applying M^T.
// A zero forward weight can still have a nonzero derivative.
extern "C" __global__ void adea(int B, int P, int N, int NY, int NQ, REAL dt,
        const REAL* __restrict__ coef, const REAL* __restrict__ wm,
        const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez,
        const REAL* __restrict__ Wx, const REAL* __restrict__ Wy, const REAL* __restrict__ Wz,
        REAL* __restrict__ tx, REAL* __restrict__ ty, REAL* __restrict__ tz,
        REAL* __restrict__ Pbx, REAL* __restrict__ Jbx, REAL* __restrict__ Pby, REAL* __restrict__ Jby,
        REAL* __restrict__ Pbz, REAL* __restrict__ Jbz, REAL* __restrict__ dWx, REAL* __restrict__ dWy,
        REAL* __restrict__ dWz, int K0, int NK) {
    GRID_IDX_R
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int Kp = c == 2 ? P - 1 : P;
        if (k >= Kp) break;
        const PoleEdge edge = pole_edge(b, k, j, i, Kp, N, NY, NQ);
        const REAL* E = c == 0 ? Ex : c == 1 ? Ey : Ez;
        const REAL e = wm ? stencil(E, b, k, j, i, Kp, N, NY, c, wm) : E[edge.id];
        const REAL w = (c == 0 ? Wx : c == 1 ? Wy : Wz)[edge.id];
        REAL* pb = c == 0 ? Pbx : c == 1 ? Pby : Pbz;
        REAL* jb = c == 0 ? Jbx : c == 1 ? Jby : Jbz;
        REAL* dw = c == 0 ? dWx : c == 1 ? dWy : dWz;
        REAL* t = c == 0 ? tx : c == 1 ? ty : tz;
        const REAL eb = ade_transpose_edge(pb + edge.base, jb + edge.base, edge.stride,
                                           NQ, coef, dt, w, e, dw[edge.id]);
        if (wm) t[edge.id] = eb;
        else t[edge.id] += eb;
    }
}

// Standalone products needed by the pole drive transpose and lossless
// spectral screen. Normal propagation and both field transposes use tiles.
extern "C" __global__ void mst(int B, int P, int N, int NY,
        const REAL* ix, const REAL* iy, const REAL* iz, const REAL* w,
        int acc, int magnetic, REAL* ox, REAL* oy, REAL* oz, int K0, int NK) {
    GRID_IDX_R
    #pragma unroll
    for (int c=0; c<3; ++c) {
        const int Kp = P - (magnetic ? c != 2 : c == 2);
        if (k >= Kp) continue;
        const REAL* v = c == 0 ? ix : c == 1 ? iy : iz;
        REAL* out = c == 0 ? ox : c == 1 ? oy : oz;
        const long long id = IDX(b,k,j,i);
        const REAL value = stencil(v,b,k,j,i,Kp,N,NY,c,w);
        if (acc) out[id] += value;
        else out[id] = value;
    }
}

// ---------------- interface record of the reverse reconstruction ----------------
// Record planes h = 0..2 HALO-1: node / half plane a-HALO+h (h < HALO) or b+1+h-HALO. HGAT copies three fields
// (half: bit c of hmask) to dst (3, B, 2 HALO, N, N); HSCT copies back.
__device__ __forceinline__ int hplane(int h, int a, int b, int HL) { return h < HL ? a - HL + h : b + 1 + h - HL; }
extern "C" __global__ void hgat(int B, int P, int N, int NY, int a, int b2, int HL, int hmask,
        const REAL* f0, const REAL* f1, const REAL* f2, REAL* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z, h = z % (2 * HL), bc = z / (2 * HL), bb = bc % B, c = bc / B;
    if (i >= N || j >= NY || c >= 3) return;
    const REAL* f = c == 0 ? f0 : (c == 1 ? f1 : f2);
    int Kp = (hmask >> c) & 1 ? P - 1 : P, p = hplane(h, a, b2, HL);
    dst[((((long long)c * B + bb) * 2 * HL + h) * NY + j) * N + i] = f[(((long long)bb * Kp + p) * NY + j) * N + i];
}
extern "C" __global__ void hsct(int B, int P, int N, int NY, int a, int b2, int HL, int hmask,
        REAL* f0, REAL* f1, REAL* f2, const REAL* src) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z, h = z % (2 * HL), bc = z / (2 * HL), bb = bc % B, c = bc / B;
    if (i >= N || j >= NY || c >= 3) return;
    REAL* f = c == 0 ? f0 : (c == 1 ? f1 : f2);
    int Kp = (hmask >> c) & 1 ? P - 1 : P, p = hplane(h, a, b2, HL);
    f[(((long long)bb * Kp + p) * NY + j) * N + i] = src[((((long long)c * B + bb) * 2 * HL + h) * NY + j) * N + i];
}
// ZOUT: zero the planes outside [lo, hi] of up to six arrays (half-plane arrays: bit m of hmask); the grid runs
// over the outside planes only.
extern "C" __global__ void zout(int B, int P, int N, int NY, int lo, int hi, int hmask,
        REAL* a0, REAL* a1, REAL* a2, REAL* a3, REAL* a4, REAL* a5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    int nout = lo + (P - 1 - hi), z = blockIdx.z * blockDim.z + threadIdx.z, kk = z % nout, bb = z / nout;
    if (i >= N || j >= NY || bb >= B) return;
    int p = kk < lo ? kk : hi + 1 + (kk - lo);
    REAL* arr[6] = {a0, a1, a2, a3, a4, a5};
    for (int m = 0; m < 6; ++m) {
        if (arr[m] == nullptr) continue;
        int Kp = (hmask >> m) & 1 ? P - 1 : P;
        if (p < Kp) arr[m][(((long long)bb * Kp + p) * NY + j) * N + i] = 0;
    }
}
"""

_SRC += _FORWARD_TILE + _BACKWARD_TILE
_TILED_KERNELS = ("tile_e", "tile_h", "tile_e_transpose", "tile_h_transpose")
_RESTRICTED = ("adef", "adea", "mst", "plane_pairs_transpose", "plane_current_transpose")
_KERNELS = _TILED_KERNELS + _RESTRICTED + ("plane_metric", "plane_curl_transpose", "plane_filter_transpose",
                                             "plane_magnetic_transpose", "hgat", "hsct", "zout")


class _MemoryModule:
    """Compile the header-free kernels without a temporary source filename."""

    def __init__(self, code, options):
        from cupy.cuda import compiler, function
        # Match CuPy RawModule's floating-point options and architecture selection.
        image, _ = compiler.compile_using_nvrtc(code, options=options + ("-ftz=true",), cache_in_memory=True)
        self.module = function.Module()
        self.module.load(image)

    def get_function(self, name):
        from cupy_backends.cuda.api import driver
        kernel = self.module.get_function(name)
        # Low-level CuPy functions launch directly but lack the attributes used by _fits and benchmarks.
        launch = partial(kernel)
        launch.attributes = {
            key: driver.funcGetAttribute(getattr(driver, "CU_FUNC_ATTRIBUTE_" + key.upper()), kernel.ptr)
            for key in ("max_threads_per_block", "num_regs", "local_size_bytes", "shared_size_bytes")
        }
        return launch


def _raw_module(source, dtype, options=("--std=c++14",)):
    # NVRTC can misread a non-ASCII temporary path on Windows, even for ASCII kernel text.
    memory = sys.platform == "win32" and not tempfile.gettempdir().isascii()
    return _compile_module(source, dtype, options, torch.cuda.current_device(), memory)


@cache
def _compile_module(source, dtype, options, device, memory):
    """Loaded modules belong to the CUDA device that compiled them."""
    cp = prepare_cuda_kernels()
    code = source.replace("REAL", "double" if dtype == torch.float64 else "float")
    return _MemoryModule(code, options) if memory else cp.RawModule(code=code, options=options)


def _module(dtype, *, open_cpml=False, cap=None, bounded=False):
    opts = ("--std=c++14", f"-DOPEN_CPML={int(open_cpml)}")
    if cap is not None:
        opts += (f"--maxrregcount={cap}",)
    if bounded:
        opts += ("-DTILE_BOUNDED=1",)
    return _raw_module(_SRC, dtype, opts)
