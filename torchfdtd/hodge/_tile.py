"""Shared CUDA neighbourhoods for packed planes and the xyz resident grid."""

import torch


def tile_shape(dtype):
    # A radius-four scalar tile aliases the three scale tiles. Both
    # layouts fit in 48 KiB of static shared memory at either precision.
    return (16, 6, 6) if dtype == torch.float32 else (8, 4, 4)


_TILE = r"""
constexpr int TX = sizeof(REAL) == 4 ? 16 : 8, TY = sizeof(REAL) == 4 ? 6 : 4, TZ = TY;
constexpr int THREADS = TX*TY*TZ;
// A tile kernel whose registers exceed a block of THREADS on some device (FP32 transposes on sm_90)
// is compiled again with TILE_BOUNDED=1; elsewhere the macro is empty and the code unchanged.
#if TILE_BOUNDED
#define TILE_BOUNDS __launch_bounds__(THREADS)
#else
#define TILE_BOUNDS
#endif
constexpr int IX = TX+4, IY = TY+4, IZ = TZ+4, IC = IX*IY*IZ;
constexpr int OX = TX+8, OY = TY+8, OZ = TZ+8, OC = OX*OY*OZ;
struct FilterTile {
    REAL g[3][IC];
    // M consumes the outer current before K0 needs the inner scales.
    union { REAL v[OC], s[3][IC]; };
};
static_assert(sizeof(FilterTile) <= 48*1024, "Shared tile exceeds 48 KiB");
__device__ __forceinline__ int tile_lane() {
    return (threadIdx.z*TY + threadIdx.y)*TX + threadIdx.x;
}
__device__ __forceinline__ int inner(int x, int y, int z) {
    return ((z+2)*IY + y+2)*IX + x+2;
}
__device__ __forceinline__ int outer(int x, int y, int z) {
    return ((z+4)*OY + y+4)*OX + x+4;
}
__device__ __forceinline__ int periodic(int x, int n) {
    if ((unsigned)x < (unsigned)n) return x;
    x = x < 0 ? x+n : x-n;
    if ((unsigned)x < (unsigned)n) return x;
    const int r = x % n;
    return r < 0 ? r+n : r;
}

// Combine the required load barrier with an exact block-wide test.
// A signed sum would miss opposite currents, and the four halo cells
// can drive a block whose owned currents are all zero.
template<class Sample>
__device__ __forceinline__ bool load_current_tile(FilterTile& tile, const Sample& sample) {
    int live = 0;
    for (int t = tile_lane(); t < OC; t += THREADS) {
        const REAL v = sample(t%OX-4, (t/OX)%OY-4, t/(OX*OY)-4);
        tile.v[t] = v;
        live |= v != 0;
    }
    return __syncthreads_or(live);
}

// Map a physical (dx,dy,dz) reader to the polynomial in (dk,dj,di).
template<class Sample>
__device__ __forceinline__ REAL tile_filter(int c, const Sample& sample, const REAL* w) {
    const REAL center = w[0] * sample(0,0,0);
    if (center_only(w)) return center;
    auto read = [&](int dk, int dj, int di) { return sample(di,dj,dk); };
    return c == 0 ? stencil_sum<0>(center,read,w) :
           c == 1 ? stencil_sum<1>(center,read,w) : stencil_sum<2>(center,read,w);
}

// Explicit rounding preserves the split plane kernels' evaluation order
// through reconstruction. Keep the resident --fmad=false convention.
__device__ __forceinline__ float rounded_product(float a, float b) { return __fmul_rn(a,b); }
__device__ __forceinline__ double rounded_product(double a, double b) { return __dmul_rn(a,b); }
__device__ __forceinline__ float paired_product(float a, float b, float c, float d) {
    return __fmaf_rn(a,b,c*d);
}
__device__ __forceinline__ double paired_product(double a, double b, double c, double d) {
    return __fma_rn(a,b,c*d);
}

// A node's pair channels couple both incident edges. Accessors implement
// the boundary and data layout. Preserve the packed tensor summation order.
template<bool PLANE = false, class Field, class Coeff>
__device__ __forceinline__ void tile_pairs(const Field& field, const Coeff& coeff,
                                          REAL& ox, REAL& oy, REAL& oz) {
    auto pair = [](int right, REAL a, REAL b, REAL c, REAL d) {
        if (!PLANE) return a*b + c*d;
        return right ? paired_product(c,d,a,b) : paired_product(a,b,c,d);
    };
    ox = oy = oz = 0;
    #pragma unroll
    for (int u=0; u<2; ++u) {
        #pragma unroll
        for (int v=0; v<2; ++v) {
            ox += pair(u,coeff(u+2*v,u,0,0),field(1,u,-v,0),coeff(4+u+2*v,u,0,0),field(2,u,0,-v));
            oy += pair(u,coeff(v+2*u,0,u,0),field(0,-v,u,0),coeff(8+u+2*v,0,u,0),field(2,0,u,-v));
            oz += pair(0,coeff(4+v+2*u,0,0,u),field(0,-v,0,u),coeff(8+v+2*u,0,0,u),field(1,0,-v,u));
        }
    }
}
"""


_PLANE_PAIRS = r"""
__device__ __forceinline__ int wrap(int a, int n) { return a < 0 ? a + n : (a >= n ? a - n : a); }
template<class Field>
__device__ __forceinline__ void plane_pairs(
        const REAL* od, const REAL* xy, int b, int k, int j, int i,
        int P, int N, int NY, const Field& field, REAL& ox, REAL& oy, REAL& oz) {
    ox = oy = oz = 0;
    if (od) {
        auto coeff = [&](int channel, int dx, int dy, int dz) -> REAL {
            if ((unsigned)(k+dz) >= (unsigned)P) return (REAL)0;
            const long long row = (((long long)b*P+k+dz)*12+channel)*NY + wrap(j+dy,NY);
            return od[row*N + wrap(i+dx,N)];
        };
        tile_pairs<true>(field,coeff,ox,oy,oz);
    }
    if (xy) {
        auto q = [&](int channel, int dx, int dy) -> REAL {
            const long long row = (((long long)b*P+k)*4+channel)*NY + wrap(j+dy,NY);
            return xy[row*N + wrap(i+dx,N)];
        };
        ox += (REAL).25 * (q(0,0,0)*field(1,0,0,0) + q(2,0,0)*field(1,0,-1,0)
                         + q(1,1,0)*field(1,1,0,0) + q(3,1,0)*field(1,1,-1,0));
        oy += (REAL).25 * (q(0,0,0)*field(0,0,0,0) + q(1,0,0)*field(0,-1,0,0)
                         + q(2,0,1)*field(0,0,1,0) + q(3,0,1)*field(0,-1,1,0));
    }
}
"""
