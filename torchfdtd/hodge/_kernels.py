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

from ..cuda_bootstrap import prepare_cuda_kernels
import torch

_SRC = r"""
#define IDX(b,k,j,i) ((((long long)(b)*Kp + (k))*NY + (j))*N + (i))
__device__ __forceinline__ int wrap(int a, int n) { return a < 0 ? a + n : (a >= n ? a - n : a); }
__device__ __forceinline__ REAL at(const REAL* u, int b, int k, int j, int i, int Kp, int N, int NY) {
    if (k < 0 || k >= Kp) return (REAL)0;
    return u[IDX(b, k, wrap(j, NY), wrap(i, N))];
}
// Stencil accessors at a linear index (the centre plus an offset).
struct ArrA { const REAL* u;
    __device__ __forceinline__ REAL operator()(long long id) const { return u[id]; } };
struct ProdA { const REAL* u; const REAL* s;         // u = s g formed on the fly (no stored u)
    __device__ __forceinline__ REAL operator()(long long id) const { return s[id] * u[id]; } };
// Point (dk, dj, di) of a stencil centred at c0 = (k, j, i): lateral offsets ox / oy wrapped once per call, zero
// outside the planes [0, Kp) (d* compile-time constants after unrolling).
template <class A> __device__ __forceinline__ REAL spt(const A& u, long long c0, int k, int Kp, int PS, const int* oy, const int* ox,
                                                       int dk, int dj, int di) {
    if (dk != 0 && (unsigned)(k + dk) >= (unsigned)Kp) return (REAL)0;
    return u(c0 + (dk * PS + oy[dj + 2] + ox[di + 2]));
}
// 25-point stencil along axis AX (0 x, 1 y, 2 z); a, b the transverse axes. w: c, p1, p2, t1, t2, pt, tt.
template <int AX, class A> __device__ __forceinline__ REAL stencil_t(const A& u, int b, int k, int j, int i, int Kp, int N, int NY, const REAL* w) {
    // unit (dk, dj, di) of the axis p and of the transverse a = p + 1, b = p + 2 (x, y, z cyclic)
    constexpr int pk = AX == 2, pj = AX == 1, pi = AX == 0;
    constexpr int ak = AX == 1, aj = AX == 0, ai = AX == 2;
    constexpr int bk = AX == 0, bj = AX == 2, bi = AX == 1;
    const long long c0 = IDX(b, k, j, i);
    const REAL w0 = w[0];
    REAL s = w0 * u(c0);
    const REAL w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6];
    if (w1 == 0 && w2 == 0 && w3 == 0 && w4 == 0 && w5 == 0 && w6 == 0) return s;   // plain Yee
    const int PS = NY * N;
    int ox[5], oy[5];
    #pragma unroll
    for (int d = -2; d <= 2; ++d) { ox[d + 2] = wrap(i + d, N) - i; oy[d + 2] = (wrap(j + d, NY) - j) * N; }
    #define SP(dk, dj, di) spt(u, c0, k, Kp, PS, oy, ox, dk, dj, di)
    #pragma unroll
    for (int sg = -1; sg <= 1; sg += 2) {
        s += w1 * SP(sg*pk, sg*pj, sg*pi);
        s += w2 * SP(2*sg*pk, 2*sg*pj, 2*sg*pi);
        s += w3 * (SP(sg*ak, sg*aj, sg*ai) + SP(sg*bk, sg*bj, sg*bi));
        s += w4 * (SP(2*sg*ak, 2*sg*aj, 2*sg*ai) + SP(2*sg*bk, 2*sg*bj, 2*sg*bi));
        #pragma unroll
        for (int sh = -1; sh <= 1; sh += 2) {
            s += w5 * (SP(sg*pk + sh*ak, sg*pj + sh*aj, sg*pi + sh*ai) + SP(sg*pk + sh*bk, sg*pj + sh*bj, sg*pi + sh*bi));
            s += w6 * SP(sg*ak + sh*bk, sg*aj + sh*bj, sg*ai + sh*bi);
        }
    }
    #undef SP
    return s;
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
#define GRID_IDX int i = blockIdx.x * blockDim.x + threadIdx.x; int j = blockIdx.y * blockDim.y + threadIdx.y; \
    int kb = blockIdx.z * blockDim.z + threadIdx.z; int k = kb % P; int b = kb / P; if (i >= N || j >= NY || b >= B) return;

// F3: c = curl E with CPML (updates Ph).  Hx, Hy faces on half planes, Hz on node planes.
extern "C" __global__ void f3(int B, int P, int N, int NY, const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez,
        REAL* __restrict__ Phx, REAL* __restrict__ Phy, const REAL* __restrict__ bh, const REAL* __restrict__ ah, REAL* __restrict__ cx, REAL* __restrict__ cy, REAL* __restrict__ cz, const int* __restrict__ rows) {
    GRID_IDX
    int Q = P - 1;
    if (k < Q) { int Kp = Q; long long id = IDX(b,k,j,i);
      long long n1 = (((long long)b*P + k + 1)*NY + j)*N + i, n0 = (((long long)b*P + k)*NY + j)*N + i;
      REAL dey = Ey[n1] - Ey[n0], dex = Ex[n1] - Ex[n0];
      REAL px = 0, py = 0;
      if (ah[k] != 0 && rows[k] >= 0) {
        long long slot = (((long long)b*rows[Q] + rows[k])*NY + j)*N + i;
        px = bh[k] * Phx[slot] + ah[k] * dey; Phx[slot] = px; py = bh[k] * Phy[slot] + ah[k] * dex; Phy[slot] = py; }
      cx[id] = (Ez[IDX(b,k,wrap(j+1, NY),i)] - Ez[id]) - (dey + px);
      cy[id] = (dex + py) - (Ez[IDX(b,k,j,wrap(i+1,N))] - Ez[id]); }
    { int Kp = P; long long id = IDX(b,k,j,i);
      cz[id] = (Ey[IDX(b,k,j,wrap(i+1,N))] - Ey[id]) - (Ex[IDX(b,k,wrap(j+1, NY),i)] - Ex[id]); }
}

// F4: H -= dt N0 c  (also used for the adjoint c_bar = -dt N0 H_bar with sign = -1, out = c_bar).
extern "C" __global__ void f4(int B, int P, int N, int NY, REAL dt, REAL* __restrict__ Hx, REAL* __restrict__ Hy, REAL* __restrict__ Hz,
        const REAL* __restrict__ cx, const REAL* __restrict__ cy, const REAL* __restrict__ cz, const REAL* __restrict__ wn, int write_only, REAL* __restrict__ ox, REAL* __restrict__ oy, REAL* __restrict__ oz) {
    GRID_IDX
    int Q = P - 1;
    if (k < Q) { int Kp = Q; long long id = IDX(b,k,j,i);
      REAL sx = stencil(cx, b, k, j, i, Q, N, NY, 0, wn), sy = stencil(cy, b, k, j, i, Q, N, NY, 1, wn);
      if (write_only) { ox[id] = -dt * sx; oy[id] = -dt * sy; } else { Hx[id] -= dt * sx; Hy[id] -= dt * sy; } }
    { int Kp = P; long long id = IDX(b,k,j,i);
      REAL sz = stencil(cz, b, k, j, i, P, N, NY, 2, wn);
      if (write_only) oz[id] = -dt * sz; else Hz[id] -= dt * sz; }
}

// ---------------- adjoint ----------------
// A3a (faces): transpose of F3's CPML: q = Pbar_h + (-cbar_x | +cbar_y); Pbar_h <- bh q; d_ey = -cbar_x + ah q_x,
// d_ex = cbar_y + ah q_y (stored in place of cbar_x, cbar_y as dEy_bar, dEx_bar).
extern "C" __global__ void a3a(int B, int P, int N, int NY, REAL* Pbhx, REAL* Pbhy, const REAL* bh, const REAL* ah,
        REAL* cbx, REAL* cby, REAL* dbey, REAL* dbex, const int* __restrict__ rows) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, j = blockIdx.y*blockDim.y + threadIdx.y;
    int u = blockIdx.z*blockDim.z + threadIdx.z;
    int count = rows[P-1];
    if (i >= N || j >= NY || u >= B*count) return;
    int b = u/count, k = rows[P-1+1+u%count];
    long long slot = ((long long)u*NY+j)*N+i;
    int Q = P - 1;
    if (k < Q) { int Kp = Q; long long id = IDX(b,k,j,i);
      if (ah[k] == 0) return;                                    // A3b forms -cbar_x, cbar_y inline
      REAL qx = Pbhx[slot] - cbx[id], qy = Pbhy[slot] + cby[id];
      Pbhx[slot] = bh[k] * qx; Pbhy[slot] = bh[k] * qy;
      dbey[id] = -cbx[id] + ah[k] * qx; dbex[id] = cby[id] + ah[k] * qy; }
}

// A3b (edges): Ebar += C_E^T cbar (with dE bars), plus the DFT adjoint on plane km.
extern "C" __global__ void a3b(int B, int P, int N, int NY, REAL* __restrict__ Ebx, REAL* __restrict__ Eby, REAL* __restrict__ Ebz,
        const REAL* __restrict__ cbx, const REAL* __restrict__ cby, const REAL* __restrict__ cbz, const REAL* __restrict__ dbey, const REAL* __restrict__ dbex, const REAL* __restrict__ ah,
        int km, int F, const REAL* __restrict__ wdft, const REAL* __restrict__ G) {
    GRID_IDX
    int Q = P - 1;
    { int Kp = P; long long id = IDX(b,k,j,i);
      REAL sx = cbz[id] - cbz[IDX(b,k,wrap(j-1, NY),i)];
      REAL sy = cbz[IDX(b,k,j,wrap(i-1,N))] - cbz[id];
      { int Kq = Q;
        if (k - 1 >= 0) { long long m = (((long long)b*Kq + k - 1)*NY + j)*N + i; bool c = ah[k - 1] != 0;
                          sx += c ? dbex[m] : cby[m]; sy += c ? dbey[m] : -cbx[m]; }
        if (k < Q)      { long long m = (((long long)b*Kq + k)*NY + j)*N + i;     bool c = ah[k] != 0;
                          sx -= c ? dbex[m] : cby[m]; sy -= c ? dbey[m] : -cbx[m]; } }
      if (k == km) {
        for (int f = 0; f < F; ++f) {
          REAL wc = wdft[2*f], ws = wdft[2*f+1];
          long long a0 = ((((long long)b*F + f)*2 + 0)*2)*NY*N + (long long)j*N + i;
          sx += wc * G[a0] + ws * G[a0 + 2L*NY*N];
          sy += wc * G[a0 + (long long)NY*N] + ws * G[a0 + 3L*NY*N];
        }
      }
      Ebx[id] += sx; Eby[id] += sy; }
    if (k < Q) { int Kp = Q; long long id = IDX(b,k,j,i);
      Ebz[id] += (cbx[IDX(b,k,wrap(j-1, NY),i)] - cbx[id]) + (cby[id] - cby[IDX(b,k,j,wrap(i-1,N))]); }
}

// A2C (edges): F2^T with vbar = dt Ebar (Ebar zero on the PEC planes): gbar = S K0 (S vbar) + O vbar;
// dS += vbar K0(S g) + g K0(S vbar) and dXY (null for octant tensors) on planes GK0..GK1 only; K0(S g) is read
// from q when the reverse pass has it from FE2.
extern "C" __global__ void a2c(int B, int P, int N, int NY, REAL dt, const REAL* __restrict__ Ebx, const REAL* __restrict__ Eby, const REAL* __restrict__ Ebz,
        const REAL* __restrict__ Sx, const REAL* __restrict__ Sy, const REAL* __restrict__ Sz, const REAL* __restrict__ XY, const REAL* __restrict__ gx, const REAL* __restrict__ gy, const REAL* __restrict__ gz,
        const REAL* __restrict__ wk, REAL* __restrict__ gbx, REAL* __restrict__ gby, REAL* __restrict__ gbz, REAL* __restrict__ dSx, REAL* __restrict__ dSy, REAL* __restrict__ dSz, REAL* __restrict__ dXY,
        const REAL* __restrict__ qx, const REAL* __restrict__ qy, const REAL* __restrict__ qz, int GK0, int GK1) {
    GRID_IDX
    int Q = P - 1;
    bool gd = k >= GK0 && k <= GK1;
    { int Kp = P; long long id = IDX(b,k,j,i);
      #define VX(jj,ii) (dt * Ebx[IDX(b,k,wrap(jj, NY),wrap(ii,N))])
      #define VY(jj,ii) (dt * Eby[IDX(b,k,wrap(jj, NY),wrap(ii,N))])
      REAL vx = dt * Ebx[id], vy = dt * Eby[id];
      REAL kx_t = dt * stencil_a(ProdA{Ebx, Sx}, b, k, j, i, P, N, NY, 0, wk), ky_t = dt * stencil_a(ProdA{Eby, Sy}, b, k, j, i, P, N, NY, 1, wk);
      long long q0 = (((long long)b*P + k)*4)*NY*N;
      REAL ox = 0, oy = 0;
      if (XY != nullptr) {
        #define XYQ(q,jj,ii) XY[q0 + (long long)(q)*NY*N + (long long)wrap(jj, NY)*N + wrap(ii,N)]
        ox = (REAL)0.25 * (XYQ(0,j,i) * vy + XYQ(2,j,i) * VY(j-1,i) + XYQ(1,j,i+1) * VY(j,i+1) + XYQ(3,j,i+1) * VY(j-1,i+1));
        oy = (REAL)0.25 * (XYQ(0,j,i) * vx + XYQ(1,j,i) * VX(j,i-1) + XYQ(2,j+1,i) * VX(j+1,i) + XYQ(3,j+1,i) * VX(j+1,i-1));
        #undef XYQ
      }
      bool in = (k > 0 && k < P - 1);
      gbx[id] = in ? Sx[id] * kx_t + ox : (REAL)0;
      gby[id] = in ? Sy[id] * ky_t + oy : (REAL)0;
      if (gd) {
        REAL kx_u = qx != nullptr ? qx[id] : stencil_a(ProdA{gx, Sx}, b, k, j, i, P, N, NY, 0, wk);
        REAL ky_u = qy != nullptr ? qy[id] : stencil_a(ProdA{gy, Sy}, b, k, j, i, P, N, NY, 1, wk);
        dSx[id] += vx * kx_u + gx[id] * kx_t;
        dSy[id] += vy * ky_u + gy[id] * ky_t;
      }
      if (gd && dXY != nullptr) {                                 // quadrant couplings owned by node (j, i)
        int jm = wrap(j-1, NY), im = wrap(i-1,N);
        dXY[q0 + 0L*NY*N + (long long)j*N + i] += (REAL)0.25 * (vx * gy[id] + vy * gx[id]);
        dXY[q0 + 1L*NY*N + (long long)j*N + i] += (REAL)0.25 * (VX(j,im) * gy[id] + vy * gx[IDX(b,k,j,im)]);
        dXY[q0 + 2L*NY*N + (long long)j*N + i] += (REAL)0.25 * (vx * gy[IDX(b,k,jm,i)] + VY(jm,i) * gx[id]);
        dXY[q0 + 3L*NY*N + (long long)j*N + i] += (REAL)0.25 * (VX(j,im) * gy[IDX(b,k,jm,i)] + VY(jm,i) * gx[IDX(b,k,j,im)]);
      }
      #undef VX
      #undef VY
    }
    if (k < Q) { int Kp = Q; long long id = IDX(b,k,j,i);
      REAL kz_t = dt * stencil_a(ProdA{Ebz, Sz}, b, k, j, i, Q, N, NY, 2, wk);
      gbz[id] = Sz[id] * kz_t;
      if (gd) {
        REAL kz_u = qz != nullptr ? qz[id] : stencil_a(ProdA{gz, Sz}, b, k, j, i, Q, N, NY, 2, wk);
        dSz[id] += dt * Ebz[id] * kz_u + gz[id] * kz_t; } }
}

// A1a (edges): transpose of F1's CPML: q = Pbar_e + (-gbar_x | +gbar_y); Pbar_e <- be q; dHy_bar, dHx_bar.
extern "C" __global__ void a1a(int B, int P, int N, int NY, REAL* Pbex, REAL* Pbey, const REAL* be, const REAL* ae,
        const REAL* gbx, const REAL* gby, REAL* dbhy, REAL* dbhx, const int* __restrict__ rows) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, j = blockIdx.y*blockDim.y + threadIdx.y;
    int u = blockIdx.z*blockDim.z + threadIdx.z;
    int count = rows[P];
    if (i >= N || j >= NY || u >= B*count) return;
    int b = u/count, k = rows[P+1+u%count];
    long long slot = ((long long)u*NY+j)*N+i;
    { int Kp = P; long long id = IDX(b,k,j,i);
      if (k > 0 && k < P - 1 && ae[k] != 0) {                     // CPML planes only; A1b inlines the rest
        REAL qx = Pbex[slot] - gbx[id], qy = Pbey[slot] + gby[id];
        Pbex[slot] = be[k] * qx; Pbey[slot] = be[k] * qy;
        dbhy[id] = -gbx[id] + ae[k] * qx; dbhx[id] = gby[id] + ae[k] * qy; } }
}

// A1b (faces): Hbar += C_H^T gbar.
extern "C" __global__ void a1b(int B, int P, int N, int NY, REAL* __restrict__ Hbx, REAL* __restrict__ Hby, REAL* __restrict__ Hbz,
        const REAL* __restrict__ gbx, const REAL* __restrict__ gby, const REAL* __restrict__ gbz, const REAL* __restrict__ dbhy, const REAL* __restrict__ dbhx, const REAL* __restrict__ ae) {
    GRID_IDX
    int Q = P - 1;
    #define DBX(m, n) ((m) <= 0 || (m) >= P - 1 ? (REAL)0 : (ae[m] != 0 ? dbhx[n] : gby[n]))
    #define DBY(m, n) ((m) <= 0 || (m) >= P - 1 ? (REAL)0 : (ae[m] != 0 ? dbhy[n] : -gbx[n]))
    if (k < Q) { int Kp = Q; long long id = IDX(b,k,j,i);
      long long n0 = (((long long)b*P + k)*NY + j)*N + i, n1 = (((long long)b*P + k + 1)*NY + j)*N + i;
      Hbx[id] += (DBX(k, n0) - DBX(k + 1, n1)) + (gbz[IDX(b,k,wrap(j+1, NY),i)] - gbz[id]);
      Hby[id] += (DBY(k, n0) - DBY(k + 1, n1)) + (gbz[id] - gbz[IDX(b,k,j,wrap(i+1,N))]); }
    #undef DBX
    #undef DBY
    { int Kp = P; long long id = IDX(b,k,j,i);
      Hbz[id] += (gbx[id] - gbx[IDX(b,k,wrap(j+1, NY),i)]) + (gby[IDX(b,k,j,wrap(i+1,N))] - gby[id]); }
}

// ---------------- full 3D (octant) couplings ----------------
// OD (B, P, 12, N, N): pair couplings of node (k, j, i), each the octant sum 1/8 sum over the third bit:
// [0..3] xy  Ex(k, j, i-bx) - Ey(k, j-by, i),  index bx + 2 by
// [4..7] xz  Ex(k, j, i-bx) - Ez(half k-bz, j, i), index bx + 2 bz
// [8..11] yz Ey(k, j-by, i) - Ez(half k-bz, j, i), index by + 2 bz
#define ODI(kk,c,jj,ii) OD[(((long long)b*P + (kk))*12 + (c))*(long long)NY*N + (long long)wrap(jj, NY)*N + wrap(ii,N)]
#define PN(a,kk,jj,ii) a[(((long long)b*P + (kk))*NY + wrap(jj, NY))*N + wrap(ii,N)]
#define QN(a,kk,jj,ii) a[(((long long)b*(P-1) + (kk))*NY + wrap(jj, NY))*N + wrap(ii,N)]
__device__ __forceinline__ REAL qat(const REAL* a, int b, int kk, int jj, int ii, int P, int N, int NY) {
    return (kk >= 0 && kk < P - 1) ? QN(a, kk, jj, ii) : (REAL)0;
}
// Offsets of the octant-coupling neighbours of node (k, j, i): node-plane centre cP, half-plane centre cQ, OD channel
// 0 centre cO, plane stride PS, lateral offsets of i -/+ 1 (xm, xp) and j -/+ 1 (ym, yp), wrapped.
struct O3Idx { long long cP, cQ, cO; int PS, xm, xp, ym, yp; };
__device__ __forceinline__ O3Idx o3idx(int b, int k, int j, int i, int P, int N, int NY) {
    O3Idx o; o.PS = NY * N;
    o.cP = (((long long)b*P + k)*NY + j)*N + i; o.cQ = (((long long)b*(P-1) + k)*NY + j)*N + i;
    o.cO = (((long long)b*P + k)*12)*(long long)o.PS + (long long)j*N + i;
    o.xm = wrap(i - 1, N) - i; o.xp = wrap(i + 1, N) - i; o.ym = (wrap(j - 1, NY) - j) * N; o.yp = (wrap(j + 1, NY) - j) * N;
    return o;
}
// O g = off-diagonal octant couplings at the three edges owned by (k, j, i).
__device__ __forceinline__ void apply_o3(const REAL* OD, const REAL* gx, const REAL* gy, const REAL* gz, int b, int k, int j, int i,
                         int P, int N, int NY, REAL* ox, REAL* oy, REAL* oz) {
    const O3Idx o = o3idx(b, k, j, i, P, N, NY);
    #define OD_(dk, c, d) OD[o.cO + ((long long)(dk) * 12 + (c)) * o.PS + (d)]
    #define GZ_(dk, d) ((unsigned)(k + (dk)) < (unsigned)(P - 1) ? gz[o.cQ + (dk) * o.PS + (d)] : (REAL)0)
    REAL sx = 0, sy = 0, sz = 0;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int du = u ? o.xp : 0, dv = v ? o.ym : 0, eu = u ? o.yp : 0, ev = v ? o.xm : 0;
            // Ex(k, j, i) as the x edge of node (k, j, i+bx), bx = u; partner bit v (by or bz)
            sx += OD_(0, u + 2*v, du) * gy[o.cP + dv + du] + OD_(0, 4 + u + 2*v, du) * GZ_(-v, du);
            // Ey(k, j, i) as the y edge of node (k, j+by, i), by = u; partner bits bx = v (xy), bz = v (yz)
            sy += OD_(0, v + 2*u, eu) * gx[o.cP + eu + ev] + OD_(0, 8 + u + 2*v, eu) * GZ_(-v, eu);
            // Ez(half k, j, i) as the z edge of node (k+bz, j, i), bz = u; partner bits bx = v (xz), by = v (yz)
            if (k < P - 1) {
              sz += OD_(u, 4 + v + 2*u, 0) * gx[o.cP + u * o.PS + ev] + OD_(u, 8 + v + 2*u, 0) * gy[o.cP + u * o.PS + dv]; }
        }
    }
    #undef OD_
    #undef GZ_
    *ox = sx; *oy = sy; *oz = sz;
}

// O3A: gbar += O vbar (after A2c), and dOD of node (k, j, i) += v_a g_b + v_b g_a over its 12 edge pairs;
// vbar = sv times the input (the barred E, sv = dt).
extern "C" __global__ void o3a(int B, int P, int N, int NY, const REAL* __restrict__ OD, const REAL* __restrict__ vx, const REAL* __restrict__ vy, const REAL* __restrict__ vz,
        const REAL* __restrict__ gx, const REAL* __restrict__ gy, const REAL* __restrict__ gz, REAL* __restrict__ gbx, REAL* __restrict__ gby, REAL* __restrict__ gbz, REAL* __restrict__ dOD, REAL sv, int K0, int NK) {
    GRID_IDX_R
    REAL ox, oy, oz;
    apply_o3(OD, vx, vy, vz, b, k, j, i, P, N, NY, &ox, &oy, &oz);
    if (k > 0 && k < P - 1) { PN(gbx,k,j,i) += sv * ox; PN(gby,k,j,i) += sv * oy; }
    if (k < P - 1) QN(gbz,k,j,i) += sv * oz;
    REAL vxe[2], gxe[2], vye[2], gye[2], vze[2], gze[2];
    const O3Idx o = o3idx(b, k, j, i, P, N, NY);
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dx = t ? o.xm : 0, dy = t ? o.ym : 0;
        const bool zin = (unsigned)(k - t) < (unsigned)(P - 1);
        vxe[t] = vx[o.cP + dx]; gxe[t] = gx[o.cP + dx];
        vye[t] = vy[o.cP + dy]; gye[t] = gy[o.cP + dy];
        vze[t] = zin ? vz[o.cQ - t * o.PS] : (REAL)0; gze[t] = zin ? gz[o.cQ - t * o.PS] : (REAL)0;
    }
    long long d0 = (((long long)b*P + k)*12)*(long long)NY*N + (long long)j*N + i, NN = (long long)NY*N;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            dOD[d0 + (u + 2*v) * NN]     += sv * (vxe[u] * gye[v] + vye[v] * gxe[u]);
            dOD[d0 + (4 + u + 2*v) * NN] += sv * (vxe[u] * gze[v] + vze[v] * gxe[u]);
            dOD[d0 + (8 + u + 2*v) * NN] += sv * (vye[u] * gze[v] + vze[v] * gye[u]);
        }
    }
}
#undef ODI
#undef PN
#undef QN

// ---------------- Lorentz poles on the edges (explicit leapfrog ADE) ----------------
// Packed pole states (B, NQ, planes, N, N); coef[2q] = S_q, coef[2q+1] = w0_q^2 (grid units); W = per-edge weights.
#define PQ(a,q,kk,Kp) a[((((long long)b*NQ + (q))*(Kp) + (kk))*NY + j)*N + i]

// ADEF: P += dt J; J += dt (S W e - w0^2 P) (after F2).  sign = -1: exact inverse (J -= ..., P -= dt J).
extern "C" __global__ void adef(int B, int P, int N, int NY, int NQ, REAL dt, const REAL* coef, int inverse,
        const REAL* Ex, const REAL* Ey, const REAL* Ez, const REAL* Wx, const REAL* Wy, const REAL* Wz,
        REAL* Px, REAL* Jx, REAL* Py, REAL* Jy, REAL* Pz, REAL* Jz, REAL* JSx, REAL* JSy, REAL* JSz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    for (int c = 0; c < 3; ++c) {
        if (c == 2 && k >= Q) break;
        int Kp = (c == 2) ? Q : P;
        long long id = (((long long)b*Kp + k)*NY + j)*N + i;
        const REAL* E = (c == 0) ? Ex : (c == 1) ? Ey : Ez;
        const REAL* W = (c == 0) ? Wx : (c == 1) ? Wy : Wz;
        REAL* Pp = (c == 0) ? Px : (c == 1) ? Py : Pz;
        REAL* Jp = (c == 0) ? Jx : (c == 1) ? Jy : Jz;
        REAL* JS = (c == 0) ? JSx : (c == 1) ? JSy : JSz;
        REAL e = E[id], w = W[id], js = 0;
        for (int q = 0; q < NQ; ++q) {
            REAL S = coef[2*q], w2 = coef[2*q+1];
            REAL pq = PQ(Pp,q,k,Kp), jq = PQ(Jp,q,k,Kp);
            if (!inverse) { REAL p1 = pq + dt * jq; PQ(Pp,q,k,Kp) = p1; jq = jq + dt * (S * w * e - w2 * p1); PQ(Jp,q,k,Kp) = jq; }
            else { jq = jq - dt * (S * w * e - w2 * pq); PQ(Jp,q,k,Kp) = jq; PQ(Pp,q,k,Kp) = pq - dt * jq; }
            js += jq;
        }
        JS[id] = js;
    }
}

// ADEA: transpose of ADEF given the forward e of that step: Ebar += dt S W Jbar; dW += dt S Jbar e;
// Pbar -= dt w0^2 Jbar; Jbar += dt Pbar.
extern "C" __global__ void adea(int B, int P, int N, int NY, int NQ, REAL dt, const REAL* coef,
        const REAL* Ex, const REAL* Ey, const REAL* Ez, const REAL* Wx, const REAL* Wy, const REAL* Wz,
        REAL* Ebx, REAL* Eby, REAL* Ebz, REAL* Pbx, REAL* Jbx, REAL* Pby, REAL* Jby, REAL* Pbz, REAL* Jbz,
        REAL* dWx, REAL* dWy, REAL* dWz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    for (int c = 0; c < 3; ++c) {
        if (c == 2 && k >= Q) break;
        int Kp = (c == 2) ? Q : P;
        long long id = (((long long)b*Kp + k)*NY + j)*N + i;
        const REAL* E = (c == 0) ? Ex : (c == 1) ? Ey : Ez;
        const REAL* W = (c == 0) ? Wx : (c == 1) ? Wy : Wz;
        REAL* Eb = (c == 0) ? Ebx : (c == 1) ? Eby : Ebz;
        REAL* Pb = (c == 0) ? Pbx : (c == 1) ? Pby : Pbz;
        REAL* Jb = (c == 0) ? Jbx : (c == 1) ? Jby : Jbz;
        REAL* dW = (c == 0) ? dWx : (c == 1) ? dWy : dWz;
        REAL e = E[id], w = W[id], eb = 0, dw = 0;
        for (int q = 0; q < NQ; ++q) {
            REAL S = coef[2*q], w2 = coef[2*q+1];
            REAL jb = PQ(Jb,q,k,Kp);
            eb += dt * S * w * jb;
            dw += dt * S * jb * e;
            REAL pb = PQ(Pb,q,k,Kp) - dt * w2 * jb;
            PQ(Pb,q,k,Kp) = pb;
            PQ(Jb,q,k,Kp) = jb + dt * pb;
        }
        Eb[id] += eb; dW[id] += dw;
    }
}

// ADEAM: ADEA with the coupling M: the forward drive M e is formed on the fly and t = dt sum_q S_q W Jbar_q is
// written (not accumulated) for Ebar += M t (MST).
extern "C" __global__ void adeam(int B, int P, int N, int NY, int NQ, REAL dt, const REAL* __restrict__ coef, const REAL* __restrict__ wm,
        const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez, const REAL* __restrict__ Wx, const REAL* __restrict__ Wy, const REAL* __restrict__ Wz,
        REAL* __restrict__ tx, REAL* __restrict__ ty, REAL* __restrict__ tz, REAL* __restrict__ Pbx, REAL* __restrict__ Jbx, REAL* __restrict__ Pby, REAL* __restrict__ Jby, REAL* __restrict__ Pbz, REAL* __restrict__ Jbz,
        REAL* __restrict__ dWx, REAL* __restrict__ dWy, REAL* __restrict__ dWz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    #define PQ2(a,q,kk,Kp) a[((((long long)b*NQ + (q))*(Kp) + (kk))*NY + j)*N + i]
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (c == 2 && k >= Q) break;
        int Kp = (c == 2) ? Q : P;
        long long id = (((long long)b*Kp + k)*NY + j)*N + i;
        const REAL* E = (c == 0) ? Ex : (c == 1) ? Ey : Ez;
        const REAL* W = (c == 0) ? Wx : (c == 1) ? Wy : Wz;
        REAL* t = (c == 0) ? tx : (c == 1) ? ty : tz;
        REAL* Pb = (c == 0) ? Pbx : (c == 1) ? Pby : Pbz;
        REAL* Jb = (c == 0) ? Jbx : (c == 1) ? Jby : Jbz;
        REAL* dW = (c == 0) ? dWx : (c == 1) ? dWy : dWz;
        REAL w = W[id], eb = 0, dw = 0;
        REAL e = stencil(E, b, k, j, i, Kp, N, NY, c, wm);
        for (int q = 0; q < NQ; ++q) {
            REAL S = coef[2*q], w2 = coef[2*q+1];
            REAL jb = PQ2(Jb,q,k,Kp);
            eb += dt * S * w * jb;
            dw += dt * S * jb * e;
            REAL pb = PQ2(Pb,q,k,Kp) - dt * w2 * jb;
            PQ2(Pb,q,k,Kp) = pb;
            PQ2(Jb,q,k,Kp) = jb + dt * pb;
        }
        t[id] = eb; dW[id] += dw;
    }
    #undef PQ2
}

// JSUBA: transpose of JSUB: Jbar_q -= gbar (after A2b / O3A).
extern "C" __global__ void jsuba(int B, int P, int N, int NY, int NQ, const REAL* gbx, const REAL* gby, const REAL* gbz,
        REAL* Jbx, REAL* Jby, REAL* Jbz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    { long long id = (((long long)b*P + k)*NY + j)*N + i;                  // every plane: with M, the masked gbar spreads
      for (int q = 0; q < NQ; ++q) { PQ(Jbx,q,k,P) -= gbx[id]; PQ(Jby,q,k,P) -= gby[id]; } }
    if (k < Q) { long long id = (((long long)b*Q + k)*NY + j)*N + i;
      for (int q = 0; q < NQ; ++q) PQ(Jbz,q,k,Q) -= gbz[id]; }
}
#undef PQ

// MST: out (=|+=) stencil_M(in) per component (pole coupling M; acc = 1 accumulates).
extern "C" __global__ void mst(int B, int P, int N, int NY, const REAL* __restrict__ ix, const REAL* __restrict__ iy, const REAL* __restrict__ iz, const REAL* __restrict__ wm,
        int acc, REAL* __restrict__ ox, REAL* __restrict__ oy, REAL* __restrict__ oz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    { long long id = (((long long)b*P + k)*NY + j)*N + i;
      REAL sx = stencil(ix, b, k, j, i, P, N, NY, 0, wm), sy = stencil(iy, b, k, j, i, P, N, NY, 1, wm);
      if (acc) { ox[id] += sx; oy[id] += sy; } else { ox[id] = sx; oy[id] = sy; } }
    if (k < Q) { long long id = (((long long)b*Q + k)*NY + j)*N + i;
      REAL sz = stencil(iz, b, k, j, i, Q, N, NY, 2, wm);
      if (acc) oz[id] += sz; else oz[id] = sz; }
}

// ADEFM: the pole update of ADEF driven by M e computed in place (inverse = 1: exact inverse).
extern "C" __global__ void adefm(int B, int P, int N, int NY, int NQ, REAL dt, const REAL* __restrict__ coef, int inverse, const REAL* __restrict__ wm,
        const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez, const REAL* __restrict__ Wx, const REAL* __restrict__ Wy, const REAL* __restrict__ Wz,
        REAL* __restrict__ Px, REAL* __restrict__ Jx, REAL* __restrict__ Py, REAL* __restrict__ Jy, REAL* __restrict__ Pz, REAL* __restrict__ Jz, REAL* __restrict__ JSx, REAL* __restrict__ JSy, REAL* __restrict__ JSz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    #define PQ2(a,q,kk,Kp) a[((((long long)b*NQ + (q))*(Kp) + (kk))*NY + j)*N + i]
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (c == 2 && k >= Q) break;
        int Kp = (c == 2) ? Q : P;
        long long id = (((long long)b*Kp + k)*NY + j)*N + i;
        const REAL* E = (c == 0) ? Ex : (c == 1) ? Ey : Ez;
        const REAL* W = (c == 0) ? Wx : (c == 1) ? Wy : Wz;
        REAL* Pp = (c == 0) ? Px : (c == 1) ? Py : Pz;
        REAL* Jp = (c == 0) ? Jx : (c == 1) ? Jy : Jz;
        REAL w = W[id];
        if (w == 0) continue;                                       // no pole on this edge: P, J stay zero
        REAL e = stencil(E, b, k, j, i, Kp, N, NY, c, wm), js = 0;
        for (int q = 0; q < NQ; ++q) {
            REAL S = coef[2*q], w2 = coef[2*q+1];
            REAL pq = PQ2(Pp,q,k,Kp), jq = PQ2(Jp,q,k,Kp);
            if (!inverse) { REAL p1 = pq + dt * jq; PQ2(Pp,q,k,Kp) = p1; jq = jq + dt * (S * w * e - w2 * p1); PQ2(Jp,q,k,Kp) = jq; }
            else { jq = jq - dt * (S * w * e - w2 * pq); PQ2(Jp,q,k,Kp) = jq; PQ2(Pp,q,k,Kp) = pq - dt * jq; }
            js += jq;
        }
        ((c == 0) ? JSx : (c == 1) ? JSy : JSz)[id] = js;
    }
    #undef PQ2
}

// JSUBAM: transpose of GSUBM's subtraction: Jbar_q -= M gbar (every plane).
extern "C" __global__ void jsubam(int B, int P, int N, int NY, int NQ, const REAL* __restrict__ gbx, const REAL* __restrict__ gby, const REAL* __restrict__ gbz, const REAL* __restrict__ wm,
        REAL* __restrict__ Jbx, REAL* __restrict__ Jby, REAL* __restrict__ Jbz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    #define PQ2(a,q,kk,Kp) a[((((long long)b*NQ + (q))*(Kp) + (kk))*NY + j)*N + i]
    { REAL sx = stencil(gbx, b, k, j, i, P, N, NY, 0, wm), sy = stencil(gby, b, k, j, i, P, N, NY, 1, wm);
      for (int q = 0; q < NQ; ++q) { PQ2(Jbx,q,k,P) -= sx; PQ2(Jby,q,k,P) -= sy; } }
    if (k < Q) { REAL sz = stencil(gbz, b, k, j, i, Q, N, NY, 2, wm);
      for (int q = 0; q < NQ; ++q) PQ2(Jbz,q,k,Q) -= sz; }
    #undef PQ2
}

// ---------------- fused forward step (two kernels for the E half step) ----------------
// FE1: g = curl H with CPML (auxiliaries touched on CPML planes only), minus [M] JS on the pole planes K0..K1,
// JS = sum_q J_q (null: no poles; wm = null: no M).
extern "C" __global__ void fe1(int B, int P, int N, int NY, const REAL* __restrict__ Hx, const REAL* __restrict__ Hy, const REAL* __restrict__ Hz,
        REAL* __restrict__ Pex, REAL* __restrict__ Pey, const REAL* __restrict__ be, const REAL* __restrict__ ae, REAL* __restrict__ gx, REAL* __restrict__ gy, REAL* __restrict__ gz,
        const REAL* __restrict__ JSx, const REAL* __restrict__ JSy, const REAL* __restrict__ JSz, const REAL* __restrict__ wm, int K0, int K1, const int* __restrict__ rows) {
    GRID_IDX
    int Q = P - 1;
    bool pq = JSx != nullptr && k >= K0 && k <= K1;
    { int Kp = P; long long id = IDX(b,k,j,i);
      REAL vx = 0, vy = 0;
      if (k > 0 && k < P - 1) {
        int Kq = Q;
        REAL hy1 = Hy[(((long long)b*Kq + k)*NY + j)*N + i], hy0 = Hy[(((long long)b*Kq + k - 1)*NY + j)*N + i];
        REAL hx1 = Hx[(((long long)b*Kq + k)*NY + j)*N + i], hx0 = Hx[(((long long)b*Kq + k - 1)*NY + j)*N + i];
        REAL dhy = hy1 - hy0, dhx = hx1 - hx0;
        REAL px = 0, py = 0;
        if (ae[k] != 0 && rows[k] >= 0) {
        long long slot = (((long long)b*rows[P] + rows[k])*NY + j)*N + i;
        px = be[k] * Pex[slot] + ae[k] * dhy; Pex[slot] = px; py = be[k] * Pey[slot] + ae[k] * dhx; Pey[slot] = py; }
        REAL hz = Hz[id];
        vx = (hz - Hz[IDX(b,k,wrap(j-1, NY),i)]) - (dhy + px);
        vy = (dhx + py) - (hz - Hz[IDX(b,k,j,wrap(i-1,N))]);
        if (pq) {
          if (wm != nullptr) { vx -= stencil(JSx, b, k, j, i, P, N, NY, 0, wm); vy -= stencil(JSy, b, k, j, i, P, N, NY, 1, wm); }
          else { vx -= JSx[id]; vy -= JSy[id]; } }
      }
      gx[id] = vx; gy[id] = vy; }
    if (k < Q) { int Kp = Q; long long id = IDX(b,k,j,i);
      REAL v = (Hy[id] - Hy[IDX(b,k,j,wrap(i-1,N))]) - (Hx[id] - Hx[IDX(b,k,wrap(j-1, NY),i)]);
      if (pq) v -= (wm != nullptr) ? stencil(JSz, b, k, j, i, Q, N, NY, 2, wm) : JSz[id];
      gz[id] = v; }
}

// FE2: E += dt (S K0 (S g) + O g), with O the quadrant couplings XY (extruded layers) or the octant couplings OD on
// planes K0..K1 (3D); either may be null. Source on plane ks; DFT on plane km. With q != null also q = K0 (S g).
extern "C" __global__ void fe2(int B, int P, int N, int NY, REAL dt, REAL* __restrict__ Ex, REAL* __restrict__ Ey, REAL* __restrict__ Ez,
        const REAL* __restrict__ Sx, const REAL* __restrict__ Sy, const REAL* __restrict__ Sz, const REAL* __restrict__ XY, const REAL* __restrict__ OD,
        const REAL* __restrict__ gx, const REAL* __restrict__ gy, const REAL* __restrict__ gz, const REAL* __restrict__ wk, int ks, int pol, REAL src,
        int km, int F, const REAL* __restrict__ wdft, REAL* __restrict__ acc, int K0, int K1, REAL* __restrict__ qx, REAL* __restrict__ qy, REAL* __restrict__ qz) {
    GRID_IDX
    int Q = P - 1;
    bool o3 = OD != nullptr && k >= K0 && k <= K1;
    REAL o3x = 0, o3y = 0, o3z = 0;
    if (o3) apply_o3(OD, gx, gy, gz, b, k, j, i, P, N, NY, &o3x, &o3y, &o3z);
    { int Kp = P; long long id = IDX(b,k,j,i);
      if (k > 0 && k < P - 1) {
        REAL ox = o3x, oy = o3y;
        if (XY != nullptr) {
          long long q0 = (((long long)b*P + k)*4)*NY*N;
          #define XYQ(q,jj,ii) XY[q0 + (long long)(q)*NY*N + (long long)wrap(jj, NY)*N + wrap(ii,N)]
          ox += (REAL)0.25 * (XYQ(0,j,i) * gy[id] + XYQ(2,j,i) * gy[IDX(b,k,wrap(j-1, NY),i)]
                   + XYQ(1,j,i+1) * gy[IDX(b,k,j,wrap(i+1,N))] + XYQ(3,j,i+1) * gy[IDX(b,k,wrap(j-1, NY),wrap(i+1,N))]);
          oy += (REAL)0.25 * (XYQ(0,j,i) * gx[id] + XYQ(1,j,i) * gx[IDX(b,k,j,wrap(i-1,N))]
                   + XYQ(2,j+1,i) * gx[IDX(b,k,wrap(j+1, NY),i)] + XYQ(3,j+1,i) * gx[IDX(b,k,wrap(j+1, NY),wrap(i-1,N))]);
          #undef XYQ
        }
        REAL kx = stencil_a(ProdA{gx, Sx}, b, k, j, i, P, N, NY, 0, wk), ky = stencil_a(ProdA{gy, Sy}, b, k, j, i, P, N, NY, 1, wk);
        if (qx != nullptr) { qx[id] = kx; qy[id] = ky; }
        REAL ex = Ex[id] + dt * (Sx[id] * kx + ox);
        REAL ey = Ey[id] + dt * (Sy[id] * ky + oy);
        if (k == ks) { if (pol == 0) ex += src; else ey += src; }
        Ex[id] = ex; Ey[id] = ey;
        if (k == km) {
          for (int f = 0; f < F; ++f) {
            REAL wc = wdft[2*f], ws = wdft[2*f+1];
            long long a0 = ((((long long)b*F + f)*2 + 0)*2)*NY*N + (long long)j*N + i;     // acc (B, F, re/im, comp, N, N)
            acc[a0] += wc * ex; acc[a0 + (long long)NY*N] += wc * ey;
            acc[a0 + 2L*NY*N] += ws * ex; acc[a0 + 3L*NY*N] += ws * ey;
          }
        }
      } else { Ex[id] = 0; Ey[id] = 0; } }
    if (k < Q) { int Kp = Q; long long id = IDX(b,k,j,i);
      REAL st = stencil_a(ProdA{gz, Sz}, b, k, j, i, Q, N, NY, 2, wk);
      if (qz != nullptr) qz[id] = st;
      if (o3) Ez[id] += dt * (Sz[id] * st + o3z); else Ez[id] += dt * Sz[id] * st; }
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
// ---------------- mirror ghosts of a symmetry-reduced (quarter) domain ----------------
// MFILL: ghost columns (axis 0) or rows (axis 1) of up to three arrays from their mirror images about the node planes
// GH and GH + Nq of that axis. kind bits per array: 1 half planes in z, 2 half-staggered along the axis, 4 odd parity.
// Node-staggered values at l mirror to 2 GH - l / 2 (GH + Nq) - l (odd: zero on the planes); half-staggered ones at l
// to 2 GH - 1 - l / 2 (GH + Nq) - 1 - l. Slots: 0..GH-1 low side, GH..2GH low on-plane / high side, see below.
extern "C" __global__ void mfill(int B, int P, int N, int NY, int GH, int Nq, int axis, int k0, int k1, int k2,
        REAL* a0, REAL* a1, REAL* a2) {
    int o = blockIdx.x * blockDim.x + threadIdx.x, slot = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z, c = z % 3, bp = z / 3, k = bp % P, b = bp / P;
    int NO = axis == 0 ? NY : N;
    if (o >= NO || slot >= 2 * GH + 3 || b >= B) return;
    REAL* a = c == 0 ? a0 : (c == 1 ? a1 : a2);
    int kind = c == 0 ? k0 : (c == 1 ? k1 : k2);
    if (a == nullptr) return;
    int Kp = (kind & 1) ? P - 1 : P;
    if (k >= Kp) return;
    bool half = (kind & 2) != 0;
    REAL p = (kind & 4) ? (REAL)-1 : (REAL)1;
    int dst = -1, src = -1;
    if (slot < GH) {                                         // low side ghosts l = GH - 1 - slot
        int kk = slot + 1;
        dst = GH - kk; src = half ? GH + kk - 1 : GH + kk;
    } else if (slot < 2 * GH + 1) {                          // high side ghosts
        int kk = slot - GH + 1;                              // 1..GH+1
        if (half) { dst = GH + Nq - 1 + kk; src = GH + Nq - kk; }
        else if (kk <= GH) { dst = GH + Nq + kk; src = GH + Nq - kk; }
    } else if (!half && (kind & 4)) {                        // odd node values vanish on the mirror planes
        dst = slot == 2 * GH + 1 ? GH : GH + Nq;
    }
    if (dst < 0) return;
    long long base = ((long long)b * Kp + k) * NY * (long long)N;
    long long id = axis == 0 ? base + (long long)o * N + dst : base + (long long)dst * N + o;
    if (src < 0) { a[id] = 0; return; }
    long long is = axis == 0 ? base + (long long)o * N + src : base + (long long)src * N + o;
    a[id] = p * a[is];
}
"""

_KERNELS = (
    "f3",
    "f4",
    "a3a",
    "a3b",
    "a2c",
    "a1a",
    "a1b",
    "o3a",
    "adef",
    "adea",
    "adeam",
    "jsuba",
    "mst",
    "adefm",
    "jsubam",
    "fe1",
    "fe2",
    "hgat",
    "hsct",
    "zout",
    "mfill",
)
_MOD = {}
_RESTRICTED = ("o3a", "adef", "adea", "adeam", "jsuba", "mst", "adefm", "jsubam")
# Register caps per kernel (float; the stencil kernels are latency-bound and gain from more resident warps), by
# compute capability major: sweeps of 32..56 on the H200 (9) and the RTX PRO 6000 Blackwell (default); kernels not
# listed are compiled without a cap.
_REGCAP = {
    9: {"fe2": 48, "f4": 40, "o3a": 40, "fe1": 32, "adefm": 32, "adeam": 32, "jsubam": 32, "mst": 32},
    None: {"fe2": 48, "f4": 40, "fe1": 40, "jsubam": 40, "a3b": 40},
}


def _module(dtype, cap=None):
    cp = prepare_cuda_kernels()
    key = (torch.cuda.current_device(), str(dtype), cap)
    if key not in _MOD:
        real = "double" if dtype == torch.float64 else "float"
        opts = ("--std=c++14",) + (
            () if cap is None or dtype == torch.float64 else (f"--maxrregcount={cap}",)
        )
        _MOD[key] = cp.RawModule(code=_SRC.replace("REAL", real), options=opts)
    return _MOD[key]
