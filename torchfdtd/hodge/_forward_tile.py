"""Plane updates with either shared tiles or one reusable device workspace."""

_FORWARD_TILE = r"""
// A z block belongs to one batch, even when P is not a multiple of TZ.
struct ForwardOrigin {
    int x, y, z, b;
    __device__ __forceinline__ ForwardOrigin(int P) {
        const int depth = (P + TZ - 1) / TZ;
        x = blockIdx.x * TX;
        y = blockIdx.y * TY;
        z = (blockIdx.z % depth) * TZ;
        b = blockIdx.z / depth;
    }
};

// A local diagonal update only needs the curl at its own site. Use
// the same incidence and CPML code with one shared index per lane.
struct CurlRange {
    int begin, end;
    __device__ __forceinline__ CurlRange(bool local) {
        begin = local ? inner(threadIdx.x, threadIdx.y, threadIdx.z) : tile_lane();
        end = local ? begin + 1 : IC;
    }
};

// The tangential field has P planes when reading E and P-1 when reading H.
// The opposite staggering holds for the normal component. Neighbour blocks
// recompute overlapping curls from the same old CPML state. Only a core
// cell writes the new state, and uses the unwrapped coordinates for ownership.
template<bool electric>
__device__ __forceinline__ void curl_at(
        int b, int k, int j, int i, bool owner, int P, int N, int NY,
        const REAL* X, const REAL* Y, const REAL* Z,
        const REAL* px0, const REAL* py0, REAL* px1, REAL* py1,
        const REAL* decay, const REAL* coupling, const int* rows,
        REAL& u, REAL& v, REAL& w) {
    const int Q = P - 1, tangent = electric ? Q : P, normal = electric ? P : Q;
    const int step = electric ? -1 : 1;
    const int plane = NY*N;
    const int di = wrap(i + step, N) - i, dj = (wrap(j + step, NY) - j)*N;
    const long long a = ((long long)b*tangent + k)*plane + j*N + i;
    if (k < Q && (!electric || OPEN_CPML || k > 0)) {
        const long long c = ((long long)b*normal + k)*plane + j*N + i;
        REAL dx = 0, dy = 0;
        if (electric ? k > 0 : (!OPEN_CPML || k != Q-1)) {
            dx = electric ? X[a] - X[a-plane] : X[a+plane] - X[a];
            dy = electric ? Y[a] - Y[a-plane] : Y[a+plane] - Y[a];
        }
        REAL px = 0, py = 0;
        if (px0 && coupling[k] != 0 && rows[k] >= 0) {
            const long long slot = ((long long)b*rows[normal] + rows[k])*plane + j*N + i;
            px = decay[k] * px0[slot] + coupling[k] * dy;
            py = decay[k] * py0[slot] + coupling[k] * dx;
            if (owner) {
                px1[slot] = px;
                py1[slot] = py;
            }
        }
        u = (electric ? Z[c] - Z[c+dj] : Z[c+dj] - Z[c]) - (dy + px);
        v = (dx + py) - (electric ? Z[c] - Z[c+di] : Z[c+di] - Z[c]);
    }
    if (k < tangent) {
        w = electric ? (Y[a] - Y[a+di]) - (X[a] - X[a+dj])
                     : (Y[a+di] - Y[a]) - (X[a+dj] - X[a]);
    }
}

template<bool electric>
__device__ __forceinline__ void forward_curl(
        const CurlRange& range, const ForwardOrigin& base, int P, int N, int NY,
        const REAL* X, const REAL* Y, const REAL* Z,
        const REAL* px0, const REAL* py0, REAL* px1, REAL* py1,
        const REAL* decay, const REAL* coupling, const int* rows,
        REAL g[3][IC]) {
    for (int t = range.begin; t < range.end; t += THREADS) {
        const int x = t % IX - 2, y = (t / IX) % IY - 2, z = t / (IX*IY) - 2;
        const int k = base.z + z;
        REAL u = 0, v = 0, w = 0;
        if ((unsigned)k < (unsigned)P) {
            const int i = periodic(base.x + x, N), j = periodic(base.y + y, NY);
            const bool owner = (unsigned)x < TX && (unsigned)y < TY && (unsigned)z < TZ &&
                               base.x+x < N && base.y+y < NY;
            curl_at<electric>(base.b,k,j,i,owner,P,N,NY,X,Y,Z,px0,py0,px1,py1,
                              decay,coupling,rows,u,v,w);
        }
        g[0][t] = u;
        g[1][t] = v;
        g[2][t] = w;
    }
}

// M needs another two samples around every curl point. Reuse the outer
// tile for each current component. For M=I there is no outer-tile traffic.
template<int C>
__device__ __forceinline__ void subtract_tile_current(
        FilterTile& tile, const ForwardOrigin& base, int P, int N, int NY,
        const REAL* js, const REAL* wm, int K0, int K1) {
    const int depth = C == 2 ? P - 1 : P;
    const bool filtered = wm && !center_only(wm);
    if (filtered) {
        auto current_at = [&](int x, int y, int z) -> REAL {
            const int k = base.z + z;
            if ((unsigned)k >= (unsigned)depth) return (REAL)0;
            const int i = periodic(base.x + x, N), j = periodic(base.y + y, NY);
            return js[(((long long)base.b*depth + k)*NY + j)*N + i];
        };
        if (!load_current_tile(tile, current_at)) return;
    }
    for (int t = tile_lane(); t < IC; t += THREADS) {
        const int x = t % IX - 2, y = (t / IX) % IY - 2, z = t / (IX*IY) - 2;
        const int k = base.z + z;
        if (k < K0 || k > K1 || k >= P-1 || (C != 2 && !OPEN_CPML && k == 0)) continue;
        if (filtered) {
            auto sample = [&](int dx, int dy, int dz) { return tile.v[outer(x+dx, y+dy, z+dz)]; };
            tile.g[C][t] -= tile_filter(C, sample, wm);
        } else {
            const int i = periodic(base.x + x, N), j = periodic(base.y + y, NY);
            const REAL value = js[(((long long)base.b*depth + k)*NY + j)*N + i];
            tile.g[C][t] -= wm ? wm[0]*value : value;
        }
    }
    if (filtered) __syncthreads();
}

__device__ __forceinline__ REAL filter_curl(
        const REAL g[3][IC], int c, const REAL* weights) {
    const int x = threadIdx.x, y = threadIdx.y, z = threadIdx.z;
    auto sample = [&](int dx, int dy, int dz) { return g[c][inner(x+dx, y+dy, z+dz)]; };
    return weights ? tile_filter(c, sample, weights) : sample(0, 0, 0);
}

// The split electric kernel formed S*g at each tap. Rounding *every*
// product before adding transverse neighbours changes the reverse sweep
// on weak pole gradients. Keep the two factors until the paired addition.
// The stencil unrolls both the component and the offsets at compile time.
struct ScaledTap {
    enum Order { separate, left, right };
    REAL scale, curl;
    Order order;

    __device__ __forceinline__ operator REAL() const { return scale * curl; }
    __device__ __forceinline__ REAL operator+(const ScaledTap& other) const {
        if (order == left) return paired_product(scale, curl, other.scale, other.curl);
        if (order == right) return paired_product(other.scale, other.curl, scale, curl);
        return rounded_product(scale, curl) + rounded_product(other.scale, other.curl);
    }
};

__device__ __forceinline__ REAL electric_filter(const FilterTile& tile, int c, const REAL* w) {
    const int x = threadIdx.x, y = threadIdx.y, z = threadIdx.z;
    auto sample = [&](int dx, int dy, int dz) {
        const int i = inner(x+dx, y+dy, z+dz);
        // In the original FE2, the y component contracts the right tap.
        // The z component contracts the left within a transverse plane.
        // For double Ex the first negative transverse pair also contracts.
        ScaledTap::Order order = ScaledTap::separate;
        if (c == 1) order = ScaledTap::right;
        if ((c == 2 && dz == 0) ||
                (c == 0 && sizeof(REAL) == 8 && dx == 0 && dy == -1 && dz == 0))
            order = ScaledTap::left;
        return ScaledTap{tile.s[c][i], tile.g[c][i], order};
    };
    return tile_filter(c, sample, w);
}

// One material, source and DFT sequence for both storage layouts.
template<class Filter>
__device__ __forceinline__ void apply_electric(
        int b, int k, int j, int i, int P, int N, int NY, REAL dt,
        REAL* Ex, REAL* Ey, REAL* Ez, const REAL* Sx, const REAL* Sy, const REAL* Sz,
        const Filter& filter, REAL ox, REAL oy, REAL oz, bool o3,
        int ks, int pol, REAL src, int km, int F, const REAL* wdft, REAL* acc,
        REAL* qx, REAL* qy, REAL* qz) {
    const int plane = NY*N, Q = P-1;
    const long long a = ((long long)b*P + k)*plane + j*N + i;
    if ((OPEN_CPML || k > 0) && k < Q) {
        const REAL kx = filter(0), ky = filter(1);
        if (qx) { qx[a] = kx; qy[a] = ky; }
        REAL ex = Ex[a] + dt * (Sx[a] * kx + ox);
        REAL ey = Ey[a] + dt * (Sy[a] * ky + oy);
        if (k == ks) { if (pol == 0) ex += src; else ey += src; }
        Ex[a] = ex;
        Ey[a] = ey;
        if (k == km) {
            for (int f = 0; f < F; ++f) {
                const REAL wc = wdft[2*f], ws = wdft[2*f+1];
                const long long d = ((long long)b*F + f)*4*plane + j*N + i;
                acc[d] += wc * ex;
                acc[d + plane] += wc * ey;
                acc[d + 2LL*plane] += ws * ex;
                acc[d + 3LL*plane] += ws * ey;
            }
        }
    } else {
        Ex[a] = Ey[a] = 0;
        if (qx) qx[a] = qy[a] = 0;
    }
    if (k < Q) {
        const long long h = a - (long long)b*plane;
        const REAL kz = filter(2);
        if (qz) qz[h] = kz;
        if (o3) Ez[h] += dt * (Sz[h] * kz + oz);
        else Ez[h] += dt * Sz[h] * kz;
    }
}

extern "C" __global__ void TILE_BOUNDS tile_e(
        int B, int P, int N, int NY, REAL dt,
        REAL* __restrict__ Ex, REAL* __restrict__ Ey, REAL* __restrict__ Ez,
        const REAL* __restrict__ Hx, const REAL* __restrict__ Hy, const REAL* __restrict__ Hz,
        const REAL* __restrict__ Pex, const REAL* __restrict__ Pey,
        REAL* __restrict__ outPex, REAL* __restrict__ outPey,
        const REAL* __restrict__ be, const REAL* __restrict__ ae, const int* __restrict__ rows,
        const REAL* __restrict__ Sx, const REAL* __restrict__ Sy, const REAL* __restrict__ Sz,
        const REAL* __restrict__ XY, const REAL* __restrict__ OD, const REAL* __restrict__ wk,
        const REAL* __restrict__ JSx, const REAL* __restrict__ JSy, const REAL* __restrict__ JSz,
        const REAL* __restrict__ wm, int K0, int K1, int ks, int pol, REAL src, int km, int F,
        const REAL* __restrict__ wdft, REAL* __restrict__ acc,
        REAL* __restrict__ gx, REAL* __restrict__ gy, REAL* __restrict__ gz,
        REAL* __restrict__ qx, REAL* __restrict__ qy, REAL* __restrict__ qz) {
    __shared__ FilterTile tile;
    const ForwardOrigin base(P);
    const CurlRange range(!JSx && !XY && !OD && center_only(wk));
    forward_curl<true>(range, base, P, N, NY, Hx, Hy, Hz, Pex, Pey, outPex, outPey, be, ae, rows, tile.g);
    if (JSx && base.z - 2 <= K1 && base.z + TZ + 1 >= K0) {
        subtract_tile_current<0>(tile, base, P, N, NY, JSx, wm, K0, K1);
        subtract_tile_current<1>(tile, base, P, N, NY, JSy, wm, K0, K1);
        subtract_tile_current<2>(tile, base, P, N, NY, JSz, wm, K0, K1);
    }

    const int x = threadIdx.x, y = threadIdx.y, z = threadIdx.z;
    const int b = base.b, i = base.x+x, j = base.y+y, k = base.z+z, Q = P-1;
    const bool valid = i < N && j < NY && k < P;
    const bool o3 = OD && k >= K0 && k <= K1;
    REAL ox = 0, oy = 0, oz = 0;
    // O reads unscaled g across lanes before the material filter.
    if (XY || (OD && base.z <= K1 && base.z + TZ > K0)) {
        __syncthreads();
        if (valid && (XY || o3)) {
            auto field = [&](int c, int dx, int dy, int dz) {
                return tile.g[c][inner(x+dx, y+dy, z+dz)];
            };
            plane_pairs(o3 ? OD : nullptr, XY, b, k, j, i, P, N, NY, field, ox, oy, oz);
        }
    }

    // This loop has the same lane-to-site assignment as forward_curl and
    // subtract_tile_current. Only replay needs a global copy of unscaled g.
    const int plane = NY*N;
    for (int t = range.begin; t < range.end; t += THREADS) {
        const int lx = t % IX - 2, ly = (t / IX) % IY - 2, lz = t / (IX*IY) - 2;
        const int kk = base.z + lz;
        if ((unsigned)kk >= (unsigned)P) {
            tile.s[0][t] = tile.s[1][t] = tile.s[2][t] = 0;
            continue;
        }
        const int ii = periodic(base.x + lx, N), jj = periodic(base.y + ly, NY);
        const long long a = ((long long)b*P + kk)*plane + jj*N + ii;
        const long long h = a - (long long)b*plane;
        if (gx && (unsigned)lx < TX && (unsigned)ly < TY && (unsigned)lz < TZ &&
                base.x+lx < N && base.y+ly < NY) {
            gx[a] = tile.g[0][t];
            gy[a] = tile.g[1][t];
            if (kk < Q) gz[h] = tile.g[2][t];
        }
        tile.s[0][t] = Sx[a];
        tile.s[1][t] = Sy[a];
        tile.s[2][t] = kk < Q ? Sz[h] : (REAL)0;
    }
    __syncthreads();
    if (!valid) return;
    auto filter = [&](int c) { return electric_filter(tile, c, wk); };
    apply_electric(b,k,j,i,P,N,NY,dt,Ex,Ey,Ez,Sx,Sy,Sz,filter,ox,oy,oz,o3,
                   ks,pol,src,km,F,wdft,acc,qx,qy,qz);
}

template<class Filter>
__device__ __forceinline__ void apply_magnetic(
        int b, int k, int j, int i, int P, int N, int NY, REAL dt,
        REAL* Hx, REAL* Hy, REAL* Hz, const Filter& filter) {
    const int plane = NY*N;
    const long long a = ((long long)b*P + k)*plane + j*N + i;
    if (k < P-1) {
        const long long h = a - (long long)b*plane;
        // Match the separate x/z products and contracted y update of F4.
        Hx[h] -= rounded_product(dt, filter(0));
        Hy[h] -= dt * filter(1);
    }
    Hz[a] -= rounded_product(dt, filter(2));
}

extern "C" __global__ void TILE_BOUNDS tile_h(
        int B, int P, int N, int NY, REAL dt,
        REAL* __restrict__ Hx, REAL* __restrict__ Hy, REAL* __restrict__ Hz,
        const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez,
        const REAL* __restrict__ Phx, const REAL* __restrict__ Phy,
        REAL* __restrict__ outPhx, REAL* __restrict__ outPhy,
        const REAL* __restrict__ bh, const REAL* __restrict__ ah,
        const int* __restrict__ rows, const REAL* __restrict__ wn) {
    __shared__ REAL g[3][IC];
    const ForwardOrigin base(P);
    const CurlRange range(!wn || center_only(wn));
    forward_curl<false>(range, base, P, N, NY, Ex, Ey, Ez, Phx, Phy, outPhx, outPhy, bh, ah, rows, g);
    __syncthreads();
    const int i = base.x + threadIdx.x, j = base.y + threadIdx.y, k = base.z + threadIdx.z;
    if (i >= N || j >= NY || k >= P) return;
    auto filter = [&](int c) { return filter_curl(g,c,wn); };
    apply_magnetic(base.b,k,j,i,P,N,NY,dt,Hx,Hy,Hz,filter);
}

// The staged plan visits each derivative once. Both half steps reuse the
// same allocation through their native node and half-plane views.
#define PLANE_SITE \
    const int i = blockIdx.x*blockDim.x+threadIdx.x, j = blockIdx.y*blockDim.y+threadIdx.y; \
    const int z = blockIdx.z*blockDim.z+threadIdx.z, k = z%P, b = z/P; \
    if (i >= N || j >= NY || b >= B) return

template<bool electric>
__device__ __forceinline__ void stage_curl(
        int B, int P, int N, int NY, const REAL* X, const REAL* Y, const REAL* Z,
        const REAL* px, const REAL* py, REAL* out_x, REAL* out_y,
        const REAL* decay, const REAL* coupling, const int* rows,
        REAL* gx, REAL* gy, REAL* gz, const REAL* Jx, const REAL* Jy, const REAL* Jz,
        const REAL* wm, int K0, int K1) {
    PLANE_SITE;
    REAL x = 0, y = 0, zc = 0;
    curl_at<electric>(b,k,j,i,true,P,N,NY,X,Y,Z,px,py,out_x,out_y,decay,coupling,rows,x,y,zc);
    const int Q = P-1;
    const long long a = (((long long)b*P+k)*NY+j)*N+i, h = a-(long long)b*NY*N;
    if (electric && Jx && k >= K0 && k <= K1 && k < Q) {
        if (OPEN_CPML || k > 0) {
            x -= wm ? stencil_t<0>(ArrA{Jx},b,k,j,i,P,N,NY,wm) : Jx[a];
            y -= wm ? stencil_t<1>(ArrA{Jy},b,k,j,i,P,N,NY,wm) : Jy[a];
        }
        zc -= wm ? stencil_t<2>(ArrA{Jz},b,k,j,i,Q,N,NY,wm) : Jz[h];
    }
    if (electric || k < Q) {
        gx[electric ? a : h] = x;
        gy[electric ? a : h] = y;
    }
    if (!electric || k < Q) gz[electric ? h : a] = zc;
}

extern "C" __global__ void stage_e(
        int B, int P, int N, int NY, const REAL* Hx, const REAL* Hy, const REAL* Hz,
        const REAL* Pex, const REAL* Pey, REAL* outPex, REAL* outPey,
        const REAL* be, const REAL* ae, const int* rows, REAL* gx, REAL* gy, REAL* gz,
        const REAL* JSx, const REAL* JSy, const REAL* JSz, const REAL* wm, int K0, int K1) {
    stage_curl<true>(B,P,N,NY,Hx,Hy,Hz,Pex,Pey,outPex,outPey,be,ae,rows,gx,gy,gz,
                     JSx,JSy,JSz,wm,K0,K1);
}

extern "C" __global__ void stage_h(
        int B, int P, int N, int NY, const REAL* Ex, const REAL* Ey, const REAL* Ez,
        const REAL* Phx, const REAL* Phy, REAL* outPhx, REAL* outPhy,
        const REAL* bh, const REAL* ah, const int* rows, REAL* cx, REAL* cy, REAL* cz) {
    stage_curl<false>(B,P,N,NY,Ex,Ey,Ez,Phx,Phy,outPhx,outPhy,bh,ah,rows,cx,cy,cz,
                      nullptr,nullptr,nullptr,nullptr,0,0);
}

extern "C" __global__ void update_e(
        int B, int P, int N, int NY, REAL dt,
        REAL* __restrict__ Ex, REAL* __restrict__ Ey, REAL* __restrict__ Ez,
        const REAL* __restrict__ Sx, const REAL* __restrict__ Sy, const REAL* __restrict__ Sz,
        const REAL* XY, const REAL* OD, const REAL* wk,
        const REAL* __restrict__ gx, const REAL* __restrict__ gy, const REAL* __restrict__ gz,
        int K0, int K1, int ks, int pol, REAL src, int km, int F,
        const REAL* wdft, REAL* acc, REAL* qx, REAL* qy, REAL* qz) {
    PLANE_SITE;
    const bool o3 = OD && k >= K0 && k <= K1;
    REAL ox = 0, oy = 0, oz = 0;
    if (o3 || XY) {
        auto field = [&](int c, int dx, int dy, int dz) -> REAL {
            const int Kp = c == 2 ? P-1 : P;
            if ((unsigned)(k+dz) >= (unsigned)Kp) return (REAL)0;
            const long long id = IDX(b,k+dz,wrap(j+dy,NY),wrap(i+dx,N));
            return (c == 0 ? gx : c == 1 ? gy : gz)[id];
        };
        plane_pairs(o3 ? OD : nullptr,XY,b,k,j,i,P,N,NY,field,ox,oy,oz);
    }
    auto filter = [&](int c) {
        ProdA u{c == 0 ? gx : c == 1 ? gy : gz, c == 0 ? Sx : c == 1 ? Sy : Sz, c == 0};
        return stencil_a(u,b,k,j,i,c == 2 ? P-1 : P,N,NY,c,wk);
    };
    apply_electric(b,k,j,i,P,N,NY,dt,Ex,Ey,Ez,Sx,Sy,Sz,filter,ox,oy,oz,o3,
                   ks,pol,src,km,F,wdft,acc,qx,qy,qz);
}

extern "C" __global__ void update_h(
        int B, int P, int N, int NY, REAL dt, REAL* Hx, REAL* Hy, REAL* Hz,
        const REAL* cx, const REAL* cy, const REAL* cz, const REAL* wn) {
    PLANE_SITE;
    auto filter = [&](int c) {
        const REAL* curl = c == 0 ? cx : c == 1 ? cy : cz;
        const int Kp = c == 2 ? P : P-1;
        return wn ? stencil(curl,b,k,j,i,Kp,N,NY,c,wn) : curl[IDX(b,k,j,i)];
    };
    apply_magnetic(b,k,j,i,P,N,NY,dt,Hx,Hy,Hz,filter);
}
#undef PLANE_SITE
"""
