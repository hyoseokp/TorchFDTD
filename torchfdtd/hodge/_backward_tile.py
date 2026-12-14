# Adapted from SPLG-FDTD at 6a75cfc, MIT. See _kernels.py for the notice.
"""Block-local transposes of the two staggered Maxwell half steps."""

_BACKWARD_TILE = r"""
// H^T needs cbar on the negative face of the tile. E^T needs gbar on
// the positive face, or two cells on both sides for the M transpose.
// Reuse the outer tile one component at a time, retaining all three
// filtered components in the inner tile for the incidence transpose.
template<int LO, int HI, bool ELECTRIC>
__device__ __forceinline__ void transpose_filter(
        FilterTile& tile, int b, int x0, int y0, int z0, int P, int N, int NY,
        REAL dt, const REAL* ax, const REAL* ay, const REAL* az,
        const REAL* sx, const REAL* sy, const REAL* sz, const REAL* w) {
    constexpr int X = TX+LO+HI, Y = TY+LO+HI, Z = TZ+LO+HI;
    const int lane = tile_lane();
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int Kp = P - (ELECTRIC ? c == 2 : c != 2);
        const REAL* field = c == 0 ? ax : c == 1 ? ay : az;
        const REAL* scale = c == 0 ? sx : c == 1 ? sy : sz;
        #pragma unroll 1
        for (int t = lane; t < (X+4)*(Y+4)*(Z+4); t += THREADS) {
            const int x = t%(X+4)-LO-2, y = t/(X+4)%(Y+4)-LO-2, z = t/((X+4)*(Y+4))-LO-2;
            const int k = z0+z;
            REAL v = 0;
            if ((unsigned)k < (unsigned)Kp) {
                const long long id = IDX(b,k,periodic(y0+y,NY),periodic(x0+x,N));
                v = ELECTRIC ? scale[id] * field[id] : field[id];
            }
            tile.v[outer(x,y,z)] = v;
        }
        __syncthreads();
        #pragma unroll 1
        for (int t = lane; t < X*Y*Z; t += THREADS) {
            const int x = t%X-LO, y = t/X%Y-LO, z = t/(X*Y)-LO;
            auto sample = [&](int dx, int dy, int dz) {
                return tile.v[outer(x+dx,y+dy,z+dz)];
            };
            tile.g[c][inner(x,y,z)] = (unsigned)(z0+z) < (unsigned)Kp
                ? dt * tile_filter(c,sample,w) : (REAL)0;
        }
        __syncthreads();
    }
}

// A derivative is used at two adjacent z planes. Both read the old packed
// row, and only the owning thread writes its successor. No halo writes.
__device__ __forceinline__ void transpose_cpml(
        REAL x, REAL y, int k, int count, int b, int ps, int ij, bool owner,
        const REAL* px, const REAL* py, REAL* nx, REAL* ny,
        const REAL* decay, const REAL* coupling, const int* rows,
        REAL& dx, REAL& dy) {
    dx = y;
    dy = -x;
    const int row = rows[k];
    if (row < 0) return;
    const long long slot = ((long long)b*rows[count] + row)*ps + ij;
    const REAL qx = px[slot] - x, qy = py[slot] + y;
    dy += coupling[k] * qx;
    dx += coupling[k] * qy;
    if (owner) {
        nx[slot] = decay[k] * qx;
        ny[slot] = decay[k] * qy;
    }
}

// H -= dt N0 curl(E). Add the monitor seed after the incidence transpose.
extern "C" __global__ void TILE_BOUNDS tile_h_transpose(
        int B, int P, int N, int NY, REAL dt,
        const REAL* Hbx, const REAL* Hby, const REAL* Hbz, REAL* Ebx, REAL* Eby, REAL* Ebz,
        const REAL* Pbhx, const REAL* Pbhy, REAL* outPbhx, REAL* outPbhy,
        const REAL* bh, const REAL* ah, const int* rows, const REAL* wn,
        int km, int F, const REAL* wdft, const REAL* G) {
    __shared__ FilterTile tile;
    const int tiles = (P+TZ-1)/TZ, b = blockIdx.z/tiles;
    if (b >= B) return;
    const int x0 = blockIdx.x*TX, y0 = blockIdx.y*TY, z0 = blockIdx.z%tiles*TZ;
    transpose_filter<1,0,false>(tile,b,x0,y0,z0,P,N,NY,-dt,Hbx,Hby,Hbz,nullptr,nullptr,nullptr,wn);
    const int x = threadIdx.x, y = threadIdx.y, z = threadIdx.z;
    const int i = x0+x, j = y0+y, k = z0+z;
    if (i >= N || j >= NY || k >= P) return;
    const int Q = P-1, ps = NY*N, ij = j*N+i, t = inner(x,y,z);
    const REAL *cx = tile.g[0], *cy = tile.g[1], *cz = tile.g[2];
    REAL sx = cz[t] - cz[t-IX], sy = cz[t-1] - cz[t];
    REAL dx, dy;
    if (k > 0 && k-1 < Q-OPEN_CPML) {
        transpose_cpml(cx[t-IX*IY],cy[t-IX*IY],k-1,Q,b,ps,ij,false,
                       Pbhx,Pbhy,outPbhx,outPbhy,bh,ah,rows,dx,dy);
        sx += dx;
        sy += dy;
    }
    if (k < Q) {
        transpose_cpml(cx[t],cy[t],k,Q,b,ps,ij,true,
                       Pbhx,Pbhy,outPbhx,outPbhy,bh,ah,rows,dx,dy);
        if (k < Q-OPEN_CPML) {
            sx -= dx;
            sy -= dy;
        }
        Ebz[((long long)b*Q+k)*ps+ij] += (cx[t-IX] - cx[t]) + (cy[t] - cy[t-1]);
    }
    if (k == km) {
        for (int f = 0; f < F; ++f) {
            const REAL wc = wdft[2*f], ws = wdft[2*f+1];
            const long long base = ((long long)b*F+f)*4*ps+ij;
            sx += wc * G[base] + ws * G[base+2LL*ps];
            sy += wc * G[base+ps] + ws * G[base+3LL*ps];
        }
    }
    const long long id = ((long long)b*P+k)*ps+ij;
    Ebx[id] += sx;
    Eby[id] += sy;
}

// Each node owns its four incident quadrants or twelve octant pairs.
// Keep dt inside the XY terms and outside the OD sum, as in the forward fit.
__device__ __forceinline__ void pair_gradients(
        const O3Idx& o, int k, int P, REAL dt, const REAL* ex, const REAL* ey,
        const REAL* ez, const REAL* gx, const REAL* gy, const REAL* gz,
        REAL* dXY, REAL* dOD) {
    const long long ps = o.PS;
    const long long xy0 = o.cO - 8LL*(o.cP/ps)*ps;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const long long x = o.cP + u*o.xm, y = o.cP + v*o.ym;
            const int q = u + 2*v;
            if (dXY) {
                dXY[xy0+q*ps] += (REAL).25 * ((dt*ex[x]) * gy[y] + (dt*ey[y]) * gx[x]);
            }
            if (dOD) {
                const long long yy = o.cP + u*o.ym, z = o.cQ - v*ps;
                const bool valid = (unsigned)(k-v) < (unsigned)(P-1);
                const REAL vz = valid ? ez[z] : (REAL)0, g = valid ? gz[z] : (REAL)0;
                dOD[o.cO+q*ps] += dt * (ex[x] * gy[y] + ey[y] * gx[x]);
                dOD[o.cO+(4+q)*ps] += dt * (ex[x] * g + vz * gx[x]);
                dOD[o.cO+(8+q)*ps] += dt * (ey[yy] * g + vz * gy[yy]);
            }
        }
    }
}

// Finish the material transpose in place, converting dt*K0(S*Ebar)
// to gbar on the tile and LO/HI halo cells. Only physical tile owners
// accumulate material gradients.
template<int LO, int HI>
__device__ __forceinline__ void transpose_metric(
        FilterTile& tile, int b, int x0, int y0, int z0, int P, int N, int NY, REAL dt,
        const REAL* Ebx, const REAL* Eby, const REAL* Ebz,
        const REAL* Sx, const REAL* Sy, const REAL* Sz,
        const REAL* XY, const REAL* OD, const REAL* wk,
        const REAL* gx, const REAL* gy, const REAL* gz,
        const REAL* qx, const REAL* qy, const REAL* qz,
        REAL* dSx, REAL* dSy, REAL* dSz, int GK0, int GK1, int K0, int K1) {
    constexpr int X = TX+LO+HI, Y = TY+LO+HI, Z = TZ+LO+HI;
    transpose_filter<LO,HI,true>(tile,b,x0,y0,z0,P,N,NY,dt,Ebx,Eby,Ebz,Sx,Sy,Sz,wk);
    #pragma unroll 1
    for (int p = tile_lane(); p < X*Y*Z; p += THREADS) {
        const int x = p%X-LO, y = p/X%Y-LO, z = p/(X*Y)-LO;
        const int k = z0+z;
        if ((unsigned)k >= (unsigned)P) continue;
        const int t = inner(x,y,z), i = periodic(x0+x,N), j = periodic(y0+y,NY);
        const long long ip = (((long long)b*P+k)*NY+j)*N+i;
        const long long iq = ip - (long long)b*NY*N;
        const REAL tx = tile.g[0][t], ty = tile.g[1][t], tz = tile.g[2][t];
        const bool own = (unsigned)x < TX && (unsigned)y < TY && (unsigned)z < TZ
                      && x0+x < N && y0+y < NY;
        if (own && k >= GK0 && k <= GK1) {
            const REAL ux = qx ? qx[ip] : stencil_t<0>(ProdA{gx,Sx},b,k,j,i,P,N,NY,wk);
            const REAL uy = qy ? qy[ip] : stencil_t<1>(ProdA{gy,Sy},b,k,j,i,P,N,NY,wk);
            dSx[ip] += dt * Ebx[ip] * ux + gx[ip] * tx;
            dSy[ip] += dt * Eby[ip] * uy + gy[ip] * ty;
            if (k < P-1) {
                const REAL uz = qz ? qz[iq] : stencil_t<2>(ProdA{gz,Sz},b,k,j,i,P-1,N,NY,wk);
                dSz[iq] += dt * Ebz[iq] * uz + gz[iq] * tz;
            }
        }
        const REAL* od = k >= K0 && k <= K1 ? OD : nullptr;
        REAL ox = 0, oy = 0, oz = 0;
        if ((od || XY) && k < P-1) {
            auto field = [&](int c, int dx, int dy, int dz) -> REAL {
                const int Kp = c == 2 ? P-1 : P;
                if ((unsigned)(k+dz) >= (unsigned)Kp) return (REAL)0;
                const long long a = IDX(b,k+dz,periodic(j+dy,NY),periodic(i+dx,N));
                const REAL v = (c == 0 ? Ebx : c == 1 ? Eby : Ebz)[a];
                return XY ? dt * v : v;
            };
            plane_pairs(od,XY,b,k,j,i,P,N,NY,field,ox,oy,oz);
        }
        REAL bx = 0, by = 0, bz = 0;
        if ((OPEN_CPML || k > 0) && k < P-1) {
            bx = Sx[ip] * tx + (XY ? ox : (REAL)0);
            by = Sy[ip] * ty + (XY ? oy : (REAL)0);
            if (od) {
                bx += dt * ox;
                by += dt * oy;
            }
        }
        if (k < P-1) {
            bz = Sz[iq] * tz;
            if (od) bz += dt * oz;
        }
        tile.g[0][t] = bx;
        tile.g[1][t] = by;
        tile.g[2][t] = bz;
    }
    __syncthreads();
}

// With a filtered pole current the M transpose reads gbar two cells
// beyond the tile. Recomputing the metric there costs 3.5 (FP32) or
// 6 (FP64) times the owned cells, so store it once per cell first.
// Halo cells are periodic copies of owned values: results are unchanged.
extern "C" __global__ void TILE_BOUNDS tile_e_metric(
        int B, int P, int N, int NY, REAL dt,
        const REAL* Ebx, const REAL* Eby, const REAL* Ebz,
        const REAL* Sx, const REAL* Sy, const REAL* Sz, const REAL* XY, const REAL* OD,
        const REAL* wk, const REAL* gx, const REAL* gy, const REAL* gz,
        const REAL* qx, const REAL* qy, const REAL* qz,
        REAL* dSx, REAL* dSy, REAL* dSz, REAL* dXY, REAL* dOD,
        int GK0, int GK1, int K0, int K1, REAL* Mbx, REAL* Mby, REAL* Mbz) {
    __shared__ FilterTile tile;
    const int tiles = (P+TZ-1)/TZ, b = blockIdx.z/tiles;
    if (b >= B) return;
    const int x0 = blockIdx.x*TX, y0 = blockIdx.y*TY, z0 = blockIdx.z%tiles*TZ;
    transpose_metric<0,0>(tile,b,x0,y0,z0,P,N,NY,dt,Ebx,Eby,Ebz,Sx,Sy,Sz,XY,OD,wk,
                          gx,gy,gz,qx,qy,qz,dSx,dSy,dSz,GK0,GK1,K0,K1);
    const int x = threadIdx.x, y = threadIdx.y, z = threadIdx.z;
    const int i = x0+x, j = y0+y, k = z0+z;
    if (i >= N || j >= NY || k >= P) return;
    if ((dXY && k >= GK0 && k <= GK1) || (dOD && k >= K0 && k <= K1)) {
        pair_gradients(o3idx(b,k,j,i,P,N,NY),k,P,dt,Ebx,Eby,Ebz,gx,gy,gz,dXY,dOD);
    }
    const int t = inner(x,y,z);
    const long long id = (((long long)b*P+k)*NY+j)*N+i;
    Mbx[id] = tile.g[0][t];
    Mby[id] = tile.g[1][t];
    if (k < P-1) Mbz[id - (long long)b*NY*N] = tile.g[2][t];
}

// Gather the stored gbar with the two-cell halo of the M transpose.
__device__ __forceinline__ void load_metric(
        FilterTile& tile, int b, int x0, int y0, int z0, int P, int N, int NY,
        const REAL* Mbx, const REAL* Mby, const REAL* Mbz) {
    constexpr int X = TX+4, Y = TY+4, Z = TZ+4;
    #pragma unroll 1
    for (int p = tile_lane(); p < X*Y*Z; p += THREADS) {
        const int x = p%X-2, y = p/X%Y-2, z = p/(X*Y)-2;
        const int k = z0+z, t = inner(x,y,z);
        const int i = periodic(x0+x,N), j = periodic(y0+y,NY);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int Kp = c == 2 ? P-1 : P;
            const REAL* m = c == 0 ? Mbx : c == 1 ? Mby : Mbz;
            tile.g[c][t] = (unsigned)k < (unsigned)Kp ? m[IDX(b,k,j,i)] : (REAL)0;
        }
    }
    __syncthreads();
}

extern "C" __global__ void TILE_BOUNDS tile_e_transpose(
        int B, int P, int N, int NY, REAL dt,
        const REAL* Ebx, const REAL* Eby, const REAL* Ebz, REAL* Hbx, REAL* Hby, REAL* Hbz,
        const REAL* Pbex, const REAL* Pbey, REAL* outPbex, REAL* outPbey,
        const REAL* be, const REAL* ae, const int* rows,
        const REAL* Sx, const REAL* Sy, const REAL* Sz, const REAL* XY, const REAL* OD,
        const REAL* wk, const REAL* gx, const REAL* gy, const REAL* gz,
        const REAL* qx, const REAL* qy, const REAL* qz,
        REAL* dSx, REAL* dSy, REAL* dSz, REAL* dXY, REAL* dOD,
        int GK0, int GK1, int K0, int K1, int NQ,
        const REAL* wm, REAL* Jbx, REAL* Jby, REAL* Jbz,
        const REAL* Mbx, const REAL* Mby, const REAL* Mbz) {
    __shared__ FilterTile tile;
    const int tiles = (P+TZ-1)/TZ, b = blockIdx.z/tiles;
    if (b >= B) return;
    const int x0 = blockIdx.x*TX, y0 = blockIdx.y*TY, z0 = blockIdx.z%tiles*TZ;
    if (Mbx) {
        load_metric(tile,b,x0,y0,z0,P,N,NY,Mbx,Mby,Mbz);
    } else if (NQ && wm && z0 <= K1 && z0+TZ > K0) {
        transpose_metric<2,2>(tile,b,x0,y0,z0,P,N,NY,dt,Ebx,Eby,Ebz,Sx,Sy,Sz,XY,OD,wk,
                              gx,gy,gz,qx,qy,qz,dSx,dSy,dSz,GK0,GK1,K0,K1);
    } else {
        transpose_metric<0,1>(tile,b,x0,y0,z0,P,N,NY,dt,Ebx,Eby,Ebz,Sx,Sy,Sz,XY,OD,wk,
                              gx,gy,gz,qx,qy,qz,dSx,dSy,dSz,GK0,GK1,K0,K1);
    }
    const int x = threadIdx.x, y = threadIdx.y, z = threadIdx.z;
    const int i = x0+x, j = y0+y, k = z0+z;
    if (i >= N || j >= NY || k >= P) return;
    const bool active = k >= K0 && k <= K1;
    if (!Mbx && ((dXY && k >= GK0 && k <= GK1) || (dOD && active))) {
        pair_gradients(o3idx(b,k,j,i,P,N,NY),k,P,dt,Ebx,Eby,Ebz,gx,gy,gz,dXY,dOD);
    }
    const int ps = NY*N, ij = j*N+i, t = inner(x,y,z);
    const REAL *bx = tile.g[0], *by = tile.g[1], *bz = tile.g[2];
    // F1 omits z differences at both end nodes, even on an open CPML.
    if (k < P-1) {
        REAL x0b = 0, y0b = 0, x1b = 0, y1b = 0;
        if (k > 0) {
            transpose_cpml(bx[t],by[t],k,P,b,ps,ij,true,
                           Pbex,Pbey,outPbex,outPbey,be,ae,rows,x0b,y0b);
        }
        if (k+1 < P-1) {
            transpose_cpml(bx[t+IX*IY],by[t+IX*IY],k+1,P,b,ps,ij,false,
                           Pbex,Pbey,outPbex,outPbey,be,ae,rows,x1b,y1b);
        }
        const long long id = ((long long)b*(P-1)+k)*ps+ij;
        Hbx[id] += (x0b - x1b) + (bz[t+IX] - bz[t]);
        Hby[id] += (y0b - y1b) + (bz[t] - bz[t+1]);
    }
    Hbz[((long long)b*P+k)*ps+ij] += (bx[t] - bx[t+IX]) + (by[t+1] - by[t]);
    if (NQ && active) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int Kp = c == 2 ? P-1 : P;
            if (k >= Kp) break;
            auto sample = [&](int dx, int dy, int dz) {
                return tile.g[c][inner(x+dx,y+dy,z+dz)];
            };
            const REAL value = wm ? tile_filter(c,sample,wm) : tile.g[c][t];
            const PoleEdge edge = pole_edge(b,k,j,i,Kp,N,NY,NQ);
            REAL* jb = c == 0 ? Jbx : c == 1 ? Jby : Jbz;
            for (int q = 0; q < NQ; ++q) jb[edge.base + q*edge.stride] -= value;
        }
    }
}
"""
