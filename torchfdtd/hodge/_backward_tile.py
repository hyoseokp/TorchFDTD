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
        const REAL* wm, REAL* Jbx, REAL* Jby, REAL* Jbz) {
    __shared__ FilterTile tile;
    const int tiles = (P+TZ-1)/TZ, b = blockIdx.z/tiles;
    if (b >= B) return;
    const int x0 = blockIdx.x*TX, y0 = blockIdx.y*TY, z0 = blockIdx.z%tiles*TZ;
    if (NQ && wm && z0 <= K1 && z0+TZ > K0) {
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
    if ((dXY && k >= GK0 && k <= GK1) || (dOD && active)) {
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

// With a filtered pole current the M transpose reads gbar two cells away.
// Store gbar once per cell and split the electric transpose into plane
// kernels, so that the pair and pole terms visit the active planes only.
extern "C" __global__ void plane_metric(
        int B, int P, int N, int NY, REAL dt,
        const REAL* __restrict__ Ebx, const REAL* __restrict__ Eby, const REAL* __restrict__ Ebz,
        const REAL* __restrict__ Sx, const REAL* __restrict__ Sy, const REAL* __restrict__ Sz,
        const REAL* __restrict__ XY, const REAL* __restrict__ wk,
        const REAL* __restrict__ gx, const REAL* __restrict__ gy, const REAL* __restrict__ gz,
        const REAL* __restrict__ qx, const REAL* __restrict__ qy, const REAL* __restrict__ qz,
        REAL* __restrict__ dSx, REAL* __restrict__ dSy, REAL* __restrict__ dSz, REAL* __restrict__ dXY,
        int GK0, int GK1, REAL* __restrict__ Mbx, REAL* __restrict__ Mby, REAL* __restrict__ Mbz) {
    PLANE_SITE;
    const long long ip = (((long long)b*P+k)*NY+j)*N+i, iq = ip-(long long)b*NY*N;
    const bool own = k >= GK0 && k <= GK1;
    REAL ox = 0, oy = 0, oz = 0;
    if (XY) {
        auto field = [&](int c, int dx, int dy, int) -> REAL {
            const int Kp = P;
            return dt * (c == 0 ? Ebx : Eby)[IDX(b,k,wrap(j+dy,NY),wrap(i+dx,N))];
        };
        plane_pairs(nullptr,XY,b,k,j,i,P,N,NY,field,ox,oy,oz);
        if (own && dXY) pair_gradients(o3idx(b,k,j,i,P,N,NY),k,P,dt,Ebx,Eby,Ebz,gx,gy,gz,dXY,nullptr);
    }
    const bool in = (OPEN_CPML || k > 0) && k < P-1;
    const REAL tx = dt * stencil_t<0>(ProdA{Ebx,Sx},b,k,j,i,P,N,NY,wk);
    const REAL ty = dt * stencil_t<1>(ProdA{Eby,Sy},b,k,j,i,P,N,NY,wk);
    Mbx[ip] = in ? Sx[ip] * tx + ox : (REAL)0;
    Mby[ip] = in ? Sy[ip] * ty + oy : (REAL)0;
    if (own) {
        const REAL ux = qx ? qx[ip] : stencil_t<0>(ProdA{gx,Sx},b,k,j,i,P,N,NY,wk);
        const REAL uy = qy ? qy[ip] : stencil_t<1>(ProdA{gy,Sy},b,k,j,i,P,N,NY,wk);
        dSx[ip] += dt * Ebx[ip] * ux + gx[ip] * tx;
        dSy[ip] += dt * Eby[ip] * uy + gy[ip] * ty;
    }
    if (k < P-1) {
        const REAL tz = dt * stencil_t<2>(ProdA{Ebz,Sz},b,k,j,i,P-1,N,NY,wk);
        Mbz[iq] = Sz[iq] * tz;
        if (own) {
            const REAL uz = qz ? qz[iq] : stencil_t<2>(ProdA{gz,Sz},b,k,j,i,P-1,N,NY,wk);
            dSz[iq] += dt * Ebz[iq] * uz + gz[iq] * tz;
        }
    }
}

extern "C" __global__ void plane_pairs_transpose(
        int B, int P, int N, int NY, REAL dt,
        const REAL* __restrict__ Ebx, const REAL* __restrict__ Eby, const REAL* __restrict__ Ebz,
        const REAL* __restrict__ OD,
        const REAL* __restrict__ gx, const REAL* __restrict__ gy, const REAL* __restrict__ gz,
        REAL* __restrict__ dOD, REAL* __restrict__ Mbx, REAL* __restrict__ Mby, REAL* __restrict__ Mbz,
        int K0, int NK) {
    GRID_IDX_R
    if (k < P-1) {
        auto field = [&](int c, int dx, int dy, int dz) -> REAL {
            const int Kp = c == 2 ? P-1 : P;
            if ((unsigned)(k+dz) >= (unsigned)Kp) return (REAL)0;
            return (c == 0 ? Ebx : c == 1 ? Eby : Ebz)[IDX(b,k+dz,wrap(j+dy,NY),wrap(i+dx,N))];
        };
        REAL ox, oy, oz;
        plane_pairs(OD,nullptr,b,k,j,i,P,N,NY,field,ox,oy,oz);
        const long long id = (((long long)b*P+k)*NY+j)*N+i;
        if (OPEN_CPML || k > 0) {
            Mbx[id] += dt * ox;
            Mby[id] += dt * oy;
        }
        Mbz[id-(long long)b*NY*N] += dt * oz;
    }
    pair_gradients(o3idx(b,k,j,i,P,N,NY),k,P,dt,Ebx,Eby,Ebz,gx,gy,gz,nullptr,dOD);
}

extern "C" __global__ void plane_current_transpose(
        int B, int P, int N, int NY, int NQ, const REAL* __restrict__ wm,
        const REAL* __restrict__ Mbx, const REAL* __restrict__ Mby, const REAL* __restrict__ Mbz,
        REAL* __restrict__ Jbx, REAL* __restrict__ Jby, REAL* __restrict__ Jbz, int K0, int NK) {
    GRID_IDX_R
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int Kp = c == 2 ? P-1 : P;
        if (k >= Kp) break;
        const REAL value = stencil(c == 0 ? Mbx : c == 1 ? Mby : Mbz,b,k,j,i,Kp,N,NY,c,wm);
        const PoleEdge edge = pole_edge(b,k,j,i,Kp,N,NY,NQ);
        REAL* jb = c == 0 ? Jbx : c == 1 ? Jby : Jbz;
        for (int q = 0; q < NQ; ++q) jb[edge.base + q*edge.stride] -= value;
    }
}

// F1 omits z differences at both end nodes, even on an open CPML.
extern "C" __global__ void plane_curl_transpose(
        int B, int P, int N, int NY,
        const REAL* __restrict__ bx, const REAL* __restrict__ by, const REAL* __restrict__ bz,
        REAL* __restrict__ Hbx, REAL* __restrict__ Hby, REAL* __restrict__ Hbz,
        const REAL* Pbex, const REAL* Pbey, REAL* outPbex, REAL* outPbey,
        const REAL* be, const REAL* ae, const int* rows) {
    PLANE_SITE;
    const int ps = NY*N, ij = j*N+i, xp = wrap(i+1,N)-i, yp = (wrap(j+1,NY)-j)*N;
    const long long ip = ((long long)b*P+k)*ps+ij, iq = ip-(long long)b*ps;
    if (k < P-1) {
        REAL x0b = 0, y0b = 0, x1b = 0, y1b = 0;
        if (k > 0) {
            transpose_cpml(bx[ip],by[ip],k,P,b,ps,ij,true,
                           Pbex,Pbey,outPbex,outPbey,be,ae,rows,x0b,y0b);
        }
        if (k+1 < P-1) {
            transpose_cpml(bx[ip+ps],by[ip+ps],k+1,P,b,ps,ij,false,
                           Pbex,Pbey,outPbex,outPbey,be,ae,rows,x1b,y1b);
        }
        Hbx[iq] += (x0b - x1b) + (bz[iq+yp] - bz[iq]);
        Hby[iq] += (y0b - y1b) + (bz[iq] - bz[iq+xp]);
    }
    Hbz[ip] += (bx[ip] - bx[ip+yp]) + (by[ip+xp] - by[ip]);
}

// The magnetic transpose in two launches: cbar = -dt N0 Hbar, then the curl,
// incidence and monitor seed of tile_h_transpose.
extern "C" __global__ void plane_filter_transpose(
        int B, int P, int N, int NY, REAL dt,
        const REAL* __restrict__ Hbx, const REAL* __restrict__ Hby, const REAL* __restrict__ Hbz,
        const REAL* __restrict__ wn,
        REAL* __restrict__ cx, REAL* __restrict__ cy, REAL* __restrict__ cz) {
    PLANE_SITE;
    const long long ip = (((long long)b*P+k)*NY+j)*N+i, iq = ip-(long long)b*NY*N;
    if (k < P-1) {
        cx[iq] = -dt * stencil_t<0>(ArrA{Hbx},b,k,j,i,P-1,N,NY,wn);
        cy[iq] = -dt * stencil_t<1>(ArrA{Hby},b,k,j,i,P-1,N,NY,wn);
    }
    cz[ip] = -dt * stencil_t<2>(ArrA{Hbz},b,k,j,i,P,N,NY,wn);
}

extern "C" __global__ void plane_magnetic_transpose(
        int B, int P, int N, int NY,
        const REAL* __restrict__ cx, const REAL* __restrict__ cy, const REAL* __restrict__ cz,
        REAL* __restrict__ Ebx, REAL* __restrict__ Eby, REAL* __restrict__ Ebz,
        const REAL* Pbhx, const REAL* Pbhy, REAL* outPbhx, REAL* outPbhy,
        const REAL* bh, const REAL* ah, const int* rows,
        int km, int F, const REAL* wdft, const REAL* G) {
    PLANE_SITE;
    const int Q = P-1, ps = NY*N, ij = j*N+i, xm = wrap(i-1,N)-i, ym = (wrap(j-1,NY)-j)*N;
    const long long ip = ((long long)b*P+k)*ps+ij, iq = ip-(long long)b*ps;
    REAL sx = cz[ip] - cz[ip+ym], sy = cz[ip+xm] - cz[ip];
    REAL dx, dy;
    if (k > 0 && k-1 < Q-OPEN_CPML) {
        transpose_cpml(cx[iq-ps],cy[iq-ps],k-1,Q,b,ps,ij,false,
                       Pbhx,Pbhy,outPbhx,outPbhy,bh,ah,rows,dx,dy);
        sx += dx;
        sy += dy;
    }
    if (k < Q) {
        transpose_cpml(cx[iq],cy[iq],k,Q,b,ps,ij,true,
                       Pbhx,Pbhy,outPbhx,outPbhy,bh,ah,rows,dx,dy);
        if (k < Q-OPEN_CPML) {
            sx -= dx;
            sy -= dy;
        }
        Ebz[iq] += (cx[iq+ym] - cx[iq]) + (cy[iq] - cy[iq+xm]);
    }
    if (k == km) {
        for (int f = 0; f < F; ++f) {
            const REAL wc = wdft[2*f], ws = wdft[2*f+1];
            const long long base = ((long long)b*F+f)*4*ps+ij;
            sx += wc * G[base] + ws * G[base+2LL*ps];
            sy += wc * G[base+ps] + ws * G[base+3LL*ps];
        }
    }
    Ebx[ip] += sx;
    Eby[ip] += sy;
}
#undef PLANE_SITE
"""
