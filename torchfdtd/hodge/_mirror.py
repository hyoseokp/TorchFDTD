# Adapted from hyoseokp/SPLG-FDTD at 6a75cfc, MIT. See _kernels.py for the notice.
"""Optional mirror faces for a symmetry-reduced domain, compiled only on first use."""

import torch


def mirror_halo(cy, arrays, axis, kinds, ghost=2):
    """Reflect up to three staggered fields in place along x (0) or y (1).

    Two node mirrors enclose n intervals in a length n+1+2*ghost buffer.
    Bit 0 of each kind selects half planes in z, bit 1 half staggering along
    the reflected axis and bit 2 odd reflection. Each component is a full
    contiguous field or None. Apply x then y to fill the corners as well.
    This operates on solver workspaces only, outside the autograd tape.
    """
    if type(axis) is not int or axis not in (0, 1) or len(arrays) != 3 or len(kinds) != 3:
        raise ValueError("Expected an x or y axis and three mirror components")
    if type(ghost) is not int or ghost < 2 or any(type(k) is not int or not 0 <= k < 8 for k in kinds):
        raise ValueError("Invalid mirror width or parity flags")
    n, other = (cy.nx, cy.ny) if axis == 0 else (cy.ny, cy.nx)
    cells = n - 1 - 2 * ghost
    v = next((x for x in arrays if x is not None), None)
    if v is None or v.ndim != 4 or cells <= ghost or torch.cuda.current_device() != cy.dev.index:
        raise ValueError("Check the CUDA device, field shape and separation between mirrors")
    b, p = v.shape[0], cy.g.nz + 1
    if b == 0 or b * p * 3 > 65535 * cy.block[2]:
        raise ValueError("Unsupported mirror batch size")
    for a, k in zip(arrays, kinds):
        if a is not None and (
            a.shape != (b, p - (k & 1), cy.ny, cy.nx)
            or not a.is_contiguous()
            or a.device != cy.dev
            or a.dtype != cy.dtype
            or a.requires_grad
        ):
            raise ValueError(
                "Mirror fields must match the solver staggering, dtype and device and be detached"
            )
    if "mfill" not in cy.k:
        real = "double" if cy.dtype == torch.float64 else "float"
        cy.k["mfill"] = cy.cp.RawKernel(_SRC.replace("REAL", real), "mfill", options=("--std=c++14",))
    cy._launch_ext(
        "mfill", (other, 2 * ghost + 3, b * p * 3), b, p, cy.nx, cy.ny, ghost, cells, axis, *kinds, *arrays
    )


_SRC = r"""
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
