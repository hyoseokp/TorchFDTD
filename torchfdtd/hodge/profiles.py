"""Lateral periodic, phase-shifted and absorbing excitation profiles on square planes.

Adapted from SPLG-FDTD general/solver.py, MIT (see _kernels.py).
"""

from copy import copy

import math
import numpy as np
import torch
import torch.nn.functional as F

from ..cuda_bootstrap import prepare_cuda_kernels
from . import cuda as cu
from ._adjoint import _Adjoint

GH = 2

_GHOST = r"""
// ghost cells of axis 0 (x) or 1 (y): thread (t, g, b p); (re, im)(ghost beyond the far face) = R(theta) (re, im)(first cells)
extern "C" __global__ void ghost(int axis, int B, int P, int n, const REAL* rot, REAL* a0, REAL* a1, REAL* a2, int p0, int p1, int p2) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, g = threadIdx.y, bp = blockIdx.z * blockDim.z + threadIdx.z;
    int m = n + 4;
    if (t >= m || bp >= B * P) return;
    if (axis == 0 && (t < 2 || t >= n + 2)) return;
    int b = bp / P, p = bp % P;
    int dst = g < 2 ? g : n + g, src = g < 2 ? n + g : g;          // 0, 1 <- n, n + 1;   n + 2, n + 3 <- 2, 3
    REAL c = rot[2 * b], s = g < 2 ? -rot[2 * b + 1] : rot[2 * b + 1];
    REAL* arr[3] = {a0, a1, a2};
    int pl[3] = {p0, p1, p2};
    for (int q = 0; q < 3; ++q) {
        if (p >= pl[q]) continue;
        REAL* re = arr[q] + ((long long)b * pl[q] + p) * m * m;
        REAL* im = re + (long long)B * pl[q] * m * m;
        long long d = axis == 0 ? (long long)t * m + dst : (long long)dst * m + t, f = axis == 0 ? (long long)t * m + src : (long long)src * m + t;
        REAL u = re[f], v = im[f];
        re[d] = c * u - s * v; im[d] = s * u + c * v;
    }
}
"""
_MOD = {}


def _ghost_kernel(dtype):
    cp = prepare_cuda_kernels()
    if dtype not in _MOD:
        _MOD[dtype] = cp.RawModule(
            code=_GHOST.replace("REAL", "double" if dtype == torch.float64 else "float"),
            options=("--std=c++14",),
        )
    return _MOD[dtype].get_function("ghost")


class _Run(torch.autograd.Function):
    """Checkpointed run with source profile and lateral damping; gradients for Sx, Sy, Sz, OD."""

    @staticmethod
    def forward(ctx, Sx, Sy, Sz, OD, cy, prof):
        S = [s.contiguous() for s in (Sx, Sy, Sz)]
        OD = None if OD is None else OD.contiguous()
        B = Sx.shape[0]
        st, buf = cy.new_state(B), cy.buffers(B)
        acc = torch.zeros((B, cy.dft.shape[1], 2, 2, cy.ny, cy.nx), device=cy.dev, dtype=cy.dtype)
        need, ck = any(ctx.needs_input_grad[:4]), []
        for n in range(cy.g.steps):
            if need and n % cy.chunk == 0:
                ck.append({k: v.clone() for k, v in st.items()})
            cy.gstep(st, n, S, OD, prof, acc, buf)
        cy.damp_exit(acc)
        ctx.save_for_backward(*S, OD, prof)
        ctx.cy, ctx.ck = cy, ck
        return acc

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, G):
        cy = ctx.cy
        *S, OD, prof = ctx.saved_tensors
        if ctx.ck and ctx.ck[0] is None:
            raise RuntimeError("Profiled checkpoints support one backward pass. Run the forward pass again.")
        cy.active = None
        B, P = S[0].shape[0], cy.g.nz + 1
        z = lambda p: torch.empty((B, p, cy.ny, cy.nx), device=cy.dev, dtype=cy.dtype)
        A, buf, G = _Adjoint(cy, B, None, OD, None), cy.buffers(B), G.contiguous()
        dummy = torch.zeros_like(G)
        gs = [[z(P), z(P), z(P - 1)] for _ in range(cy.chunk)]
        for c in reversed(range(len(ctx.ck))):
            n0, n1 = c * cy.chunk, min((c + 1) * cy.chunk, cy.g.steps)
            st = ctx.ck[c]
            for n in range(n0, n1):
                cy.gstep(st, n, S, OD, prof, dummy, buf, gs[n - n0])
            for n in reversed(range(n0, n1)):
                cy.damp_fields(A.adj, "H")
                cy.refresh([A.adj[k] for k in ("Hx", "Hy", "Hz")])
                cy.drive(A.part1_gen(n, G))
                cy.damp_fields(A.adj, "E")
                cy.refresh([A.adj[k] for k in ("Ex", "Ey", "Ez")])
                cy.drive(A.part2_gen(n, S, None, gs[n - n0]))
            ctx.ck[c] = None
        for d in (
            (*A.dS, A.dOD) if cy.theta is not None else ()
        ):  # full derivative on the interior cells, none on ghosts
            if d is not None:
                d[..., :GH].zero_(), d[..., -GH:].zero_(), d[..., :GH, :].zero_(), d[..., -GH:, :].zero_()
        return *A.dS, A.dOD, None, None


class ProfiledCUDA(cu.CudaYee):
    """Nondispersive, profiled CUDA stepper for fixed transverse drives."""

    def __init__(self, sim, k0, n0, chunk=32, *, dx, sponge=0):
        super().__init__(sim, k0, n0, chunk)
        if self.g.spec["k_src"] == self.g.spec["k_mon"]:
            raise ValueError("Profiled source and monitor must be on distinct planes")
        self.dx, self.n, self.theta = dx, self.nx, None
        if dx <= 0 or not 0 <= sponge < dx * self.n / 2:
            raise ValueError("Sponge must leave an interior")
        self.damp = self._sponge(sponge) if sponge else None

    # ---- Bloch faces
    def set_bloch(self, theta):
        """theta (B, 2): phase advance over the period along x and y, per sample; None: periodic real fields."""
        self.theta = None if theta is None else torch.as_tensor(theta, device=self.dev, dtype=torch.float64)
        if self.theta is not None and (
            self.theta.ndim != 2 or self.theta.shape[1] != 2 or not self.theta.isfinite().all()
        ):
            raise ValueError("Bloch phase must be finite (B,2) in radians")
        self.nx = self.ny = self.n + (2 * GH if theta is not None else 0)
        if theta is not None:
            self._rot = [
                torch.stack([torch.cos(t), torch.sin(t)], 1).to(self.dtype).contiguous()
                for t in self.theta.unbind(1)
            ]
            self._ghost = _ghost_kernel(self.dtype)

    def refresh(self, arrays):
        """Ghost cells of up to three arrays (2 B, planes, n + 4, n + 4): along x, then along y with the x ghosts (corners)."""
        if self.theta is None:
            return
        if self._stream is None or self._stream_ptr != torch.cuda.current_stream().cuda_stream:
            self._stream_ptr = torch.cuda.current_stream().cuda_stream
            self._stream = self.cp.cuda.ExternalStream(self._stream_ptr)
        a = list(arrays)
        B, m = a[0].shape[0] // 2, self.n + 2 * GH
        P = max(v.shape[1] for v in a)
        ptr = [np.uintp(v.data_ptr()) for v in a] + [np.int32(v.shape[1]) for v in a]
        for axis in (0, 1):
            self._ghost(
                ((m + 31) // 32, 1, (B * P + 1) // 2),
                (32, 4, 2),
                (
                    np.int32(axis),
                    np.int32(B),
                    np.int32(P),
                    np.int32(self.n),
                    np.uintp(self._rot[axis].data_ptr()),
                    *ptr,
                ),
                stream=self._stream,
            )

    def drive(self, gen):
        for _, arrays in gen:
            self.refresh(arrays)

    def _pair(self, a):
        """Periodic material array with ghost cells, for the real and the imaginary run."""
        if self.theta is None or a is None:
            return a
        i = torch.arange(-GH, self.n + GH, device=a.device) % self.n
        a = a.index_select(-1, i).index_select(-2, i)
        return torch.cat([a, a])

    def _solve(self, Sx, Sy, Sz, OD, prof):
        """prof (B, 2, N, N), complex with Bloch faces."""
        if self.nq or prof.requires_grad or self.theta is not None and self.theta.requires_grad:
            raise ValueError("Profiled CUDA supports fixed source profiles, phases and no poles")
        if prof.shape != (Sx.shape[0], 2, self.n, self.n) or prof.device != self.dev:
            raise ValueError("Expected a transverse (B,2,N,N) profile on the solver device")
        if self.theta is not None and self.theta.shape[0] != Sx.shape[0]:
            raise ValueError("Need exactly one phase pair per sample")
        if self.theta is None and prof.is_complex():
            raise ValueError("Supply Bloch phases (possibly zero) for a complex profile")
        # Freeze rotation and extents for a pending backward pass even if the
        # caller sets new phases for the following minibatch.
        self = copy(self)
        self.active = None
        if self.theta is None:
            cu._check(self, (Sx, Sy, Sz), None, OD, None, "x")
            return self._c(_Run.apply(Sx, Sy, Sz, OD, self, prof.to(self.dtype)))
        if not prof.is_complex():
            prof = torch.complex(prof, torch.zeros_like(prof))
        prof = torch.cat([F.pad(p.to(self.dtype), (GH,) * 4) for p in (prof.real, prof.imag)])
        tensors = tuple(map(self._pair, (Sx, Sy, Sz, OD)))
        cu._check(self, tensors[:3], None, tensors[3], None, "x")
        E = self._c(_Run.apply(*tensors, self, prof))[..., GH:-GH, GH:-GH]
        B = E.shape[0] // 2
        return E[:B] + 1j * E[B:]

    def _sponge(self, w):
        n, dx, dt = self.nx, self.dx, self.g.courant
        L = n * dx

        def prof(off):
            p = (np.arange(n) + off) * dx
            d = np.maximum(np.maximum(w - p, p - (L - w)), 0) / w
            return 6.0 * 4 / (w / dx) * d**3 * dt  # int sigma dx = 6 -> exp(-12) round trip

        a = {0.0: prof(0.0), 0.5: prof(0.5)}
        mk = lambda ox, oy: torch.tensor(
            np.exp(-(a[oy][:, None] + a[ox][None, :])), device=self.dev, dtype=self.dtype
        )
        return dict(
            Ex=mk(0.5, 0.0),
            Ey=mk(0.0, 0.5),
            Ez=mk(0.0, 0.0),
            Hx=mk(0.0, 0.5),
            Hy=mk(0.5, 0.0),
            Hz=mk(0.5, 0.5),
        )

    def damp_fields(self, st, which):
        if self.damp is not None:
            for c in "xyz":
                a = st[which + c]
                (a if self.theta is None else a[..., GH:-GH, GH:-GH]).mul_(self.damp[which + c])

    def damp_exit(self, acc):
        if self.damp is not None:
            (acc if self.theta is None else acc[..., GH:-GH, GH:-GH]).mul_(
                torch.stack([self.damp["Ex"], self.damp["Ey"]])
            )

    def gstep(self, st, n, S, OD, prof, acc, buf, keep=None):
        B, P, N, dt, spec = st["Ex"].shape[0], self.g.nz + 1, self.nx, float(self.g.courant), self.g.spec
        self.drive(
            self.e_half_gen(st, n, S, None, OD, None, keep or buf["g"], dt, 0.0, spec["k_mon"], acc, "x")
        )
        ks, w = spec["k_src"], float(self.wave[n])
        st["Ex"][:, ks].add_(prof[:, 0], alpha=w)
        st["Ey"][:, ks].add_(prof[:, 1], alpha=w)
        self.damp_fields(st, "E")
        self.refresh((st["Ex"], st["Ey"], st["Ez"]))  # after the source and the absorber
        c = buf["c"]
        self._launch("f3", B, P, N, st["Ex"], st["Ey"], st["Ez"], st["Phx"], st["Phy"], self.bh, self.ah, *c)
        self.refresh(c)
        self._launch("f4", B, P, N, dt, st["Hx"], st["Hy"], st["Hz"], *c, self.wn, 0, *c)
        self.damp_fields(st, "H")
        self.refresh((st["Hx"], st["Hy"], st["Hz"]))

    # ---- runs: exit-plane DFT (B, F, 2, N, N)
    def run(self, T, prof):
        """Octant tensors T (B, P, 8, 6, N, N), source profiles (B, 2, N, N)."""
        if T.ndim != 6 or T.shape[2:4] != (8, 6) or T.shape[-2:] != (self.n, self.n):
            raise ValueError("Need full, unpadded octant tensors")
        Sx, Sy, Sz, _, OD = cu.plane_inputs(T)
        return self._solve(Sx, Sy, Sz, OD, prof)

    def _c(self, acc):
        return torch.complex(acc[:, :, 0], acc[:, :, 1])

    def bloch_phase(self):
        """exp(i k x) at the Ex and Ey positions, (B, 2, N, N)."""
        i = torch.arange(self.n, device=self.dev, dtype=torch.float64)
        ph = [
            self.theta[:, 0, None, None] * (i + ox)[None, None, :]
            + self.theta[:, 1, None, None] * (i + oy)[None, :, None]
            for ox, oy in ((0.5, 0.0), (0.0, 0.5))
        ]
        return torch.exp(1j * torch.stack(ph, 1) / self.n)

    def profile(self, waves):
        """Source profile (2, N, N) of a sum of lateral plane waves [(mx, my, phase, ax, ay)], sampled at Ex and Ey."""
        n = self.n
        i = torch.arange(n, device=self.dev, dtype=torch.float64)
        out = torch.zeros(2, n, n, device=self.dev, dtype=torch.float64)
        for mx, my, ph, ax, ay in waves:
            for c, (ox, oy, a) in enumerate(((0.5, 0.0, ax), (0.0, 0.5, ay))):
                out[c] += a * torch.cos(
                    2 * math.pi * (mx * (i + ox)[None, :] + my * (i + oy)[:, None]) / n + ph
                )
        return out.to(self.dtype)
