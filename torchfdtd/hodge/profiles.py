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
from ._transpose import plane_vjp
from .strips import GH


_GHOST = r"""
// One thread per ghost of axis 0 (x) or 1 (y). Read only owned cells on that axis.
extern "C" __global__ void ghost(int axis, int B, int P, int n, const int* source, const REAL* rot,
        REAL* a0, REAL* a1, REAL* a2, int p0, int p1, int p2) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, g = threadIdx.y, bp = blockIdx.z * blockDim.z + threadIdx.z;
    int gh = blockDim.y / 2, m = n + 2 * gh;
    if (t >= m || bp >= B * P) return;
    if (axis == 0 && (t < gh || t >= n + gh)) return;
    int b = bp / P, p = bp % P;
    int dst = g < gh ? g : n + g, src = source[g], r = 2 * (b * blockDim.y + g);
    REAL c = rot[r], s = rot[r + 1];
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


def _ghost_plan(n, theta, dtype):
    """Map each ghost to its owned cell and rotate by the signed number of periods."""
    indices = (*range(-GH, 0), *range(n, n + GH))
    turns, cells = zip(*(divmod(i, n) for i in indices))
    source = torch.tensor([GH + i for i in cells], dtype=torch.int32, device=theta.device)
    phase = theta.T[..., None] * theta.new_tensor(turns)
    rotation = torch.stack((phase.cos(), phase.sin()), -1).to(dtype).contiguous()
    return source, rotation


def _ghost_kernel(dtype):
    cp = prepare_cuda_kernels()
    if dtype not in _MOD:
        _MOD[dtype] = cp.RawModule(
            code=_GHOST.replace("REAL", "double" if dtype == torch.float64 else "float"),
            options=("--std=c++14",),
        )
    return _MOD[dtype].get_function("ghost")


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
            self._ghost_source, self._rot = _ghost_plan(self.n, self.theta, self.dtype)
            self._ghost = _ghost_kernel(self.dtype)

    def refresh(self, arrays):
        """Rotate the x ghosts first, then rotate y including the x ghosts at corners."""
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
                (32, 2 * GH, 2),
                (
                    np.int32(axis),
                    np.int32(B),
                    np.int32(P),
                    np.int32(self.n),
                    np.uintp(self._ghost_source.data_ptr()),
                    np.uintp(self._rot[axis].data_ptr()),
                    *ptr,
                ),
                stream=self._stream,
            )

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
            return self._c(plane_vjp(self, (Sx, Sy, Sz), None, OD, None, "x", profile=prof.to(self.dtype)))
        if not prof.is_complex():
            prof = torch.complex(prof, torch.zeros_like(prof))
        prof = torch.cat([F.pad(p.to(self.dtype), (GH,) * 4) for p in (prof.real, prof.imag)])
        tensors = tuple(map(self._pair, (Sx, Sy, Sz, OD)))
        cu._check(self, tensors[:3], None, tensors[3], None, "x")
        E = self._c(plane_vjp(self, tensors[:3], None, tensors[3], None, "x", profile=prof))[..., GH:-GH, GH:-GH]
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

    def gstep(self, st, n, S, OD, prof, acc, keep=None):
        dt, spec = float(self.g.courant), self.g.spec
        km = spec["k_mon"] if acc is not None else -1
        for name, arrays in self.e_half_gen(st, n, S, None, OD, None, keep, dt, 0.0, km, acc, "x"):
            if name == "g":  # Retained only for the checkpointed material transpose.
                self.refresh(arrays)
        ks, w = spec["k_src"], float(self.wave[n])
        st["Ex"][:, ks].add_(prof[:, 0], alpha=w)
        st["Ey"][:, ks].add_(prof[:, 1], alpha=w)
        self.damp_fields(st, "E")
        self.refresh((st["Ex"], st["Ey"], st["Ez"]))  # after the source and the absorber
        self.h_half(st, n, dt)
        self.damp_fields(st, "H")
        self.refresh((st["Hx"], st["Hy"], st["Hz"]))

    def profile_transpose(self, adj, n, scales, seed, curl):
        # Each fused transpose reads the damped cotangent of the other
        # family. Only refresh after damping, just before that read.
        self.damp_fields(adj.adj, "H")
        self.refresh([adj.adj[k] for k in ("Hx", "Hy", "Hz")])
        adj.part1(n, seed)
        self.damp_fields(adj.adj, "E")
        self.refresh([adj.adj[k] for k in ("Ex", "Ey", "Ez")])
        adj.part2(n, scales, None, curl)

    def restrict_gradients(self, adj):
        if self.theta is not None:
            for value in (*adj.dS, adj.dOD):
                if value is not None:
                    value[..., :GH].zero_()
                    value[..., -GH:].zero_()
                    value[..., :GH, :].zero_()
                    value[..., -GH:, :].zero_()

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
