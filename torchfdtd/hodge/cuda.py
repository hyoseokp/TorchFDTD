# Adapted from hyoseokp/SPLG-FDTD at 6a75cfc, MIT. See _kernels.py for the notice.
"""CUDA staggered Maxwell updates with shared-memory constitutive tiles.

The electric and magnetic half steps each compute the local incidence,
update only their own CPML slots and apply the material before returning
to global memory. A checkpoint replay can request an electric curl for
the coefficient VJP. Ordinary propagation has no volume curl workspace.
"""

from __future__ import annotations

import numpy as np
import torch
from ..cuda_bootstrap import prepare_cuda_kernels
from . import _transpose as adjoint  # extension hooks for symmetry-reduced research domains
from ._transpose import interior_interval, plane_vjp
from .stencils import weights
from .options import plane_interval
from ._mirror import mirror_halo
from .metrics import oct_diagonals, octant_pairs
from ._kernels import _module, _KERNELS, _RESTRICTED, _TILED_KERNELS
from ._tile import tile_shape

__all__ = ["adjoint", "CudaYee", "interior_interval", "plane_inputs", "run", "run_edges", "run_planes"]

BLOCK = (32, 2, 4)


def _weights(c):
    if len(c) != 6 or not np.isfinite(c).all():
        raise ValueError("Expected six finite stencil coefficients")
    return weights(tuple(float(x) for x in c))


def plane_inputs(t):
    """Pack octants or four extruded quadrants without detaching gradients."""
    if t.ndim != 6 or t.shape[2:4] not in ((8, 6), (4, 4)):
        raise ValueError("Expected octants or four xy quadrants")
    if t.shape[2] == 8:
        x, y, z = oct_diagonals(t)
        return x.sqrt(), y.sqrt(), z.sqrt(), None, octant_pairs(t)
    xx, xy, yy, zz = t.unbind(3)
    # The upper and lower quadrants agree. Reduce the four incidences
    # directly to avoid expanding 16 entries into 48 and preserve the
    # paper's FP32 summation order at interfaces.
    x = (xx[:, :, 0] + xx[:, :, 2] + xx[:, :, 1].roll(-1, -1) + xx[:, :, 3].roll(-1, -1)) / 4
    y = (yy[:, :, 0] + yy[:, :, 1] + yy[:, :, 2].roll(-1, -2) + yy[:, :, 3].roll(-1, -2)) / 4
    planes = zz.sum(2)
    z = (planes[:, :-1] + planes[:, 1:]) / 8
    return x.sqrt(), y.sqrt(), z.sqrt(), xy.contiguous(), None


class CudaYee:
    """Holds the fixed problem data (grid, CPML, source, DFT, stencils) for one coarse configuration."""

    def __init__(self, sim, k0, n0, chunk=32):
        cp = prepare_cuda_kernels()
        self.cp, self.sim, self.g, self.chunk = cp, sim, sim.g, chunk
        self.graph = False
        self.block = BLOCK
        if sim.dtype not in (torch.float32, torch.float64) or not sim.wave.is_cuda:
            raise ValueError("Fused Hodge requires FP32 or FP64 CUDA tensors")
        if sim.wave.device.index != torch.cuda.current_device():
            raise ValueError("Select the input CUDA device before constructing the solver")
        if sim.wave.requires_grad or sim.dft.requires_grad:
            raise ValueError("Source and DFT gradients require the torch engine")
        if (
            sim.g.n < 2
            or sim.g.nz < 2
            or sim.g.steps < 1
            or not 0 < sim.g.courant <= 1
            or type(chunk) is not int
            or chunk < 1
        ):
            raise ValueError("Invalid CUDA grid or chunk")
        if (
            sim.wave.shape != (sim.g.steps,)
            or sim.dft.ndim != 3
            or sim.dft.shape[0] != sim.g.steps
            or sim.dft.shape[1] == 0
            or sim.dft.shape[2] != 2
            or sim.dft.device != sim.wave.device
            or len(sim.cpml) != 4
            or any(
                c.numel() != sim.g.nz + extra or c.device != sim.wave.device
                for c, extra in zip(sim.cpml, (1, 1, 0, 0))
            )
        ):
            raise ValueError("Malformed CUDA time, CPML or DFT arrays")
        if not all(
            isinstance(sim.g.spec[k], (int, np.integer)) and 0 < sim.g.spec[k] < sim.g.nz
            for k in ("k_src", "k_mon")
        ):
            raise ValueError("Source and monitor must be interior nodes")
        self.dtype, self.dev = sim.dtype, sim.wave.device
        t = lambda a: torch.as_tensor(np.asarray(a), device=self.dev, dtype=self.dtype).contiguous()
        be, ae, bh, ah = [c.reshape(-1) for c in sim.cpml]
        self.be, self.ae, self.bh, self.ah = [
            x.to(self.dtype, copy=True).contiguous() for x in (be, ae, bh, ah)
        ]

        # Both passes use identical packed rows. Build this small table once,
        # before capture, including irregular/project-specific CPML grading.
        def cpml_rows(a, nodes):
            use = (a != 0).cpu().numpy()
            if nodes:
                use[0] = use[-1] = False
            rows = np.flatnonzero(use)
            offset = np.full(len(use), -1, dtype=np.int32)
            offset[rows] = np.arange(len(rows))
            table = np.concatenate((offset, [len(rows)], rows))
            return len(rows), torch.as_tensor(table, device=self.dev, dtype=torch.int32), ~use

        self.ne, self.e_rows, self.free_e = cpml_rows(self.ae, True)
        self.nh, self.h_rows, self.free_h = cpml_rows(self.ah, False)
        self.wk = t(_weights(k0 if k0 is not None else np.zeros(6)))
        self.wn = t(_weights(n0 if n0 is not None else np.zeros(6)))
        self.wave = sim.wave.to(self.dtype).cpu().numpy().astype(np.float64)
        self.dft = sim.dft.to(self.dtype).contiguous()  # (steps, F, 2)
        self.open_cpml = getattr(self.g, "open_cpml", False)
        self.k = self._kernels(self.open_cpml)
        self._stream, self._stream_ptr = None, None
        self.nq, self.ade_coef, self.wm = 0, None, None
        self.active = None  # (k0, k1): node planes of octant couplings / poles
        self.ny = getattr(self.g, "ny", self.g.n)  # rows of the local planes (strip + ghost rows)
        self.nx = self.g.n  # columns of the local planes (quarter + ghosts)

    def _kernels(self, open_cpml):
        module = _module(self.dtype, open_cpml=open_cpml)
        return {n: module.get_function(n) for n in _KERNELS}

    mirror_halo = mirror_halo

    def set_poles(self, coef, m=None):
        """Lorentz poles [(S_q, w0_q^2), ...] in grid units (time unit = cell / c), shared by every edge; the per-edge
        weights W are inputs of run(). m: coefficients of the symmetric pole coupling stencil M (None: identity).
        An empty list removes them."""
        if any(
            len(row) != 2
            or not np.isfinite(row).all()
            or row[0] <= 0
            or not 0 <= row[1] < 4 / self.g.courant**2
            for row in coef
        ):
            raise ValueError("Expected (positive strength, resonance squared) in grid units")
        self.__dict__.pop("_graphs", None)
        self.nq = len(coef)
        self.ade_coef = (
            torch.tensor([v for c in coef for v in c], device=self.dev, dtype=self.dtype) if coef else None
        )
        self.wm = (
            None
            if m is None
            else torch.as_tensor(np.asarray(_weights(m)), device=self.dev, dtype=self.dtype).contiguous()
        )

    def mapply(self, x, y, z, out=None, acc=False, *, magnetic=False):
        """Apply M to electric edges or N to magnetic faces for the Ritz screen."""
        B, P, N = x.shape[0], self.g.nz + 1, self.nx
        if out is None:
            out = tuple(torch.empty_like(v) for v in (x, y, z))
        self._launch("mst", B, P, N, x, y, z, self.wn if magnetic else self.wm, int(acc), int(magnetic), *out)
        return out

    def pole_update(self, st, W, dt, inverse):
        """P, J update driven by M e (fused) or e."""
        B, P, N = st["Ex"].shape[0], self.g.nz + 1, self.nx
        PJ = (st["PX"], st["JX"], st["PY"], st["JY"], st["PZ"], st["JZ"], st["JSX"], st["JSY"], st["JSZ"])
        self._launch_q(
            "adef", B, P, N, dt, self.ade_coef, inverse, self.wm, st["Ex"], st["Ey"], st["Ez"], *W, *PJ
        )

    # -- launch helpers
    def _ptr(self, t):
        """Raw device pointer argument (the caller keeps the tensor alive; no per-launch array wrapping)."""
        return np.uintp(t.data_ptr())

    def _range(self, name, P, args):
        """Kernels of the octant couplings, poles and M run on the active node planes only (all when unset)."""
        if name not in _RESTRICTED:
            return P, args
        k0, k1 = self.active if self.active is not None else (0, P - 1)
        return k1 - k0 + 1, (*args, k0, k1 - k0 + 1)

    def _launch(self, name, B, P, N, *args):
        nz, args = self._range(name, P, args)
        if nz:
            self._launch_z(name, B * nz, B, P, N, *args)

    def _launch_q(self, name, B, P, N, *args):
        self._launch(name, B, P, N, self.nq, *args)

    def _launch_z(self, name, nz, B, P, N, *args):
        self._launch_ext(name, (N, self.ny, nz), B, P, N, self.ny, *args)

    def _launch_tile(self, name, batch, *args):
        # A block cannot straddle the final partial z tile and the next batch.
        planes = self.g.nz + 1
        depth = tile_shape(self.dtype)[2]
        padded = -(-planes // depth)*depth
        self._launch_ext(name, (self.nx, self.ny, batch*padded), batch, planes, self.nx, self.ny, *args)

    def _launch_ext(self, name, ext, *args):
        block = tile_shape(self.dtype) if name in _TILED_KERNELS else self.block
        grid = tuple((e + b - 1) // b for e, b in zip(ext, block))
        real = np.float64 if self.dtype == torch.float64 else np.float32
        params = tuple(
            self._ptr(a)
            if isinstance(a, torch.Tensor)
            else np.uintp(0)
            if a is None
            else real(a)
            if isinstance(a, float)
            else np.int32(a)
            for a in args
        )
        ptr = torch.cuda.current_stream().cuda_stream
        if self._stream is None or self._stream_ptr != ptr:
            self._stream_ptr = ptr
            self._stream = self.cp.cuda.ExternalStream(ptr)
        self.k[name](grid, block, params, stream=self._stream)

    def clear_outside(self, lo, hi, arrays, half):
        """Zero the planes outside [lo, hi] of up to six (B, planes, N, N) arrays; half[m]: half-plane array."""
        B, P, N = arrays[0].shape[0], self.g.nz + 1, self.nx
        nout = lo + (P - 1 - hi)
        if nout > 0:
            arrs = list(arrays) + [None] * (6 - len(arrays))
            self._launch_z(
                "zout", B * nout, B, P, N, lo, hi, sum(1 << m for m, h in enumerate(half) if h), *arrs
            )

    def boundary_state(self, B):
        # Adjacent tiles read overlapping derivatives. Ping-pong the packed
        # CPML rows only, keeping old data immutable until the launch ends.
        return {
            "P" + key + suffix: torch.zeros((B, count, self.ny, self.nx), device=self.dev, dtype=self.dtype)
            for key, count in (("ex", self.ne), ("ey", self.ne), ("hx", self.nh), ("hy", self.nh))
            for suffix in ("", "_next")
        }

    @staticmethod
    def cpml_slots(st, family, n):
        old, new = ("", "_next") if n % 2 == 0 else ("_next", "")
        return tuple(st["P" + family + c + suffix] for suffix in (old, new) for c in "xy")

    def new_state(self, B):
        P, N = self.g.nz + 1, self.nx
        z = lambda p: torch.zeros((B, p, self.ny, N), device=self.dev, dtype=self.dtype)
        st = dict(Ex=z(P), Ey=z(P), Ez=z(P-1), Hx=z(P-1), Hy=z(P-1), Hz=z(P),
                  **self.boundary_state(B))
        if self.nq:
            zq = lambda p: torch.zeros((B, self.nq, p, self.ny, N), device=self.dev, dtype=self.dtype)
            st.update(
                PX=zq(P),
                JX=zq(P),
                PY=zq(P),
                JY=zq(P),
                PZ=zq(P - 1),
                JZ=zq(P - 1),
                JSX=z(P),
                JSY=z(P),
                JSZ=z(P - 1),
            )  # JS = sum_q J_q
        return st

    def planes(self, P):
        """Node planes of the octant couplings and poles."""
        return self.active if self.active is not None else (0, P - 1)

    def e_half_gen(self, st, n, S, XY, OD, W, g, dt, src, km, acc, pol, *, cpml=True, q=None):
        """Fused E half step. Only retained curls for a VJP need an exchange."""
        batch = st["Ex"].shape[0]
        slots = self.cpml_slots(st, "e", n) if cpml else (None,)*4
        current = (st["JSX"], st["JSY"], st["JSZ"]) if W is not None else (None,)*3
        self._launch_tile(
            "tile_e", batch, dt, st["Ex"], st["Ey"], st["Ez"], st["Hx"], st["Hy"], st["Hz"],
            *slots, self.be, self.ae, self.e_rows, *S, XY, OD, self.wk, *current, self.wm,
            *self.planes(self.g.nz+1), self.g.spec["k_src"], int(pol == "y"), src, km,
            0 if km < 0 else self.dft.shape[1], self.dft[n], acc,
            *((None,)*3 if g is None else g), *((None,)*3 if q is None else q),
        )
        if g is not None:
            yield "g", g
        yield "E", (st["Ex"], st["Ey"], st["Ez"])

    def e_half(self, *args, **kw):
        for _ in self.e_half_gen(*args, **kw):
            pass

    def h_half(self, st, n, dt, *, cpml=True, curl_only=False):
        slots = self.cpml_slots(st, "h", n) if cpml else (None,)*4
        self._launch_tile(
            "tile_h", st["Ex"].shape[0], dt, st["Hx"], st["Hy"], st["Hz"],
            st["Ex"], st["Ey"], st["Ez"], *slots, self.bh, self.ah, self.h_rows,
            None if curl_only else self.wn,
        )

    def step_gen(self, st, n, S, XY, pol, acc, keep_g=None, OD=None, W=None):
        dt = float(self.g.courant)
        yield from self.e_half_gen(
            st, n, S, XY, OD, W, keep_g, dt, float(self.wave[n]),
            self.g.spec["k_mon"] if acc is not None else -1, acc, pol
        )
        if W is not None:
            self.pole_update(st, W, dt, 0)
            yield "JS", (st["JSX"], st["JSY"], st["JSZ"])
        self.h_half(st, n, dt)
        yield "H", (st["Hx"], st["Hy"], st["Hz"])

    def step(self, *args, **kw):
        for _ in self.step_gen(*args, **kw):
            pass


def _check(cy, S, XY, OD, W, pol):
    """Every raw pointer must describe the exact array shape read by the kernel."""
    if any(t.requires_grad for t in (cy.sim.wave, cy.sim.dft, *cy.sim.cpml)):
        raise ValueError("The CUDA adjoint differentiates materials only. Keep the schedule fixed.")
    if len(S) != 3 or S[0].ndim != 4 or S[0].shape[0] < 1 or pol not in ("x", "y"):
        raise ValueError("Expected three staggered scales and polarization x or y")
    B, P, ny, nx = S[0].shape[0], cy.g.nz + 1, cy.ny, cy.nx
    if (
        min(ny, nx) < 2
        or 4 * ny * nx >= 2**31
        or B * P > 65535 * cy.block[2]
        or B * (-(-P // tile_shape(cy.dtype)[2])) > 65535
        or cy.dev.index != torch.cuda.current_device()
    ):
        raise ValueError("Check CUDA device and Hodge grid limits")
    if (W is None) != (cy.nq == 0) or (W is not None and len(W) != 3) or (XY is not None and OD is not None):
        raise ValueError("Invalid pole weights or simultaneous quadrant and octant coefficients")

    def tensor(t, shape):
        if t.shape != shape or t.dtype != cy.dtype or t.device != cy.dev or t.layout != torch.strided:
            raise ValueError(f"Expected {shape}, {cy.dtype}, {cy.dev}")

    for arrays in (S,) if W is None else (S, W):
        for t, p in zip(arrays, (P, P, P - 1)):
            tensor(t, (B, p, ny, nx))
    for t, k in ((XY, 4), (OD, 12)):
        if t is not None:
            tensor(t, (B, P, k, ny, nx))


def _check_support(cy, OD, W, active, interval):
    """Reduce all unsupported material entries before one device-to-host check."""
    lo, hi = (0, cy.g.nz) if active is None else plane_interval(active)
    if not 0 <= lo <= hi <= cy.g.nz:
        raise ValueError("Invalid active plane range")
    outside = []
    for t in (OD,) + tuple(W or ()):
        if t is None:
            continue
        lower, upper = lo, hi
        if t is OD:
            # The z half-plane below lo reads O at lo. Include that plane
            # in the interval whenever the node carries couplings.
            lower += int(active is not None)
        else:
            if cy.wm is not None:
                lower += 2 if lo else 0
                upper -= 2 if hi < cy.g.nz else 0
            if interval is not None:
                lower = max(lower, interval[0] + 1)
                upper = min(upper, interval[1] - 1)
        if lower:
            outside.append(t[:, :lower].count_nonzero())
        if upper + 1 < t.shape[1]:
            outside.append(t[:, max(upper + 1, 0) :].count_nonzero())
    if outside and torch.stack(outside).any():
        raise ValueError(
            "Active planes must cover O and W including the M radius, with no O on the lowest plane. "
            "Keep pole support strictly inside the reconstruction interval."
        )


def run(cy: CudaYee, T, pol="x", reverse=None, trace="device", W=None, active=None, segments=1):
    """Exit-plane DFT (B, F, 2, N, N) complex, differentiable w.r.t. T. reverse=None: checkpointed adjoint;
    reverse="auto" or (a, b): reverse reconstruction of the interior node planes [a, b], with the interface record
    on the GPU (trace="device"), in pinned host memory (trace="cpu") or on the GPU when it fits (trace="auto").
    active=(k0, k1): node planes outside which the octant couplings and pole weights vanish (their kernels then skip
    the other planes); the gradients with respect to them are returned on these planes only. segments > 1: segmented
    record of the reverse reconstruction (RevRun)."""
    return run_planes(
        cy, *plane_inputs(T), pol=pol, reverse=reverse, trace=trace, W=W, active=active, segments=segments
    )


def run_planes(
    cy: CudaYee, Sx, Sy, Sz, XY, OD, pol="x", reverse=None, trace="device", W=None, active=None, segments=1
):
    """run() from the solver inputs of plane_inputs (lets callers recompute the tensors in the backward pass)."""
    _check(cy, (Sx, Sy, Sz), XY, OD, W, pol)
    if trace not in ("device", "cpu", "auto") or type(segments) is not int or not 1 <= segments <= cy.g.steps:
        raise ValueError("Check trace storage and segment count")
    if reverse is None and (segments != 1 or trace != "device" or cy.graph):
        raise ValueError("Records, segmentation and graph replay require reverse reconstruction")
    if cy.graph and (segments != 1 or trace != "device"):
        raise ValueError("Graph replay requires one segment and a GPU record")
    interval = None
    if reverse is not None:
        low, high = interior_interval(cy)
        interval = (low, high) if reverse == "auto" else plane_interval(reverse)
        a, b = interval
        if not low <= a < b <= high:
            raise ValueError(f"Use a reconstruction interval within [{low},{high}]")
    _check_support(cy, OD, W, active, interval)
    cy.active = active
    acc = plane_vjp(cy, (Sx, Sy, Sz), XY, OD, W, pol, interval=interval, trace=trace, segments=segments)
    return torch.complex(acc[:, :, 0], acc[:, :, 1])


def run_edges(cy, kx, ky, kz, pol="x", W=None, active=None):
    """Low-level diagonal forward solve for matched research data generation.

    kx, ky and kz are positive inverse relative permittivities. Like
    run_planes, this path assumes the caller has validated a specific fit.
    """
    if not all(((k > 0) & torch.isfinite(k)).all() for k in (kx, ky, kz)):
        raise ValueError("Expected positive finite inverse edge permittivities")
    return run_planes(cy, kx.sqrt(), ky.sqrt(), kz.sqrt(), None, None, pol=pol, W=W, active=active)
