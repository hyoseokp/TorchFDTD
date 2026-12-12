# Adapted from SPLG-FDTD dist_yee.py (6a75cfc), MIT. See _kernels.py.
"""Strip decomposition of the coarse solver over several GPUs (single domain, no tiling).

The periodic domain is cut along y into strips of NYl rows; every strip lives on one GPU with GH = 2 ghost rows on
each side (the y radius of the K0 / N0 / M stencils), local planes (B, planes, NY = NYl + 2 GH, N). The kernels of
the Hodge engine run unchanged on the local planes (their y wrap only touches ghost rows, whose values are garbage until
refreshed). RevRun's forward and backward passes are generators that pause after every kernel whose output is read
at y-neighbours; at each pause the ghost rows of those arrays are refreshed from the neighbouring strips (a ring,
periodic in y). Every interior row therefore sees exactly the operands of the single-domain run, and the outputs
and gradients on interior rows are those of the single domain (up to the summation order of the stencil fast path
near y = 0 of the global grid).

Exchanges per step: forward g, E, JS, c, H; backward (reconstruction and adjoint) cb, t, Ebar, c, H, JS, g, E, gbar,
Hbar. Static inputs (S, OD, W) are formed by the caller with their ghost rows (ghosted()).

Communicators: LocalComm drives all strips from one process (one GPU or one per strip; peer copies) and is used to
validate the decomposition; NcclComm runs one strip per process (torchrun), exchanging the ghost rows with NCCL
point-to-point operations (NVLink within a node, InfiniBand across nodes)."""

from __future__ import annotations

from contextlib import ExitStack
from copy import copy

import torch
from torch.autograd.function import once_differentiable

from . import cuda as cu
from ..adjoint_run import consume
from ._transpose import RevRun
from .options import plane_interval

GH = 2


def strip_rows(N, nstrips, s):
    """Global rows [r0, r1) of strip s (N divisible by nstrips)."""
    if not 1 <= nstrips <= N // GH or N % nstrips or not 0 <= s < nstrips:
        raise ValueError("Split y evenly, leaving at least two owned rows per strip")
    n = N // nstrips
    return s * n, (s + 1) * n


def ghosted(t, r0, r1, gh=GH):
    """Rows r0 - gh .. r1 + gh (periodic) of a global (..., N, N) tensor; differentiable."""
    N = t.shape[-2]
    idx = torch.arange(r0 - gh, r1 + gh, device=t.device) % N
    return t.index_select(-2, idx)


def interior(t, gh=GH):
    """The interior rows of a local (..., NY, N) tensor."""
    return t[..., gh : t.shape[-2] - gh, :]


def _drive(comm, gens):
    """Unwind every suspended run on its own device if an exchange or another run fails."""

    def close(gen, device):
        with torch.cuda.device(device):
            gen.close()

    with ExitStack() as stack:
        for gen, device in gens:
            stack.callback(close, gen, device)
        comm.drive(gens)


class LocalComm:
    """All strips in this process (one device, or one device per strip). drive() advances the strips' generators in
    lockstep and refreshes the ghost rows at every pause."""

    def drive(self, gens):
        while True:
            items = []
            for gen, device in gens:
                with torch.cuda.device(device):
                    items.append(next(gen, None))
            if items[0] is None:
                assert all(it is None for it in items)
                return
            assert len({it[0] for it in items}) == 1, "strips out of step"
            self.exchange([it[1] for it in items])

    @staticmethod
    def exchange(arrays):
        """arrays[s]: the tuple of local arrays (..., NY, N) of strip s; ghost rows from the ring neighbours."""
        ns = len(arrays)
        for c in range(len(arrays[0])):
            for s in range(ns):
                dst, up, dn = arrays[s][c], arrays[(s - 1) % ns][c], arrays[(s + 1) % ns][c]
                NYl, NYu = dst.shape[-2] - 2 * GH, up.shape[-2] - 2 * GH  # strips may differ in rows
                dst[..., :GH, :].copy_(up[..., NYu : NYu + GH, :])
                dst[..., GH + NYl :, :].copy_(dn[..., GH : 2 * GH, :])


class NcclComm:
    """One strip per process (torch.distributed with the NCCL backend, ranks in strip order). The ghost rows of all
    arrays of one pause travel in one message per direction (packed, batched point-to-point operations)."""

    def __init__(self):
        import torch.distributed as dist

        self.dist = dist
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.up, self.dn = (self.rank - 1) % self.world, (self.rank + 1) % self.world

    def drive(self, gens):
        ((gen, _),) = gens
        for _, arrs in gen:
            self.exchange([arrs])

    def exchange(self, arrays):
        (arrs,) = arrays
        if self.world == 1:
            LocalComm.exchange([arrs])
            return
        NYl = arrs[0].shape[-2] - 2 * GH
        to_up = torch.cat([a[..., GH : 2 * GH, :].reshape(-1) for a in arrs])  # my first interior rows
        to_dn = torch.cat([a[..., NYl : NYl + GH, :].reshape(-1) for a in arrs])  # my last interior rows
        from_up, from_dn = torch.empty_like(to_dn), torch.empty_like(to_up)
        P2P = self.dist.P2POp
        ops = [
            P2P(self.dist.isend, to_up, self.up),
            P2P(self.dist.irecv, from_dn, self.dn),
            P2P(self.dist.isend, to_dn, self.dn),
            P2P(self.dist.irecv, from_up, self.up),
        ]
        for r in self.dist.batch_isend_irecv(ops):
            r.wait()
        o = 0
        for a in arrs:
            m = a[..., :GH, :].numel()
            a[..., :GH, :].copy_(from_up[o : o + m].view(a[..., :GH, :].shape))
            a[..., GH + NYl :, :].copy_(from_dn[o : o + m].view(a[..., GH + NYl :, :].shape))
            o += m


class _RunStrips(torch.autograd.Function):
    """Exit-plane DFT of every strip (interior rows) from the strips' solver inputs; reverse-reconstruction
    adjoint. Inputs per strip: Sx, Sy, Sz, OD, Wx, Wy, Wz with ghost rows (OD, W may be None)."""

    @staticmethod
    def forward(ctx, comm, cys, pol, interval, trace, segments, *flat):
        k = len(flat) // len(cys)
        need = any(ctx.needs_input_grad[6:])
        runs = []
        for s, cy in enumerate(cys):
            Sx, Sy, Sz, OD, Wx, Wy, Wz = flat[s * k : (s + 1) * k]
            W = None if Wx is None else (Wx.contiguous(), Wy.contiguous(), Wz.contiguous())
            runs.append(
                RevRun(
                    cy,
                    (Sx.contiguous(), Sy.contiguous(), Sz.contiguous()),
                    None,
                    None if OD is None else OD.contiguous(),
                    W,
                    pol,
                    interval,
                    trace,
                    need,
                    segments,
                )
            )
        _drive(comm, [(r.forward(), r.cy.dev) for r in runs])
        ctx.save_for_backward(*flat)
        ctx.comm, ctx.runs = comm, runs
        return tuple(interior(r.acc).contiguous() for r in runs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *G):
        runs = consume(ctx, "runs")
        _ = ctx.saved_tensors
        full = []
        for r, g in zip(runs, G):
            gf = torch.zeros_like(r.acc)
            interior(gf).copy_(g)
            full.append(gf)
        _drive(ctx.comm, [(r.backward(g), r.cy.dev) for r, g in zip(runs, full)])
        out = []
        for r in runs:
            dSx, dSy, dSz, _, dOD, dWx, dWy, dWz = r.grads
            for d in (dSx, dSy, dSz, dOD, dWx, dWy, dWz):  # the owner strip carries every interior-row term
                if d is not None:
                    d[..., :GH, :].zero_()
                    d[..., d.shape[-2] - GH :, :].zero_()
                out.append(d)
        return (None, None, None, None, None, None, *out)


def make_strips(make_cy, N, nstrips, devices=None):
    """One CudaYee per strip (make_cy(device) builds the coarse solver of the whole problem), local rows NYl + 2 GH."""
    cys = []
    for s in range(nstrips):
        dev = devices[s % len(devices)] if devices else "cuda"
        with torch.cuda.device(dev):
            cy = make_cy(dev)
        r0, r1 = strip_rows(N, nstrips, s)
        cy.ny = r1 - r0 + 2 * GH
        cys.append(cy)
    return cys


def _check_strip_mode(reverse, graph):
    if reverse is None or graph:
        raise ValueError("Using strips requires reverse reconstruction without graph replay")


def run_local_strips(cy, S, OD, W, pol, options):
    """Run a periodic domain in strips on the input device and join the owned DFT rows."""
    _check_strip_mode(options.reverse, options.graph)
    cu._check(cy, S, None, OD, W, pol)
    cys, inputs = [], []
    for s in range(options.strips):
        start, end = strip_rows(cy.ny, options.strips, s)
        # Share fixed tables and compiled kernels. Stream bindings, lazy
        # kernel entries and captured runs belong to one local grid only.
        local = copy(cy)
        local.ny = end - start + 2 * GH
        local.k = cy.k.copy()
        local._stream = local._stream_ptr = None
        local._graphs = {}
        local.last_drift = None
        cys.append(local)

        def cut(t):
            return ghosted(t, start, end) if t is not None else None

        inputs.append((*map(cut, S), cut(OD), None if W is None else tuple(map(cut, W))))
    outputs = run_strips(
        LocalComm(), cys, inputs, pol=pol, reverse=options.reverse, trace=options.trace,
        segments=options.segments, active=options.active,
    )
    return torch.cat(outputs, dim=-2)


def run_strips(comm, cys, inputs, pol="x", reverse="auto", trace="auto", active=None, segments=1):
    """Exit-plane DFT (B, F, 2, NYl, N) complex of every strip. inputs[s] = (Sx, Sy, Sz, OD, (Wx, Wy, Wz)) of strip s
    with ghost rows. The active interval is common to every strip."""
    if (
        not cys
        or len(cys) != len(inputs)
        or trace not in ("cpu", "auto", "device")
        or type(segments) is not int
        or not 1 <= segments <= cys[0].g.steps
    ):
        raise ValueError("Check strip count, trace and segments")
    _check_strip_mode(reverse, any(cy.graph for cy in cys))
    interval = cu.interior_interval(cys[0]) if reverse == "auto" else plane_interval(reverse)
    for cy, (x, y, z, o, w) in zip(cys, inputs):
        with torch.cuda.device(cy.dev):
            cu._check(cy, (x, y, z), None, o, w, pol)
            cu._check_support(cy, o, w, active, interval)
        low, high = cu.interior_interval(cy)
        if not low <= interval[0] < interval[1] <= high:
            raise ValueError("Invalid reconstruction interval")
        if (
            cy.ny < 3 * GH
            or x.shape[0] != inputs[0][0].shape[0]
            or cy.nq != cys[0].nq
            or cy.dtype != cys[0].dtype
            or cy.dft.shape != cys[0].dft.shape
            or (o is None) != (inputs[0][3] is None)
            or cy.nx != cys[0].nx
            or cy.ny != cys[0].ny
            or cy.g.steps != cys[0].g.steps
            or cy.g.nz != cys[0].g.nz
        ):
            raise ValueError("Need matching local shapes, steps and two or more owned rows")
        cy.active = active
    flat = []
    for Sx, Sy, Sz, OD, W in inputs:
        flat += [Sx, Sy, Sz, OD, *(W if W is not None else (None, None, None))]
    if not torch.is_grad_enabled():
        flat = [None if t is None else t.detach() for t in flat]
    accs = _RunStrips.apply(comm, cys, pol, interval, trace, segments, *flat)
    return [torch.complex(a[:, :, 0], a[:, :, 1]) for a in accs]
