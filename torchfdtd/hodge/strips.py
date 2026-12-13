# Adapted from SPLG-FDTD dist_yee.py (6a75cfc), MIT. See _kernels.py.
"""Strip decomposition of the coarse solver over several GPUs (single domain, no tiling).

The periodic domain is cut along y. Each strip stores four ghost rows per side
for the two radius-two filters K0 and M in a fused electric step. A strip can
own as few as two rows. Narrow strips forward a neighbour's data on the next
exchange round to cover the full stencil.

Forward steps exchange E, summed pole currents and H. Reverse reconstruction
can also exchange the retained electric curl. The adjoint exchanges the pole
drive cotangent and the E and H cotangents. Static inputs (S, OD, W) are
formed by the caller with their ghost rows (ghosted()).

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

GH = 4
_MIN_ROWS = 2


def strip_rows(N, nstrips, s):
    """Global rows [r0, r1) of strip s (N divisible by nstrips)."""
    if not 1 <= nstrips <= N // _MIN_ROWS or N % nstrips or not 0 <= s < nstrips:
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


def _halo_rounds(rows):
    """Send and receive bands measured from each end of the local tensor.

    Fill nearest ghosts first. At depth lo the first and last lo ghost
    rows already hold valid data and can be sent on to the next strip.
    """
    if rows < _MIN_ROWS:
        raise ValueError("Need at least two owned rows per strip")
    for lo in range(0, GH, rows):
        hi = min(lo + rows, GH)
        first, last = slice(GH + lo, GH + hi), slice(-GH - hi, -GH - lo)
        low, high = slice(GH - hi, GH - lo), slice(lo - GH, hi - GH if hi < GH else None)
        yield first, last, low, high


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
        rows = min(strip[0].shape[-2] for strip in arrays) - 2 * GH
        for first, last, low, high in _halo_rounds(rows):
            for s, strip in enumerate(arrays):
                for dst, up, dn in zip(strip, arrays[s - 1], arrays[(s + 1) % ns]):
                    dst[..., low, :].copy_(up[..., last, :])
                    dst[..., high, :].copy_(dn[..., first, :])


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
        # Each rank sees only its own rows. Use a common packet width so
        # mixed strip sizes agree without a separate size collective.
        rows = min(_MIN_ROWS, arrs[0].shape[-2] - 2 * GH)
        P2P = self.dist.P2POp
        for first, last, low, high in _halo_rounds(rows):
            to_up = torch.cat([a[..., first, :].reshape(-1) for a in arrs])
            to_dn = torch.cat([a[..., last, :].reshape(-1) for a in arrs])
            from_up, from_dn = torch.empty_like(to_dn), torch.empty_like(to_up)
            ops = [
                P2P(self.dist.isend, to_up, self.up),
                P2P(self.dist.irecv, from_dn, self.dn),
                P2P(self.dist.isend, to_dn, self.dn),
                P2P(self.dist.irecv, from_up, self.up),
            ]
            for request in self.dist.batch_isend_irecv(ops):
                request.wait()
            offset = 0
            for a in arrs:
                upper, lower = a[..., low, :], a[..., high, :]
                end = offset + upper.numel()
                upper.copy_(from_up[offset:end].view_as(upper))
                lower.copy_(from_dn[offset:end].view_as(lower))
                offset = end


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
            cy.ny < 2 * GH + _MIN_ROWS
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
