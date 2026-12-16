# Adapted from hyoseokp/SPLG-FDTD at 6a75cfc, MIT. See _kernels.py for copyright and license.
"""Staggered plane field operations for the shared adjoint scheduler."""

from __future__ import annotations

import weakref

import torch
from torch.autograd.function import once_differentiable

from ..adjoint_run import GraphRun, Snapshots, consume, drain, forward_steps, graph_run, reverse_steps
from ..reversible_trace import TraceArchive, resolve_trace


class _Adjoint:
    """Work arrays and one transposed step of the scheme (shared by the checkpointed and the reconstructing pass)."""

    def __init__(self, cy, B, XY, OD=None, W=None):
        P, N = cy.g.nz + 1, cy.nx
        z = lambda p: torch.zeros((B, p, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        self.cy, self.B, self.P, self.N = cy, B, P, N
        self.gplanes = (0, P - 1)  # planes on which dS, dXY are accumulated
        self.adj = dict(
            Ex=z(P),
            Ey=z(P),
            Ez=z(P - 1),
            Hx=z(P - 1),
            Hy=z(P - 1),
            Hz=z(P),
            **cy.boundary_state(B),
        )
        self.dS = [z(P), z(P), z(P - 1)]
        self.dXY = None if XY is None else torch.zeros_like(XY)
        self.OD = OD
        self.dOD = None if OD is None else torch.zeros_like(OD)
        self.W = W
        if W is not None:
            zq = lambda p: torch.zeros((B, cy.nq, p, cy.ny, N), device=cy.dev, dtype=cy.dtype)
            self.adj.update(PX=zq(P), JX=zq(P), PY=zq(P), JY=zq(P), PZ=zq(P - 1), JZ=zq(P - 1))
            self.dW = [torch.zeros_like(w) for w in W]
        self.t = [z(P), z(P), z(P - 1)] if W is not None and cy.wm is not None else None
        # gbar of the electric metric, stored once for the M transpose of the filtered poles
        # and, earlier in the same step, cbar of the magnetic filter in the same memory.
        self.m = self.c = None
        if self.t is not None:
            stored = torch.zeros((B * (3 * P - 1), cy.ny, N), device=cy.dev, dtype=cy.dtype)
            views = lambda *p: [v.view(B, -1, cy.ny, N) for v in stored[:B * sum(p)].split([B * q for q in p])]
            self.m, self.c = views(P, P, P - 1), views(P - 1, P - 1, P)

    def step(self, n, S, XY, G, g, e=None):
        """Transpose of forward step n, given g = C^T h (- M sum J) of that step (and its new e with poles)."""
        self.part1(n, G, e)
        self.part2(n, S, XY, g)

    def part1(self, *args, **kw):
        drain(self.part1_gen(*args, **kw))

    def part2(self, *args, **kw):
        drain(self.part2_gen(*args, **kw))

    def part1_gen(self, n, G, e=None):
        """Magnetic transpose and observation seed, then the post-source pole transpose."""
        cy, B, P, N, adj = self.cy, self.B, self.P, self.N, self.adj
        dt, electric, magnetic = float(cy.g.courant), (adj["Ex"], adj["Ey"], adj["Ez"]), (adj["Hx"], adj["Hy"], adj["Hz"])
        cpml = (*cy.cpml_slots(adj, "h", n + 1), cy.bh, cy.ah, cy.h_rows)
        seed = cy.g.spec["k_mon"], cy.dft.shape[1], cy.dft[n], G
        if self.m is not None:
            cy._launch("plane_filter_transpose", B, P, N, dt, *magnetic, cy.wn, *self.c)
            if cy.narrow_halo:
                yield "cbar", self.c
            cy._launch("plane_magnetic_transpose", B, P, N, *self.c, *electric, *cpml, *seed)
        else:
            cy._launch_tile("tile_h_transpose", B, dt, *magnetic, *electric, *cpml, cy.wn, *seed)
        if self.W is not None:
            PJb = (adj["PX"], adj["JX"], adj["PY"], adj["JY"], adj["PZ"], adj["JZ"])
            output = self.t if self.t is not None else electric
            cy._launch_q(
                "adea", B, P, N, float(cy.g.courant), cy.ade_coef, cy.wm,
                *e, *self.W, *output, *PJb, *self.dW,
            )
            if self.t is not None:
                yield "t", self.t
                cy.mapply(*self.t, out=electric, acc=True)
        yield "Ebar", (adj["Ex"], adj["Ey"], adj["Ez"])

    def part2_gen(self, n, S, XY, g, q=(None, None, None)):
        """Transpose the electric metric, CPML incidence and filtered current."""
        cy, adj = self.cy, self.adj
        for k in ("Ex", "Ey"):
            if not cy.open_cpml:
                adj[k][:, 0].zero_()
            adj[k][:, -1].zero_()
        dt, electric = float(cy.g.courant), (adj["Ex"], adj["Ey"], adj["Ez"])
        magnetic = (adj["Hx"], adj["Hy"], adj["Hz"])
        cpml = (*cy.cpml_slots(adj, "e", n + 1), cy.be, cy.ae, cy.e_rows)
        current = (adj["JX"], adj["JY"], adj["JZ"]) if self.W is not None else (None,)*3
        if self.m is not None:
            size = self.B, self.P, self.N
            cy._launch("plane_metric", *size, dt, *electric, *S, XY, cy.wk, *g, *q, *self.dS, self.dXY,
                       *self.gplanes, *self.m)
            if self.OD is not None:
                cy._launch("plane_pairs_transpose", *size, dt, *electric, self.OD, *g, self.dOD, *self.m)
            if cy.narrow_halo:
                yield "gbar", self.m
            cy._launch_q("plane_current_transpose", *size, cy.wm, *self.m, *current)
            cy._launch("plane_curl_transpose", *size, *self.m, *magnetic, *cpml)
        else:
            cy._launch_tile(
                "tile_e_transpose", self.B, dt, *electric, *magnetic, *cpml,
                *S, XY, self.OD, cy.wk, *g, *q, *self.dS, self.dXY, self.dOD,
                *self.gplanes, *cy.planes(self.P), cy.nq if self.W is not None else 0, cy.wm, *current,
            )
        yield "Hbar", (adj["Hx"], adj["Hy"], adj["Hz"])


HALO = 3  # planes of the interface record: curl (1) + z radius of the K0 / N0 stencils (2)
_E, _H = ("Ex", "Ey", "Ez"), ("Hx", "Hy", "Hz")


def _clear_outside(t, lo, hi):
    """Zero the planes of t (B, planes, N, N) outside [lo, hi]."""
    t[:, : max(lo, 0)].zero_()
    t[:, hi + 1 :].zero_()


def interior_interval(cy):
    """Largest node-plane interval [a, b] that the reverse reconstruction can rebuild: the curls it recomputes
    (E side on node planes a-2..b+2, H side on half planes a-3..b+2) see no CPML, and the record planes
    a-HALO..b+HALO exclude the PEC planes."""
    P = cy.g.nz + 1
    free_e, free_h = cy.free_e, cy.free_h
    ok = [
        k
        for k in range(HALO + 1, P - 2 - HALO)
        if free_e[k - 2 : k + 3].all() and free_h[k - 3 : k + 3].all()
    ]
    if not ok or ok != list(range(ok[0], ok[-1] + 1)):
        raise ValueError("No contiguous reconstruction interval. Increase nz or use checkpoints.")
    a, b = ok[0], ok[-1]
    return a, b


def _accumulator(cy, batch):
    return torch.zeros((batch, cy.dft.shape[1], 2, 2, cy.ny, cy.nx), device=cy.dev, dtype=cy.dtype)


def _gradients(adjoint):
    weights = (None,)*3 if adjoint.W is None else tuple(adjoint.dW)
    return (*adjoint.dS, adjoint.dXY, adjoint.dOD, *weights)


class _PlaneRun:
    """A single tensor schedule with a fixed active range and material layout."""

    def __init__(self, cy, S, XY, OD, W, pol, need):
        self.cy, self.active, self.need = cy, cy.active, need
        self.S, self.XY, self.OD, self.W, self.pol = S, XY, OD, W, pol
        self.B = S[0].shape[0]


class _CheckpointRun(_PlaneRun):
    """Replay one chunk at a time, retaining its intermediate curls only."""

    def __init__(self, cy, S, XY, OD, W, pol, need, profile):
        super().__init__(cy, S, XY, OD, W, pol, need)
        self.profile = profile
        self.snapshots = Snapshots(cy.g.steps, width=cy.chunk)

    def _step(self, st, n, acc, keep=None):
        if self.profile is not None:
            self.cy.gstep(st, n, self.S, self.OD, self.profile, acc, keep)
        else:
            self.cy.step(st, n, self.S, self.XY, self.pol, acc, keep_g=keep, OD=self.OD, W=self.W)

    def forward(self):
        cy = self.cy
        st = cy.new_state(self.B)
        self.acc = _accumulator(cy, self.B)

        def save(n):
            if n % cy.chunk == 0:
                self.snapshots.save(n, st)

        yield from forward_steps(0, cy.g.steps, lambda n, _: self._step(st, n, self.acc),
                                 save=save if self.need else None)
        if self.profile is not None:
            cy.damp_exit(self.acc)

    def backward(self, G):
        cy = self.cy
        cy.active = self.active
        st = cy.new_state(self.B)
        adj = _Adjoint(cy, self.B, self.XY, self.OD, self.W)
        curls = [tuple(torch.empty_like(st[k]) for k in _E) for _ in range(min(cy.chunk, cy.g.steps))]
        electric = None if self.W is None else [tuple(torch.empty_like(st[k]) for k in _E) for _ in curls]

        def replay(n, _):
            row = n - start
            self._step(st, n, None, curls[row])
            if electric is not None:
                for dst, k in zip(electric[row], _E):
                    dst.copy_(st[k])

        def transpose(n, frame, row):
            u = curls[n - start]
            if self.profile is None:
                e = None if electric is None else electric[n - start]
                adj.step(n, self.S, self.XY, G, u, e)
            else:
                cy.profile_transpose(adj, n, self.S, G, u)

        for start, stop in self.snapshots.replay(st):
            yield from forward_steps(start, stop, replay)
            yield from reverse_steps(start, stop, transpose)
        if self.profile is not None:
            cy.restrict_gradients(adj)
        self.grads = _gradients(adj)


class RevRun(_PlaneRun):
    """Reconstruct only the lossless interior, exchanging intermediate strip halos.

    The adjoint propagates through every CPML memory. The primal exterior
    is never reversed. For segmented runs, restore all auxiliary state and
    regenerate the boundary record for only the current segment.
    """

    capturing = False

    def __init__(self, cy, S, XY, OD, W, pol, interval, trace, need, segments=1):
        super().__init__(cy, S, XY, OD, W, pol, need)
        self.interval = tuple(interval)
        self.trace = resolve_trace(self._shape(-(-cy.g.steps // segments)), cy.dev, dtype=cy.dtype, trace=trace)
        self.snapshots = Snapshots(cy.g.steps, segments=segments, host=self.trace == "cpu")
        self.record = None

    def _shape(self, length):
        return (length, 6, self.B, 2 * HALO, self.cy.ny, self.cy.nx)

    def _transfer(self, name, st, frame, family):
        cy = self.cy
        fields, half_mask, offset = (_E, 4, 0) if family == "E" else (_H, 3, 3)
        cy._launch_z(name, 3*self.B*2*HALO, self.B, cy.g.nz+1, cy.nx, *self.interval,
                     HALO, half_mask, *(st[k] for k in fields), frame[offset:offset+3])

    def _advance(self, start, stop, st, acc, record):
        cy = self.cy

        def advance(n, frame):
            if frame is not None:
                self._transfer("hgat", st, frame, "H")
            yield from cy.step_gen(st, n, self.S, self.XY, self.pol, acc, OD=self.OD, W=self.W)
            if frame is not None:
                self._transfer("hgat", st, frame, "E")

        archive = TraceArchive(self._shape(stop - start), cy.dev, dtype=cy.dtype, trace=self.trace) if record else None
        try:
            yield from forward_steps(start, stop, advance, record=archive)
            if archive is not None:
                archive.finish()
        except BaseException:
            if archive is not None:
                archive.close()
            raise
        self.record = archive

    def forward(self):
        cy = self.cy
        st = cy.new_state(self.B)
        self.acc = _accumulator(cy, self.B)
        segmented = len(self.snapshots.bounds) > 1
        for start, stop in self.snapshots.bounds:
            if self.need and segmented:
                self.snapshots.save(start, st)
            yield from self._advance(start, stop, st, self.acc, self.need and not segmented)
        self.final = st if self.need else None

    def report_drift(self):
        self.cy.last_drift = torch.stack([self.final[k].abs().amax() for k in (*_E, *_H)]).amax()

    def backward(self, G):
        cy, S, XY, OD, W, pol = self.cy, self.S, self.XY, self.OD, self.W, self.pol
        a, b = self.interval
        cy.active = self.active
        B, P, N = self.B, cy.g.nz + 1, cy.nx
        st = self.final
        F6 = [st[k] for k in (*_E, *_H)]
        H6 = (False, False, True, True, True, False)  # Ez, Hx, Hy live on half planes
        z = lambda p: torch.zeros((B, p, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        # The material VJP needs only the reconstructed electric curl.
        # The magnetic curl and both cotangent curls stay in shared memory.
        g = [z(P), z(P), z(P - 1)]
        A = _Adjoint(cy, B, XY, OD, W)
        A.gplanes = (a, b)  # the returned gradients live on a..b
        q = [z(P), z(P), z(P - 1)]  # K0 (S g) reused on the reverse sweep
        dt, ks = float(cy.g.courant), cy.g.spec["k_src"]

        def transpose(n, frame, row):
            self._transfer("hsct", st, frame, "E")  # e^{n+1} on the record planes
            yield from A.part1_gen(
                n, G, [st[k] for k in _E]
            )  # magnetic transpose and poles at e^{n+1}
            yield from cy.h_half_gen(st, n, -dt, cpml=False)
            yield "H", (st["Hx"], st["Hy"], st["Hz"])
            if W is not None:  # poles back to J^{n+1/2}, P^n
                cy.pole_update(st, W, dt, 1)
                yield "JS", (st["JSX"], st["JSY"], st["JSZ"])
            self._transfer("hsct", st, frame, "H")  # h^{n+1/2} on the record planes
            src = -float(cy.wave[n]) if a <= ks <= b else 0.0
            for name, arrs in cy.e_half_gen(st, n, S, XY, OD, W, g, -dt, src, -1, None, pol, cpml=False, q=q):
                if name == "g":  # g of step n: exact on a-2..b+2
                    cy.clear_outside(a - 2, b + 2, g, (False, False, True))
                else:
                    cy.clear_outside(a, b, F6, H6)
                yield name, arrs
            yield from A.part2_gen(n, S, XY, g, q)

        segmented = len(self.snapshots.bounds) > 1
        ranges = self.snapshots.replay(st) if segmented else self.snapshots.bounds
        for start, stop in ranges:
            if segmented:
                yield from self._advance(start, stop, st, None, True)
            try:
                cy.clear_outside(a, b, F6, H6)
                with self.record.reverse() as frames:
                    yield from reverse_steps(start, stop, transpose, frames=frames)
            finally:
                if not self.capturing:
                    self.record.close()
                    self.record = None
        if not self.capturing:
            self.report_drift()
            self.final = None
        self.grads = _gradients(A)
        for value in self.grads:
            if value is not None:
                _clear_outside(value, a, b)


class _PlaneVJP(torch.autograd.Function):
    """One first-order material VJP, with a common version and record lifetime."""

    @staticmethod
    def forward(ctx, cy, pol, interval, trace, segments, profile, *inputs):
        need = any(ctx.needs_input_grad[6:])
        ctx.save_for_backward(profile, *inputs)
        values = tuple(None if v is None else v.contiguous() for v in inputs)

        def make_run(arrays, backend=cy):
            sx, sy, sz, xy, od, wx, wy, wz = arrays
            w = None if wx is None else (wx, wy, wz)
            args = backend, (sx, sy, sz), xy, od, w, pol
            if interval is None:
                return _CheckpointRun(*args, need, profile)
            return RevRun(*args, interval, trace, need, segments)

        if cy.graph and interval is not None:
            key = (tuple(v.shape if v is not None else None for v in values), pol, tuple(interval),
                   bool(need), cy.active, torch.cuda.current_stream(cy.dev).cuda_stream)
            cache = cy.__dict__.setdefault("_graphs", {})
            # The backend owns this cache. A strong return edge would let
            # cyclic GC destroy old CUDA graphs inside a later capture.
            graph = graph_run(cache, key, lambda inputs: make_run(inputs, weakref.proxy(cy)), values)
            if graph is not None:
                # A live tape must outlast a temporary simulation object.
                ctx.backend = cy
                ctx.run = graph
                return graph.forward(ctx, values, need)
        ctx.run = make_run(values)
        drain(ctx.run.forward())
        # The returned tensor acquires a reference to ctx. Do not keep
        # that tensor on the tape, even if the caller abandons a solve.
        result, ctx.run.acc = ctx.run.acc, None
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        run = consume(ctx)
        try:
            _ = ctx.saved_tensors
            seed = seed.contiguous()
            if isinstance(run, GraphRun):
                grads = run.backward(seed)
            else:
                drain(run.backward(seed))
                grads = run.grads
            return (None,)*6 + tuple(grads)
        finally:
            if hasattr(ctx, "release"):
                ctx.release()
                ctx.backend = None


def plane_vjp(cy, S, XY, OD, W, pol, *, interval=None, trace="device", segments=1, profile=None):
    inputs = (*S, XY, OD, *((None,)*3 if W is None else W))
    if not torch.is_grad_enabled():
        inputs = tuple(None if v is None else v.detach() for v in inputs)
    return _PlaneVJP.apply(cy, pol, interval, trace, segments, profile, *inputs)
