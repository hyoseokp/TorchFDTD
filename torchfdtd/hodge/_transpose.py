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
            Pex=z(cy.ne),
            Pey=z(cy.ne),
            Phx=z(cy.nh),
            Phy=z(cy.nh),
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
        self.cb = [z(P - 1), z(P - 1), z(P)]
        self.db = [z(P - 1), z(P - 1)]  # dEy_bar, dEx_bar on half planes
        self.t = [z(P), z(P), z(P - 1)] if W is not None and cy.wm is not None else None
        self.gb = [z(P), z(P), z(P - 1)]
        self.dh = [z(P), z(P)]  # dHy_bar, dHx_bar on node planes

    def step(self, n, S, XY, G, g, e=None):
        """Transpose of forward step n, given g = C^T h (- M sum J) of that step (and its new e with poles)."""
        self.part1(n, G, e)
        self.part2(n, S, XY, g)

    def part1(self, *args, **kw):
        drain(self.part1_gen(*args, **kw))

    def part2(self, *args, **kw):
        drain(self.part2_gen(*args, **kw))

    def part1_gen(self, n, G, e=None):
        """F4^T, F3^T (with the transform adjoint) and, with poles, the pole transpose (needs the forward e^{n+1})."""
        cy, B, P, N, adj = self.cy, self.B, self.P, self.N, self.adj
        cb, db = self.cb, self.db
        # F4^T: cbar = -dt N0 Hbar
        cy._launch(
            "f4",
            B,
            P,
            N,
            float(cy.g.courant),
            adj["Hx"],
            adj["Hy"],
            adj["Hz"],
            adj["Hx"],
            adj["Hy"],
            adj["Hz"],
            cy.wn,
            1,
            cb[0],
            cb[1],
            cb[2],
        )
        yield "cb", cb
        # F3^T (+ DFT adjoint of step n on plane km)
        cy._launch("a3a", B, P, N, adj["Phx"], adj["Phy"], cy.bh, cy.ah, cb[0], cb[1], db[0], db[1])
        cy._launch(
            "a3b",
            B,
            P,
            N,
            adj["Ex"],
            adj["Ey"],
            adj["Ez"],
            cb[0],
            cb[1],
            cb[2],
            db[0],
            db[1],
            cy.ah,
            cy.g.spec["k_mon"],
            cy.dft.shape[1],
            cy.dft[n],
            G,
        )
        if self.W is not None:
            PJb = (adj["PX"], adj["JX"], adj["PY"], adj["JY"], adj["PZ"], adj["JZ"])
            if cy.wm is None:
                cy._launch_q(
                    "adea",
                    B,
                    P,
                    N,
                    float(cy.g.courant),
                    cy.ade_coef,
                    *e,
                    *self.W,
                    adj["Ex"],
                    adj["Ey"],
                    adj["Ez"],
                    *PJb,
                    *self.dW,
                )
            else:  # Ebar += M (dt sum S W Jbar), drive M e on the fly
                cy._launch_q(
                    "adeam",
                    B,
                    P,
                    N,
                    float(cy.g.courant),
                    cy.ade_coef,
                    cy.wm,
                    *e,
                    *self.W,
                    *self.t,
                    *PJb,
                    *self.dW,
                )
                yield "t", self.t
                cy.mapply(*self.t, out=[adj["Ex"], adj["Ey"], adj["Ez"]], acc=True)
        yield "Ebar", (adj["Ex"], adj["Ey"], adj["Ez"])

    def part2_gen(self, n, S, XY, g, q=(None, None, None)):
        """F2^T (+ octant couplings), the transpose of the J subtraction, F1^T."""
        cy, B, P, N, adj = self.cy, self.B, self.P, self.N, self.adj
        gb, dh, dS = self.gb, self.dh, self.dS
        gx, gy, gz = g
        dt = float(cy.g.courant)
        for k in ("Ex", "Ey"):  # transpose of the PEC mask of F2
            if not cy.open_cpml:
                adj[k][:, 0].zero_()
            adj[k][:, -1].zero_()
        # F2^T with vbar = dt Ebar
        cy._launch(
            "a2c",
            B,
            P,
            N,
            dt,
            adj["Ex"],
            adj["Ey"],
            adj["Ez"],
            *S,
            XY,
            gx,
            gy,
            gz,
            cy.wk,
            gb[0],
            gb[1],
            gb[2],
            dS[0],
            dS[1],
            dS[2],
            self.dXY,
            *q,
            *self.gplanes,
        )
        if self.OD is not None:
            cy._launch(
                "o3a",
                B,
                P,
                N,
                self.OD,
                adj["Ex"],
                adj["Ey"],
                adj["Ez"],
                gx,
                gy,
                gz,
                gb[0],
                gb[1],
                gb[2],
                self.dOD,
                dt,
            )
        yield "gbar", gb
        if self.W is not None:  # Jbar_q -= M gbar
            if cy.wm is None:
                cy._launch_q("jsuba", B, P, N, gb[0], gb[1], gb[2], adj["JX"], adj["JY"], adj["JZ"])
            else:
                cy._launch_q("jsubam", B, P, N, gb[0], gb[1], gb[2], cy.wm, adj["JX"], adj["JY"], adj["JZ"])
        # F1^T
        cy._launch("a1a", B, P, N, adj["Pex"], adj["Pey"], cy.be, cy.ae, gb[0], gb[1], dh[0], dh[1])
        cy._launch("a1b", B, P, N, adj["Hx"], adj["Hy"], adj["Hz"], gb[0], gb[1], gb[2], dh[0], dh[1], cy.ae)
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

    def _step(self, st, n, acc, buf, keep=None):
        if self.profile is not None:
            self.cy.gstep(st, n, self.S, self.OD, self.profile, acc, buf, keep)
        else:
            self.cy.step(st, n, self.S, self.XY, self.pol, acc, buf, keep_g=keep, OD=self.OD, W=self.W)

    def forward(self):
        cy = self.cy
        st, buf = cy.new_state(self.B), cy.buffers(self.B)
        self.acc = _accumulator(cy, self.B)

        def save(n):
            if n % cy.chunk == 0:
                self.snapshots.save(n, st)

        yield from forward_steps(0, cy.g.steps, lambda n, _: self._step(st, n, self.acc, buf),
                                 save=save if self.need else None)
        if self.profile is not None:
            cy.damp_exit(self.acc)

    def backward(self, G):
        cy = self.cy
        cy.active = self.active
        st, buf = cy.new_state(self.B), cy.buffers(self.B)
        adj = _Adjoint(cy, self.B, self.XY, self.OD, self.W)
        curls = [tuple(torch.empty_like(g) for g in buf["g"]) for _ in range(min(cy.chunk, cy.g.steps))]
        electric = None if self.W is None else [tuple(torch.empty_like(st[k]) for k in _E) for _ in curls]

        def replay(n, _):
            row = n - start
            self._step(st, n, None, buf, curls[row])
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

    def _advance(self, start, stop, st, buf, acc, record):
        cy = self.cy

        def advance(n, frame):
            if frame is not None:
                self._transfer("hgat", st, frame, "H")
            yield from cy.step_gen(st, n, self.S, self.XY, self.pol, acc, buf, OD=self.OD, W=self.W)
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
        st, buf = cy.new_state(self.B), cy.buffers(self.B)
        self.acc = _accumulator(cy, self.B)
        segmented = len(self.snapshots.bounds) > 1
        for start, stop in self.snapshots.bounds:
            if self.need and segmented:
                self.snapshots.save(start, st)
            yield from self._advance(start, stop, st, buf, self.acc, self.need and not segmented)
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
        Pe, Ph = (z(cy.ne), z(cy.ne)), (z(cy.nh), z(cy.nh))  # CPML auxiliaries: zero off the CPML
        buf = cy.buffers(B)
        g = buf["g"]
        cx, cyy, cz = buf["c"]
        A = _Adjoint(cy, B, XY, OD, W)
        A.gplanes = (a, b)  # the returned gradients live on a..b
        q = [z(P), z(P), z(P - 1)]  # K0 (S g) of the rebuilt step, shared with A2C
        dt, ks = float(cy.g.courant), cy.g.spec["k_src"]

        def transpose(n, frame, row):
            self._transfer("hsct", st, frame, "E")  # e^{n+1} on the record planes
            yield from A.part1_gen(
                n, G, [st[k] for k in _E]
            )  # adjoint F4^T, F3^T (+ poles, with e^{n+1})
            cy._launch(
                "f3", B, P, N, st["Ex"], st["Ey"], st["Ez"], Ph[0], Ph[1], cy.bh, cy.ah, cx, cyy, cz
            )
            yield "c", (cx, cyy, cz)
            cy._launch(
                "f4", B, P, N, -dt, st["Hx"], st["Hy"], st["Hz"], cx, cyy, cz, cy.wn, 0, cx, cyy, cz
            )
            yield "H", (st["Hx"], st["Hy"], st["Hz"])
            if W is not None:  # poles back to J^{n+1/2}, P^n
                cy.pole_update(st, W, dt, 1)
                yield "JS", (st["JSX"], st["JSY"], st["JSZ"])
            self._transfer("hsct", st, frame, "H")  # h^{n+1/2} on the record planes
            src = -float(cy.wave[n]) if a <= ks <= b else 0.0
            for name, arrs in cy.e_half_gen(st, n, S, XY, OD, W, g, -dt, src, -1, None, pol, Pe=Pe, q=q):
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
                yield from self._advance(start, stop, st, buf, None, True)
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
