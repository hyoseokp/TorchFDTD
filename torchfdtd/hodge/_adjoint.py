# Adapted from hyoseokp/SPLG-FDTD at 6a75cfc, MIT. See _kernels.py for copyright and license.
"""Discrete transpose, checkpoint replay, and three-plane time reversal."""

from __future__ import annotations

import numpy as np
import torch
from torch.autograd.function import once_differentiable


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
        for _ in self.part1_gen(*args, **kw):
            pass

    def part2(self, *args, **kw):
        for _ in self.part2_gen(*args, **kw):
            pass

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


class _Run(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Sx, Sy, Sz, XY, OD, Wx, Wy, Wz, cy, pol):
        B = Sx.shape[0]
        S = (Sx.contiguous(), Sy.contiguous(), Sz.contiguous())
        XY = None if XY is None else XY.contiguous()
        OD = None if OD is None else OD.contiguous()
        W = None if Wx is None else (Wx.contiguous(), Wy.contiguous(), Wz.contiguous())
        st = cy.new_state(B)
        buf = cy.buffers(B)
        F, N = cy.dft.shape[1], cy.nx
        acc = torch.zeros((B, F, 2, 2, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        ckpts = []
        need = any(ctx.needs_input_grad[:8])  # forward only (no checkpoints) when no gradient is needed
        for n in range(cy.g.steps):
            if need and n % cy.chunk == 0:
                ckpts.append({k: v.clone() for k, v in st.items()})
            cy.step(st, n, S, XY, pol, acc, buf, OD=OD, W=W)
        ctx.cy, ctx.pol, ctx.ckpts, ctx.OD, ctx.W, ctx.active = cy, pol, ckpts, OD, W, cy.active
        ctx.save_for_backward(*S, XY, OD, Wx, Wy, Wz)
        return acc

    @staticmethod
    @once_differentiable
    def backward(ctx, G):
        cy, pol = ctx.cy, ctx.pol
        cy.active = ctx.active
        Sx, Sy, Sz, XY, *_ = ctx.saved_tensors
        S = (Sx, Sy, Sz)
        B, P, N = Sx.shape[0], cy.g.nz + 1, cy.nx
        G = G.contiguous()
        z = lambda p: torch.zeros((B, p, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        A = _Adjoint(cy, B, XY, ctx.OD, ctx.W)
        buf = cy.buffers(B)
        acc_dummy = torch.zeros((B, cy.dft.shape[1], 2, 2, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        steps = cy.g.steps
        for c in reversed(range(len(ctx.ckpts))):
            n0, n1 = c * cy.chunk, min((c + 1) * cy.chunk, steps)
            st = {k: v_.clone() for k, v_ in ctx.ckpts[c].items()}
            gs, es = [], []
            for n in range(n0, n1):  # recompute the chunk, keeping g of every step
                keep = [z(P), z(P), z(P - 1)]
                cy.step(st, n, S, XY, pol, acc_dummy, buf, keep_g=keep, OD=ctx.OD, W=ctx.W)
                gs.append(keep)
                if ctx.W is not None:
                    es.append([st[k].clone() for k in ("Ex", "Ey", "Ez")])
            for n in reversed(range(n0, n1)):
                A.step(n, S, XY, G, gs[n - n0], es[n - n0] if ctx.W is not None else None)
        dW = A.dW if ctx.W is not None else (None, None, None)
        return A.dS[0], A.dS[1], A.dS[2], A.dXY, A.dOD, *dW, None, None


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


class _Record:
    """Interface record (steps, 6, B, 2 HALO, N, N) of the reverse reconstruction: E^{n+1} (0..2) and H^{n+1/2} (3..5)
    on the record planes of every step. trace="device": one GPU array; trace="cpu": pinned host memory, written and
    read through two GPU blocks of K steps that a side stream copies while the solver runs; trace="auto": the GPU
    when the record takes less than 40% of the free GPU memory (the driver's free memory plus the unused part of
    torch's cache, so that the choice does not flip between runs). A segment of the run records steps n0..n1-1."""

    K = 16

    def __init__(self, cy, interval, B, trace, n0=0, n1=None, capacity=None):
        N, n1 = cy.nx, cy.g.steps if n1 is None else n1
        self.cy, self.B, self.n0, self.steps, (self.a, self.b) = cy, B, n0, n1 - n0, interval
        self.shape = (capacity or self.steps, 6, B, 2 * HALO, cy.ny, N)
        if trace == "auto":
            nbytes = int(np.prod(self.shape)) * torch.empty((), dtype=cy.dtype).element_size()
            free = (
                torch.cuda.mem_get_info(cy.dev)[0]
                + torch.cuda.memory_reserved(cy.dev)
                - torch.cuda.memory_allocated(cy.dev)
            )
            trace = "device" if nbytes < 0.4 * free else "cpu"
        self.trace = trace
        if trace == "device":
            self.buf = torch.empty(self.shape, dtype=cy.dtype, device=cy.dev)
        else:
            self.host = torch.empty(self.shape, dtype=cy.dtype, pin_memory=True)
            self.stage = torch.empty((2, self.K) + self.shape[1:], dtype=cy.dtype, device=cy.dev)
            self.copy = torch.cuda.Stream(device=cy.dev)
            self.ev_ready = [torch.cuda.Event(), torch.cuda.Event()]  # block in stage[i] is complete / loaded
            self.ev_free = [torch.cuda.Event(), torch.cuda.Event()]  # stage[i] may be overwritten
            self.blk_in = [None, None]

    def _slot(self, n):
        return self.buf[n] if self.trace == "device" else self.stage[(n // self.K) % 2, n % self.K]

    def _io(self, name, n, fields, c0, half):
        cy, P, N = self.cy, self.cy.g.nz + 1, self.cy.nx
        hm = sum(1 << c for c, h in enumerate(half) if h)
        cy._launch_z(
            name,
            3 * self.B * 2 * HALO,
            self.B,
            P,
            N,
            self.a,
            self.b,
            HALO,
            hm,
            *fields,
            self._slot(n)[c0 : c0 + 3],
        )

    # forward
    def put(self, n, st, comps):
        """Record E (comps "E", after step n) or H (comps "H", before step n) of step n."""
        n -= self.n0
        if self.trace != "device" and n % self.K == 0 and comps == "H":
            i = (n // self.K) % 2
            if self.blk_in[i] is not None:  # the copy of the block two back must be done
                torch.cuda.current_stream().wait_event(self.ev_free[i])
        if comps == "H":
            self._io("hgat", n, [st[k] for k in _H], 3, (True, True, False))
        else:
            self._io("hgat", n, [st[k] for k in _E], 0, (False, False, True))
            if self.trace != "device" and ((n + 1) % self.K == 0 or n == self.steps - 1):
                i, n0 = (n // self.K) % 2, (n // self.K) * self.K
                self.ev_ready[i].record()
                with torch.cuda.stream(self.copy):
                    self.copy.wait_event(self.ev_ready[i])
                    self.host[n0 : n + 1].copy_(self.stage[i, : n + 1 - n0], non_blocking=True)
                    self.ev_free[i].record(self.copy)
                self.blk_in[i] = n0

    def finish_forward(self):
        if self.trace != "device":
            torch.cuda.current_stream().wait_stream(self.copy)

    # backward
    def _load(self, blk):
        i, n0 = blk % 2, blk * self.K
        n1 = min(n0 + self.K, self.steps)
        with torch.cuda.stream(self.copy):
            self.copy.wait_event(self.ev_free[i])
            self.stage[i, : n1 - n0].copy_(self.host[n0:n1], non_blocking=True)
            self.ev_ready[i].record(self.copy)
        self.blk_in[i] = blk

    def start_backward(self):
        if self.trace != "device":
            for i in range(2):
                self.ev_free[i].record()
            self.blk_in = [None, None]
            self._load((self.steps - 1) // self.K)

    def get(self, n, st, comps):
        """Write the recorded E or H of step n into the record planes of st."""
        n -= self.n0
        if self.trace != "device" and comps == "E" and (n == self.steps - 1 or (n + 1) % self.K == 0):
            blk, i = n // self.K, (n // self.K) % 2
            torch.cuda.current_stream().wait_event(self.ev_ready[i])
            if blk > 0:
                self._load(blk - 1)  # prefetch while this block is used
        if comps == "E":
            self._io("hsct", n, [st[k] for k in _E], 0, (False, False, True))
        else:
            self._io("hsct", n, [st[k] for k in _H], 3, (True, True, False))
            if self.trace != "device" and n % self.K == 0:
                self.ev_free[(n // self.K) % 2].record()


_STATE = (
    "Ex",
    "Ey",
    "Ez",
    "Hx",
    "Hy",
    "Hz",
    "Pex",
    "Pey",
    "Phx",
    "Phy",
    "PX",
    "JX",
    "PY",
    "JY",
    "PZ",
    "JZ",
    "JSX",
    "JSY",
    "JSZ",
)


class RevRun:
    """Forward pass and reverse-reconstruction adjoint of one periodic domain or one strip (dist_yee). The forward
    pass records E and H on HALO planes on each side of a CPML-free interior [a, b] at every step (_Record). The
    backward pass runs the lossless interior backwards in time from the final state with the forward kernels
    (negative time step, source subtracted, no transform), refills the record planes each step, and drives the adjoint
    with the rebuilt g = C^T h (- M sum J); the adjoint itself propagates through the whole domain, CPML included.
    segments > 1: the forward pass keeps only the full state at the starts of `segments` time segments (on the GPU,
    or in host memory with trace="cpu"); the backward pass re-runs each segment from its snapshot to record it, then
    reconstructs it backwards (record memory / segments for one extra forward pass; the reconstruction restarts
    from an exact state in every segment).
    forward() and backward(G) are generators (see CudaYee.step_gen); afterwards self.acc holds the exit-plane DFT
    and self.grads the gradients (exact for Sx, Sy, XY on node planes a..b and Sz on half planes a..b, zero
    elsewhere; with respect to the plane tensors exact on node planes a+1..b)."""

    def __init__(self, cy, S, XY, OD, W, pol, interval, trace, need, segments=1):
        self.cy, self.S, self.XY, self.OD, self.W, self.pol = cy, S, XY, OD, W, pol
        self.interval, self.trace, self.need, self.active = tuple(interval), trace, need, cy.active
        self.B = S[0].shape[0]
        steps = cy.g.steps
        self.seg_len = -(-steps // max(int(segments), 1))
        self.bounds = [(n0, min(n0 + self.seg_len, steps)) for n0 in range(0, steps, self.seg_len)]

    def _snapshot(self, st):
        host = self.trace == "cpu"
        return {
            k: (
                torch.empty(v.shape, dtype=v.dtype, pin_memory=True).copy_(v, non_blocking=True)
                if host
                else v.clone()
            )
            for k, v in st.items()
            if k in _STATE
        }

    def forward(self):
        cy, B, S, XY, OD, W, pol = self.cy, self.B, self.S, self.XY, self.OD, self.W, self.pol
        a, b = self.interval
        st, buf = cy.new_state(B), cy.buffers(B)
        F, N, steps = cy.dft.shape[1], cy.nx, cy.g.steps
        self.acc = torch.zeros((B, F, 2, 2, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        if W is not None and not getattr(
            self, "capturing", False
        ):  # poles must vanish where the record replaces the fields
            if not all((w[:, : a + 1] == 0).all() and (w[:, b:] == 0).all() for w in W):
                raise ValueError("Pole weights must vanish outside the reconstructed interior")
        segmented = len(self.bounds) > 1
        rec = _Record(cy, (a, b), B, self.trace) if self.need and not segmented else None
        self.snaps = []
        for n in range(steps):
            if self.need and segmented and n % self.seg_len == 0:
                self.snaps.append(self._snapshot(st))
            if rec is not None:
                rec.put(n, st, "H")  # h^{n+1/2}, before the step
            yield from cy.step_gen(st, n, S, XY, pol, self.acc, buf, OD=OD, W=W)
            if rec is not None:
                rec.put(n, st, "E")  # e^{n+1}
        if rec is not None:
            rec.finish_forward()
        self.rec = rec
        self.final = st if self.need else None

    def _record_segment(self, k, st, buf):
        """Re-run segment k from its snapshot (st ends in the exact state of the segment end) and record it."""
        cy, B = self.cy, self.B
        n0, n1 = self.bounds[k]
        for name, v in self.snaps[k].items():
            st[name].copy_(v, non_blocking=True)
        rec = _Record(cy, self.interval, B, self.trace, n0, n1, self.seg_len)
        dummy = torch.zeros(
            (B, cy.dft.shape[1], 2, 2, cy.ny, cy.nx), device=cy.dev, dtype=cy.dtype
        )  # DFT not kept
        for n in range(n0, n1):
            rec.put(n, st, "H")
            yield from cy.step_gen(st, n, self.S, self.XY, self.pol, dummy, buf, OD=self.OD, W=self.W)
            rec.put(n, st, "E")
        rec.finish_forward()
        self.rec = rec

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
        for k in reversed(range(len(self.bounds))):
            n0, n1 = self.bounds[k]
            if len(self.bounds) > 1:
                yield from self._record_segment(k, st, buf)
            rec = self.rec
            cy.clear_outside(a, b, F6, H6)  # only the interior is rebuilt
            rec.start_backward()
            for n in reversed(range(n0, n1)):
                rec.get(n, st, "E")  # e^{n+1} on the record planes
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
                rec.get(n, st, "H")  # h^{n+1/2} on the record planes
                src = -float(cy.wave[n]) if a <= ks <= b else 0.0
                for name, arrs in cy.e_half_gen(st, n, S, XY, OD, W, g, -dt, src, -1, None, pol, Pe=Pe, q=q):
                    if name == "g":  # g of step n: exact on a-2..b+2
                        cy.clear_outside(a - 2, b + 2, g, (False, False, True))
                    else:
                        cy.clear_outside(a, b, F6, H6)
                    yield name, arrs
                yield from A.part2_gen(n, S, XY, g, q)
            self.drift = (
                torch.stack([st[k].abs().amax() for k in (*_E, *_H)]).amax()
                if k == 0 and not getattr(self, "capturing", False)
                else None
            )
        cy.last_drift = self.drift  # the initial state is zero
        for d in A.dS:  # exact for Sx, Sy, XY on node planes a..b and
            _clear_outside(d, a, b)  # Sz on half planes a..b
        if A.dXY is not None:
            _clear_outside(A.dXY, a, b)
        if A.dOD is not None:
            _clear_outside(A.dOD, a, b)
        dW = (None, None, None)
        if W is not None:
            for d in A.dW:
                _clear_outside(d, a, b)
            dW = A.dW
        self.grads = (A.dS[0], A.dS[1], A.dS[2], A.dXY, A.dOD, *dW)
        self.final = self.rec = self.snaps = None


def _drive_plain(gen):
    for _ in gen:
        pass


def record_on_device(cy, B, trace):
    """The choice of _Record for trace ("device", "cpu", "auto"), made before any capture (it queries free memory)."""
    if trace != "auto":
        return trace == "device"
    shape = (cy.g.steps, 6, B, 2 * HALO, cy.ny, cy.nx)
    nbytes = int(np.prod(shape)) * torch.empty((), dtype=cy.dtype).element_size()
    free = (
        torch.cuda.mem_get_info(cy.dev)[0]
        + torch.cuda.memory_reserved(cy.dev)
        - torch.cuda.memory_allocated(cy.dev)
    )
    return nbytes < 0.4 * free


class GraphRun:
    """One RevRun (single GPU, record on the device, one segment) whose forward and backward time loops are captured
    as CUDA graphs and replayed, so the ~10^4 kernel launches of a pass cost no host time. The run reads its inputs
    from static tensors (set_inputs copies new values in) and writes acc, the final state, the record and the
    gradients into tensors owned by the graphs, so callers copy what they keep. The kernels and their arguments are
    those of the eager run. drive(gen) runs a pass generator (the mirror exchange of a quarter, or nothing)."""

    def __init__(self, cy, S, XY, OD, W, pol, interval, need, drive):
        st = lambda t: None if t is None else t.detach().clone().contiguous()
        self.cy, self.need, self.drive = cy, need, drive
        self.S, self.XY, self.OD = [st(t) for t in S], st(XY), st(OD)
        self.W = None if W is None else [st(t) for t in W]
        self.run = RevRun(cy, self.S, self.XY, self.OD, self.W, pol, interval, "device", need, 1)
        self.run.capturing = True
        self.fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fwd):
            drive(self.run.forward())
        self.acc, self.final, self.rec = self.run.acc, self.run.final, self.run.rec
        self.bwd, self.G, self.grads, self.pending = None, None, None, False

    def set_inputs(self, S, XY, OD, W):
        for d, s in zip(self.S, S):
            d.copy_(s)
        for d, s in ((self.XY, XY), (self.OD, OD)):
            if d is not None:
                d.copy_(s)
        if self.W is not None:
            for d, s in zip(self.W, W):
                d.copy_(s)

    def forward(self):
        self.fwd.replay()
        self.pending = self.need

    def backward(self, G):
        if self.bwd is None:
            self.G = torch.zeros_like(G)
            self.run.final, self.run.rec = self.final, self.rec
            self.bwd = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.bwd):
                self.drive(self.run.backward(self.G))
            self.grads = self.run.grads
        self.G.copy_(G)
        self.bwd.replay()
        self.pending = False
        self.cy.last_drift = torch.stack([self.final[k].abs().amax() for k in (*_E, *_H)]).amax()


def graph_run(cy, S, XY, OD, W, pol, interval, trace, need, segments, drive=_drive_plain):
    """The GraphRun of this configuration with its inputs set and its forward pass replayed, or None when the eager
    RevRun is used instead: graphs off, segments > 1, a record in host memory, the first call of a
    configuration (run eagerly, which warms up every kernel and allocation before the capture), or a gradient pass of
    this configuration still waiting for its backward."""
    if not cy.graph or segments != 1 or not record_on_device(cy, S[0].shape[0], trace):
        return None
    key = (
        S[0].shape,
        XY is None,
        OD is None,
        W is None,
        pol,
        tuple(interval),
        bool(need),
        cy.active,
        cy.nx,
        cy.ny,
    )
    cache = cy.__dict__.setdefault("_graphs", {})
    if key not in cache:
        cache[key] = None  # seen once: eager now, captured on the next call
        return None
    gr = cache[key]
    if gr is not None and gr.pending:
        return None
    if gr is None:
        gr = cache[key] = GraphRun(cy, S, XY, OD, W, pol, interval, need, drive)
    gr.set_inputs(S, XY, OD, W)
    gr.forward()
    return gr


class _RunRev(torch.autograd.Function):
    """The same scheme and gradient as _Run, with the reverse reconstruction of the production adjoint (RevRun) in
    place of checkpoints."""

    @staticmethod
    def forward(ctx, Sx, Sy, Sz, XY, OD, Wx, Wy, Wz, cy, pol, interval, trace, segments):
        S = (Sx.contiguous(), Sy.contiguous(), Sz.contiguous())
        XY = None if XY is None else XY.contiguous()
        OD = None if OD is None else OD.contiguous()
        W = None if Wx is None else (Wx.contiguous(), Wy.contiguous(), Wz.contiguous())
        need = any(ctx.needs_input_grad[:8])
        ctx.save_for_backward(*S, XY, OD, Wx, Wy, Wz)
        gr = graph_run(cy, S, XY, OD, W, pol, interval, trace, need, segments)
        if gr is not None:
            ctx.run = gr
            return gr.acc.clone()
        run = RevRun(cy, S, XY, OD, W, pol, interval, trace, need, segments)
        for _ in run.forward():
            pass
        ctx.run = run
        return run.acc

    @staticmethod
    @once_differentiable
    def backward(ctx, G):
        _ = ctx.saved_tensors  # check tensor versions before reusing the record
        run, ctx.run = ctx.run, None
        if run is None:
            raise RuntimeError("The reverse record supports one backward pass. Run the forward pass again.")
        if isinstance(run, GraphRun):
            run.backward(G.contiguous())
            return (*[None if g is None else g.clone() for g in run.grads], None, None, None, None, None)
        for _ in run.backward(G.contiguous()):
            pass
        return (*run.grads, None, None, None, None, None)
