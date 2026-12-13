"""Time ordering and replay shared by resident adjoints.

Physics stays in the forward and transpose callbacks. A callback may yield
intermediate fields at the exact points where a strip exchange is needed.
"""

from __future__ import annotations

import weakref

import torch


def drain(steps):
    """Execute a single domain, where all neighbours are local."""
    for _ in steps:
        pass


def forward_steps(start, stop, advance, *, save=None, record=None, observe=None):
    """Advance absolute steps, recording a local frame once per step."""
    for n in range(start, stop):
        if save is not None:
            save(n)
        frame = None if record is None else record.frame(n - start)
        pending = advance(n, frame)
        if pending is not None:
            yield from pending
        if record is not None:
            record.commit(n - start)
        if observe is not None:
            observe(n)


def reverse_steps(start, stop, transpose, *, frames=None, seeds=None):
    """Consume one frame per step in the exact reverse order."""
    for n in range(stop - 1, start - 1, -1):
        row = None if seeds is None else seeds.index(n)
        frame = None if frames is None else frames[n - start]
        pending = transpose(n, frame, row)
        if pending is not None:
            yield from pending


def binomial_reverse(start, stop, key, slots, *, split, checkpoints, replay, transpose, seeds):
    """Reverse an interval with a bounded number of restart slots.

    Only the right branch consumes a slot. Loop over the left branch so
    recursion depth depends on the budget, never on simulation duration.
    """
    while stop > start:
        if stop - start == 1 or slots == 0:
            def rebuild(n, frame, row):
                replay(key, start, n)
                if n > start:
                    checkpoints.prefetch(key)
                return transpose(n, frame, row)

            yield from reverse_steps(start, stop, rebuild, seeds=seeds)
            return
        middle = start + split(stop - start, slots)
        replay(key, start, middle)
        saved = checkpoints.save()
        try:
            yield from binomial_reverse(middle, stop, saved, slots-1, split=split,
                                        checkpoints=checkpoints, replay=replay,
                                        transpose=transpose, seeds=seeds)
        finally:
            checkpoints.drop(saved)
        stop = middle


class Snapshots:
    """Restart points shared by chunk replay and segmented reconstruction."""

    def __init__(self, steps, *, width=None, segments=1, host=False):
        if width is not None:
            self.bounds = [(n, min(n + width, steps)) for n in range(0, steps, width)]
        else:
            self.bounds = [(i * steps // segments, (i+1) * steps // segments) for i in range(segments)]
        self.host = host
        self.saved = {}

    def save(self, start, state):
        self.saved[start] = {
            key: (torch.empty_like(v, device="cpu", pin_memory=True).copy_(v, non_blocking=True)
                  if self.host else v.clone())
            for key, v in state.items()
        }

    def replay(self, state):
        for start, stop in reversed(self.bounds):
            snapshot = self.saved.pop(start)
            for key, dst in state.items():
                dst.copy_(snapshot[key], non_blocking=True)
            yield start, stop


def consume(ctx, name="run"):
    """Claim an adjoint tape exactly once, including retain_graph=True."""
    run = getattr(ctx, name, None)
    if run is None:
        raise RuntimeError("The record supports one backward pass. Run the forward pass again.")
    setattr(ctx, name, None)
    return run


class _SingleUse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.run = True
        return value

    @staticmethod
    def backward(ctx, seed):
        consume(ctx)
        return seed


def single_use(value):
    return _SingleUse.apply(value) if value.requires_grad else value


class GraphRun:
    """Static graph inputs and results with one outstanding forward lease.

    Capture only device work. Each replay copies updated coefficients in
    and returns owned output tensors, never aliases into the graph pool.
    """

    def __init__(self, make_run, values, drive):
        self.inputs = tuple(None if v is None else v.detach().contiguous().clone() for v in values)
        self.run = make_run(self.inputs)
        self.run.capturing = True
        self.drive = drive
        self.fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fwd):
            drive(self.run.forward())
        self.bwd = self.seed = self.pending = None

    def _release(self, token):
        if self.pending is token:
            self.pending = None

    def forward(self, ctx, inputs, need):
        for dst, src in zip(self.inputs, inputs):
            if dst is not None:
                dst.copy_(src)
        self.fwd.replay()
        if need:
            self.pending = object()
            ctx.release = weakref.finalize(ctx, self._release, self.pending)
        return self.run.acc.clone()

    def backward(self, seed):
        if self.bwd is None:
            self.seed = torch.zeros_like(seed)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.drive(self.run.backward(self.seed))
            self.bwd = graph
        self.seed.copy_(seed)
        self.bwd.replay()
        self.run.report_drift()
        return tuple(None if g is None else g.clone() for g in self.run.grads)


def graph_run(cache, key, make_run, inputs, drive=drain):
    """Warm once. An overlapping forward gets an independent eager tape."""
    if key not in cache:
        cache[key] = None
        return None
    graph = cache[key]
    if graph is not None and graph.pending is not None:
        return None
    if graph is None:
        graph = cache[key] = GraphRun(make_run, inputs, drive)
    return graph
