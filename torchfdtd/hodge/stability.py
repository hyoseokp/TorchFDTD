"""Admit lossless ADEs by a sufficient norm bound or screen with a matrix-free Ritz estimate."""

from copy import copy
import warnings

import numpy as np
import torch

from .metrics import electric
from .stencils import bounds, curl_bound, filtered


def _project(x):
    return tuple(torch.nn.functional.pad(v[:, 1:-1], (0, 0, 0, 0, 1, 1)) for v in x[:2]) + (x[2],)


def _cuda_products(backend, scales, pairs, poles):
    """Reuse the production stencil kernels in the *lossless* spectral problem."""
    from .cuda import _check

    cy = copy(backend)
    cy.active = None
    if cy.open_cpml:
        # The lossless Ritz problem has PEC ends even for a driven CPML run.
        cy.k = cy._kernels(False)
    _check(cy, scales, None, pairs, poles.weights, "x")
    s = tuple(x.contiguous() for x in scales)
    o = pairs.contiguous() if pairs is not None else None
    cy.ae, cy.ah = torch.zeros_like(cy.ae), torch.zeros_like(cy.ah)
    batch, planes, _, width = s[0].shape

    def metric(h):
        result = tuple(torch.empty_like(v) for v in h)
        cy._launch("f4", batch, planes, width, -1.0, None, None, None, *h, cy.wn, 1, *result)
        return result

    def apply(h, j):
        # CPML aux pointers are unused when a=0. The electric half step
        # starts at zero with unit step, zero source and no observation.
        e = tuple(torch.zeros_like(x) for x in s)
        g = tuple(torch.empty_like(x) for x in s)
        c = tuple(torch.empty_like(x) for x in h)
        st = dict(zip(("Hx", "Hy", "Hz", "JSX", "JSY", "JSZ", "Ex", "Ey", "Ez"), (*h, *j, *e)))
        cy.e_half(st, 0, s, None, o, poles.weights, g, 1.0, 0.0, -1, None, "x", Pe=(None, None))
        cy._launch("f3", batch, planes, width, *e, None, None, cy.bh, cy.ah, *c)
        me = cy.mapply(*e) if cy.wm is not None else e
        return c, me

    return apply, metric


@torch.no_grad()
def pole_ratio(grid, scales, pairs, poles, iterations=48, *, backend=None):
    """Largest Ritz value of the complete lossless operator (S5), per batch item.

    Apply the similar matrix in the diag(N,I) inner product. The small
    tridiagonal alone is materialized. An estimate cannot prove stability.
    """
    from .simulation import curl_e, curl_h

    fit = grid.fit
    w2 = [v for s, v in poles.coefficients]
    weights = [tuple((w * s).sqrt() for w in poles.weights) for s, v in poles.coefficients]

    def field(h, j):
        g, _ = curl_h(h)
        u = _project(tuple(x - y for x, y in zip(g, filtered(j, poles.m))))
        e = _project(electric(u, scales, fit, pairs))
        c, _ = curl_e(e)
        return c, filtered(e, poles.m)

    def magnetic(h):
        return filtered(h, fit.n0)

    if backend is not None:
        field, magnetic = _cuda_products(backend, scales, pairs, poles)

    def apply(v):
        j = tuple(
            sum(row[i] * v[3 + 3 * q + i] for q, row in enumerate(weights)).contiguous() for i in range(3)
        )
        c, me = field(v[:3], j)
        return c + tuple(
            w2[q] * v[3 + 3 * q + i] - row[i] * me[i] for q, row in enumerate(weights) for i in range(3)
        )

    def metric(v):
        return magnetic(v[:3]) + v[3:]

    def dot(v, w):
        return sum((a * b).sum((1, 2, 3), keepdim=True) for a, b in zip(v, w))

    def normalize(v):
        w = metric(v)
        norm = dot(v, w).clamp_min(1e-30).sqrt()
        return tuple(t / norm for t in v), tuple(t / norm for t in w), norm

    x, y, z = scales
    gen = torch.Generator(device=x.device).manual_seed(2718)
    u, v, _ = normalize(
        tuple(
            torch.randn(t.shape, generator=gen, dtype=x.dtype, device=x.device)
            for t in (z, z, x) + tuple(scales) * len(w2)
        )
    )
    previous = tuple(torch.zeros_like(t) for t in u)
    alpha, beta = [], []

    def step():
        w = apply(v)
        a = dot(w, v)
        r = tuple(t - a * p - q for t, p, q in zip(w, u, previous))
        next_u, next_v, b = normalize(r)
        # Stable input addresses let us replay one iteration without capturing
        # the full Krylov history. Keep the old u until previous is updated.
        for dst, src in zip(previous, u):
            torch.mul(src, b, out=dst)
        for dst, src in zip(u + v, next_u + next_v):
            dst.copy_(src)
        return a.flatten(), b.flatten()

    graph = None
    for i in range(iterations):
        if i == 2 and backend is not None and backend.graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                values = step()
        if graph is not None:
            graph.replay()
            a, b = (t.clone() for t in values)
        else:
            a, b = step()
        alpha.append(a)
        beta.append(b)
    a, b = (torch.stack(seq, -1).cpu().double() for seq in (alpha, beta))
    tri = torch.diag_embed(a) + torch.diag_embed(b[:, :-1], 1) + torch.diag_embed(b[:, :-1], -1)
    return torch.linalg.eigvalsh(tri)[:, -1] * grid.courant**2 / 4


def pole_bound(fit, poles, local_upper):
    """Sufficient bound independent of the particular exterior or pole support."""
    wmax = float(torch.stack([w.detach().max() for w in poles.weights]).max())
    mmax = max(map(abs, bounds(tuple(poles.m))))
    v = np.sqrt([curl_bound(fit.n0)] + [s * wmax * mmax**2 for s, _ in poles.coefficients])
    mat = np.diag([0.0] + [w2 for _, w2 in poles.coefficients])
    mat += np.outer(v, v) * bounds(fit.k0)[1] * local_upper
    return np.linalg.eigvalsh(mat)[-1] * fit.courant**2 / 4


def check_poles(grid, scales, pairs, poles, local_upper, *, backend=None):
    """Bound the coupled block by its diagonal resonance plus a rank-one update."""
    ratio = pole_bound(grid.fit, poles, local_upper)
    if ratio < 1:
        return
    ratio = float(pole_ratio(grid, scales, pairs, poles, backend=backend).max())
    if not 0 <= ratio < 0.98:
        raise ValueError(f"Coupled Lorentz CFL estimate {ratio:.6g} exceeds safety limit")
    warnings.warn(
        "Coupled Lorentz CFL screened by Lanczos only. No stability proof for this system.",
        RuntimeWarning,
        stacklevel=3,
    )
