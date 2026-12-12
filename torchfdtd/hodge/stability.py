"""Admit lossless ADEs by a sufficient norm bound or screen with a matrix-free Ritz estimate."""

import warnings

import numpy as np
import torch

from .metrics import electric
from .stencils import bounds, curl_bound, filtered


def _project(x):
    return tuple(torch.nn.functional.pad(v[:, 1:-1], (0, 0, 0, 0, 1, 1)) for v in x[:2]) + (x[2],)


@torch.no_grad()
def pole_ratio(grid, scales, pairs, poles, iterations=48):
    """Largest Ritz value of the complete lossless operator (S5), per batch item.

    Apply the similar matrix in the diag(N,I) inner product. The small
    tridiagonal alone is materialized. An estimate cannot prove stability.
    """
    from .simulation import curl_e, curl_h

    fit = grid.fit
    w2 = [v for s, v in poles.coefficients]
    weights = [tuple((w * s).sqrt() for w in poles.weights) for s, v in poles.coefficients]

    def apply(v):
        g, _ = curl_h(v[:3])
        j = tuple(sum(row[i] * v[3 + 3 * q + i] for q, row in enumerate(weights)) for i in range(3))
        u = _project(tuple(x - y for x, y in zip(g, filtered(j, poles.m))))
        e = _project(electric(u, scales, fit, pairs))
        c, _ = curl_e(e)
        me = filtered(e, poles.m)
        return c + tuple(
            w2[q] * v[3 + 3 * q + i] - row[i] * me[i] for q, row in enumerate(weights) for i in range(3)
        )

    def metric(v):
        return filtered(v[:3], fit.n0) + v[3:]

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
    previous = tuple(0.0 for _ in u)
    alpha, beta = [], []
    for _ in range(iterations):
        w = apply(v)
        a = dot(w, v)
        r = tuple(t - a * p - q for t, p, q in zip(w, u, previous))
        old = u
        u, v, b = normalize(r)
        previous = tuple(b * t for t in old)
        alpha.append(a.flatten())
        beta.append(b.flatten())
    a, b = (torch.stack(seq, -1).cpu().double() for seq in (alpha, beta))
    tri = torch.diag_embed(a) + torch.diag_embed(b[:, :-1], 1) + torch.diag_embed(b[:, :-1], -1)
    return torch.linalg.eigvalsh(tri)[:, -1] * grid.courant**2 / 4


def check_poles(grid, scales, pairs, poles, local_upper):
    """Bound the coupled block by its diagonal resonance plus a rank-one update."""
    wmax = max(float(w.detach().max()) for w in poles.weights)
    mmax = max(map(abs, bounds(tuple(poles.m))))
    v = np.sqrt([curl_bound(grid.fit.n0)] + [s * wmax * mmax**2 for s, _ in poles.coefficients])
    mat = np.diag([0.0] + [w2 for _, w2 in poles.coefficients])
    mat += np.outer(v, v) * bounds(grid.fit.k0)[1] * local_upper
    ratio = np.linalg.eigvalsh(mat)[-1] * grid.courant**2 / 4
    if ratio < 1:
        return
    ratio = float(pole_ratio(grid, scales, pairs, poles).max())
    if not 0 <= ratio < 0.98:
        raise ValueError(f"Coupled Lorentz CFL estimate {ratio:.6g} exceeds safety limit")
    warnings.warn(
        "Coupled Lorentz CFL screened by Lanczos only. No stability proof for this system.",
        RuntimeWarning,
        stacklevel=3,
    )
