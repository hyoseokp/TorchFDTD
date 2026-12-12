"""Matrix-free inverse electric metric and lossless pole coupling."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import torch
from torch.nn.functional import pad

from .stencils import bounds, filtered


def oct_diagonals(t):
    """Diagonal of sum(P_o.T T_o P_o)/8, also usable on three pole slopes."""

    def part(axis, bit):
        return sum(t[:, :, o, axis] for o in range(8) if (o >> axis) & 1 == bit)

    return (
        (part(0, 0) + part(0, 1).roll(-1, -1)) / 8,
        (part(1, 0) + part(1, 1).roll(-1, -2)) / 8,
        (part(2, 0)[:, :-1] + part(2, 1)[:, 1:]) / 8,
    )


def octant_pairs(t):
    """Four couplings per xy, xz, yz pair, low bit indexing the first axis."""
    packed = []
    for q, bit in enumerate((4, 2, 1)):
        packed.extend(t[:, :, o, 3 + q] + t[:, :, o + bit, 3 + q] for o in range(8) if not o & bit)
    return torch.stack(packed, 2) / 8


def off_diagonal(g, pairs):
    """Gather both incidences and scatter both transposes of each edge pair."""
    x, y, z = g
    left = ((x, x.roll(1, -1)), (y, y.roll(1, -2)), (pad(z, (0, 0, 0, 0, 0, 1)), pad(z, (0, 0, 0, 0, 1, 0))))
    out = [[0, 0] for _ in g]
    for q, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        for i in range(4):
            u, v = i & 1, i >> 1
            c = pairs[:, :, 4 * q + i]
            out[a][u] = out[a][u] + c * left[b][v]
            out[b][v] = out[b][v] + c * left[a][u]
    (xp, xm), (yp, ym), (zp, zm) = out
    return xp + xm.roll(-1, -1), yp + ym.roll(-1, -2), zp[:, :-1] + zm[:, 1:]


def electric(g, scales, fit, pairs=None):
    scaled = tuple(x * s for x, s in zip(g, scales))
    out = tuple(y * s for y, s in zip(filtered(scaled, fit.k0), scales))
    if pairs is not None:
        out = tuple(y + v for y, v in zip(out, off_diagonal(g, pairs)))
    return out


def _positive(a, b, c, d, e, f):
    """Sylvester criterion for the packed symmetric tensor."""
    det = (a * b - d * d) * c + (2 * d * e - a * f) * f - b * e * e
    return (a > 0) & (a * b > d * d) & (det > 0)


@dataclass(frozen=True)
class Metric:
    """Supply octants or assembled S and O. index is the physical maximum n,
    which is not recoverable from corrected anisotropic coefficients.
    """

    index: float
    octants: torch.Tensor | None = None
    scales: tuple[torch.Tensor, ...] | None = None
    pairs: torch.Tensor | None = None

    def assemble(self, sim):
        g = sim.grid
        g.fit.validate(g.dx, g.courant, g.wavelengths, self.index)
        kmin = bounds(g.fit.k0)[0]
        t = self.octants
        if t is not None:
            if self.scales is not None or self.pairs is not None:
                raise ValueError("Supply octants alone or scales with optional pairs")
            nx, ny, nz = g.shape
            if (
                t.ndim != 6
                or not t.shape[0]
                or t.shape[1:] != (nz + 1, 8, 6, ny, nx)
                or t.dtype != sim.dtype
                or t.device != sim.device
            ):
                raise ValueError("Expected (B,nz+1,8,6,ny,nx) octants matching the simulation")
            with torch.no_grad():
                # T > (1-min K0) diag(T) covers the small SiN fit undershoot.
                a, b, c, d, e, f = t.unbind(3)
                u = 1.001  # also absorbs the reference eigensolver's clamp tolerance
                ok = _positive(kmin * a, kmin * b, kmin * c, d, e, f) & _positive(
                    u - a, u - b, u - c, -d, -e, -f
                )
                if not ok.all():
                    raise ValueError("Octants must be positive definite and vacuum capped")
                g.fit.cfl(u)
            return tuple(k.sqrt() for k in oct_diagonals(t)), octant_pairs(t), u
        s, o = self.scales, self.pairs
        if s is None:
            raise ValueError("Supply octants or three edge scales")
        sim._check_edges(s)
        if o is not None and (
            o.shape != (*s[0].shape[:2], 12, *s[0].shape[2:])
            or o.dtype != sim.dtype
            or o.device != sim.device
        ):
            raise ValueError("Expected (B,nz+1,12,ny,nx) pairs matching scales")
        with torch.no_grad():
            if o is None:
                radius = (0.0,) * 3
            else:
                radius = off_diagonal(tuple(torch.ones_like(v) for v in s), o.abs())
            # A sufficient bound for raw coefficients without octant provenance.
            if not all(((v > 0) & (kmin * v.square() > r)).all() for v, r in zip(s, radius)):
                raise ValueError("Cannot certify positive scales and pairs. Supply SPD octants.")
            upper = float(torch.stack([(v.square() + r).max() for v, r in zip(s, radius)]).max())
            g.fit.cfl(upper)
        return tuple(s), o, upper


@dataclass(frozen=True)
class Lorentz:
    """Shared lossless (strength, omega0**2) in h/c units, spatial edge weights W."""

    coefficients: tuple[tuple[float, float], ...]
    weights: tuple[torch.Tensor, ...]
    m: tuple[float, ...] = (0.0,) * 6

    def validate(self, sim):
        sim._check_edges(self.weights)
        if not self.coefficients or any(
            not (isfinite(s) and s > 0 and 0 <= w < 4 / sim.grid.courant**2) for s, w in self.coefficients
        ):
            raise ValueError("Positive lossless poles require dt*omega0 < 2")
        if len(self.m) != 6 or not all(map(isfinite, self.m)):
            raise ValueError("M requires six finite coefficients")
        if not torch.stack([(torch.isfinite(w) & (w >= 0)).all() for w in self.weights]).all():
            raise ValueError("Need finite, nonnegative pole weights")


def current(u, state, poles):
    js = tuple(sum(j[i] for p, j in state) for i in range(3))
    return tuple(v - j for v, j in zip(u, filtered(js, poles.m)))


def advance_poles(e, state, poles, dt):
    me = filtered(e, poles.m)
    updated = []
    for (p, j), (s, w2) in zip(state, poles.coefficients):
        p = tuple(a + dt * b for a, b in zip(p, j))
        j = tuple(b + dt * (s * w * v - w2 * a) for b, w, v, a in zip(j, poles.weights, me, p))
        updated.append((p, j))
    return tuple(updated)
