"""Matrix-free inverse electric metric and lossless pole coupling."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import torch
from torch.nn.functional import pad

from .stencils import _shift, bounds, filtered


def tensor_versions(values):
    """Identity and in-place revision, without downloading coefficients.

    An inference tensor has no version counter, so its cache entry must
    never be reused after an unchecked in-place mutation.
    """
    return tuple((id(v), object() if v.is_inference() else v._version) for v in values)


def edge_shapes(shape, batch=1):
    x, y, z = shape
    return tuple((batch, k, y, x) for k in (z + 1, z + 1, z))


def check_edges(edges, shape, device, dtype):
    if (not isinstance(edges, (tuple, list)) or len(edges) != 3
            or not all(isinstance(x, torch.Tensor) and x.ndim == 4 for x in edges)
            or not edges[0].shape[0]):
        raise ValueError("Supply three staggered edge tensors (B,z,y,x)")
    for x, expected in zip(edges, edge_shapes(shape, edges[0].shape[0])):
        if x.shape != expected or x.device != device or x.dtype != dtype:
            raise ValueError(f"Expected edge {expected}, {device}, {dtype}")


def oct_diagonals(t, *, wrap=None):
    """Diagonal of sum(P_o.T T_o P_o)/8, also usable on three pole slopes."""

    def part(axis, bit):
        return sum(t[:, :, o, axis] for o in range(8) if (o >> axis) & 1 == bit)

    def high(axis):
        # The coefficients have no Bloch phase. Continue the last node
        # at an open lateral edge instead of sampling the opposite side.
        v = part(axis, 1)
        if axis == 2:
            return v[:, :-1].roll(-1, 1) if wrap is not None and 2 in wrap else v[:, 1:]
        out = v.roll(-1, -1 - axis)
        if wrap is not None and axis not in wrap:
            out.select(-1 - axis, -1).copy_(v.select(-1 - axis, -1))
        return out

    return ((part(0, 0) + high(0)) / 8, (part(1, 0) + high(1)) / 8,
            (part(2, 0)[:, :-1] + high(2)) / 8)


def octant_pairs(t):
    """Four couplings per xy, xz, yz pair, low bit indexing the first axis."""
    packed = []
    for q, bit in enumerate((4, 2, 1)):
        packed.extend(t[:, :, o, 3 + q] + t[:, :, o + bit, 3 + q] for o in range(8) if not o & bit)
    return torch.stack(packed, 2) / 8


def off_diagonal(g, pairs, *, wrap=None):
    """Gather both incidences and scatter both transposes of each edge pair."""
    x, y, z = g
    staggered = z.shape[1] != x.shape[1]
    z_edges = ((pad(z, (0, 0, 0, 0, 0, 1)), pad(z, (0, 0, 0, 0, 1, 0)))
               if staggered else (z, _shift(z, 2, -1, wrap)))
    left = ((x, _shift(x, 0, -1, wrap)), (y, _shift(y, 1, -1, wrap)), z_edges)
    out = [[0, 0] for _ in g]
    for q, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        for i in range(4):
            u, v = i & 1, i >> 1
            c = pairs[:, :, 4 * q + i]
            out[a][u] = out[a][u] + c * left[b][v]
            out[b][v] = out[b][v] + c * left[a][u]
    (xp, xm), (yp, ym), (zp, zm) = out
    z_out = zp[:, :-1] + zm[:, 1:] if staggered else zp + _shift(zm, 2, 1, wrap)
    return xp + _shift(xm, 0, 1, wrap), yp + _shift(ym, 1, 1, wrap), z_out


def electric(g, scales, fit, pairs=None, *, wrap=None, mirrors=()):
    scaled = tuple(x * s for x, s in zip(g, scales))
    out = tuple(y * s for y, s in zip(filtered(scaled, fit.k0, wrap=wrap, mirrors=mirrors), scales))
    if pairs is not None:
        out = tuple(y + v for y, v in zip(out, off_diagonal(g, pairs, wrap=wrap)))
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
        return self._assemble(g.shape, g.fit, sim.device, sim.dtype)

    def _assemble(self, shape, fit, device, dtype, *, wrap=None):
        kmin = bounds(fit.k0)[0]
        t = self.octants
        if t is not None:
            if self.scales is not None or self.pairs is not None:
                raise ValueError("Supply octants alone or scales with optional pairs")
            nx, ny, nz = shape
            if (
                t.ndim != 6
                or not t.shape[0]
                or t.shape[1:] != (nz + 1, 8, 6, ny, nx)
                or t.dtype != dtype
                or t.device != device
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
                fit.cfl(u)
            return tuple(k.sqrt() for k in oct_diagonals(t, wrap=wrap)), octant_pairs(t), u
        s, o = self.scales, self.pairs
        if s is None:
            raise ValueError("Supply octants or three edge scales")
        check_edges(s, shape, device, dtype)
        if o is not None and (
            o.shape != (*s[0].shape[:2], 12, *s[0].shape[2:])
            or o.dtype != dtype
            or o.device != device
        ):
            raise ValueError("Expected (B,nz+1,12,ny,nx) pairs matching scales")
        with torch.no_grad():
            if o is None:
                radius = (0.0,) * 3
            else:
                if wrap is None:
                    radius = off_diagonal(tuple(torch.ones_like(v) for v in s), o.abs())
                else:
                    # Resident fields store one independent sample per cell.
                    # Take absolute values before summation, including Bloch seams.
                    nz = shape[2]
                    s = tuple(v[:, :nz] for v in s)
                    o = o[:, :nz]
                    radius = off_diagonal(tuple(torch.ones_like(v) for v in s), o.abs(),
                                          wrap=dict.fromkeys(wrap, 1))
            # A sufficient bound for raw coefficients without octant provenance.
            if not all(((v > 0) & (kmin * v.square() > r)).all() for v, r in zip(s, radius)):
                raise ValueError("Cannot certify positive scales and pairs. Supply SPD octants.")
            upper = float(torch.stack([(v.square() + r).max() for v, r in zip(s, radius)]).max())
            fit.cfl(upper)
        return tuple(s), o, upper


@dataclass(frozen=True)
class Lorentz:
    """Shared lossless (strength, omega0**2) in h/c units, spatial edge weights W."""

    coefficients: tuple[tuple[float, float], ...]
    weights: tuple[torch.Tensor, ...]
    m: tuple[float, ...] = (0.0,) * 6

    def validate(self, sim):
        self._validate(sim.grid.shape, sim.grid.courant, sim.device, sim.dtype)

    def _validate(self, shape, courant, device, dtype):
        check_edges(self.weights, shape, device, dtype)
        if not self.coefficients or any(
            not (isfinite(s) and s > 0 and 0 <= w < 4 / courant**2) for s, w in self.coefficients
        ):
            raise ValueError("Positive lossless poles require dt*omega0 < 2")
        if len(self.m) != 6 or not all(map(isfinite, self.m)):
            raise ValueError("M requires six finite coefficients")
        if not torch.stack([(torch.isfinite(w) & (w >= 0)).all() for w in self.weights]).all():
            raise ValueError("Need finite, nonnegative pole weights")


def current(u, state, poles, *, wrap=None, mirrors=()):
    js = tuple(sum(j[i] for p, j in state) for i in range(3))
    return tuple(v - j for v, j in zip(u, filtered(js, poles.m, wrap=wrap, mirrors=mirrors)))


def advance_poles(e, state, poles, dt, *, wrap=None, mirrors=()):
    me = filtered(e, poles.m, wrap=wrap, mirrors=mirrors)
    updated = []
    for (p, j), (s, w2) in zip(state, poles.coefficients):
        p = tuple(a + dt * b for a, b in zip(p, j))
        j = tuple(b + dt * (s * w * v - w2 * a) for b, w, v, a in zip(j, poles.weights, me, p))
        updated.append((p, j))
    return tuple(updated)
