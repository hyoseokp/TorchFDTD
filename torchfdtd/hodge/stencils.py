"""Cubic Maxwell filters in cell units. See docs/HODGE.md and Supplementary Note 1."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from math import comb, isfinite, isclose

import numpy as np
import torch
from torch.nn.functional import pad

from ..boundaries import is_nodal


def symbol(c, p, a, b):
    """Arguments are squared Yee wave numbers, each in [0, 4]."""
    return (
        1
        + c[0] * p
        + c[1] * (a + b)
        + c[2] * p * p
        + c[3] * (a * a + b * b)
        + c[4] * p * (a + b)
        + c[5] * a * b
    )


@lru_cache(maxsize=128)
def weights(c):
    """Expand the infinite-lattice polynomial before imposing the z cut."""
    p, t, pp, tt, pt, ab = c
    return (
        1 + 2 * p + 4 * t + 6 * pp + 12 * tt + 8 * pt + 4 * ab,
        -p - 4 * pp - 4 * pt,
        pp,
        -t - 4 * tt - 2 * pt - 2 * ab,
        tt,
        pt,
        ab,
    )


def _shift(x, axis, offset, wrap=None):
    """Neighbour in (B,z,y,x). Cut outside open faces and phase a Bloch seam once."""
    if wrap is None:
        if axis != 2:
            return x.roll(-offset, -1 - axis)
        n = x.shape[1]
        return pad(x, (0, 0, 0, 0, 2, 2))[:, 2 + offset : 2 + offset + n]
    dim = -1 - axis
    y = x.roll(-offset, dim)
    phase = wrap.get(axis, 0)
    if phase != 1:
        edge = y.narrow(dim, -offset if offset > 0 else 0, abs(offset))
        if not phase:
            edge.zero_()
        else:
            edge.mul_(phase if offset > 0 else 1 / phase)
    return y


def stencil(x, c, axis, *, wrap=None):
    """Apply a self-adjoint 25-point component filter to (B,z,y,x)."""
    if not 0 <= axis < 3:
        raise ValueError("axis must be 0, 1 or 2")
    w = weights(tuple(c))
    if not any(w[1:]):
        return x
    a, b = (axis + 1) % 3, (axis + 2) % 3
    out = w[0] * x
    for sign in (-1, 1):
        u = _shift(x, axis, sign, wrap)
        v = _shift(x, a, sign, wrap)
        out = out + w[1] * u + w[2] * _shift(x, axis, 2 * sign, wrap)
        out = out + w[3] * (v + _shift(x, b, sign, wrap))
        out = out + w[4] * (_shift(x, a, 2 * sign, wrap) + _shift(x, b, 2 * sign, wrap))
        for other in (-1, 1):
            out = out + w[5] * (_shift(u, a, other, wrap) + _shift(u, b, other, wrap))
            out = out + w[6] * _shift(v, b, other, wrap)
    return out


def _mirror(x, family, component, walls):
    """Extend a weighted curl by its two ghost samples on each mirror axis.

    PMC keeps the end node, while an antisymmetric upper node is an
    omitted zero. Nodal and half-cell components have opposite parity.
    """
    window = [slice(None)] * 4
    for axis, low, high in walls:
        dim = -axis - 1
        node = int(is_nodal(family, component, axis))
        n = x.shape[dim]
        if node and high == -1:
            x = torch.cat((x, torch.zeros_like(x.narrow(dim, 0, 1))), dim=dim)
        count = min(2, x.shape[dim] - node)
        parity = 1 if node else -1
        parts = [x]
        if low:
            parts.insert(0, x.narrow(dim, node, count).flip(dim) * (low * parity))
        if high:
            start = x.shape[dim] - node - count
            parts.append(x.narrow(dim, start, count).flip(dim) * (high * parity))
        start = count if low else 0
        window[dim] = slice(start, start + n)
        x = torch.cat(parts, dim=dim)
    return x, tuple(window)


def filtered(vector, coefficients, *, wrap=None, mirrors=(), family="E"):
    if not mirrors or not any(coefficients):
        return tuple(stencil(x, coefficients, i, wrap=wrap) for i, x in enumerate(vector))
    out = []
    for i, x in enumerate(vector):
        extended, window = _mirror(x, family, i, mirrors)
        out.append(stencil(extended, coefficients, i, wrap=wrap)[window])
    return tuple(out)


@lru_cache(maxsize=64)
def taps(c, axis):
    """Infinite-lattice offsets for sparse incident surfaces, from the actual stencil."""
    impulse = torch.zeros((1, 5, 5, 5), dtype=torch.float64, device="cpu")
    impulse[0, 2, 2, 2] = 1
    kernel = stencil(impulse, c, axis)[0].numpy()
    return tuple(((int(i)-2, int(j)-2, int(k)-2), kernel[k, j, i])
                 for k, j, i in zip(*np.nonzero(kernel)))


@lru_cache(maxsize=128)
def bounds(c):
    """Extrema of a quadratic on a box, including stationary points on every face."""
    p, t, pp, tt, pt, ab = c
    h = np.array([[2 * pp, pt, pt], [pt, 2 * tt, ab], [pt, ab, 2 * tt]])
    linear = np.array([p, t, t])
    values = []
    for status in product((-1.0, 0.0, 4.0), repeat=3):
        x = np.array(status)
        free = x < 0
        if free.any():
            # A flat family of stationary points always reaches a smaller face.
            try:
                x[free] = np.linalg.solve(h[free][:, free], -linear[free] - h[free][:, ~free] @ x[~free])
            except np.linalg.LinAlgError:
                continue
        if np.all((0 <= x) & (x <= 4)):
            values.append(symbol(c, *x))
    return float(min(values)), float(max(values))


@lru_cache(maxsize=128)
def curl_bound(c):
    """Upper bound for ||C^T N C||, including the SiN case where 12 max(N) is loose.

    Interpolate the cubic exactly on each sub-box. Its Bernstein basis is a
    partition of unity with nonnegative entries. Floating point guard included.
    """
    t = np.linspace(0, 1, 4)
    inv = np.linalg.inv(np.stack([comb(3, i) * t**i * (1 - t) ** (3 - i) for i in range(4)], 1))
    grid = (np.arange(8)[:, None] + t) * 0.5
    p, a, b = np.meshgrid(*[grid.ravel()] * 3, indexing="ij")
    y = ((p + a + b) * symbol(c, p, a, b)).reshape(8, 4, 8, 4, 8, 4)
    co = np.einsum("ip,ja,kb,xpyazb->xiyjzk", inv, inv, inv, y, optimize=True)
    return float(min(12 * bounds(c)[1], co.max()) + 1e-10)


@dataclass(frozen=True)
class Fit:
    """Calibration envelope for a pair of dimensionless filters."""

    k0: tuple[float, ...]
    n0: tuple[float, ...]
    courant: float
    max_index: float
    min_vacuum_cells: float
    min_medium_cells: float

    def __post_init__(self):
        for name in ("k0", "n0"):
            raw = tuple(getattr(self, name))
            if any(isinstance(v, torch.Tensor) and v.requires_grad for v in raw):
                raise ValueError("Filter coefficients are fixed. The CUDA adjoint differentiates materials only.")
            c = tuple(float(v) for v in raw)
            if len(c) != 6 or not all(map(isfinite, c)) or bounds(c)[0] <= 0:
                raise ValueError(f"{name} must have six finite coefficients and positive symbol")
            object.__setattr__(self, name, c)
        if (
            not all(
                isfinite(v) and v > 0
                for v in (self.courant, self.max_index, self.min_vacuum_cells, self.min_medium_cells)
            )
            or self.max_index < 1
        ):
            raise ValueError("Invalid calibration envelope")

    def local(self, courant=None):
        """Identity K and N on the same tensor grid and time base."""
        return replace(self, k0=(0.,)*6, n0=(0.,)*6,
                       courant=self.courant if courant is None else courant)

    @property
    def identity(self):
        """A unit symbol for both filters leaves the Yee step unchanged."""
        return not any(self.k0) and not any(self.n0)

    def validate(self, dx, courant, wavelengths, index):
        if not isclose(courant, self.courant, rel_tol=1e-9):
            raise ValueError(f"Fit requires c dt / dx = {self.courant}")
        if not isfinite(dx) or dx <= 0 or not 1 <= index <= self.max_index + 1e-6:
            raise ValueError(f"Check dx and the fitted index range [1, {self.max_index}]")
        lower = dx * max(self.min_vacuum_cells, self.min_medium_cells * index)
        if wavelengths is not None and (
            not len(wavelengths) or any(not isfinite(v) or v < lower * (1 - 1e-7) for v in wavelengths)
        ):
            raise ValueError(f"Outside fit band, need vacuum wavelength >= {lower:g} um at n={index:g}")

    def cfl(self, local_upper=1.0):
        """Lossless, nondispersive CFL ratio for ||K_loc|| <= local_upper."""
        ratio = self.courant**2 * local_upper * bounds(self.k0)[1] * curl_bound(self.n0) / 4
        if not 0 < ratio < 1:
            raise ValueError(f"Nonlocal CFL bound {ratio:.6g} must be below one")
        return ratio


def phase_velocity(k, fit, index=1.0):
    """Both transverse phase speeds relative to c/n. k is (...,3) in rad/cell."""
    k = np.asarray(k, dtype=float)
    length = np.linalg.norm(k, axis=-1)
    if k.shape[-1] != 3 or (length == 0).any() or index <= 0:
        raise ValueError("Supply nonzero three-component wave vectors and positive index")
    x, y, z = np.moveaxis(2 * np.sin(k / 2), -1, 0)
    zero = np.zeros_like(x)
    curl = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(k.shape + (3,))

    def diag(c):
        return np.stack(
            [symbol(c, *np.moveaxis(np.roll(np.square(2 * np.sin(k / 2)), -i, -1), -1, 0)) for i in range(3)],
            -1,
        )

    singular = np.linalg.svd(
        np.sqrt(diag(fit.n0))[..., :, None] * curl * np.sqrt(diag(fit.k0))[..., None, :], compute_uv=False
    )[..., :2]
    d = fit.courant / index
    return 2 * np.arcsin(d * singular / 2) / (d * length[..., None])


# Full precision from SPLG-FDTD code/general/k0n0_60_0.42.json (MIT).
GENERAL = Fit(
    (
        7.60703349270142e-14,
        0.06832642894123342,
        -1.9276680945923275e-14,
        0.0014535731088375211,
        5.90059487034028e-13,
        -0.018535180763440642,
    ),
    (
        -0.0695652642146788,
        -0.003571395856551254,
        0.02290890165020112,
        0.020182064039853436,
        -0.00029259384151330685,
        -0.01674361267337337,
    ),
    0.42,
    3.5,
    410 / 60,
    3.5,
)
