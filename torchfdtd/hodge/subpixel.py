"""Anisotropic smoothing for three fine dielectric voxels per coarse cell."""

import math
import torch
import torch.nn.functional as F

from .metrics import oct_diagonals


def _means(features, weights):
    # Separable quadrature, offsets -2..+2 at each coarse node.
    result = features
    for axis, w in zip((-1, -2, -3), weights):
        n = result.shape[axis]
        centers = torch.arange(0, n + (axis == -3), 3, device=features.device)
        indices = centers[:, None] + torch.arange(-2, 3, device=features.device)
        ids = indices.clamp(0, n - 1) if axis == -3 else indices % n
        a = result.movedim(axis, -1)
        result = (a[..., ids] * w).sum(-1).movedim(-1, axis)
    return result.unbind(1)


def _features(eps):
    # Same replicated three-voxel margin and spectral Gaussian as the reference.
    x = F.pad(eps[:, None], (0, 0, 0, 0, 3, 3), mode="replicate")[:, 0]
    kz, ky, kx = [(torch.fft.fftfreq(n, device=x.device) * 2 * math.pi).to(x.dtype) for n in x.shape[-3:]]
    kernel = torch.exp(-0.125 * (kz[:, None, None] ** 2 + (ky[None, :, None] ** 2 + kx[None, None, :] ** 2)))
    axes = (-3, -2, -1)
    sm = torch.fft.ifftn(torch.fft.fftn(x, dim=axes) * kernel, dim=axes).real[:, 3:-3]
    z = F.pad(sm[:, None], (0, 0, 0, 0, 1, 1), mode="replicate")[:, 0]
    return torch.stack(
        [
            eps,
            1 / eps,
            0.5 * (sm.roll(-1, -1) - sm.roll(1, -1)),
            0.5 * (sm.roll(-1, -2) - sm.roll(1, -2)),
            0.5 * (z[:, 2:] - z[:, :-2]),
        ],
        1,
    )


def _cap(t):
    """Largest eigenvalue of the symmetric 3x3, including isotropic limit."""
    a, b, c, d, e, f = t.unbind(3)
    q = (a + b + c) / 3
    a, b, c = a - q, b - q, c - q
    norm = a * a + b * b + c * c + 2 * (d * d + e * e + f * f)
    p = torch.sqrt(norm.clamp_min(1e-14) / 6)
    det = a * b * c + 2 * d * e * f - a * f * f - b * e * e - c * d * d
    phi = torch.acos((det / (2 * p**3)).clamp(-1 + 1e-7, 1 - 1e-7)) / 3
    top = torch.where(norm < 1e-14, q, q + 2 * p * phi.cos())
    return t / top.clamp_min(1).unsqueeze(3)


def classical(epsilon):
    """Return (B,nz+1,8,6,ny,nx) for (B,3*nz,3*ny,3*nx) fine cell epsilon.

    Compute arithmetic tangential and harmonic normal means, then rescale
    all triplets by congruence to match the diagonal of an edge-centred cell.
    """
    if (
        epsilon.ndim != 4
        or not epsilon.shape[0]
        or any(n % 3 or n < 6 for n in epsilon.shape[1:])
        or epsilon.dtype not in (torch.float32, torch.float64)
        or not (torch.isfinite(epsilon) & (epsilon >= 1)).all()
    ):
        raise ValueError("Expected FP32/FP64 fine relative epsilon >= 1, three voxels per axis per cell")
    features = _features(epsilon)
    pos = epsilon.new_tensor([0, 0, 2, 1, 0]) / 3
    sides = (pos, epsilon.new_tensor([1, 2, 0, 0, 0]) / 3)
    tensors = []
    for octant in range(8):
        weights = [sides[(octant >> axis) & 1] for axis in range(3)]
        mean, inv, *grad = _means(features, weights)
        norm = sum(v.square() for v in grad)
        delta = torch.where(norm > 1e-24, (inv - 1 / mean) / norm.clamp_min(1e-24), 0.0)
        entries = [1 / mean + delta * v * v for v in grad]
        entries.extend(delta * grad[i] * grad[j] for i, j in ((0, 1), (0, 2), (1, 2)))
        t = torch.stack(entries, 2)
        tensors.append(t)
    # Reflect the interior octants at the two z end planes.
    t = torch.stack(tensors, 2)
    lo, hi = t[:, :1, :4], t[:, -1:, 4:]
    t = torch.cat((torch.cat((lo, lo), 2), t[:, 1:-1], torch.cat((hi, hi), 2)), 1)

    along = epsilon.new_tensor([0, 0, 1, 1, 1]) / 3
    across = epsilon.new_tensor([0.5, 1, 1, 0.5, 0]) / 3
    scale = []
    for i, diagonal in enumerate(oct_diagonals(t)):
        mean, inv, *grad = _means(features, [along if j == i else across for j in range(3)])
        norm = sum(v.square() for v in grad)
        n2 = torch.where(norm > 1e-20, grad[i].square() / norm.clamp_min(1e-20), 0.0)
        value = n2 * inv + (1 - n2) / mean
        scale.append(((value[:, :-1] if i == 2 else value) / diagonal).sqrt())
    x, y, z = scale
    xs, ys = (x, x.roll(1, -1)), (y, y.roll(1, -2))
    zs = (torch.cat((z, z[:, -1:]), 1), torch.cat((z[:, :1], z), 1))
    factors = []
    for o in range(8):
        u, v, w = xs[o & 1], ys[(o >> 1) & 1], zs[o >> 2]
        factors.append(torch.stack([u * u, v * v, w * w, u * v, u * w, v * w], 2))
    return _cap(t * torch.stack(factors, 2))
