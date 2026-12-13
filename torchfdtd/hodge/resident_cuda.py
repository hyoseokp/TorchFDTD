"""Use the resident fused curl, then apply the shared 25-point CUDA filter."""

import math

import numpy as np
import torch

from ..cuda_kernels import FusedYeeCUDA, _compile
from ._kernels import _STENCIL_SUM
from .stencils import weights


def _filter_header(shape, wrap, real):
    # The contiguous resident axis is z. The common stencil takes (dz,dy,dx).
    nx, ny, nz = shape
    edges = []
    for axis, (v, n) in enumerate(zip("xyz", shape)):
        if axis in wrap:
            edges.append(f"if ({v} < 0) {v} += {n}; else if ({v} >= {n}) {v} -= {n};")
        else:
            edges.append(f"if ((unsigned){v} >= {n}) return (REAL)0;")
    return (_STENCIL_SUM + f"""
__device__ __forceinline__ REAL resident_filter(
        const REAL* field, const REAL* scale, const REAL* w, int i, int c) {{
    const int px = i / {ny * nz}, py = (i / {nz}) % {ny}, pz = i % {nz};
    auto sample = [&](int dz, int dy, int dx) -> REAL {{
        int x = px + dx, y = py + dy, z = pz + dz;
        {" ".join(edges)}
        const int j = 3*((x * {ny} + y) * {nz} + z) + c;
        return scale ? scale[j] * field[j] : field[j];
    }};
    const REAL center = w[0] * sample(0,0,0);
    const REAL value = center_only(w) ? center :
                       c == 0 ? stencil_sum<0>(center,sample,w) :
                       c == 1 ? stencil_sum<1>(center,sample,w) : stencil_sum<2>(center,sample,w);
    return scale ? value * scale[3*i+c] : value;
}}
""").replace("REAL", real)


def _filter_source(shape, wrap, real):
    return _filter_header(shape, wrap, real) + f"""
extern "C" __global__ void material_filter(
        const REAL* __restrict__ curl, const REAL* __restrict__ scale,
        const REAL* __restrict__ w, const REAL* __restrict__ pairs, REAL dt,
        REAL* __restrict__ field) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {math.prod(shape)}) return;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {{
        REAL value = resident_filter(curl, scale, w, i, c);
        if (pairs) value += pairs[3*i+c];
        field[3*i+c] += dt * value;
    }}
}}
""".replace("REAL", real)


class FilteredCUDA(FusedYeeCUDA):
    """Specialize the last statements only. The grid owns CPML, ADE and fields."""

    def __init__(self, grid, *, fused_ade=False):
        op = grid.constitutive
        op.fused_current = fused_ade and op.ade is not None and not op.mirrors
        if op.fused_current:
            self.wm = grid.E.new_tensor(weights(op.ade.m))
        self.curl_buffer = torch.empty_like(grid.E)
        if grid.constitutive.pmc is not None:
            self.face_curls = grid.constitutive.pmc.curls
        super().__init__(grid)
        if op.mirrors:
            # All mirror faces use the same stagger-aware Torch filter
            # after the fused CUDA curl, including mixed PMC and odd walls.
            return
        self.real = np.float64 if grid.E.dtype == torch.float64 else np.float32
        real = "double" if self.real == np.float64 else "float"
        self.blocks = ((math.prod(grid.E.shape[:3]) + 255) // 256,)
        with self.cp.cuda.Device(self.device), self._stream():
            self.filter_kernel, self.module = _compile(
                _filter_source(grid.E.shape[:3], grid.wrap, real), self.device,
                self.cp.cuda.Device(self.device).compute_capability, "material_filter"
            )
            self.weights = tuple(grid.E.new_tensor(weights(c)) for c in (op.fit.k0, op.fit.n0))

    def _source(self, forward):
        source, tensors = super()._source(forward)
        if not forward and self.grid.constitutive.fused_current:
            real = "double" if self.grid.E.dtype == torch.float64 else "float"
            source = _filter_header(self.grid.E.shape[:3], self.grid.wrap, real) + source
        return source, tensors

    def _update_statements(self, forward, inverse, argument, real, *, subpixel=False):
        op = self.grid.constitutive
        if not forward and op.fused_current:
            argument("current", op.ade.current)
            argument("wm", self.wm)
            return [f"dst[3*i+{c}] = c{c} - resident_filter(current, nullptr, wm, i, {c});"
                    for c in range(3)]
        return [f"dst[3*i+{c}] = c{c};" for c in range(3)]

    def filter(self, forward, pairs):
        op = self.grid.constitutive
        args = (np.uintp(self.curl_buffer.data_ptr()),
                np.uintp(0 if forward else op.scales.data_ptr()),
                np.uintp(self.weights[forward].data_ptr()),
                np.uintp(0 if pairs is None else pairs.data_ptr()),
                self.real(-op.dt if forward else op.dt), np.uintp(op.fields[forward].data_ptr()))
        with self.cp.cuda.Device(self.device), self._stream():
            self.filter_kernel(self.blocks, (256,), args)

    def update(self, forward):
        super().update(forward)
        op = self.grid.constitutive
        op(self.curl_buffer, forward, None if op.mirrors else self.filter)
