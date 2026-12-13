"""Fused material updates for project media and spatially weighted poles."""
import math

import numpy as np
import torch

from .cuda_kernels import _compile


# Both discretizations update polarization first. The project state stores
# dt*dP/dt, while a spatially weighted pole stores the half-step current.
_ADE_STATE = r"""
template<bool staggered, class R>
__device__ __forceinline__ void ade_state(R& p, R& q, R delta,
        R dt=0, R strength=0, R weight=0, R drive=0, R w2=0, bool constrained=false) {
    p += delta;
    q = staggered ? q + dt * (strength * weight * drive - w2 * p) : -q + R(2) * delta;
    if (constrained) q = 0;
}
"""


# The transpose of the polarization increment feeds the material VJP.
# Retain the CUDA product order dt * w2 * jbar for the staggered update.
_ADE_TRANSPOSE = r"""
template<bool staggered, class R, class F>
__device__ __forceinline__ F ade_delta_bar(F pb, F qb, R dt=0, R w2=0) {
    return staggered ? pb - dt * w2 * qb : pb + R(2) * qb;
}
"""


# Preserve the original operand order, including scalar reciprocal versus
# tensor denominator. The CUDA adjoint also uses complex field values here.
_TRAPEZOIDAL_ADE = _ADE_STATE + r"""
template<bool reciprocal, class F, class R>
__device__ __forceinline__ F ade_response(F q, R a, F p, R d) {
    const F value = q - a * p;
    return reciprocal ? value * d : value / d;
}
template<class R>
__device__ __forceinline__ void ade_correct(R& p, R& q, R response, R k, R next, R old) {
    ade_state<false>(p, q, response + k * (next + old));
}
"""


# Explicit lossless poles, adapted from SPLG-FDTD 6a75cfc (MIT, see
# hodge/_kernels.py). Pass the first pole of an edge and its pole stride.
# This covers both the resident (q,x,y,z,c) and plane (b,q,z,y,x) layouts.
_WEIGHTED_ADE = _ADE_STATE + r"""
__device__ __forceinline__ REAL ade_advance_edge(
        REAL* p, REAL* j, long long stride, int poles, const REAL* coef,
        REAL dt, REAL w, REAL e, bool inverse, bool constrained) {
    REAL current = 0;
    for (int q = 0; q < poles; ++q) {
        const long long index = stride * q;
        const REAL s = coef[2*q], w2 = coef[2*q+1];
        REAL pq = p[index];
        REAL jq = j[index];
        if (!inverse) {
            ade_state<true>(pq, jq, dt * jq, dt, s, w, e, w2, constrained);
            p[index] = pq;
            j[index] = jq;
        } else {
            jq = jq - dt * (s * w * e - w2 * pq);
            j[index] = jq;
            p[index] = pq - dt * jq;
        }
        current += jq;
    }
    return current;
}
"""


_WEIGHTED_TRANSPOSE = _ADE_TRANSPOSE + r"""
__device__ __forceinline__ REAL ade_transpose_edge(
        REAL* pb, REAL* jb, long long stride, int poles, const REAL* coef,
        REAL dt, REAL w, REAL e, REAL& weight_bar) {
    REAL eb = 0, dw = 0;
    for (int q = 0; q < poles; ++q) {
        const long long index = stride * q;
        const REAL s = coef[2*q], w2 = coef[2*q+1], j = jb[index];
        eb += dt * s * w * j;
        dw += dt * s * j * e;
        const REAL p = ade_delta_bar<true>(pb[index], j, dt, w2);
        pb[index] = p;
        jb[index] = j + dt * p;
    }
    weight_bar += dw;
    return eb;
}
"""


def _weighted_source(shape, wrap, real, poles, pec, *, filtered):
    """Drive all poles of one cell and sum their half-step currents in order."""
    header = ''
    drive = 'field[t]'
    if filtered:
        from .hodge.resident_cuda import _filter_header
        header = _filter_header(shape, wrap, real)
        drive = 'resident_filter(field, nullptr, wm, i, c)'
    cells = math.prod(shape)
    # A filtered drive can be nonzero on a constrained tangential edge.
    constrained = ' || '.join(
        f'(c != {a} && (i / {math.prod(shape[a+1:])}) % {shape[a]} == 0)' for a in pec
    ) or 'false'
    return header + (_WEIGHTED_ADE + f"""
extern "C" __global__ void advance_ade(
        const REAL* __restrict__ field, const REAL* __restrict__ weights,
        const REAL* __restrict__ coef, const REAL* __restrict__ wm, REAL dt,
        REAL* __restrict__ p, REAL* __restrict__ j, REAL* __restrict__ current) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {cells}) return;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {{
        const int t = 3*i + c;
        const REAL e = {drive};
        current[t] = ade_advance_edge(p+t, j+t, {3*cells}LL, {poles}, coef,
                                      dt, weights[t], e, false, {constrained});
    }}
}}
""").replace('REAL', real)


class FusedMaterial:
    """Bind a pre-source trapezoidal correction or a post-source weighted update."""

    def __init__(self, grid, state):
        import cupy
        self.state = state
        self.device = grid.E.device.index
        if getattr(state, 'post_source', False):
            self.cp = cupy
            self._bind_weighted(grid)
            return
        self.old = torch.empty_like(state.P[0] if state.multiple else state.P)
        self.count = self.old.numel()
        poles = len(state.oscillators)
        # Torch divides by a Python scalar by multiplying by its reciprocal.
        # A multi-pole denominator is a tensor and uses ordinary division.
        if state.multiple:
            coeffs = torch.cat([x.flatten() for x in (state.a, state.d, state.k,
                                                       state.k_sum, state.eps + state.k_sum)])
        else:
            coeffs = grid.E.new_tensor([state.a, 1./state.d, state.k,
                                         state.k_sum, 1./(state.eps + state.k_sum)])
        divide = '/' if state.multiple else '*'
        real = 'double' if grid.E.dtype == torch.float64 else 'float'
        index = 'indices[i]' if state.components else '3*indices[i/3] + i%3'
        source = _TRAPEZOIDAL_ADE + f"""
        using Real = {real};
        extern "C" __global__ void correct_ade(Real* E, Real* P, Real* Q,
                const long long* indices, const Real* old, const Real* coef) {{
            const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            constexpr long long n = {self.count};
            constexpr int poles = {poles};
            if (i >= n) return;
            const long long idx = {index};
            Real response[poles], total = 0;
            #pragma unroll
            for (int j = 0; j < poles; ++j) {{
                const long long s = i + n*j;
                response[j] = ade_response<{str(not state.multiple).lower()}>(Q[s], coef[j], P[s], coef[poles+j]);
                total += response[j];
            }}
            const Real eps = (Real)({state.eps:.17g});
            const Real value = (eps*E[idx] - coef[3*poles]*old[i] - total) {divide} coef[3*poles+1];
            #pragma unroll
            for (int j = 0; j < poles; ++j) {{
                const long long s = i + n*j;
                ade_correct(P[s], Q[s], response[j], coef[2*poles+j], value, old[i]);
            }}
            E[idx] = value;
        }}
        """
        self.kernel, self.module = _compile(source, self.device,
                                           cupy.cuda.Device(self.device).compute_capability,
                                           'correct_ade')
        self.args = tuple(cupy.from_dlpack(t.detach()) for t in
                          (grid.E, state.P, state.Q, state.indices, self.old, coeffs))

    def _bind_weighted(self, grid):
        state, field = self.state, grid.E
        poles = len(state.coefficients)
        if field.dtype not in (torch.float32, torch.float64) or not field.is_cuda:
            raise ValueError('Fused weighted ADE requires real FP32 or FP64 CUDA fields.')
        for value in (field, state.weights, state.current, state.P, state.Q):
            shape = (poles, *field.shape) if value is state.P or value is state.Q else field.shape
            if (value.shape != shape or value.dtype != field.dtype or value.device != field.device
                    or not value.is_contiguous() or value.is_neg()):
                raise ValueError('Weighted ADE tensors must match the contiguous field layout, device and precision.')
        self.count = field.numel() // 3
        self._mirror_drive = bool(state.mirrors and any(state.m))
        filtered = any(state.m) and not self._mirror_drive
        self.wm = None
        if filtered:
            from .hodge.stencils import weights
            self.wm = field.new_tensor(weights(tuple(state.m)))
        self.coef = field.new_tensor(state.coefficients)
        real = 'double' if field.dtype == torch.float64 else 'float'
        source = _weighted_source(field.shape[:3], grid.wrap, real, poles, state.pec, filtered=filtered)
        self.kernel, self.module = _compile(source, self.device,
                                           self.cp.cuda.Device(self.device).compute_capability,
                                           'advance_ade')
        self.args = (np.uintp(state.weights.data_ptr()), np.uintp(self.coef.data_ptr()),
                     np.uintp(0 if self.wm is None else self.wm.data_ptr()),
                     np.float64(state.dt) if field.dtype == torch.float64 else np.float32(state.dt),
                     np.uintp(state.P.data_ptr()), np.uintp(state.Q.data_ptr()),
                     np.uintp(state.current.data_ptr()))

    def advance(self, field):
        """Apply the weighted ADE after the electric source on the caller's stream."""
        drive = self.state.drive(field) if self._mirror_drive else field
        with self.cp.cuda.Device(self.device), self.cp.cuda.ExternalStream(
                torch.cuda.current_stream(self.device).cuda_stream, device_id=self.device):
            self.kernel(((self.count + 255)//256,), (256,), (np.uintp(drive.data_ptr()), *self.args))

    def save(self, field):
        samples = field.view(-1) if self.state.components else field.view(-1, 3)
        torch.index_select(samples, 0, self.state.indices, out=self.old)

    def correct(self):
        self.kernel(((self.count + 255)//256,), (256,), self.args)
