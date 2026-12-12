"""Optional fused trapezoidal ADE correction for resident staircase media."""
import torch

from .cuda_kernels import _compile


class FusedMaterial:
    """One thread per owned E component, with P and Q held only at those samples."""

    def __init__(self, grid, state):
        import cupy
        self.state = state
        self.device = grid.E.device.index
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
        source = f"""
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
                response[j] = (Q[s] - coef[j]*P[s]) {divide} coef[poles+j];
                total += response[j];
            }}
            const Real eps = (Real)({state.eps:.17g});
            const Real value = (eps*E[idx] - coef[3*poles]*old[i] - total) {divide} coef[3*poles+1];
            #pragma unroll
            for (int j = 0; j < poles; ++j) {{
                const long long s = i + n*j;
                const Real delta = response[j] + coef[2*poles+j]*(value + old[i]);
                P[s] += delta;
                Q[s] = -Q[s] + 2*delta;
            }}
            E[idx] = value;
        }}
        """
        self.kernel, self.module = _compile(source, self.device,
                                           cupy.cuda.Device(self.device).compute_capability,
                                           'correct_ade')
        self.args = tuple(cupy.from_dlpack(t.detach()) for t in
                          (grid.E, state.P, state.Q, state.indices, self.old, coeffs))

    def save(self, field):
        samples = field.view(-1) if self.state.components else field.view(-1, 3)
        torch.index_select(samples, 0, self.state.indices, out=self.old)

    def correct(self):
        self.kernel(((self.count + 255)//256,), (256,), self.args)
