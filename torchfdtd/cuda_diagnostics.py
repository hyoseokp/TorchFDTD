"""Two fused, read-only reductions for full-domain stopping diagnostics.

Arrays remain owned by Torch. Each block reduces one contiguous array segment
in double precision, then a second kernel combines partials. No atomics, field
copies, or whole-domain double-precision temporaries are needed. The four
elements of a thread of a real FP32 array are summed as unevaluated pairs of
FP32 numbers (about 48 bits), scaled by a power of two so that weak fields do
not underflow: double precision arithmetic is slow on most GPUs.
"""
import math
import time

import numpy as np
import torch

from .cuda_kernels import _compile


class CudaStateDiagnostics:
    def __init__(self, diagnostics, stepper=None):
        """stepper: a MultistepRun, whose two banks of fields and CPML memory replace the grid arrays."""
        import cupy
        self.cp = cupy
        g = diagnostics.grid
        self.device = g.E.device.index
        self.stepper = stepper
        self.arrays = []
        banks = []
        memory = [segment['psi'] for segments in g.cpml.values() for segment in segments]
        for e, h, states in [(g.E, g.H, memory)] if stepper is None else stepper.banks():
            descriptors, factors, tasks = self._describe(diagnostics, e, h, states)
            banks.append(descriptors)
        device = g.E.device
        self.descriptors = [torch.tensor(descriptors, device=device, dtype=torch.int64) for descriptors in banks]
        self.factors = torch.tensor(factors, device=device, dtype=torch.float64)
        self.tasks = torch.tensor(tasks, device=device, dtype=torch.int64)
        self.partial = torch.empty((len(tasks), 3), device=device, dtype=torch.float64)
        self.output = torch.empty(3, device=device, dtype=torch.float64)
        self.blocks = len(tasks)
        real = 'double' if g.E.real.dtype == torch.float64 else 'float'
        stride = 2 if g.E.is_complex() else 1
        source = r'''
typedef REAL real;
#define PAIRS PAIRED
PLACE
__device__ void reduce(double sum, double peak, double bad, double* out) {
    __shared__ double sums[256], peaks[256], bads[256];
    int t = threadIdx.x;
    sums[t] = sum; peaks[t] = peak; bads[t] = bad;
    __syncthreads();
    for (int s=128; s>0; s/=2) {
        if (t<s) {
            sums[t] += sums[t+s];
            peaks[t] = fmax(peaks[t], peaks[t+s]);
            bads[t] = fmax(bads[t], bads[t+s]);
        }
        __syncthreads();
    }
    if (t==0) { out[0]=sums[0]; out[1]=peaks[0]; out[2]=bads[0]; }
}
extern "C" __global__ void diagnostic_partial(
    const long long* desc, const double* factors, const long long* tasks, double* out) {
    long long d = tasks[2*blockIdx.x], start = tasks[2*blockIdx.x+1];
    const long long* a = desc+5*d;
    const real* data = (const real*)a[0];
    const real* weight = (const real*)a[3];
    const real* inverse = (const real*)a[4];
    long long n=a[1], kind=a[2];
    double sum=0, peak=0, bad=0;
#if PAIRS
    float x[4], largest=0;
#pragma unroll
    for (int j=0; j<4; ++j) {
        const long long i=start+threadIdx.x+256*j;
        x[j] = i<n ? data[kind<2 ? place(i) : i] : 0.f;
        if (!(fabsf(x[j]) <= 3.40282347e38f)) { bad=1; x[j]=0; }
        largest = fmaxf(largest, fabsf(x[j]));
    }
    if (kind!=3 && largest>0) {
        // Exact scaling by 2^-e brings the largest element to [1, 2).
        const int bits=max(__float_as_int(largest)>>23, 1), e=bits-127;
        const float down=__int_as_float(min(254-bits, 254)<<23);
        float high=0, low=0;
#pragma unroll
        for (int j=0; j<4; ++j) {
            const long long i=start+threadIdx.x+256*j;
            if (i>=n) break;
            const float y=(bits<254 ? x[j]*down : x[j]*0.5f*__int_as_float(1<<23));
            const float p=y*y, dp=fmaf(y,y,-p);
            float w=kind==4 ? 1.f : weight[kind<2 ? i/3 : i], dw=0;
            if (kind==0) { const float v=w, q=inverse[i]; w=v/q; dw=fmaf(-w,q,v)/q; }
            const float t=p*w, dt=fmaf(p,w,-t)+(p*dw+dp*w), s=high+t, z=s-high;
            low += ((high-(s-z))+(t-z))+dt;
            high = s;
        }
        const double scale=factors[d]*__hiloint2double((e+1023)<<20, 0);
        sum = ((double)high+(double)low)*(scale*scale);
        if (kind<2) peak=largest;
    }
#else
    for (long long i=start+threadIdx.x; i<n && i<start+1024; i+=256) {
        const long long at = kind<2 ? place(i) : i;
        double re = (double)data[STRIDE*at];
        double im = STRIDE==2 ? (double)data[STRIDE*at+1] : 0.;
        if (!isfinite(re) || !isfinite(im)) bad=1;
        if (kind==3) continue;
        double scale=factors[d];
        double x=re*scale, y=im*scale;
        double w=kind==4 ? 1.0 : (double)weight[kind<2 ? i/3 : i];
        if (kind==0) w /= (double)inverse[i];
        sum += (x*x+y*y)*w;
        if (kind<2) peak=fmax(peak,STRIDE==2 ? hypot(re,im) : fabs(re));
    }
#endif
    reduce(sum,peak,bad,out+3*blockIdx.x);
}
extern "C" __global__ void diagnostic_final(const double* partial, double* out, int blocks) {
    double sum=0, peak=0, bad=0;
    for (int i=threadIdx.x; i<blocks; i+=256) {
        sum += partial[3*i];
        peak=fmax(peak,partial[3*i+1]);
        bad=fmax(bad,partial[3*i+2]);
    }
    reduce(sum,peak,bad,out);
}
'''.replace('REAL', real).replace('STRIDE', str(stride)).replace('PAIRED', str(int(real == 'float' and stride == 1)))
        source = source.replace('PLACE', self._place(stepper))
        with cupy.cuda.Device(self.device), self._stream():
            self.kernel, self.module = _compile(source, self.device,
                cupy.cuda.Device(self.device).compute_capability, 'diagnostic_partial')
            self.finish = self.module.get_function('diagnostic_final')
            self.views = tuple(cupy.from_dlpack(t) for t in (self.factors, self.tasks, self.partial, self.output))
            self.descriptor_views = [cupy.from_dlpack(t) for t in self.descriptors]

    @staticmethod
    def _place(stepper):
        """Position of field element i, counted in the grid order [x][y][z][component]."""
        if stepper is None:
            return '__device__ __forceinline__ long long place(long long i) { return i; }'
        k = stepper.kernel
        kind = 'unsigned int' if 3*k.shape[0]*k.plane < 2**32 else 'long long'
        row = f'y*{k.width}+z' if k.slow == 1 else f'z*{k.width}+y'
        return (f'__device__ __forceinline__ long long place(long long element) {{ const {kind} i = ({kind})element, cell = i/3, '
                f'column = cell/{k.shape[2]}, z = cell-column*{k.shape[2]}, x = column/{k.shape[1]}, y = column-x*{k.shape[1]}; '
                f'return x*{3*k.plane}+(i-3*cell)*{k.plane}+{row}; }}')

    def _describe(self, diagnostics, e, h, memory):
        g = diagnostics.grid
        descriptors, factors, tasks = [], [], []

        def add(array, kind, weight=None, inverse=None, factor=1., count=None):
            count = array.numel() if count is None else count
            if not array.is_contiguous():
                raise ValueError('Diagnostic arrays must be contiguous.')
            self.arrays.append(array)
            for tensor in (weight, inverse):
                if tensor is not None:
                    self.arrays.append(tensor)
            d = len(descriptors)
            descriptors.append([array.data_ptr(), count, kind,
                                weight.data_ptr() if weight is not None else 0,
                                inverse.data_ptr() if inverse is not None else 0])
            factors.append(factor)
            # Four elements per thread amortize descriptor/reduction work.
            tasks.extend((d, start) for start in range(0, count, 1024))

        add(e, 0, diagnostics.volume, diagnostics.inverse, count=g.E.numel())
        add(h, 1, diagnostics.volume, count=g.H.numel())
        for state, weight in zip(g.material_states, diagnostics.material_weights):
            if state.post_source:
                add(state.P, 4)
                add(state.Q, 4)
                add(state.current, 3)
                continue
            for j, (w0, strength, _) in enumerate(state.oscillators):
                p = state.P[j] if state.multiple else state.P
                q = state.Q[j] if state.multiple else state.Q
                add(q, 2, weight, factor=1/(g.time_step*math.sqrt(strength)))
                # Zero-frequency P is still checked for non-finite values.
                add(p, 2, weight, factor=w0/math.sqrt(strength))
        for array, weight in diagnostics.dispersive_terms:
            add(array, 2, weight)
        for state in memory:
            add(state, 3)
        for state in g.incident_states:
            add(state.e,2,state.norm_weight,factor=g.region.background_index)
            add(state.h,2,state.norm_weight)
            add(state.pe,3);add(state.ph,3)
        return descriptors, factors, tasks

    def _stream(self):
        return self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream,
                                           device_id=self.device)

    def _launch(self):
        factors, tasks, partial, output = self.views
        desc = self.descriptor_views[self.stepper.kernel.parity if self.stepper is not None else 0]
        with self.cp.cuda.Device(self.device), self._stream():
            self.kernel((self.blocks,), (256,), (desc, factors, tasks, partial))
            self.finish((1,), (256,), (partial, output, np.int32(self.blocks)))

    def measure(self):
        self._launch()
        energy, peak, bad = self.output.cpu().tolist()
        if bad:
            raise FloatingPointError('Non-finite full-domain or auxiliary state detected.')
        return energy, peak


class DeferredChecks:
    """Collect fixed-step reductions in device memory, bounded to 6 KiB.

    No step can depend on an outstanding decision. Always flush before
    returning, and attribute any failure to the original observation step.
    seconds: also read back when the last readback is that long ago.
    """
    def __init__(self, diagnostics, decision, count, seconds=math.inf):
        self.diagnostics = diagnostics
        self.decision = decision
        self.seconds, self.last = seconds, time.perf_counter()
        self.rows = diagnostics.output.new_empty((min(count, 256), 3))
        self.steps = []
        self.readbacks = 0

    def record(self, step, *, final):
        self.diagnostics._launch()
        # Copy the three scalars on the same CUDA stream before reuse.
        self.rows[len(self.steps)].copy_(self.diagnostics.output)
        self.steps.append(step)
        if final or len(self.steps) == len(self.rows) or time.perf_counter()-self.last > self.seconds:
            values = self.rows[:len(self.steps)].cpu().tolist()
            self.readbacks += 1
            self.last = time.perf_counter()
            for index, (energy, peak, bad) in zip(self.steps, values):
                try:
                    if bad:
                        raise FloatingPointError('Non-finite full-domain or auxiliary state detected.')
                    self.decision.update(index, energy, peak)
                except FloatingPointError as exc:
                    error = FloatingPointError(f'{exc} (diagnostic step {index})')
                    error.step = index
                    raise error from exc
            self.steps.clear()
