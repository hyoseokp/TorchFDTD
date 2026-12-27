"""Two fused, read-only reductions for full-domain stopping diagnostics.

Arrays remain owned by Torch. Each block reduces one contiguous array segment
in double precision, then a second kernel combines partials. No atomics, field
copies, or whole-domain double-precision temporaries are needed. A thread sums
real FP32 arrays by a cell of E and H, or by four elements of another array, as
unevaluated pairs of FP32 numbers (about 48 bits), scaled by a power of two so
that weak fields do not underflow: double precision arithmetic is slow on most
GPUs.
"""
import math
import time

import numpy as np
import torch

from .cuda_kernels import _compile

CELLS = 256*16                     # grid cells per block of the check of E and H


class CudaStateDiagnostics:
    def __init__(self, diagnostics, stepper=None):
        """stepper: a MultistepRun, whose two banks of fields and CPML memory replace the grid arrays."""
        import cupy
        self.cp = cupy
        g = diagnostics.grid
        self.device = g.E.device.index
        # The planes along x that the sums take: a slab of a run on several devices leaves out its ghosts.
        first, end = getattr(g, 'owned', (0, g.E.shape[0]))
        self.plane = math.prod(g.E.shape[1:3])
        self.owned = first*self.plane, end*self.plane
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
        self.tasks = torch.as_tensor(tasks, device=device)
        self.partial = torch.empty((self.cell_blocks+len(tasks), 3), device=device, dtype=torch.float64)
        self.output = torch.empty(3, device=device, dtype=torch.float64)
        self.blocks = len(tasks)
        real = 'double' if g.E.real.dtype == torch.float64 else 'float'
        stride = 2 if g.E.is_complex() else 1
        source = r'''
typedef REAL real;
#define PAIRS PAIRED
PLACE
#if PAIRS
// Add x*x*(w+dw), with x scaled by 2^-e, to the pair high+low.
__device__ __forceinline__ void add_square(float x, float w, float dw, int bits, float down, float& high, float& low) {
    const float y=bits<254 ? x*down : x*0.5f*__int_as_float(1<<23);
    const float p=y*y, dp=fmaf(y,y,-p);
    const float t=p*w, dt=fmaf(p,w,-t)+(p*dw+dp*w), s=high+t, z=s-high;
    low += ((high-(s-z))+(t-z))+dt;
    high = s;
}
// v/q as a pair
__device__ __forceinline__ void divide(float v, float q, float& w, float& dw) { const float u=1.f/q; w=v*u; dw=fmaf(-w,q,v)*u; }
// Exact scaling by 2^-e brings the largest element to [1, 2).
__device__ __forceinline__ int exponent(float largest) { return max(__float_as_int(largest)>>23, 1); }
__device__ __forceinline__ float downscale(int bits) { return __int_as_float(min(254-bits, 254)<<23); }
#endif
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
    for (long long row=start; row<n && row<start+1024*ROWS; row+=1024) {
        float x[4], largest=0;
#pragma unroll
        for (int j=0; j<4; ++j) {
            const long long i=row+threadIdx.x+256*j;
            x[j] = i<n ? data[i] : 0.f;
            if (!(fabsf(x[j]) <= 3.40282347e38f)) { bad=1; x[j]=0; }
            largest = fmaxf(largest, fabsf(x[j]));
        }
        if (kind==3 || largest==0) continue;
        const int bits=exponent(largest);
        const float down=downscale(bits);
        float high=0, low=0;
#pragma unroll
        for (int j=0; j<4; ++j) {
            const long long i=row+threadIdx.x+256*j;
            if (i<n) add_square(x[j], weight ? weight[i] : 1.f, 0, bits, down, high, low);
        }
        const double scale=factors[d]*__hiloint2double((bits-127+1023)<<20, 0);
        sum += ((double)high+(double)low)*(scale*scale);
    }
#else
    for (long long i=start+threadIdx.x; i<n && i<start+1024*ROWS; i+=256) {
        const long long at = kind<2 ? place(i) : i;
        const long long first = kind<2 ? FIRST : STRIDE*at;
        double re = (double)data[first];
        double im = STRIDE==2 ? (double)data[first+(kind<2 ? BESIDE : 1)] : 0.;
        if (!isfinite(re) || !isfinite(im)) bad=1;
        if (kind==3) continue;
        double scale=factors[d];
        double x=re*scale, y=im*scale;
        double w=weight ? (double)weight[kind<2 ? i/3 : i] : 1.0;
        if (kind==0) w /= (double)inverse[i];
        sum += (x*x+y*y)*w;
        if (kind<2) peak=fmax(peak,STRIDE==2 ? hypot(re,im) : fabs(re));
    }
#endif
    reduce(sum,peak,bad,out+3*blockIdx.x);
}
#if PAIRS
// E and H of a cell. desc: their descriptors.
extern "C" __global__ void diagnostic_cells(const long long* desc, double* out) {
    const real *E=(const real*)desc[0], *H=(const real*)desc[5], *volume=(const real*)desc[3], *inverse=(const real*)desc[4];
    const long long cells=desc[1]/3, start=(long long)blockIdx.x*CELLS+FROM;
    const unsigned char* codes=(const unsigned char*)desc[9]; // where set, `inverse` holds the values of each code
    double sum=0;
    float peak=0;
    bool bad=false;
    for (long long cell=start+threadIdx.x; cell<cells && cell<start+CELLS; cell+=256) {
        const long long at=place(3*cell), next=place(3*cell+1)-at;
        float x[6]={E[at], E[at+next], E[at+2*next], H[at], H[at+next], H[at+2*next]}, largest=0;
        const float* const e=inverse+3*(codes ? codes[coded(at)] : cell);
        const float q[3]={e[0], e[1], e[2]}, v=volume ? volume[cell] : 1.f;
#pragma unroll
        for (int j=0; j<6; ++j) {
            if (!(fabsf(x[j]) <= 3.40282347e38f)) { bad=true; x[j]=0; }
            largest = fmaxf(largest, fabsf(x[j]));
        }
        if (largest==0) continue;
        const int bits=exponent(largest);
        const float down=downscale(bits);
        float high=0, low=0;
#pragma unroll
        for (int j=0; j<6; ++j) {
            float w=v, dw=0;
            if (j<3) divide(v, q[j], w, dw);
            add_square(x[j], w, dw, bits, down, high, low);
        }
        sum += ((double)high+(double)low)*__hiloint2double((2*(bits-127)+1023)<<20, 0);
        peak = fmaxf(peak, largest);
    }
    reduce(sum,(double)peak,(double)bad,out+3*blockIdx.x);
}
#endif
extern "C" __global__ void diagnostic_final(const double* partial, double* out, int blocks) {
    double sum=0, peak=0, bad=0;
    for (int i=threadIdx.x; i<blocks; i+=256) {
        sum += partial[3*i];
        peak=fmax(peak,partial[3*i+1]);
        bad=fmax(bad,partial[3*i+2]);
    }
    reduce(sum,peak,bad,out);
}
'''.replace('FIRST', 'STRIDE*at' if stepper is None else 'at').replace('BESIDE', '1' if stepper is None else str(stepper.kernel.image_cells)).replace('REAL', real).replace('STRIDE', str(stride)).replace('PAIRED', str(int(self.paired))).replace('ROWS', str(self.rows)).replace('CELLS', str(CELLS)).replace('FROM', str(self.owned[0]))
        source = source.replace('PLACE', self._place(stepper))
        with cupy.cuda.Device(self.device), self._stream():
            self.kernel, self.module = _compile(source, self.device,
                cupy.cuda.Device(self.device).compute_capability, 'diagnostic_partial')
            self.finish = self.module.get_function('diagnostic_final')
            self.cells = self.module.get_function('diagnostic_cells') if self.paired else None
            self.views = tuple(cupy.from_dlpack(t) for t in (self.factors, self.tasks, self.partial, self.output))
            self.descriptor_views = [cupy.from_dlpack(t) for t in self.descriptors]

    @staticmethod
    def _place(stepper):
        """Position of field element i, counted in the grid order [x][y][z][component], and of a cell in the material codes from that of its first element."""
        if stepper is None:
            return '__device__ __forceinline__ long long place(long long i) { return i; }\n__device__ __forceinline__ long long coded(long long at) { return at; }'
        k = stepper.kernel
        kind = 'unsigned int' if 3*k.cells < 2**32 else 'long long'
        slow, fast = 'yz' if k.slow == 1 else 'zy'
        return (f'__device__ __forceinline__ long long place(long long element) {{ const {kind} i = ({kind})element, cell = i/3, '
                f'column = cell/{k.shape[2]}, z = cell-column*{k.shape[2]}, x = column/{k.shape[1]}, y = column-x*{k.shape[1]}; '
                f'return (({fast}/{k.strip}*{k.shape[0]}+x)*3+i-3*cell)*{k.step}+{slow}*{k.strip}+{fast}%{k.strip}; }}\n'
                f'__device__ __forceinline__ long long coded(long long at) {{ const {kind} i = ({kind})at; return i/{3*k.step}*{k.step}+i%{3*k.step}; }}')

    def _describe(self, diagnostics, e, h, memory):
        g = diagnostics.grid
        descriptors, factors = [], []

        def add(array, kind, weight=None, inverse=None, factor=1., count=None):
            count = array.numel() if count is None else count
            if not array.is_contiguous():
                raise ValueError('Diagnostic arrays must be contiguous.')
            self.arrays.append(array)
            for tensor in (weight, inverse):
                if tensor is not None:
                    self.arrays.append(tensor)
            descriptors.append([array.data_ptr(), count, kind,
                                weight.data_ptr() if weight is not None else 0,
                                inverse.data_ptr() if inverse is not None else 0])
            factors.append(factor)

        volume = None if bool((diagnostics.volume == 1).all()) else diagnostics.volume
        codes, inverse = self.stepper.kernel.medium if diagnostics.inverse is None else (None, diagnostics.inverse)
        first, end = self.owned
        add(e, 0, volume, inverse, count=3*end)
        add(h, 1, volume, codes, count=3*end)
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
        # Four to 64 elements per thread amortize the descriptor and reduction work of the blocks of a large grid.
        self.rows = min(16, max(1, sum(count for _, count, *_ in descriptors) >> 22))
        self.paired = g.E.dtype == torch.float32
        self.cell_blocks = -(-(end-first)//CELLS) if self.paired else 0
        starts = [np.arange(3*first if kind < 2 else 0, 0 if kind < 2 and self.paired else count, 1024*self.rows, dtype=np.int64) for _, count, kind, *_ in descriptors]
        tasks = np.concatenate([np.stack((np.full_like(start, d), start), axis=1) for d, start in enumerate(starts)])
        return descriptors, factors, tasks

    def _stream(self):
        return self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream,
                                           device_id=self.device)

    def _launch(self):
        factors, tasks, partial, output = self.views
        desc = self.descriptor_views[self.stepper.kernel.parity if self.stepper is not None else 0]
        with self.cp.cuda.Device(self.device), self._stream():
            if self.cells:
                self.cells((self.cell_blocks,), (256,), (desc, partial))
            if self.blocks:
                self.kernel((self.blocks,), (256,), (desc, factors, tasks, partial[self.cell_blocks:]))
            self.finish((1,), (256,), (partial, output, np.int32(self.cell_blocks+self.blocks)))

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
            self.flush()

    def flush(self):
        """Read back and judge the outstanding checks."""
        if not self.steps:
            return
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
