"""Optional shared CUDA interpolation and online six-component plane DFT.

Torch owns the state. One launch evaluates double-precision spectral phases. One
launch for each time_downsample interpolates its planes and adds the samples to
their complex spectra.
No history of volume fields, time-by-frequency table, or atomic sum is needed.
"""
from __future__ import annotations

import torch

from .cuda_kernels import _compile


def plane_blocks(sizes, least=512, each=256):
    """Work of a launch in blocks of `each` samples: rows (monitor, first sample, first frequency, end of the frequencies).

    A thread adds its sample to one frequency after the other. Where the samples make few blocks, the frequencies are
    divided too, so that the blocks fill the device. sizes: (monitor, samples, frequencies) of every plane."""
    blocks = sum(-(-samples//each) for _, samples, _ in sizes)
    rows = []
    for monitor, samples, frequencies in sizes:
        part = max(16, -(-frequencies*blocks//least))
        rows += [(monitor, sample, f, min(f+part, frequencies)) for sample in range(0, samples, each) for f in range(0, frequencies, part)]
    return rows


class FusedFrequencyPlanes:
    def __init__(self, monitors, *, phase_kernel='cuda'):
        if phase_kernel not in ('torch','cuda'):
            raise ValueError('phase_kernel must be torch or cuda.')
        self.phase_kernel=phase_kernel
        self.monitors = list(monitors)
        if any(not m.torch or not m.grid.E.is_cuda or m.grid.E.is_complex()
               for m in self.monitors):
            raise ValueError('Fused frequency monitors require real CUDA fields. Use cuda_monitor_kernel="torch" for CPU or Bloch fields.')
        import cupy
        self.cp = cupy
        first = self.monitors[0]
        self.device = first.grid.E.device.index
        dtype, device = first.grid.E.dtype, first.grid.E.device
        if any(m.grid.E.dtype != dtype or m.grid.E.device != device or m.value.dtype!=first.value.dtype for m in self.monitors):
            raise ValueError('Fused frequency monitors must share a CUDA device and precision.')
        self.phases = []
        self.owners = []
        groups = {}
        rows = []
        for m in self.monitors:
            key = (m.frequency.tobytes(), m.grid.time_step)
            if key not in groups:
                phase = torch.empty_like(m.omega)
                ephase = torch.empty_like(m.half_phase)
                hphase = torch.empty_like(ephase)
                group = (m.omega, m.half_phase, phase, ephase, hphase)
                groups[key] = group
                self.phases.append(group)
            _, _, _, ephase, hphase = groups[key]
            nc=len(m.components)
            padding=[torch.empty(0,device=device)]*(6-nc)
            arrays = [m.grid.E, m.grid.H, *[x[0] for x in m.maps],*padding,
                      *[x[1] for x in m.maps],*padding, m.value, *m.windows,
                      ephase, hphase]
            self.owners.extend(arrays)
            rows.append([*(a.data_ptr() for a in arrays),m.value.shape[1],len(m.frequency),m.maps[0][0].shape[0],nc,
                         sum(c.startswith('E') for c in m.components),m.monitor.time_downsample])
        # Planes with the same time_downsample share a launch, on the steps that they sample.
        blocks={every:plane_blocks([(j,row[19]*row[22],row[20]) for j,row in enumerate(rows) if row[24]==every])
                for every in sorted({row[24] for row in rows})}
        table = torch.tensor(rows, device=device, dtype=torch.int64)
        block_tables = [torch.tensor(block, device=device, dtype=torch.int64) for block in blocks.values()]
        # One thread per frequency in each distinct frequency/dt group. Planes
        # share these buffers, with a single writer and ordered later readers.
        phase_table=torch.tensor([[omega.data_ptr(),half.data_ptr(),e.data_ptr(),h.data_ptr(),omega.numel()]
            for omega,half,_,e,h in self.phases],device=device,dtype=torch.int64)
        self.max_frequencies=max(group[0].numel() for group in self.phases)
        self.owners.extend((table, *block_tables,phase_table))
        source = r'''
typedef REAL real;
typedef SPECTRAL spectral;
extern "C" __global__ void spectral_phases(const long long* groups,
                                          const long long* counter) {
    const long long* row=groups+5*blockIdx.y;
    long long f=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(f>=row[4]) return;
    const double* omega=(const double*)row[0];
    const spectral* half=(const spectral*)row[1];
    spectral* e=(spectral*)row[2];
    spectral* h=(spectral*)row[3];
    double angle=omega[2*f+1]*(double)(counter[0]+1);
    double si,co;
    sincos(angle,&si,&co);
    spectral er=(spectral)co, ei=(spectral)si;
    e[2*f]=er; e[2*f+1]=ei;
    h[2*f]=er*half[2*f]-ei*half[2*f+1];
    h[2*f+1]=er*half[2*f+1]+ei*half[2*f];
}
// A thread interpolates one sample and adds it to a range of the frequencies.
extern "C" __global__ void accumulate_planes(const long long* table, const long long* blocks,
                                           const long long* counter) {
    const long long* block=blocks+4*blockIdx.x;
    const long long* row=table+25*block[0];
    const long long step=counter[0],n=row[19],k=row[21],nc=row[22],i=block[1]+threadIdx.x;
    if(step%row[24] || i>=nc*n) return;
    const int c=(int)(i%nc);
    const bool magnetic=c>=row[23];
    const long long p=i/nc;
    const real* field=(const real*)row[magnetic];
    const long long* indices=(const long long*)row[2+c];
    const real* weights=(const real*)row[8+c];
    real value=0;
    for(int j=0;j<k;j++) value+=field[indices[j*n+p]]*weights[j*n+p];
    value=value*((const real*)row[15+magnetic])[step];
    const spectral* phase=(const spectral*)row[17+magnetic];
    spectral* output=(spectral*)row[14]+2*i;
    const long long end=block[3];
    for(long long f=block[2];f<end;f++) {
        spectral* sum=output+2*f*nc*n;
        sum[0]+=phase[2*f]*value;
        sum[1]+=phase[2*f+1]*value;
    }
}
'''.replace('REAL', 'double' if dtype == torch.float64 else 'float').replace('SPECTRAL','double' if first.value.dtype==torch.complex128 else 'float')
        with cupy.cuda.Device(self.device), self._stream():
            self.accumulate_kernel, self.module = _compile(source, self.device,
                cupy.cuda.Device(self.device).compute_capability, 'accumulate_planes')
            self.phase_function = self.module.get_function('spectral_phases')
            self.table = cupy.from_dlpack(table)
            self.launches = {every:(len(block),cupy.from_dlpack(a)) for (every,block),a in zip(blocks.items(),block_tables)}
            self.phase_table=cupy.from_dlpack(phase_table)
        self.counter = None

    def _stream(self):
        return self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream,
                                          device_id=self.device)

    def update(self, counter, step=None):
        """Add the samples of step counter[0]. step: the same number where the host knows it, which
        saves the launches for planes that skip the step."""
        due=[launch for every,launch in self.launches.items() if step is None or step%every==0]
        if not due:
            return
        # Retain the previous expression for independent ablation/validation.
        # The CUDA path computes phases from absolute time, never recurrence.
        if self.phase_kernel=='torch':
            for omega, half, phase, ephase, hphase in self.phases:
                torch.exp(omega*(counter+1), out=phase)
                ephase.copy_(phase)
                torch.mul(ephase, half, out=hphase)
        with self.cp.cuda.Device(self.device), self._stream():
            if self.counter is None:
                self.counter = counter
                self.counter_view = self.cp.from_dlpack(counter)
            elif counter is not self.counter:
                raise ValueError('A fused monitor group must retain its time counter.')
            if self.phase_kernel=='cuda':
                self.phase_function(((self.max_frequencies+127)//128,len(self.phases)),(128,),
                                    (self.phase_table,self.counter_view))
            for count,blocks in due:
                self.accumulate_kernel((count,),(256,),(self.table,blocks,self.counter_view))
