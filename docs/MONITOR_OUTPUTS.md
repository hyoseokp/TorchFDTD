# Resident solves with monitor outputs only

For a sweep that consumes point traces or plane spectra, request a
`MonitorResult`. The default `Simulation.run()` still produces a full
`Result` with display frames and the final E and H volumes.

```python
from torchfdtd import FieldMonitor, Project, Region, Simulation, Source

p = Project(
    region=Region(dimension="3d", size=(4, 4, 4), mesh=0.1, steps=400),
    sources=[Source(center=(-0.8, 0, 0), wavelength=1.55)],
    monitors=[FieldMonitor(name="output", center=(0.8, 0, 0),
                           size=(0, 1, 1), normal="x",
                           record_fields=(), record_poynting=(), record_flux=True)],
)
result = Simulation(p).run(monitors_only=True)
power = result.field_monitor("output")
print(power["frequency_hz"], power["flux"])
```

- The compact result exposes `project`, `summary`, `signals`, `times`,
  `point_monitors`, `spectra`, `frequency_fields`, `field_monitor()`,
  `monitor_data()` and `flux_data()`. Use a full run for frame callbacks,
  final fields, the permittivity slice, or NPZ/HDF5 export.
- The option is for resident Cartesian `Simulation` projects with at least
  one active monitor. Tensor-material and endpoint-storage paths reject it.
  The existing conservative memory admission checks still apply.
- To normalize reflection by subtracting incident fields, keep the tangential
  E and H components in both planes. If the only requested quantity on a
  plane is signed flux, the compact CUDA path integrates the Poynting vector
  in double precision on the device and copies one value per frequency.
  GPU and CPU reductions can differ at roundoff, especially near zero.
- Set `cuda_graph_steps=8` on CUDA to try more time steps per replay. The
  default remains one. A larger graph can add setup time and consume more
  memory. Every physical source and monitor sample is retained.
- Fixed-step solves with fused diagnostics can batch up to 256 checks in
  6 KiB of device memory. The diagnostic steps and history are preserved,
  except that with `monitors_only=True` a run of several steps per launch
  makes a check at the end of the launch that contains its step
  ([CUDA_MULTISTEP.md](CUDA_MULTISTEP.md#supported-runs)).
  A failure can be reported later, with the step of its check. Decay
  shutoff, a field limit, or a cancellation token keeps checks immediate.
  `summary["diagnostic_readbacks"]` counts batches copied to the host, not
  individual checks. The final field check still runs if diagnostics are off.
  A full run without a progress callback batches its checks and display frames
  in the same way and reads them back at least once per second.

## Experimental material correction

Pass `fused_ade=True` to `Simulation.run` for a real, fused CUDA simulation
with active Drude or Lorentz samples and staircase interfaces. Use it with
either output policy. The correction gathers the old electric field before
the Yee update. A single CUDA kernel per material state then updates all
poles and writes back E, P and Q. The pole sum can differ in its rounding
from the default Torch path. Compare both paths for the intended geometry
and duration before relying on a new configuration. This option does not
change the adjoint, tensor batch, streamed or workbench execution paths.
Dispersive absorber samples and subpixel corrections are unsupported.

## Reproduce the timing comparison

Run `python -m benchmarks.monitor_outputs --size 96 --steps 800 --repeats 5`
on an NVIDIA GPU with the CUDA kernels extra. The benchmark checks a point
trace and nine signed flux samples against the full solve, warms each mode,
and rotates the order of timed runs. The wall time covers the call to
`Simulation.run` with a cached plan. Loop time excludes setup and final
output processing. For the recorded run, see
[the JSON measurements](validation/monitor-outputs-rtx5080.json).

| RTX 5080, FP32, 96³, 800 steps | Full | Monitors | Monitors, graph 8 | Monitors, graph 8, fused ADE |
| --- | ---: | ---: | ---: | ---: |
| Dielectric sphere, median wall time | 76.78 ms | 69.78 ms | 68.91 ms | — |
| Three-pole sphere, median wall time | 110.85 ms | 100.36 ms | 99.42 ms | 77.78 ms |

Both runs used a point source, eight PML cells on each face, one point
monitor and one flux-only plane. The full run also returned 40 frames
and both final volumes. These are output-policy and implementation
comparisons for these two cases. Larger domains, other monitors and
different GPUs can give different speedups.
