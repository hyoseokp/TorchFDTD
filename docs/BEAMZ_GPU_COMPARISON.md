# Compared with BeamZ on one GH200

TorchFDTD 1.11.1 and [BeamZ](https://github.com/beamzorg/beamz) 0.7.0 ran the same problem on one NVIDIA GH200 on 2026-12-27 ([record](validation/beamz_gpu_gh200.json), [script](../benchmarks/beamz_gpu.py)). TorchFDTD takes its time steps 6.0 times as fast as BeamZ's native CUDA kernels and 10.6 times as fast as BeamZ's JAX backend, which is what `pip install beamz` runs.

| Solver | 10⁹ cell updates per second | Time loop (s) | Whole run after the first (s) | First run (s) | TorchFDTD against it |
|---|---:|---:|---:|---:|---:|
| TorchFDTD, four steps per launch | 116.5 | 0.576 | 0.60 | 4.4 | |
| BeamZ, CUDA component, schedule chosen by BeamZ | 19.3 | 3.47 | 3.48 | 4.5 | 6.0 |
| BeamZ, CUDA component, `schedule="streamed"` | 19.4 | 3.47 | 3.47 | 3.6 | 6.0 |
| BeamZ, CUDA component, `schedule="mstep"` | 15.5 | 4.34 | 4.35 | 4.6 | 7.5 |
| BeamZ, JAX backend | 11.0 | 6.11 | 6.14 | 7.2 | 10.6 |

## The problem

A 256 × 256 × 256 grid with a 50 nm mesh, absorbers of 8 cells on all faces, a sphere of index 1.45 and radius 0.8 µm, a point source and 4,000 steps in single precision. It is the 256³ box of the [comparison with Meep](MEEP_GPU_COMPARISON.md). Both solvers use the same time step, the same staircase permittivity on the Yee grid, the same source samples and the same Ez cells for the source and the monitor. The Ez traces at the monitor differ by 1.3e-4 (relative L2). Each solver uses its own absorber profile.

## Conditions

- **GPU:** one GPU reserved for this job on a compute node. It held no other process and showed 0% utilization before the first run. The other three GPUs of the node were allocated to other jobs.
- **Order:** TorchFDTD ran before, between and after two passes of BeamZ. Each speed is the median of the time loops after the first run of every pass: nine for TorchFDTD and six for each row of BeamZ. The loops of one row differ by less than 1%.
- **Timing:** the time loop is what each solver reports itself, `summary["seconds"]` and `performance.runtime_s`. A whole run also includes setup and the copy of the results. First runs include compiling, or loading kernels compiled earlier from a cache on disk.
- **BeamZ's CUDA component:** version 0.32.0, built from the 0.7.0 source package for the GH200 (architecture 90) with CUDA 12.9, g++ 13 and JAX 0.9.0, the version it asks for. It is not part of the wheels on PyPI. The JAX backend ran with JAX 0.12.2.
- **Schedules of BeamZ:** left to choose, BeamZ takes one step at a time here because it has no measured profile for the GH200. `mstep` advances 16 steps per block.
- **Monitors:** TorchFDTD records Ez at the point at every step. BeamZ accumulates one frequency there; its trace comes from a separate run that is not timed.

This is one problem on one GPU. BeamZ documents a specialized rolling schedule for grids with absorbers of 12 cells and publishes its own results for much larger grids on several GPUs; neither was measured here. Nor were gradients, other materials or double precision.
