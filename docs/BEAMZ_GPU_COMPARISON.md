# Compared with BeamZ on one GH200

TorchFDTD 1.11.1 and [BeamZ](https://github.com/beamzorg/beamz) 0.7.0 ran the same problems on one NVIDIA GH200 on 2026-12-27 ([record](validation/beamz_gpu_gh200.json), [script](../benchmarks/beamz_gpu.py)). On a 512 × 512 × 512 grid TorchFDTD takes its time steps 3.0 times as fast as BeamZ's fastest schedule, the rolling one of its native CUDA component. BeamZ does not select that schedule on a GH200 by itself; it ran because the GPU was reported to BeamZ as an H100.

## 512³ cells, absorbers of 12 cells

| Solver | 10⁹ cell updates per second | Time loop (s) | Whole run after the first (s) | TorchFDTD against it |
|---|---:|---:|---:|---:|
| TorchFDTD, four steps per launch | 136.0 | 0.987 | 1.08 | |
| BeamZ, rolling schedule (H100 profile) | 45.3 | 2.96 | 2.98 | 3.0 |
| BeamZ, `schedule="mstep"` | 39.7 | 3.38 | 3.39 | 3.4 |
| BeamZ, schedule chosen by BeamZ | 26.4 | 5.09 | 5.11 | 5.2 |
| BeamZ, JAX backend | 11.2 | 11.96 | 12.02 | 12.1 |

1,000 steps. `cuda_plan` reports `rolling_band: 128` for the rolling schedule. The Ez traces at the monitor differ by 2.3e-6 (relative L2).

## 256³ cells

Billions of cell updates per second over 4,000 steps, with TorchFDTD against BeamZ in brackets:

| Solver | Absorbers of 12 cells | Absorbers of 8 cells |
|---|---:|---:|
| TorchFDTD, four steps per launch | 101.7 | 116.5 |
| BeamZ, H100 profile, memory policy `speed` | 28.1 (3.6) | |
| BeamZ, H100 profile | 25.8 (3.9) | |
| BeamZ, `schedule="mstep"` | 24.5 (4.2) | 15.5 (7.5) |
| BeamZ, schedule chosen by BeamZ | 21.1 (4.8) | 19.3 (6.0) |
| BeamZ, `schedule="streamed"` | | 19.4 (6.0) |
| BeamZ, JAX backend | 10.7 (9.5) | 11.0 (10.6) |

- **8 cells do not suit BeamZ.** Its specialized kernel for single steps takes absorbers of 12 cells only, and its multistep schedule is slower than single steps with 8 cells but faster with 12.
- **The grid is too small for the rolling schedule,** which starts at 100 million cells.
- The traces differ by 3.5e-5 with 12 cells and by 1.3e-4 with 8.

## The problem

A cube with a 50 nm mesh, absorbers on all faces, a sphere of index 1.45 and radius 0.8 µm, and a point source, in single precision. Both solvers use the same time step, the same staircase permittivity on the Yee grid, the same source samples and the same Ez cells for the source and the monitor. Each solver uses its own absorber profile.

## Conditions

- **GPU:** one GPU reserved for each of two jobs, one for the absorbers of 8 cells and one for those of 12. It held no other process and showed 0% utilization before the first run.
- **Order:** TorchFDTD ran before and after BeamZ in every scene. Each speed is the median of three to nine time loops that follow a first run. The loops of one row differ by less than 1%.
- **Timing:** the time loop is what each solver reports itself, `summary["seconds"]` and `performance.runtime_s`. A whole run also includes setup and the copy of the results. The first runs are in the record.
- **BeamZ's CUDA component:** version 0.32.0, built from the 0.7.0 source package for the GH200 (architecture 90) with CUDA 12.9, g++ 13 and JAX 0.9.0, the version it asks for. It is not part of the wheels on PyPI. The JAX backend, which is what `pip install beamz` runs, used JAX 0.12.2.
- **H100 profile:** BeamZ 0.7.0 has measured tuning profiles for some GPUs and none for the GH200, so by itself it takes one step at a time here. The script replaces the name of the GPU that BeamZ reads by `NVIDIA H100 80GB HBM3`, and BeamZ then picks its schedule as on that GPU. The memory policy `speed` gave the same speed at 512³.
- **Monitors:** TorchFDTD records Ez at the point at every step. BeamZ accumulates one frequency there; its trace comes from a separate run that is not timed.
- **Script:** the scenes with 12 cells ran with an earlier form of it and the same settings.

Larger grids, gradients, other materials, double precision and several GPUs were not measured.
