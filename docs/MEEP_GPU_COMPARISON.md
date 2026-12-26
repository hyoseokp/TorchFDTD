# Compared with Meep's CUDA backend

Meep's development version has a CUDA backend since December 2026 ([pull request 3401](https://github.com/NanoComp/meep/pull/3401)). Here TorchFDTD and Meep 1.37.0b0 run the same problems on NVIDIA GH200 GPUs, measured on 2026-12-25 and 26 ([record](validation/meep_gpu_gh200.json)). [MEEP_COMPARISON.md](MEEP_COMPARISON.md) compares the results of the two solvers in detail, with Meep on the CPU.

- **Ordinary materials:** TorchFDTD takes its time steps 7 to 16 times as fast in single precision and 3 to 6 times as fast in double precision.
- **Bloch boundaries with a phase:** TorchFDTD is 7.0 times as fast in single precision and 2.9 times in double precision. This needs the development version. TorchFDTD 1.10.0 computes Bloch fields without its fused kernels at 2.1 billion updates per second (1.1 in double precision), where Meep is 4.4 times (5.6 times) as fast.
- **Dispersive materials:** with default settings Meep is 1.04 times as fast in single precision and 1.3 times in double precision. The experimental option `fused_ade=True` makes TorchFDTD 2.0 times as fast as Meep in single precision.
- **A single short run:** TorchFDTD compiles its kernels first, so Meep finishes small 2D problems sooner.

## Time stepping

Billions of cell updates per second. The last column of each precision is TorchFDTD against Meep; below 1, Meep is faster.

| Scene | FP32 TorchFDTD | FP32 Meep | Ratio | FP64 TorchFDTD | FP64 Meep | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| 64³, absorber on all faces | 32.1 | 4.1 | 7.8 | | | |
| 128³, absorber on all faces | 65.4 | 8.3 | 7.9 | 24.2 | 5.9 | 4.1 |
| 256³, absorber on all faces | 113.5 | 15.4 | 7.4 | 37.3 | 9.8 | 3.8 |
| 512³, absorber on all faces | 141.9 | 18.5 | 7.7 | 44.6 | 12.7 | 3.5 |
| 2D, 1024² | 187.6 | 18.8 | 10.0 | | | |
| 2D, 4096² | 672.2 | 42.7 | 15.8 | 180.9 | 28.8 | 6.3 |
| Unit cell 512 × 192 × 192, two planes of 20 frequencies, every step | 157.2 | 17.5 | 9.0 | 37.9 | 12.0 | 3.2 |
| The same, every 8th step | 167.3 | 18.3 | 9.2 | | | |
| 256³, half of it a Lorentz medium | 7.7 | 8.0 | **0.96** | 4.5 | 5.8 | **0.78** |
| The same, TorchFDTD with `fused_ade=True` | 16.2 | 8.0 | 2.0 | | | |
| Unit cell 512 × 192 × 192, Bloch phase | 65.7 | 9.4 | 7.0 | 18.2 | 6.4 | 2.9 |

FP32 is Meep's backend `cuda-single`, which keeps the fields in single precision on the GPU, and FP64 its backend `cuda`. TorchFDTD takes several steps per launch in the scenes without dispersion. Each speed is the median of three runs after a first one.

## Whole devices

The [microring, metalenses and metagrating](../examples/meep_comparison) on the same grid, time step, step count and monitors. With both of Meep's backends all agreement criteria of these examples pass. Times in seconds, single precision:

| Device | Stepping, TorchFDTD | Stepping, Meep | Ratio | Repeated solve with setup, TorchFDTD | Meep | First solve of a new process, TorchFDTD | Meep |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2D microring | 0.738 | 6.86 | 9.3 | 0.80 | 7.00 | 5.3 | 7.0 |
| 2D ridge metalens | 0.057 | 0.347 | 6.1 | 0.16 | 0.62 | 5.8 | **1.3** |
| 3D pillar metalens | 0.175 | 2.85 | 16.3 | 0.41 | 4.25 | 3.0 | 4.6 |
| 2D metagrating | 0.050 | 0.601 | 11.9 | 0.08 | 0.61 | 2.5 | **1.2** |

The repeated solves are medians of three, for TorchFDTD with four steps per launch. The first solves are single runs, for TorchFDTD with default settings and an empty kernel cache.

## Conditions

- Meep is the aarch64 wheel that the CI of [pull request 3415](https://github.com/NanoComp/meep/pull/3415) built (commit cf999d4b), compiled without fused multiply-adds. Meep's documentation puts their gain below 1%.
- Choices in favour of Meep: in the first table it records no point trace, which TorchFDTD does at every step, and it skips its NaN check and the copy of the fields at the end of a run. The device times use Meep's own Gaussian source ([meep_native_source.py](../examples/meep_comparison/meep_native_source.py)), because the shared pulse of the agreement runs is a Python function that Meep calls at every step.
- The GPU belongs to a shared debug node. Other processes held up to 30 GB of its memory and nvidia-smi showed 0% utilization before and after each group of runs.
- With its default tolerances, 20 of the 22 tests of Meep's CUDA backend passed on this machine; `test_bfast` and `test_sources` failed. We did not find the cause. A separate check with an extended 3D source agreed with Meep on the CPU to 1e-14.
- Only forward runs on one GPU were measured, no gradients and no runs on several GPUs.

The scenes are in [benchmarks/meep_gpu.py](../benchmarks/meep_gpu.py). TorchFDTD ran them with this script on 2026-12-26, in the development version after 1.10.0. Meep ran them on 2026-12-25 with an earlier form of the script and the same settings, on another GPU of the same type. A first TorchFDTD pass over the 512³, 1024² and 4096² grids was slower by 14 to 34%, probably because of other work on the shared node, and was repeated; the table holds the repetition. The device times are from 2026-12-25 with TorchFDTD 1.10.0.
