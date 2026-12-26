---
title: How to run a slow Meep simulation on a GPU
description: Meep's own CUDA backend, its limits, and when moving the model to a GPU FDTD solver such as TorchFDTD pays off, with a parameter-by-parameter translation.
updated: 2026-12-24
---
A 3D [Meep](https://github.com/NanoComp/meep) run that takes hours has two routes to a GPU: Meep's own GPU backend, which keeps your script, or a rewrite for a solver built for GPUs. Try the first one first.

## 1. Meep's CUDA backend

Meep's development version gained a CUDA backend in December 2026 ([pull request 3401](https://github.com/NanoComp/meep/pull/3401)). According to its documentation, the script stays the same and the backend is chosen in the constructor or by an environment variable:

```sh
MEEP_BACKEND=cuda python my_simulation.py
```

- It was merged after Meep 1.36.0 (19 November 2026), so check that your version has it. Its [documentation](https://github.com/NanoComp/meep/blob/master/doc/docs/GPU_Acceleration.md) describes the build with `--with-cuda` and the Linux wheels.
- A few features still run on the CPU, such as the frequency-domain solver and materials that change during a run. Meep prints the reason when it falls back.
- Small 2D problems gain little, because launching the kernels takes as long as the step.

If this covers your problem, you are done.

## 2. When to move the model to TorchFDTD

[TorchFDTD](https://github.com/hyoseokp/TorchFDTD) is a separate FDTD solver (MIT licence) whose kernels were written for NVIDIA GPUs. Moving a model costs you a rewrite of the script, so do it for one of these reasons:

- You want gradients inside PyTorch, for example with a [neural network in the same loss](neural-network-metasurface-pytorch.md).
- You work on Windows without WSL.
- The grid does not fit the GPU: TorchFDTD can [stream it through host memory or disk](docs/EXECUTION_MODES.md).
- You run many variants of one device: [tensor batches](docs/TENSOR_BATCH.md) step them in one kernel launch.

Stay with Meep for nonlinear or gyrotropic materials, multilevel gain media, or an established workflow built on MPB and its eigenmode sources.

## Same device, same answer

Four devices were run in both solvers on the same grid, time step, source and monitors, with the pass limits fixed beforehand:

| Device | Quantity | Difference |
|---|---|---|
| 2D microring | resonance wavelengths | 5.6e-05 nm |
| 2D ridge metalens | focusing efficiency | 4.0e-06 |
| 3D pillar metalens | focusing efficiency | 2.1e-06 |
| 2D metagrating | order efficiencies | 2.0e-04 |

The time stepping of the 3D metalens (3.4 million cells, 2,500 steps) took 0.17 s on one NVIDIA GH200 in single precision. Meep 1.34 took 129 s on 4 CPU cores of a shared workstation in double precision, which is an upper bound for Meep. These runs used Meep on the CPU. [Conditions, scripts and records](docs/MEEP_COMPARISON.md).

On the same GH200, Meep's CUDA backend took 2.9 s for this metalens in single precision. Over a set of test scenes with ordinary materials, TorchFDTD stepped 7 to 16 times as fast, and with a Bloch phase 7 times (in the development version; Meep is 4.4 times as fast as TorchFDTD 1.10.0 there). Meep was slightly faster with a dispersive medium in default settings, and it finishes a single short 2D run sooner because it compiles no kernels. [Speed on the same GPU](docs/MEEP_GPU_COMPARISON.md).

## Translate a Meep script

| Meep | TorchFDTD |
|---|---|
| `resolution=40` with a = 1 µm | `Region(mesh=0.025)`, always in µm |
| `cell_size=mp.Vector3(8, 6)` | `Region(dimension="2d", size=(8, 6, 0.025))` |
| `mp.PML(1.0)` | `Region(pml_cells=40)`; the PML also lies inside the cell |
| `mp.Block`, `mp.Cylinder`, `mp.Prism` | `Structure(kind="rectangle")`, `"circle"`, `"polygon"` |
| `mp.Medium(index=3.48)` | `Material(name="Si", index=3.48)` |
| `default_material` | `Region(background_index=...)` |
| `k_point=mp.Vector3()` | `BoundaryFace(kind="periodic")` on both faces of the axis |
| `mp.Source(mp.GaussianSource(...), component=mp.Ez)` | `Source(component="Ez", wavelength=1.55, pulse_cycles=3)` |
| `sim.add_flux(...)` | `FieldMonitor(normal="x", spectrum=SpectrumSettings(...))` |
| `load_minus_flux_data`, then divide by the straight run | `normalize_flux(sample, reference, subtract_incident=True)` |
| `run(until=T)` | `Region(steps=...)`, a number of time steps |

Two differences change numbers. Meep averages the permittivity at interfaces by default, TorchFDTD samples a staircase by default ([subpixel interfaces](docs/SUBPIXEL_INTERFACES.md)). Set `eps_averaging=False` in Meep for a like-for-like check. The Courant numbers also differ by default, so compare run times in femtoseconds, not in steps.

## A first check

Run your smallest useful case in both solvers, compare one spectrum, then refine the mesh in both. The [microring scripts](examples/meep_comparison/microring) are a complete pair to copy from, and the [ring resonator guide](ring-resonator-spectrum.md) shows the TorchFDTD side alone.
