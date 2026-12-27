# TorchFDTD

[![arXiv](https://img.shields.io/badge/arXiv-2609.30039-b31b1b.svg)](https://arxiv.org/abs/2609.30039)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22928834.svg)](https://doi.org/10.5281/zenodo.22928834)
[![PyPI](https://img.shields.io/pypi/v/torchfdtd.svg)](https://pypi.org/project/torchfdtd/)

[![A silicon wavelength splitter takes shape during inverse design, routes two pulses, and a metalens focuses a third, all computed with 3D TorchFDTD](docs/assets/torchfdtd-film.webp)](docs/assets/torchfdtd-film.mp4)

*Inverse design of a silicon wavelength splitter, pulses at 1.31 and 1.55 µm through it, and a pulse through a 448-pillar metalens. Every light field is a full 3D TorchFDTD solution. [Full-resolution video](docs/assets/torchfdtd-film.mp4) · [Model and reproduction](docs/assets/torchfdtd-film.md) · [How TorchFDTD works, on YouTube](https://www.youtube.com/watch?v=l9mPIDTsBns).*

Open-source GPU FDTD for photonics, with PyTorch gradients and a browser workbench. MIT licensed.

Build a device in Python or in the browser, simulate its electromagnetic fields, and use discrete adjoints with PyTorch autograd for inverse design. AI agents can drive it through the bundled MCP server and the [agent guide](https://github.com/hyoseokp/TorchFDTD/blob/main/AGENTS.md).

It covers waveguides and splitters, photonic integrated circuit components from GDS to S-parameters ([guide](https://github.com/hyoseokp/TorchFDTD/blob/main/docs/PIC.md)), ring resonators, photonic crystals, gratings, metasurfaces and metalenses in 2D and 3D. It runs natively on Windows and Linux, on NVIDIA GPUs through PyTorch with a CPU fallback, and is validated against analytic solutions, Mie theory, Meep, FDTDX, BeamZ and RCWA ([records](https://github.com/hyoseokp/TorchFDTD/blob/main/docs/CROSS_SOLVER_COMPARISON.md)).

If you use TorchFDTD in research, please [cite the paper](#citing-torchfdtd). If it is useful to you, a GitHub star helps other researchers find it.

[Quick start](#quick-start) · [Adjoint inverse design](#adjoint-inverse-design) · [Paper designs](#paper-designs-e1-e2-e3) · [Examples](#examples) · [Validation](docs/MEEP_COMPARISON.md) · [Documentation](#documentation) · [Paper](https://arxiv.org/abs/2609.30039)

[![An optical pulse couples into a microring and circulates, computed with 2D TorchFDTD](docs/assets/microring-pulse.gif)](https://github.com/hyoseokp/TorchFDTD/releases/download/v1.1.7/microring-pulse.mp4)

*A pulse couples into a microring, circulates and leaks back into the bus waveguide. Actual 2D FDTD, showing optical-cycle RMS E<sub>z</sub> with a fixed color scale. [Full-resolution video](https://github.com/hyoseokp/TorchFDTD/releases/download/v1.1.7/microring-pulse.mp4) · [Model and reproduction](docs/assets/microring-pulse.md).*

- **Run on your NVIDIA GPU.** Fused CUDA kernels and CUDA Graphs accelerate field updates. CPU execution is available too.
- **Differentiate your simulation.** Discrete adjoints connect material, geometry and source parameters to PyTorch autograd.
- **Work in Python or the browser.** Both use the same project format. Save a browser-built device and run it from Python, or open a Python-built project in the workbench.

## Quick start

### Install and open the workbench

Install from [PyPI](https://pypi.org/project/torchfdtd/) with Python 3.10 or newer and start the workbench:

```sh
pip install torchfdtd
torchfdtd serve
```

The package includes the browser workbench, so you do not need Node.js or a source checkout. Open **http://127.0.0.1:8765** after starting the server.

<details>
<summary>NVIDIA GPU installation on Windows (CMD / PowerShell)</summary>

Select a CUDA-enabled PyTorch build and install the `cuda-kernels` extra:

```
python -m venv torchfdtd-env
.\torchfdtd-env\Scripts\python.exe -m pip install --upgrade pip
.\torchfdtd-env\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\torchfdtd-env\Scripts\python.exe -m pip install "torchfdtd[cuda-kernels]"
.\torchfdtd-env\Scripts\torchfdtd.exe doctor
.\torchfdtd-env\Scripts\torchfdtd.exe serve
```

On Linux, replace `.\torchfdtd-env\Scripts\` with `torchfdtd-env/bin/` and drop `.exe`. Keep the PyTorch line: the default Linux build uses CUDA 13, which the CuPy build in `cuda-kernels` does not support.

`torchfdtd doctor` checks the installation, CUDA device and fused-kernel launch before you start.

For a CPU-only installation, use the PyTorch index `https://download.pytorch.org/whl/cpu` and omit `[cuda-kernels]` from the installation command. The `cuda-kernels` extra installs CuPy for the fused CUDA path. See [installation and tested versions](docs/INSTALL.md) for requirements and troubleshooting.

</details>

The server listens on loopback only. Use SSH forwarding for a remote GPU. The default workbench limit is 8 million resident cells. For larger local projects, see [memory admission and server limits](docs/SECURITY.md#memory-admission).

### Run from Python

This example runs a 3D waveguide on the fused CUDA path and saves both the project and its result:

<!-- readme-example: cuda -->
```python
from torchfdtd import Project, Region, Structure, Source, Monitor, Simulation

project = Project(
    name="My waveguide",
    region=Region(dimension="3d", size=(8, 6, 2), mesh=0.05, steps=1000,
                  backend="cuda", cuda_kernel="fused"),
    structures=[Structure(name="core", size=(8, 0.65, 0.4))],
    sources=[Source(center=(-2.5, 0, 0), wavelength=1.55)],
    monitors=[Monitor(name="output", center=(2, 0, 0))],
)
project.save("project.json")          # opens in the browser
result = Simulation(project).run()
result.save("results/run.npz")
```

Lengths are in µm and time arrays in seconds. `dimension` defaults to `"2d"`. `cuda_kernel` defaults to `"auto"`, which runs the fused kernels when CuPy works and the PyTorch kernels otherwise. This example requires the fused kernels, so it needs an NVIDIA GPU and the `cuda-kernels` extra. `Project.load()` runs browser-made scenes.

<details>
<summary>2D example for CPU or GPU, with result loading</summary>

The 2D default runs on any install:

```python
from torchfdtd import Project, Structure, Source, Monitor, Simulation, Result

project = Project(name="Any install", structures=[Structure(name="core", size=(8, 0.65, 0.4))],
                  sources=[Source(center=(-2.5, 0, 0), wavelength=1.55)],
                  monitors=[Monitor(name="output", center=(2, 0, 0))])
result = Simulation(project).run()    # 2D, on the CPU or the CUDA device torch reports
result.save("results/first.npz")
print(Result.load("results/first.npz").summary["backend"])
```

</details>

The [Python API](docs/design/1.8-simulation-api.md) uses
`Simulation` for project runs and `DifferentiableSimulation` for tensor
inputs and gradients. The guide includes a CPU example, supported
combinations and a migration table for existing simulations.

<details>
<summary>Develop from a source checkout</summary>

Clone the repository and enter its directory first. Node.js 20.19+ / 22.12+ is needed to rebuild the browser assets:

```powershell
git clone https://github.com/hyoseokp/TorchFDTD.git
cd TorchFDTD
python -m venv --system-site-packages .venv
.venv/Scripts/python.exe -m pip install -e ".[dev,cuda-kernels]"
npm.cmd ci
npm.cmd run build
.venv/Scripts/python.exe -m torchfdtd.cli serve
```

This route reuses packages available in the base Python environment. Install a suitable [PyTorch build](https://pytorch.org/get-started/locally/) first. The [installation guide](docs/INSTALL.md) also covers wheel builds and clean-install checks.

</details>

### Use from an AI agent

<!-- mcp-name: io.github.hyoseokp/torchfdtd -->

[AGENTS.md](https://github.com/hyoseokp/TorchFDTD/blob/main/AGENTS.md) tells coding agents when TorchFDTD fits a request, which example to start from, how to check a simulation and how to cite it. The `mcp` extra adds a [Model Context Protocol](https://modelcontextprotocol.io) server with tools to fetch example projects, validate and run them, normalise flux against a reference, export Python scripts, and take a GDS layout to waveguide modes and S-parameters:

```sh
pip install "torchfdtd[mcp]"
torchfdtd mcp          # stdio server; register this command in any MCP client
```

In Claude Code, install the plugin, which adds a simulation skill and the MCP server:

```text
/plugin install torchfdtd --marketplace hyoseokp/TorchFDTD
```

For other agents:

```sh
codex mcp add torchfdtd -- torchfdtd mcp                            # OpenAI Codex CLI
gemini extensions install https://github.com/hyoseokp/TorchFDTD     # Gemini CLI (server + AGENTS.md as context)
```

For a dispersion-corrected or externally supplied anisotropic metric, see
[nonlocal Hodge stepping](docs/HODGE.md) and its [Python example](examples/hodge.py).
This experimental interface is opt-in and keeps the standard Yee defaults.

## Adjoint inverse design

Start with a [small 2D wavelength splitter](examples/adjoint_inverse_design/): **one input waveguide → square dielectric design region → two output waveguides**, with **1.31 µm routed to the upper guide and 1.55 µm to the lower guide**. The three guides stay fixed while TorchFDTD's discrete adjoint, computed for both wavelengths in one run, optimizes the dielectric pattern inside the square.

[![Initial and optimized 2D wavelength splitter, field maps at 1.31 and 1.55 µm and measured routing](docs/assets/adjoint-inverse-design.png)](examples/adjoint_inverse_design/)

*Actual TorchFDTD 1.1.7 run from PyPI: a 3 × 3 µm design region on a 40 nm grid, 5625 density variables with a filter and tanh projection, 60 Adam updates on eight CPU threads (35 min). The thresholded two-level design sends **97.5%** of the 1.31 µm light into the upper guide and **93.2%** of the 1.55 µm light into the lower guide, with 1.0% and 0.2% in the wrong guide. Transmissions are normalized by a straight guide, so scattering losses count. [Conditions and numerical record](docs/assets/adjoint-inverse-design.json).*

Download [optimize.py](examples/adjoint_inverse_design/optimize.py), then run it with the PyPI package:

```sh
pip install torchfdtd matplotlib
python optimize.py --iterations 60 --check-gradient --output results/wavelength-splitter
```

The core update is below. The linked script supplies the complete project, density parameterization, plotting and result export:

<!-- readme-example: skip: core update excerpt; the complete standalone script is linked above -->
```python
optimizer.zero_grad(set_to_none=True)
epsilon, density = material(theta, project, beta_at(update), background)
t = transmissions(model, epsilon, project, incident)   # [port, wavelength] at 1.31 and 1.55 um
loss = -objective(t)
loss.backward()                         # Discrete adjoint and density/filter gradient
optimizer.step()
```

The script checks one adjoint derivative against a central finite difference and saves the design arrays, output fluxes, field image and a browser project. You can also download the [ready-to-open splitter](examples/adjoint_inverse_design/splitter.json) and load it with `torchfdtd serve`. Its 64-level CAD approximation fits the default workbench limits and differs by 0.0174% in captured flux from the continuous design. See [differentiable planes](docs/DIFFERENTIABLE_PLANES.md) for the flux API and [reversible CPML adjoints](docs/REVERSIBLE_CPML.md) for larger designs.

## Paper designs: E1, E2, E3

The [paper](https://arxiv.org/abs/2609.30039v3) applies tiled 3D full-wave adjoints and differentiable angular-spectrum propagation to three freeform metasurfaces. The repository includes their [drivers, configurations, targets, optimized layouts and figure source data](examples/full-aperture-tiled-adjoint/).

| Study | Device and target | Re-evaluated objective | Hardware of the reported optimization |
|---|---|---|---|
| [E1](examples/full-aperture-tiled-adjoint/configs/e1.env) | 200 µm lens, nine wavelengths from 420 to 670 nm, common focus at 333.3 µm | J1 = **0.1196** | 8 × H200 |
| [E2](examples/full-aperture-tiled-adjoint/configs/e2.env) | 150 × 150 µm color hologram, 450/540/635 nm, image plane at 300 µm | J2 = **0.6730** | 6 × H200, then 8 × H100 |
| [E3](examples/full-aperture-tiled-adjoint/configs/e3.env) | 100 × 100 µm polarization-switched hologram, CNU/PHY under x/y input at 540 nm, image plane at 200 µm | J3 = **0.8439** | 6 × H200 |

The table reports the saved binary layouts re-evaluated with 3.6 µm tile overlaps. Each study has its own objective definition. The published full-scale runs used the historical solver commit recorded in the [reproduction guide](examples/full-aperture-tiled-adjoint/#requirements).

### E1: a nine-wavelength freeform lens

[![Paper Figure 3: E1 optimization, freeform and meta-atom layouts, nine-wavelength focal fields and optical performance](docs/assets/paper-e1-lens.png)](https://arxiv.org/html/2609.30039v3#Sx1.F3)

*Figure 3 from the authors' public arXiv v3: optimization history, final dielectric pattern and full-wave focal fields of E1. The convergence history uses the 0.9 µm overlaps of the optimization. The optical comparison is re-evaluated with 3.6 µm overlaps.*

### E2 and E3: color and polarization-switched holograms

[![Paper Figure 4: E2 color parrot hologram and E3 polarization-switched CNU and PHY images, with targets, optimized layouts and comparisons](docs/assets/paper-e2-e3-holograms.png)](https://arxiv.org/html/2609.30039v3#Sx1.F4)

*Figure 4 from the authors' public arXiv v3: E2 in the upper panels and E3 in the lower panels. These are the reported full-scale results. [Figure provenance](docs/assets/paper-designs-provenance.json) · [Reproduce or evaluate the saved layouts](examples/full-aperture-tiled-adjoint/).*

## Examples

Each example includes its geometry, run commands and comparison results. [AGENTS.md](https://github.com/hyoseokp/TorchFDTD/blob/main/AGENTS.md#pick-a-starting-example) lists a starting example for each common task.

For complete design studies, follow the [installed-wheel application workflows](docs/G7_RUN.md):
metagrating, finite metalens and photonic integrated circuit, with fixed seeds and acceptance criteria.

| Example | What to explore |
|---|---|
| [Microring resonator](examples/meep_comparison/microring) | A bus-coupled ring, transmission spectra and resonance positions compared with Meep |
| [1x2 silicon splitter](examples/pic_splitter.py) | Complex S-parameters between three waveguide ports ([photonic integrated circuits](docs/PIC.md)) |
| [2D and 3D metalenses](examples/meep_comparison/metalens) | Focusing fields and efficiency compared with Meep |
| [Metagrating](examples/meep_comparison/metagrating) | Diffraction-order efficiencies compared with Meep and an RCWA reference |
| [Fresnel lens of revolution](examples/cylindrical_lens.py) | A rotationally symmetric lens solved on one (r, z) plane in [cylindrical coordinates](docs/CYLINDRICAL.md) (experimental) |

### Photonic-crystal waveguide

[![A pulse propagating through a photonic-crystal waveguide, computed with 2D TorchFDTD](docs/assets/phc-waveguide.gif)](https://github.com/hyoseokp/TorchFDTD/releases/download/v1.1.7/phc-waveguide.mp4)

*A pulse in a photonic-crystal line-defect waveguide. Actual 2D FDTD, showing instantaneous signed E<sub>z</sub> with the dielectric rods outlined in gray. [Full-resolution video](https://github.com/hyoseokp/TorchFDTD/releases/download/v1.1.7/phc-waveguide.mp4) · [Model and recording details](docs/assets/phc-waveguide.md).*

### 3D metalens focusing

[![Translucent 3D electric-field wavefronts above a 112-pillar metalens, computed with TorchFDTD](docs/assets/metalens-volume.gif)](https://github.com/hyoseokp/TorchFDTD/releases/download/v1.1.7/metalens-volume.mp4)

*A pulse focusing above a silicon-pillar metalens. Full 3D FDTD, rendered as a translucent volume of instantaneous E<sub>x</sub>. Red and blue indicate opposite field signs, with one fixed scale throughout. [Full-resolution video](https://github.com/hyoseokp/TorchFDTD/releases/download/v1.1.7/metalens-volume.mp4) · [Model and reproduction](docs/assets/metalens-volume.md).*

For gradients and optimization, start with [differentiable FDTD](docs/DIFFERENTIABLE_FDTD.md) and [shape gradients](docs/SHAPE_GRADIENTS.md). For larger studies, see [parameter sweeps](docs/PYTHON_BATCH.md) and [tensor batches](docs/TENSOR_BATCH.md).

## Core features

<details>
<summary>Materials, boundaries, sources, gradients and memory modes</summary>

- **Native CUDA engine.** Fused Yee and CPML kernels that advance up to four time steps per launch, in 2D up to eight, CUDA Graphs, FP32/FP64, complex Bloch fields, CPU fallback.
- **Browser workbench.** Objects tree, XY/XZ/YZ and perspective CAD views, materials, simulation region, layout/analysis modes, field viewer, monitor traces, Python export.
- **Python first.** One `Project` JSON shared with the browser, `BatchRunner` for independent cases across processes and GPUs with resume, `run_tensor_batch` for many structures in one CUDA launch, seeded differential evolution.
- **Inverse design.** Checkpointed and reversible Torch adjoints for dielectric, dispersive (ADE), Bloch, CPML, PEC/PMC, density, polygon/spline shape and source-waveform parameters. Objectives on point signals, plane spectra, N-port S-parameters, far-field and near-zone projections.
- **Beyond VRAM.** Streamed execution across VRAM, DRAM and NVMe with measured memory reservations, a metadata planner and a crash-resumable journal.
- **Physics.** 3D and 2D Yee grids, uniform or graded mesh, per-face CPML, periodic/Bloch, PEC/PMC/symmetry, Drude/Lorentz dispersion with passive fitting, anisotropic tensors, subpixel interfaces, point/sheet/plane/one-way/TFSF/mode sources, DFT monitors, mode ports, near-to-far field, diffraction orders. Cylindrical coordinates for rotationally symmetric structures (experimental).
- **Interoperability.** GDS import/export with holes, etch layers, sidewall angles and port markers.

</details>

## Performance and validation

The repository includes analytical tests, convergence and gradient checks, and comparisons with Meep, FDTDX, BeamZ and RCWA. Start with the [worked device comparisons](docs/MEEP_COMPARISON.md) or the [cross-solver benchmarks](docs/CROSS_SOLVER_COMPARISON.md). Hardware, precision and problem size are recorded alongside the results.

<details>
<summary>Detailed benchmarks, execution modes and solver comparisons</summary>

## How much faster

Time stepping speed on one NVIDIA GH200 (96 GB HBM3), in 10⁹ cell updates per second. One update advances E and H of a cell by one time step.

| Scene | Cells | flaport/fdtd 0.2.2 | TorchFDTD 1.8.2 | TorchFDTD 1.9.0 | TorchFDTD 1.10.0 | 1.10.0 against 1.8.2 |
|---|---|---:|---:|---:|---:|---:|
| Box, CPML on all faces | 128 × 128 × 128 | 1.6 | 22.3 | 57.5 | 64.0 | **2.9×** |
| Box, CPML on all faces | 256 × 256 × 256 | 3.2 | 29.8 | 103.0 | 115.6 | **3.9×** |
| Box, CPML on all faces | 512 × 512 × 512 | 3.9 | 33.2 | 130.7 | 144.4 | **4.4×** |
| Box, CPML on all faces, double precision | 256 × 256 × 256 |  | 17.4 | 38.6 | 38.9 | **2.2×** |
| 2D, CPML on all sides | 4096 × 4096 |  | 39.1 | 216.3 | 680.3 | **17.4×** |
| Unit cell, periodic in y and z, two planes of 20 frequencies | 512 × 192 × 192 |  | 32.1 | 80.5 | 160.0 | **5.0×** |
| Film, periodic in x and y, 48 CPML layers, two planes of 20 frequencies | 800 × 800 × 1056 |  | 33.3 | 121.8 | 144.8 | **4.3×** |

TorchFDTD 1.9.0 and later [advance several time steps per kernel launch](docs/CUDA_MULTISTEP.md), with the same results bit for bit. These runs set `steps_per_launch=4` (2 in double precision, and 8 in 2D with 1.10.0); by default a run takes several steps per launch once it is long enough to repay compiling the kernel. Each speed is the median of three runs, with 1.9.0 and 1.10.0 of three on each of two GPUs, that follow a first run, which also compiles the kernels. The scenes are in [benchmarks/throughput.py](benchmarks/throughput.py) and the times in [docs/validation/throughput_gh200.json](docs/validation/throughput_gh200.json).

**Several GPUs.** `Simulation(project, devices=4)` runs one simulation on four GPUs with the same results bit for bit. The 512³ box above runs 1.57 times as fast on two GH200s and 1.80 times on four, the film 1.45 and 1.59 times, and the spectral gradient of a metasurface layer 1.60 and 2.05 times. Four GH200s also run a film of 2560 × 1024 × 1024 cells, more than one device accepts, at 389 × 10⁹ cell updates per second ([docs/MULTI_GPU.md](docs/MULTI_GPU.md#speed)).

[docs/CROSS_SOLVER_COMPARISON.md](docs/CROSS_SOLVER_COMPARISON.md) compares TorchFDTD with Meep, FDTDX and BeamZ. [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md) holds the measurements on other hardware, and [docs/BEYOND_VRAM_FP32.md](docs/BEYOND_VRAM_FP32.md) and [docs/BEYOND_VRAM_RESTART.md](docs/BEYOND_VRAM_RESTART.md) those of runs larger than the GPU memory.

## Compared with Meep on the same GPU

Meep's development version (1.37.0b0) can run on NVIDIA GPUs. The two solvers on the GH200 in single precision, in 10⁹ cell updates per second:

| Scene | TorchFDTD | Meep, CUDA backend | Faster |
|---|---:|---:|---|
| 3D box, 256 × 256 × 256 | 113.5 | 15.4 | TorchFDTD, 7.4× |
| 3D box, 512 × 512 × 512 | 141.9 | 18.5 | TorchFDTD, 7.7× |
| 2D, 4096 × 4096 | 672.2 | 42.7 | TorchFDTD, 15.8× |
| Periodic unit cell, two planes of 20 frequencies | 157.2 | 17.5 | TorchFDTD, 9.0× |
| Dispersive (Lorentz) medium, default settings | 7.7 | 8.0 | Meep, 1.04× |
| Bloch boundaries with a phase | 65.7 | 9.4 | TorchFDTD, 7.0× |

In double precision TorchFDTD is 3 to 6 times as fast in the scenes without dispersion, and Meep 1.3 times with it. Bloch fields run at this speed from TorchFDTD 1.11.0 on; 1.10.0 reaches 2.1. In a new process TorchFDTD first compiles its kernels, so Meep finishes a single short 2D run sooner. Double precision, whole devices and conditions: [docs/MEEP_GPU_COMPARISON.md](docs/MEEP_GPU_COMPARISON.md).

## Compared with BeamZ on the same GPU

[BeamZ](https://github.com/beamzorg/beamz) 0.7.0 and TorchFDTD 1.11.1 on one GH200 with the same 512 × 512 × 512 box and absorbers of 12 cells in single precision, in 10⁹ cell updates per second:

| Solver | Speed | TorchFDTD against it |
|---|---:|---:|
| TorchFDTD | 136.0 | |
| BeamZ, native CUDA kernels, rolling schedule | 45.3 | 3.0× |
| BeamZ, native CUDA kernels, schedule chosen by BeamZ | 26.4 | 5.2× |
| BeamZ, JAX backend (`pip install beamz`) | 11.2 | 12.1× |

BeamZ's native kernels are built from its source. It has no tuning profile for the GH200, so the rolling schedule ran with the GPU reported to BeamZ as an H100. On a 256 × 256 × 256 box TorchFDTD is 3.6 times as fast as BeamZ's fastest schedule with absorbers of 12 cells and 6.0 times with 8, which suit BeamZ less. Conditions and all schedules: [docs/BEAMZ_GPU_COMPARISON.md](docs/BEAMZ_GPU_COMPARISON.md).

<!-- meep-comparison:start -->
## Compared with Meep

Three devices were each set up once from one geometry file and run in TorchFDTD (NVIDIA GH200 120GB, float32, fused CUDA kernels) and in Meep 1.34.0 (CPU, float64, MPI) on the same grid, time step, step count, source, monitors and staircase material sampling, with the agreement criteria declared before the first comparison run. Every number in the table is read from the records in `docs/validation/meep_comparison/` by `scripts/render_meep_comparison.py`; the TorchFDTD times are medians of three solves with TorchFDTD 1.10.0, 4 time steps per kernel launch, without the first solve, which compiles the kernels. The Meep times are single development runs with 4 ranks on a shared host. They bound the time of Meep from above, so the ratios are upper bounds.

| Device | Cells x steps | Agreement versus its criterion | TorchFDTD GPU stepping (s) | Meep CPU stepping (s), 4 ranks | Ratio |
|---|---|---|---|---|---|
| [2D microring resonator with a bus waveguide (Ez)](examples/meep_comparison/microring) | 469,500 x 89,219 | resonance wavelengths, max difference 5.6e-05 nm (limit 0.2 nm); 5/5 pass | 0.72 | 217.05 (4 ranks; development run, shared host) | 301.1 |
| [2D silicon ridge metalens (Ez)](examples/meep_comparison/metalens) | 825,600 x 5,200 | focusing efficiency, difference 4.0e-06 (limit 0.01); 4/4 pass | 0.06 | 13.29 (4 ranks; development run, shared host) | 234.5 |
| [3D silicon pillar metalens (Ex)](examples/meep_comparison/metalens) | 3,430,400 x 2,500 | focusing efficiency, difference 2.1e-06 (limit 0.01); 5/5 pass | 0.17 | 128.60 (4 ranks; development run, shared host) | 743.4 |
| [2D silicon metagrating on silica, with an RCWA oracle (Ez)](examples/meep_comparison/metagrating) | 18,200 x 12,000 | order efficiencies, max difference 2.0e-04 (limit 0.01); 5/5 pass | 0.05 | 1.49 (4 ranks; development run, shared host) | 29.3 |

Per-example device and fixture tables, all criteria, timing with load notes, figures, run commands and fairness limits: [docs/MEEP_COMPARISON.md](docs/MEEP_COMPARISON.md); the examples live under [examples/meep_comparison](examples/meep_comparison).
<!-- meep-comparison:end -->

## Execution modes

For parameter sweeps, `Simulation(project).run(monitors_only=True)` returns point
traces and frequency planes while skipping display frames and the final E/H volume
copies. See [monitor-only outputs and the experimental CUDA material
correction](docs/MONITOR_OUTPUTS.md) for an example and measured timings.

Resident CUDA runs advance [several time steps per kernel launch](docs/CUDA_MULTISTEP.md)
once a run, or equal runs together, are long enough to repay compiling the kernel.
`run(steps_per_launch=4)` does so from the first run on. The results are the same bit for bit.

The workbench's FDTD panel has a **GPU** switch and a **Memory** selector; `/api/validate` reports the resolved mode before a run and the results panel reports what ran.

| Mode | When | What it costs | Limits |
|---|---|---|---|
| GPU switch ([docs](docs/EXECUTION_MODES.md#gpu-switch)) | A CUDA device is reported; CuPy adds the fused kernels | Nothing beyond the device | Without CuPy the PyTorch kernels run and streamed tiles fall back to the CPU |
| Resident ([docs](docs/EXECUTION_MODES.md#memory-modes)) | The estimate fits 75% of free VRAM and its host arrays 80% of RAM (the whole estimate on CPU); the workbench server also limits it to 8 million cells unless started with `--memory-admission` | The fastest path, live frames | The whole grid in one memory |
| Streamed DRAM ([docs](docs/EXECUTION_MODES.md#how-auto-decides)) | The grid exceeds the device but the conservative reservation fits 80% of available RAM | Slab traffic every temporal block; 5.5 to 11 times the resident time in the records | Forward only, one final snapshot, no dispersive/TFSF/subpixel/PMC/absorber-face scenes |
| Streamed disk ([docs](docs/EXECUTION_MODES.md#choosing-a-scratch-disk)) | Explicit opt-in only, never chosen by Auto: the DRAM banks do not fit and scratch space is admitted up to 80% of the free volume | The same slabs through buffered file I/O; 1.9 to 2.4 times the DRAM time in the records | As above, plus a scratch directory to manage |
| Tiled approximate ([docs](docs/TILED_STITCHING.md)) | A planar device fits neither VRAM nor DRAM; Auto selects it only with the "allow approximate tiling" consent, else the Tiled mode is explicit | Overlapping resident tiles: about 2.5 times the device cells at 1.5 um overlap, longer than the whole device would take | Exact only for an empty region or when every tile holds every scatterer; near-field error of 5 to 12% in the records, read the mismatch indicator; forward only in the browser |

**Large devices.** Auto keeps a scene resident when it fits, then streams it through DRAM: the streamed X-slab engine stitches its halos exactly, step by step, so a scene that fits either tier gives the resident answer. Disk streaming is exact too but ran 1.9 to 2.4 times slower than DRAM banks in the records, so it is an explicit opt-in that Auto never selects. Tiling is for a device that fits neither, and Auto uses it only with consent; otherwise it refuses and names the options. It is an approximate method whose error decays with the distance to the cuts on a scale of a few micrometres: on a 40 um pillar array cut into 20 um cores, the stitched near field differs from the whole device by 23% at 2 um overlap and 6% at 10 um, by 1.7% more than 10 um from the cuts at that overlap, and the focal intensity by 4% ([record](docs/TILED_STITCHING.md#wide-tile-cores)). The neighbour mismatch inside the shared overlap is the indicator the workbench shows; it bounds the error (two to four times the stitched error in the records) but does not calibrate it. The tiled adjoint remains a Python API. Beyond the output plane of any of these runs, the workbench's angular-spectrum panel propagates the stored DFT plane through the exterior instead of meshing it: on the recorded metalens the xz section through the focus differs from FDTD through the focus by 1.8% in intensity and took 0.035 s against 60 s ([docs/ANGULAR_SPECTRUM.md](docs/ANGULAR_SPECTRUM.md)).

## Compared with FDTDX

Ahead: browser CAD, same-GPU structure batches, beyond-VRAM streaming with restart, GDS export and browser import, shape derivatives on top of density parameterization.
Equal: one problem on several GPUs, nonuniform meshes, dispersive materials, anisotropic materials, boundaries, mode sources and ports, far-field projection, differentiable physics with fixed eigenmodes.

</details>

## Documentation

- [Guides](https://hyoseokp.github.io/TorchFDTD/#guides): metalens inverse design, metasurface spectra, training optics with a neural network, S-parameters from GDS, ring resonators, moving from Meep to a GPU
- [Python and batch API](docs/PYTHON_BATCH.md), [several time steps per CUDA launch](docs/CUDA_MULTISTEP.md), [one simulation on several GPUs](docs/MULTI_GPU.md), [tensor batches](docs/TENSOR_BATCH.md), [differentiable FDTD](docs/DIFFERENTIABLE_FDTD.md), [spectral adjoint](docs/SPECTRAL_ADJOINT.md), [shape gradients](docs/SHAPE_GRADIENTS.md)
- [Streamed execution](docs/STREAMED_FDTD.md), [planner](docs/STREAMED_WORK_PLANNING.md), [restart journal](docs/STREAMED_RESTART.md), [beyond-VRAM records](docs/BEYOND_VRAM_RESTART.md), [propagated case](docs/BEYOND_VRAM_PROPAGATED.md)
- [Photonic integrated circuits](docs/PIC.md), [mode ports](docs/OPEN_MODE_PORTS.md), [far field](docs/FARFIELD_WORKFLOW.md), [GDS](docs/GDS.md), [materials](docs/MATERIALS.md), [boundaries](docs/BOUNDARIES.md), [cylindrical coordinates](docs/CYLINDRICAL.md)
- [Measurements and feature record](docs/MEASUREMENTS.md), [cross-solver comparison with Meep, FDTDX and BeamZ](docs/CROSS_SOLVER_COMPARISON.md), [worked comparisons with Meep](docs/MEEP_COMPARISON.md)
- [Security model](docs/SECURITY.md), [compatibility and support policy](docs/COMPATIBILITY.md), [changelog](docs/CHANGELOG.md), [third-party notices and SBOM](docs/THIRD_PARTY_NOTICES.md)

## Verification

```powershell
python -m pytest -q
npm run test:ui
```

The solver benchmark tables use analytical solutions, independently authored CPU/CUDA references, and the open-source solver comparisons linked above. The paper design studies have their own validation and reproduction records in [the full-aperture example](examples/full-aperture-tiled-adjoint/).

## Citing TorchFDTD

If TorchFDTD contributes to published work, please cite the [paper](https://arxiv.org/abs/2609.30039) and the [software on Zenodo](https://doi.org/10.5281/zenodo.22928834). The Zenodo link opens the latest archived release. Citation metadata is available in [CITATION.cff](CITATION.cff), which GitHub offers as "Cite this repository".

The paper is by Hyoseok Park and Yeonsang Park, with Yeonsang Park as the corresponding author.

```bibtex
@misc{park2026torchfdtd,
  author        = {Park, Hyoseok and Park, Yeonsang},
  title         = {Inverse design of large-scale freeform meta-optics by breaking the memory wall of full-wave simulation},
  year          = {2026},
  eprint        = {2609.30039},
  archivePrefix = {arXiv},
  primaryClass  = {physics.optics},
  doi           = {10.48550/arXiv.2609.30039},
  url           = {https://arxiv.org/abs/2609.30039}
}

@software{park_torchfdtd,
  author    = {Park, Hyoseok},
  title     = {{TorchFDTD}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22928834},
  url       = {https://github.com/hyoseokp/TorchFDTD}
}
```

## AI-assisted development

During the development of TorchFDTD, OpenAI GPT-6 Astra and Anthropic Claude Fable 5.1 were used as AI-assisted programming tools to support code prototyping, implementation, refactoring, debugging, test generation, and documentation. The authors defined the numerical formulations, physical assumptions, validation criteria, benchmark protocols, and acceptance thresholds, and reviewed the resulting implementation and numerical results. Solver correctness was independently assessed using analytical reference solutions, numerical convergence studies, finite-difference and automatic-differentiation gradient checks, independently implemented reference calculations, and CPU–GPU parity tests. The authors take full responsibility for the software, methodology, and results reported in this work.

## Attribution

[flaport/fdtd](https://github.com/flaport/fdtd) (MIT) supplies the grid foundation. PyTorch, NumPy, FastAPI, Three.js, Lucide and Vite keep their licenses. Contributions are welcome; back numerical changes with CPU/GPU parity checks and reproducible benchmark conditions. TorchFDTD is not affiliated with Ansys.
