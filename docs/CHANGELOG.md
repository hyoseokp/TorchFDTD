# Changelog

User-visible changes of TorchFDTD, newest first, one line per change with the commit
that made it. The rules for what goes here, for deprecations and for result-impact
notices are in [COMPATIBILITY.md](COMPATIBILITY.md). Dated sections correspond
to release versions, and the unreleased section collects changes for the next release.
Commits that only record validation evidence or documentation ("Record ...",
"[skip ci]") are not listed; `git log` has them.

## Unreleased

### Fixed

- `estimate` checks custom frequencies against the monitor's effective settings, including inherited ones. CPU and automatic runs keep the launch coordinates in `oneway_planes` even with frequency monitors. The grid alignment warning now searches sorted nodes and stops after finding enough names to display (c7c9bd3).
- Diffraction checks reject complex 2D periods and Bloch wavevectors, fractional orders that rounded to integers and orders that overflowed the Nyquist check. The [interpolation advice](RADIATION.md#2d-gratings) now distinguishes the two polarizations (0b27cc4).
- `diffraction_record` reports scalar orders for 2D lines, accepts CUDA order tensors and rejects a reference of a different dimension. `ResultRecord.as_dict()` exports nonfinite numbers as JSON null while preserving the NumPy arrays and reasons (0b27cc4).
- The spectral adjoint works with separate PyTorch CPU and CUDA precision settings. Overlapping calls keep their full FP32 products and ordered sums until the last call exits, then restore the caller's settings. A strict deterministic policy stays strict (588ba61).
- `PeriodicResponseCache` tracks CPU and CUDA matrix product precision separately so it can reuse responses under mixed settings and invalidate them when either setting changes (e9c1c34).

### Results change

- In 0.15.0 through 1.12.0, CUDA FP32 far-field projections could use TF32. On an RTX 3060 the largest relative difference from the CPU in the dipole point test was 2.71e-4, above the 1e-5 limit. The corrected field and its gradient pass that limit. Recompute affected far fields and gradients if TF32 was enabled. The diffraction sum now weights phases first to avoid expanding the fields across orders. The new summation order changed normalized order power by at most 9.66e-6 in FP32 and 3.27e-13 in FP64 on the plane-wave comparisons with 1.12.0. Earlier result files remain readable (d158ae9).
- In 0.15.0 through 1.12.0, `diffraction_record` and normalized `farfield_record` lost the sign and original precision of the reference flux before checking it. A reference flowing against its dominant direction gave a finite ratio. With `min_reference_fraction=1e-9`, a two-frequency FP32 test with a reference power of 1e-6 of the peak gave efficiencies up to 1.00e6 and intensities up to 6.03e7 per steradian. The affected entries are now NaN with a reason. A consistently negative reference remains valid. Earlier result files remain readable. Recompute these records from the stored fields if the reference changed sign or you lowered the threshold below the rounding floor. Also check that reference planes use matching dimensions and Fourier conventions, which the records now enforce (69e279e).

## 1.12.0 (2026-12-27)

### Added

- `Simulation(project, devices=N)`, `torchfdtd run --devices N` and `SpectralAdjointOptions(devices=N)` run one simulation or spectral gradient on several GPUs with several time steps per launch ([MULTI_GPU.md](MULTI_GPU.md)). The results are those of one GPU bit for bit, except with a Bloch phase along x, where they agree to rounding (34529e4).

### Fixed

- Repeated FP32 gradients of `gradient="spectral"` on CUDA are equal bit for bit. The GPU added the drive of points that share a cell in changing order, so that about 1 gradient in 25 of a test scene differed by 4e-6 of its norm. Earlier gradients stay valid (8a30438).

### Validation scope

- On a GH200 GPU node shared with other jobs (Linux aarch64, torch 2.7 of NVIDIA's PyTorch 25.03 container), 6,205 tests passed with the release candidate 92810ab, 111 were skipped and 16 failed. One failed because the install record of this version was missing, and two because another job had filled the GPU; all three pass now. The other 13 are those that failed there with 1.11.0, for the reasons named in its section. The tests of runs on several GPUs passed with four GH200s of this node.
- A clean CPU and CUDA install of the 1.12.0 wheel on a GH200 (Python 3.12, torch 2.9.1, CuPy for CUDA 12) passed every step, including a fused CUDA forward run and the README examples. The Verify CI and the Install workflow (CPU only) passed on the release commit. Neither the test suite with CUDA on Windows or x86-64 Linux nor runs on several GPUs other than the GH200 were tested for this release.

## 1.11.1 (2026-12-27)

### Added

- `diffraction_orders`, `diffraction_efficiency` and `native_radiation_plane` take the line planes of 2D runs, with a list of integer orders and one period ([RADIATION.md](RADIATION.md#2d-gratings)). `examples/grating_orders.py` computes all orders of a dielectric grating and agrees with RCWA (0c86dcd).
- `inspect_gds` lists the extent of every layer, the text labels with their positions and the referenced cells. `device_s_parameters` of the MCP server returns the complex S matrix, and its NPZ file also holds neff, the mesh, the step count and the port positions (0c86dcd).
- `estimate` and the workbench warn when `material_sampling="yee"` makes a box one cell thicker because two opposite faces lie on grid nodes, and when `custom_frequencies_hz` is ignored because `sampling` is not `"custom"` (0c86dcd).

### Fixed

- The MCP server tells the client why a tool failed. With version 2 of the `mcp` package the client saw only "Error executing tool" and the tool name (0c86dcd).
- `device_s_parameters` names the port and the missing room when a port is too close to the PML (0c86dcd).
- The analytic check of `examples/flux_slab.py` holds for any index and thickness, not only for an index of 1.5 (0c86dcd).
- Resident and spectral CUDA runs try smaller 3D tiles when the usual layouts do not fit. A two-step FP64 Bloch run with CPML and frequency planes now fits the 99 KiB of shared memory on an RTX 3060 (a6f42fc, 1fbb728).
- A zero drive gives zero fields and gradients in the spectral adjoint. The solver checks the design sampling interval and warns if an explicit stride can alias the forward drive (ab481f5).
- The spectral adjoint skips design records under `torch.no_grad()`, counts saved spectra once against the GPU budget and reuses the forward material codes (910a779).
- One-way source validation in differentiable runs transfers just the minimum and maximum permittivity of the injection planes from CUDA to the host (b326826).
- `torchfdtd doctor` reads the driver and CUDA versions from the KMD and CUDA UMD headers of `nvidia-smi` (fe62504).
- CUDA kernels for staggered planes, mirror faces and Bloch profiles compile in memory when the Windows temporary directory has a non-ASCII path. NVRTC could fail to open the temporary source file on these systems (746657d).

### Results change

- In 1.11.0, `gradient="spectral"` could give a wrong permittivity gradient even after both fields had decayed. A short adjoint pulse could alias at the sampling interval chosen for the forward source. In an FP64 slab the derivative was 6587.18 against 621.58 by finite differences. It is now 621.56. The [spectral adjoint](SPECTRAL_ADJOINT.md) cancels the aliases of the pulse and also preserves double precision for frequencies supplied as Python floats. Earlier result files remain readable. Rerun spectral gradients with automatic sampling or `sample_every > 1`, and FP64 spectral calculations that used Python float sequences. The default checkpoint gradient is unchanged (ab481f5).
- FP32 gradients of `gradient="spectral"` were less accurate in 1.11.0 where PyTorch may use TF32 matrix products, as after `torch.set_float32_matmul_precision("high")` or in NVIDIA's PyTorch containers. In two tests on a GH200 they differed from the default gradient by 0.4% and 0.6%, above the limit of 0.2%. The solver now computes these products in full FP32 and leaves the setting as it was. Earlier result files stay readable. Rerun spectral gradients from such programs if this accuracy matters (5f244b0).

### Validation scope

- On a GH200 GPU node shared with other jobs (Linux aarch64, torch 2.7 of NVIDIA's PyTorch 25.03 container), 6,167 tests passed with the release candidate 4e5e5d3, 111 were skipped and 14 failed. One failed because the install record of this version was missing, and it passes now. The other 13 are those that failed there with 1.11.0, for the reasons named in its section. After the TF32 change (5f244b0) the spectral adjoint tests passed again on this node, with TF32 products allowed and without.
- A clean CPU and CUDA install of the 1.11.1 wheel on a GH200 (Python 3.12, torch 2.9.1, CuPy for CUDA 12) passed every step, including a fused CUDA forward run and the README examples. The Verify CI and the Install workflow (CPU only) passed on the release commit. The test suite was not run with CUDA on Windows or x86-64 Linux for this release.

## 1.11.0 (2026-12-27)

### Added

- Runs with Bloch faces use the fused CUDA kernels and take up to four time steps per launch, in 2D up to eight ([CUDA_MULTISTEP.md](CUDA_MULTISTEP.md#method)). They ran on the Torch kernels before. On a GH200 a grid of 512 × 192 × 192 cells runs 31 times as fast in FP32 and 16 times in FP64. `cuda_kernel="fused"` accepts Bloch fields, except with dispersive materials or subpixel interfaces. Results agree with the Torch kernels to rounding (e396685, a6868bc).
- `DifferentiableSimulation(..., gradient="spectral")` with `SpectralAdjointOptions` computes permittivity gradients of 3D frequency planes from two CUDA runs of up to four steps per launch ([SPECTRAL_ADJOINT.md](SPECTRAL_ADJOINT.md)). On a GH200 one gradient of a metalens tile of 730 × 730 × 125 cells with nine wavelengths and 1200 steps takes 2.2 s instead of 7.8 s with the recorded adjoint. The gradient assumes that the fields decay within the run and is zero outside `design_cells`. The feature is experimental, and the default gradient is unchanged (7ea8283).
- The documentation site has [guides](https://hyoseokp.github.io/TorchFDTD/#guides) that start from a question, such as metalens inverse design on a GPU, the spectrum of a periodic metasurface or a slow Meep run, each also as Markdown for agents (fc735ed).
- `examples/metalens_inverse_design.py` optimizes a 2D silicon metalens and checks the binary lens on half the mesh. `examples/metasurface_with_network.py` trains a metasurface and a neural network with one loss (fc735ed).
- `server.json` describes the MCP server for the MCP registry, where releases list it from this one on (fc735ed).

### Results change

- Streamed runs with `tile_transfers="async"` could compute wrong fields and gradients, or stop with an error, in every version up to 1.10.0. The first upload into a newly allocated tile buffer did not wait for the kernels that had used this memory before, so either could overwrite the other. It happened at random, more often on a busy GPU: on a shared GH200, 10 of 16 passes over the 23 asynchronous cases of the validation case G5-01 had a wrong gradient or stopped, and the largest error seen was 9% of the largest gradient value. `tile_transfers="sync"` is the default and was right, but `tune_streamed`, `tune_adjoint_execution`, `PeriodicLayerResponse.auto` and `run_periodic_design` can choose `"async"`. Earlier result files stay readable. Run gradients from asynchronous tiles again (6549dc6).

### Validation scope

- On GH200 GPUs shared with other jobs (Linux aarch64, torch 2.7 of NVIDIA's PyTorch 25.03 container), 6,122 tests passed with the release candidate 6187dc7, 110 were skipped and 15 failed. Two of these pass now: the full-aperture example did not take a new argument of the fused kernels, and the install record was missing. The other 13 fail there with 1.10.0 or its development version as well. Five need more than the 64 MB of GPU memory in their settings, because cuBLAS reserves more on this GPU. Three compare single-precision results with limits of 5e-5 to 1e-4, and rounding reaches 1.4e-4 to 2.6e-4. Four expect interface couplings that come only from rounding in their scene and are exactly zero on this CPU. One asks for a platform record of this GPU.
- The 23 asynchronous cases of G5-01 passed in all of 16 further passes with the corrected tile buffers (6549dc6).
- A clean CPU and CUDA install of the 1.11.0 wheel on a GH200 (Python 3.12, torch 2.9.1, CuPy for CUDA 12) passed every step, including a fused CUDA forward run and the README examples. The Verify CI and the Install workflow (Ubuntu and Windows, CPU only) passed on the release commit. CUDA on Windows and on x86-64 Linux was not run for this release.

## 1.10.0 (2026-12-24)

### Added

- `BoundaryFace(absorber=True)` puts a graded, matched electric and magnetic loss in place of the CPML on a face, whatever the media ([BOUNDARIES.md](BOUNDARIES.md#absorber-faces-for-long-runs)). It never returns energy to fields that decay towards the layer, which a CPML can do, so lossless modes near a boundary do not grow in runs of very many steps. Runs with such faces along one axis advance several steps per CUDA launch. `benchmarks/absorber_layer.py` lists the reflection of both layers. Earlier versions refuse project and result files with such a face (a2a177a).
- `Simulation.run(checkpoint=..., stop_after=..., checkpoint_interval=...)` saves the state of an unfinished resident run to a file or a `RunState` in host memory, and the same call continues from it ([RUN_CONTROL_AND_CONVERGENCE.md](RUN_CONTROL_AND_CONVERGENCE.md#stopping-and-continuing-a-run)). The result is that of an uninterrupted run bit for bit. A run that stops at its time limit has the termination reason `"paused"` (989015e).
- 3D CUDA runs of several steps per launch take grids of fewer than 2^31 cells instead of a third of that. In FP32 grids of 2^25 cells and more the material codes take the place of the permittivity array during the run, which saves 12 bytes per cell (d037c7b).
- `device_s_parameters` returns the complex S matrix between the waveguide ports of a 3D Project at one or more wavelengths, for bends, splitters, crossings, couplers and rings, and `waveguide_modes` returns neff and the polarization of a cross-section ([PIC.md](PIC.md)). `examples/pic_splitter.py` computes a 1x2 silicon splitter (b54f38f).
- The MCP server has four more tools for photonic integrated circuits: `inspect_gds`, `project_from_gds`, `waveguide_modes` and `device_s_parameters`. `validate_project`, `run_project` and `python_script` also take the path of a project file (b54f38f).

### Changed

- 2D CUDA runs advance up to eight steps per launch instead of four. With `"auto"` they take four steps in FP32, six from 2^20 cells and eight from 2^22 cells on, and in FP64 three, four from 2^20 cells on. The components Ez, Hx, Hy and Hz, Ex, Ey, which do not act on each other in 2D, are computed apart, and three of them without a source take no time. Results are unchanged (02ac15e, 81205e6).
- On 3D FP32 grids below 2^24 cells `"auto"` takes two or three steps per launch where the blocks of a launch of four compute too many cells twice, and below 2^19 cells also smaller tiles. Results are unchanged (81205e6).
- During runs of several steps per launch the fields lie in strips of 16 cells along z for every length of z, and a periodic z axis of any length runs on the same tiles. On a GH200 the time stepping of a film of 800 × 800 cells across is 1.2 times as fast as with 1.9.0 with 1000 cells along z, and 2.5 times with 1001. Lengths that are not a multiple of four need 24 bytes per cell less in FP32 and 48 less in FP64 where z is not periodic. Results are unchanged (81205e6).
- The kernels of several steps per launch and their recording of frequency planes take less time. For this a run keeps up to 64 samples of every frequency plane on the GPU instead of 16, fewer where memory is short, so a run with planes can need more GPU memory. On a GH200 the time stepping of a unit cell of 512 × 192 × 192 cells with two planes is twice as fast as with 1.9.0, and that of the 3D lens of the [Meep comparison](validation/meep_comparison/) 2.9 times. Results are unchanged (d67e9ab, 24a64ab, 81205e6).
- With `monitors_only=True` and without decay shutoff, a field check of a run with several steps per launch waits for the end of the launch that contains its step, and its record in `summary["diagnostics"]` names that step, for example 52 in place of 50 (d67e9ab).

### Results change

- Frequency planes of 1.9.0 could miss samples on grids that are narrow across x and thousands of cells long, such as 2D runs with fewer than 128 cells along y and more than about 650 times as many along x on a GPU with 28 multiprocessors (GeForce RTX 3060), or 3,000 times on a GH200. This happened with two to four steps per launch, also when `"auto"` chose them, to planes that cover more than four and at most half of the positions along x. In a test of 8000 × 8 cells, 599 of 3000 points were wrong, by up to 28% of the largest value. Fields, frames and point traces were right. Earlier result files stay readable. Run such cases again, with 1.9.0 under `steps_per_launch=1` (dee7c9c).

### Fixed

- A run that follows larger runs in the same process is no longer refused for lack of GPU memory that only the cache of PyTorch holds (ed194e5).
- A finished run releases its fields at once where a second kernel took its shorter launches. They stayed on the GPU until the next garbage collection (dee7c9c).

### Validation scope

- On a GH200 (Linux aarch64, torch 2.7 of NVIDIA's PyTorch 25.03 container, CuPy 13.3), 1,530 of the 1,539 CUDA tests passed with commit 81205e6, one was skipped and eight failed. Seven of these fail there with 1.8.2 as well: two on the fused material correction, two on the tuning of adjoint execution and three on the streamed policy benchmark. One asks for a platform record of this GPU. The solver changed once more after that, in the GPU memory that runs with frequency planes take (3e516ec). With this change the 1,211 tests of the kernels of several steps, the plane recorders, saved runs, absorber faces and memory checks passed there. On an RTX 5880 (Windows, torch 2.10, CuPy 14.2) 1,209 of them passed and two were skipped.
- On the GH200, passes from random fields on 429 grids, most of them with a periodic z axis whose length is not a multiple of four, and 705 runs of random scenes with sources, monitors, frames and checks, 345 of them with 3e516ec, were bit for bit those of the per-step kernels.
- The speeds were measured on the GH200. The Verify CI and the Install workflow (Ubuntu, Windows and macOS, CPU only) passed on the release commit, and a clean CPU and CUDA install of the 1.10.0 wheel on the RTX 5880 (torch 2.10, CuPy 13.6) passed every step, including a fused CUDA forward run and the README examples. The full suite on other GPUs and CUDA on x86-64 Linux remain outside this release's validation.

## 1.9.0 (2026-12-23)

### Added

- Resident CUDA runs advance two to four time steps per kernel launch ([CUDA_MULTISTEP.md](CUDA_MULTISTEP.md)). On a GH200 the time stepping of the benchmark scenes in the README is 2.5 to 5.6 times as fast as with 1.8.2 in FP32 and 2.1 times in FP64. Fields, traces, plane spectra, frames and energy checks are bit for bit those of the per-step kernels. `Simulation.run(steps_per_launch=...)` takes `"auto"` (default), 1, 2, 3 or 4, and `summary["steps_per_launch"]` holds the number used. `"auto"` changes over once equal runs of a process are long enough together to repay compiling the kernel. Bloch fields, dispersive materials, subpixel interfaces, TFSF sources, absorber, PMC and symmetric faces, batches, adjoints, streamed and tiled runs keep the per-step kernels (6972662, d2ea184).
- `benchmarks/multistep_kernels.py` times whole runs with one to four steps per launch and compares their results (6972662). `benchmarks/throughput.py` measures the speeds of the README table (2974aff).
- `narrow_halo` on the low-level staged FP32 Hodge backend (experimental): the step generators also pause at the stored curls and cotangents, so a domain with exchanged ghost cells needs two per side instead of four (6e5895f).

### Changed

- CUDA runs without a progress callback, cancellation token, decay shutoff or field limit read their field checks and display frames back in batches, at least once per second, instead of stopping the GPU for each of them. A failed check still names its step. It is raised after about one second and at most two further checks or frames (6972662).
- Planes that are sampled every `time_downsample` steps are accumulated in one kernel launch for each distinct value, and large planes are split over several thread blocks. Results are unchanged (d2ea184).
- Resident CUDA runs spend less time outside the time loop: the kernel text is reused by equal runs, material and boundary arrays are prepared with fewer copies and transfers, and the final fields are checked on the device. Results are unchanged (d2ea184).
- The energy of the FP32 field checks is summed in pairs of FP32 numbers instead of FP64. Energies in `summary["diagnostics"]` change by less than 1e-12 relative (6972662).
- The magnetic transpose of fused Hodge adjoints with filtered poles runs as two plane kernels instead of one tile kernel and reuses the memory of the electric transpose. Gradients change at rounding level (6e5895f).

### Fixed

- The Poynting vectors and the flux of frequency planes no longer depend on memory addresses. NumPy on aarch64 rounds products of complex arrays differently at different addresses, so equal double-precision spectra gave values that differed in the last digit. Values change at rounding level (d2ea184).

### Validation scope

- On a GH200 (Linux aarch64, torch 2.7 of NVIDIA's PyTorch 25.03 container, CuPy 13.3), 1,395 of the 1,406 CUDA tests passed, one was skipped and ten failed. Seven of these fail there with 1.8.2 as well: two on the fused material correction, two on the tuning of adjoint execution and three on the streamed policy benchmark. One asks for a platform record of this GPU, and one passes when no other process uses the GPU. The last one showed the rounding of the Poynting vectors that is fixed above.
- With the final code, the 229 tests of the multi-step kernels, frequency planes and field checks passed on the GH200 and on an RTX 5880 Ada (Windows, Python 3.14, torch 2.10, CuPy 14.2), and runs of random scenes on the GH200 were bit for bit those of the per-step kernels.
- The speeds were measured on the GH200. The Verify CI and the Install workflow (Ubuntu, Windows and macOS, CPU only) passed on the release commit, and a clean CPU and CUDA install of the 1.9.0 wheel on the RTX 5880 (torch 2.10, CuPy 13.6) passed every step, including a fused CUDA forward run and the README examples. The full suite on other GPUs and CUDA on x86-64 Linux remain outside this release's validation.

## 1.8.2 (2026-12-16)

### Fixed

- CUDA runs no longer stop when CuPy imports but cannot compile a kernel, as with CuPy for CUDA 12 beside the CUDA 13 torch that `pip` installs on Linux (`CuPy failed to load libnvrtc.so.12`). The divergence check and the streamed tiles used CuPy whenever it was installed; they now use it only when it works, so resident runs fall back to the torch kernels on the GPU and streamed tiles to the CPU. Results are unchanged (8645865).

### Added

- The Install workflow installs the wheel into a fresh environment on Ubuntu, Windows and macOS (Apple silicon) with Python 3.10 and 3.12 and runs the solver, the workbench, `torchfdtd doctor` and the README examples. INSTALL.md gains the Linux GPU commands and states that Macs with Intel processors are not supported (5277cad).

### Changed

- The electric transpose of fused Hodge adjoints with filtered poles runs as four plane kernels instead of two tile kernels, and its pair and pole terms visit the active planes only. On an RTX 3060 it takes 1.5 to 1.7 times less time in FP32 and 1.3 to 1.5 times less in FP64. Forward results are unchanged and gradients change at rounding level (2987fab).

### Validation scope

- The Verify CI and the Install workflow (Ubuntu, Windows and macOS, CPU only) passed on the release commit, and a clean CPU and CUDA install of the 1.8.2 wheel on an RTX 3060 (Windows, torch 2.10, CuPy 13.6) passed every step, including a fused CUDA forward run and the README examples. The CuPy fix was also run on Ubuntu 22.04 under WSL2 with torch 2.15 for CUDA 13 and no system CUDA toolkit. The electric transpose change passed the Hodge CUDA tests (251) on the RTX 3060 and was not measured on GH200. CUDA on Linux outside WSL2, other GPUs and the full release suite remain outside this release's validation.

## 1.8.1 (2026-12-15)

### Added

- Experimental `BandSimulation`: one sector of an annulus (r_min to radius, n-fold symmetry, angular order m) solved on the fused CUDA kernels of the Cartesian solver. The sector is mapped to a Cartesian box with the metric folded into the permittivity and a per-radius permeability; the phi seam is a Bloch boundary. Includes plane and volume phasors, ring flux and an adjoint permittivity gradient ([CYLINDRICAL.md](CYLINDRICAL.md#annular-sectors-on-the-cartesian-kernels)). The Cartesian solver and `CylindricalSimulation` are unchanged (28c98c9, b8389ea).

### Fixed

- Hodge tile kernels whose registers exceed a whole tile block on the device are compiled again with launch bounds. The FP32 electric transposes needed 114 registers per thread on sm_90 (GH200) and failed with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`; they now use 96. Devices where the kernels already fit, such as the RTX 3060, run the unchanged code (81e3fd7).

### Validation scope

- RTX 3060 (Windows, torch 2.10, CuPy 13.6): the Verify CI of the release commit passed, and a clean CPU and CUDA install of the 1.8.1 wheel passed every step, including a fused CUDA forward run and the README examples. The GH200 fix was checked with its new test on the RTX 3060 only; other GPUs and the full release suite remain outside this release's validation.

## 1.8.0 (2026-12-14)

### Added

- [The Cartesian simulation API](design/1.8-simulation-api.md) brings resident, streamed and tiled projects to `Simulation` and material inputs, observations, source waveforms and adjoint options to `DifferentiableSimulation`. Existing Yee defaults and cylindrical coordinates are unchanged.
- Choose `operator="yee"` (default), `"corrected"` or `"hodge"` on `Simulation`. [DifferentiableSimulation](HODGE.md) accepts staggered tensors, a metric and lossless poles for plane calculations.
- Experimental [nonlocal Hodge stepping](HODGE.md) adds calibrated dispersion correction, differentiable anisotropic metrics and symmetric Lorentz coupling (1bfe7db, 49c5240).
- Optional fused CUDA, checkpointed or recorded adjoints, graph replay and experimental two-row strip exchange for Hodge grids (abde201, 30ea997).
- Hodge project adapter for full tangential sheets and a CUDA path for profiled Bloch sources (7e73d70). Existing Yee and project defaults are unchanged.
- Low-level Hodge schedules and inverse-edge input, GPU pole screening, packed absorbing layers and shared curl storage (6fb65f8, d3cd44e, 928036e).
- [Spatial Lorentz weights](HODGE.md#material-and-transpose) now use the project ADE state and its material transpose. `Simulation.run(fused_ade=True)` supports real fused CUDA Hodge grids, including multiple spatial poles. The Yee update and existing default settings are unchanged.
- The [FP64 derivative matrix](OPERATOR_MATRIX.md) checks operator, dispersion, execution and gradient combinations. Nonlocal filters now reject project ADEs in CPML and reject spatially localized project poles with a nonlocal electric filter after a passive instability was found. See the [reference calculation](validation/filtered-ade.md). Ordinary Yee runs are unchanged.

### Changed

- Changing a bound `Simulation.project` after planning or running raises `PlanInvalidated` on the next plan access or run.
- `DifferentiableSimulation.operator` and `.fit` are read-only after construction.
- `capabilities.fp64_adjoint_solver(...)` returns `DifferentiableSimulation` for every supported FP64 configuration.
- [CUDA layout selection](HODGE.md#storage-and-parallelism) keeps real fused resident nonlocal projects and plane field transposes on shared tiles. FP32 planes with filters or active CPML reuse a single curl workspace. Plane strips use four ghost rows per side.
- Yee, corrected and Hodge tensor solves share [checkpoint, reconstruction, graph and strip schedules](HODGE.md#storage-and-parallelism). A plane result supports one backward. Existing point-signal and recorded solver calls keep their retained-gradient contract.
- All three operators use the [resident project loop](HODGE.md) for injection, diagnostics, ADEs, CPML, traces and frequency planes. Nonlocal CUDA updates use the resident curl and a shared 25-point filter.
- Nonlocal filters reflect on symmetric and antisymmetric faces and truncate at physical PEC walls. External material hashes are cached while the coefficient tensors remain unchanged.
- The experimental tensor CPML now uses the project end treatment. The symmetric reproduction profile retains its PEC closure. The Yee default is unchanged.
- Guard the lowest active octant plane and repeated backward passes, add optional mirror ghosts and share CPML coefficients with BoundaryDescription (b0ff76b, 4a55793, 56fa178).
- Hodge tensor grids default to the grading of a default project PML face; `HodgeGrid(pml_profile="symmetric")` keeps the paper profile for reproduction.

### Deprecated

- The [21 specialized constructors](design/1.8-simulation-api.md#migration-of-the-24-classes) remain available through 1.x and issue a `DeprecationWarning` with the replacement call. Removal is planned for 2.0.

### Performance

- The [electric field transpose](HODGE.md#storage-and-parallelism) with filtered Lorentz poles stores the metric transpose once per edge instead of recomputing it on the two-cell halo of each tile. It is about 1.5 times faster and results are bitwise unchanged. The adjoint holds three more field planes.
- Reuse a device stream for spectral matrix products so new caller streams no longer accumulate cuBLAS workspaces during repeated solves. The [resident allocation report](RESIDENT_ALLOCATION_MODEL.md) itemizes the cuBLAS and cuBLASLt allowances.

### Validation scope

- RTX 3060 (Windows, torch 2.10, CuPy 13.6): the Verify CI of the release commit passed, and a clean CPU and CUDA install of the 1.8.0 wheel passed every step, including a fused CUDA forward run and the README examples. Other GPUs and the full release suite remain outside this release's validation.

## 1.6.0 (2026-12-12)

### Added

- `Simulation.run(monitors_only=True)` returns a `MonitorResult` with point traces and frequency planes. Resident runs skip snapshots and final E/H downloads. CUDA flux-only planes integrate on the GPU and eligible fixed-step runs batch diagnostic readbacks. See [monitor outputs](MONITOR_OUTPUTS.md) for supported grids and failure reporting (dc5f3dc).
- Experimental `Simulation.run(fused_ade=True)` combines the updates of dispersive poles and the electric-field correction on real CUDA staircase grids. Both new options default to off. Device reductions and pole sums can differ at roundoff from the standard path (dc5f3dc).

## 1.5.0 (2026-12-11)

### Added

- Experimental `CylindricalSimulation`: FDTD in cylindrical coordinates with absorbing, metal or periodic boundaries, Drude/Lorentz materials and gradients. One azimuthal order on an (r, z) plane covers structures with rotational symmetry, and one sector covers small structures with n-fold symmetry. [examples/cylindrical_lens.py](../examples/cylindrical_lens.py) solves a lens 20 um wide in 8 s on an RTX 3060 ([CYLINDRICAL.md](CYLINDRICAL.md), 711bda0).

### Results change

- With the default cell sampling, a point source, point monitor, sheet or recorded slice whose position lies exactly on a cell edge can move up by one cell, and a sheet that ends on cell centres can gain the end row it was missing. In a scan of 14 mesh sizes and 19 grid sizes, versions up to 1.4.0 placed 22% of the positions on cell edges one cell too low and dropped a row of 44% of such sheets. The effect is a shift of one cell, so phases and near fields change most. Positions inside a cell, `material_sampling="yee"` and earlier result files are not affected. Run a case again if its positions are multiples of the mesh and a shift of one cell matters.

### Fixed

- A position on a cell edge belongs to the cell above it in every case, whichever way the division by the mesh rounds (74d4328).

### Validation scope

- RTX 3060 (Windows, torch 2.10, CuPy 13.6): the CPU suite, 2875 passed. The CUDA suite without the long tests, 1097 passed and 5 failed. Four of the failures compared rounding on a source that the fix had moved by one cell; they pass with the original cell named in the case file. The fifth, the memory check of `test_tensor_slab_acceptance`, fails in this order since 1.3.0 and passes alone. The cylindrical solver was checked against the exact power of a dipole in a sphere and against the 3D Cartesian solver. Other GPUs and the full release suite remain outside this release's validation.

## 1.4.0 (2026-11-26)

### Changed

- `Region.cuda_kernel` and `Region.cuda_monitor_kernel` default to `"auto"`: a resident run on CUDA uses the fused kernels for real fields when CuPy imports and compiles a kernel for the device and the grid is within the fused index range, and the Torch kernels otherwise. An explicit `"torch"` or `"fused"` is kept; `"auto"` is not written to project JSON, and the result summary names the kernels that ran ([EXECUTION_MODES.md](EXECUTION_MODES.md#gpu-switch), 0575762).

### Results change

- Projects that set no kernel and run on CUDA with CuPy installed move from the Torch to the fused kernels. Fields and point traces were bit-identical for the sphere scenes measured at 64^3, 128^3 and 256^3 (RTX 3060, FP32). Plane-monitor spectra differ by rounding: the largest flux difference of the 128^3 scene was 3.8e-9 of the peak, and the tests accept 3e-6 in FP32. Earlier result files stay readable; `cuda_kernel="torch"` restores the previous kernels.

### Performance

- A run that sets no kernel steps 7.6 to 8.6 times faster than in 1.3.0 and completes 4.9 to 6.3 times sooner with CuPy installed (64^3 to 256^3 cells, RTX 3060, medians of three alternated runs) (0575762).
- The resident grid holds one unit inverse permeability instead of a full array of ones, and is built without full-size temporaries. The fused kernels step 6 to 11% faster on the same scenes, with bit-identical fields, and the peak memory of fused dielectric runs of 16 million cells and more falls by 17 to 33% (baba365).

### Fixed

- The memory estimate bounds dispersive runs with `cuda_graph_steps` above 1 again. In 1.2.0 and 1.3.0 the cached temporaries of the uncaptured steps stayed reserved beside the graph pools, and a 4.1-million-cell Lorentz run reserved 1300 MiB against an estimate of 1149 MiB (1c4d02b).

### Validation scope

- RTX 3060 (Windows, torch 2.10, CuPy 13.6): the CUDA suite without the long tests, 1099 passed; the one failure, the memory check of `test_tensor_slab_acceptance`, fails in the same order on 1.3.0 and passes alone. The CPU suite passed except the clean-install record, which this release regenerates. The resident memory record was measured again (48 cases) and the workbench journeys recorded again on a CPU-only server. Other GPUs and the full release suite remain outside this release's validation scope.

## 1.3.0 (2026-11-14)

### Added

- `torchfdtd mcp`, a Model Context Protocol server for AI agents (optional `mcp` extra): example projects, the project schema, validation, runs through the workbench job path, flux ratios against a reference run and Python export as seven tools ([AGENTS.md](../AGENTS.md#tools-for-agents-mcp), 8155af6, de7dca2).
- [AGENTS.md](../AGENTS.md), a guide for coding agents with a starting example per task, a checking workflow, citation and contribution rules; a Claude Code plugin marketplace with a simulation skill (`/plugin install torchfdtd --marketplace hyoseokp/TorchFDTD`); `llms.txt` and `llms-full.txt` on the project site (8155af6).

### Changed

- Package metadata: a description that names the solver, keywords, classifiers and project links on PyPI (8155af6).

### Validation scope

- CPU tests of the MCP tools with mcp 1.27 and 2.3, an end-to-end stdio session (list, validate and run on an RTX 3060), the server, API, security and README tests, and `claude plugin validate`. Agents started without context completed a bend-transmission task through the MCP tools and through the Python package. The solver and kernels are unchanged from 1.2.0.

## 1.2.0 (2026-11-13)

### Added

- Experimental slab decomposition (`SlabDecomposition`, `decomposition=`) for `DifferentiableSimulation`, `DifferentiablePlaneSimulation` and the recorded CPML point/plane adjoints: halo rows inside the existing Yee/CPML, fused CUDA and adjoint code, per-rank admission, torchrun and local launchers, bit-identical to one device on CPU, Gloo and single-GPU thread ranks ([DISTRIBUTED.md](DISTRIBUTED.md)) (71ff83f).

### Performance

- CUDA step graphs are captured on their side stream without the full garbage collection and cache release that `torch.cuda.graph()` runs before every capture. Results are bit-identical; the 64^3 throughput solve on an RTX 5090 host took 0.050 s instead of 0.118 s ([CROSS_SOLVER_COMPARISON.md](CROSS_SOLVER_COMPARISON.md#c2-forward-throughput-against-beamz-on-an-rtx-5090), ac7bed8).

### Validation scope

- Changed-code tests on an RTX 3060 (WSL, torch 2.11, CuPy 14.2): 760 passed, covering slab decomposition, the differentiable and recorded CPML adjoints, adjoint memory, planes and spectra, and CUDA graph steps. Slab decomposition is bit-identical to one device on CPU, Gloo and single-GPU thread ranks. The CUDA graph tests also passed on an RTX 5090. Several physical GPUs and the full release suite remain outside this release's validation scope.

## 1.1.7 (2026-10-07)

### Added

- Isotropic Lorentz density mixtures in periodic and recorded CPML point/plane adjoints, with packed CUDA pole state, z-dependent fixed backgrounds, retained VJPs, terminal offload and complete pole memory admission ([REVERSIBLE_CPML.md](REVERSIBLE_CPML.md#isotropic-lorentz-density-mixtures), 36589c6).
- Public `fit_discrete_lorentz` for timestep-specific Sellmeier and oscillator inputs, reported fit errors and optional normal-incidence Yee phase compensation. A small voxel lens example demonstrates the API (36589c6).

### Validation scope

- Changed-code CPU and RTX 3060 regressions, direct bit comparison with the supplied reference and version-specific clean installation are recorded separately. Full legacy RC, RTX 5880 and multiple GPUs remain outside this patch release's validation scope.

## 1.1.6 (2026-10-06)

### Added

- Example `examples/full-aperture-tiled-adjoint/`: the meta-atom libraries of the baseline designs (`libraries/`).

### Fixed

- Example `examples/full-aperture-tiled-adjoint/`: the source data of Supplementary Fig. 9 list the apertures and wavelengths of the three plotted designs (E3, 100 um at 540 nm), and the README names the examples as in the paper.

## 1.1.5 (2026-10-06)

### Added

- Example `examples/full-aperture-tiled-adjoint/`: full-aperture tiled-adjoint optimization of three freeform metasurfaces (a broadband lens and two holograms), with drivers, settings, final layouts, optimization histories, an evaluation script and the source data of the figures and tables of the accompanying preprint (2fae7bd).

## 1.1.4 (2026-10-02)

### Added

- Optional block-strided multi-entry CUDA launches for split Yee and field-adjoint kernels, with joint block/count tuning, reported choices and bounded scratch admission. The default remains one entry per thread ([REVERSIBLE_CPML.md](REVERSIBLE_CPML.md#multiple-entries-per-cuda-thread), this commit).

- Recorded CPML point and plane models accept optional `trace_storage="auto"`, selecting a complete device reservation or a bounded asynchronous CPU archive before allocating fields. Selection, budgets and denied candidates are reported per solve. The existing default remains `"device"` ([REVERSIBLE_CPML.md](REVERSIBLE_CPML.md#automatic-boundary-history-placement), 86e3d01).

## 1.1.3 (2026-10-01)

### Performance

- Recorded CPML plane models reuse fixed host observation tables across solves, avoiding repeated dense-plane index preparation while preserving monitor and duplicate-adjoint ordering. Each solve owns fresh CUDA maps and field/seed bindings ([REVERSIBLE_CPML.md](REVERSIBLE_CPML.md#online-fixed-plane-spectra), db4d3d0).

## 1.1.2 (2026-09-30)

### Added

- Recorded CPML point and plane APIs accept optional per-kernel CUDA block-size selection, fused E/H forward updates, and a one-pass field adjoint through `ReversibleCPMLOptions`. Reports identify actual kernels, fallbacks and tuning source hashes. Admission includes the extra field/CPML buffers and tuning scratch. Existing defaults remain unchanged ([REVERSIBLE_CPML.md](REVERSIBLE_CPML.md#optional-cuda-launch-and-fusion-settings), this commit).
- A public-API reversible tile benchmark alternates the optional kernels against the same split-path interval, checks bitwise fields and gradients, and records timings and source hashes (this commit).

### Fixed

- CR and streamed-policy benchmark records retry brief Windows file-replacement errors while preserving the previous complete output. Persistent errors are still reported (this commit).

## 1.1.1 (2026-09-28)

### Added

- `ReversibleCPMLOptions(interior_z=(a, b))` restricts reconstruction to an explicit inclusive z interval inside the CPML-free interior. It reduces reconstruction work and terminal-field storage while preserving the full-domain forward and field adjoint. Each call checks that epsilon equals the fixed material map outside the interval. Point and plane APIs and `PeriodicLayerResponse` use the same interval and support checks ([REVERSIBLE_CPML.md](REVERSIBLE_CPML.md#restricting-reconstruction-to-the-design-layers), this commit).

### Changed

- Recorded CPML simulations accept soft electric sources outside the reconstruction interval, including its non-PML collar. Each component must lie wholly inside or outside the interval. Exterior sources enter through the recorded halos. The default interval is unchanged, and previously supported inputs keep their forward results and gradients (this commit).

### Performance

- CUDA recorded CPML observations write directly into the sample buffer, preserving field bits and removing temporary gather/scatter outputs. The observation index is included in host/device memory admission. See [measured comparisons](REVERSIBLE_CPML.md#recorded-observation-performance) for workload-specific timings (this commit).

- CUDA reconstruction combines the inverse electric-field update and material VJP in one kernel. Real and complex paths share curl H without changing component arithmetic. Interior kernels use restricted pointers, bounded 32-bit indices and 128-thread launch bounds. Comparisons with the separate kernels require bitwise equality of fields, gradients and adjoint states across block sizes 64, 128, 256 and 512. Changing `interior_z` can change gradient roundoff and remains opt-in (this commit).

## 1.0.0 (2026-09-27)

### Added

- Installed-wheel application examples: an examples-only ZIP with a per-file SHA-256 manifest and a PowerShell guide for the metagrating, finite metalens and PIC coupler. The metagrating r4 workflow uses a disclosed TORCWA-assisted initializer, constrained ridge/gap lengths and new held-out seeds, with unchanged accuracy and efficiency limits (`0f45751`, [G7_RUN.md](G7_RUN.md)).
- Complete design-iteration cost study: seven synchronized stages, five fresh processes with cold/warm statistics, resident versus host-streamed execution, broadband versus sequential adjoints and policy-tuning break-even. The native tensor-batch path remains forward only (`1fb6efd`, case G7-05r2).

- Dispersive subpixel interfaces: with `interface_method='subpixel'`, node cells (two mesh steps per axis) that meet a Drude, Lorentz or multipole object take the dispersive averaging tensor `n n^T (B + f/eps_m) + (I - n n^T)/(C + f eps_m)` with its normal and tangential laminate branches (Deinega and Valuev 2007), assembled on the edge triplets of the coupled operator and advanced by trapezoidal ADE banks driven by D (`torchfdtd/subpixel_dispersive.py`); nondispersive cells next to them take the static tensor without its coupling between a D-driven and an E-updated edge. The D-driven samples keep D as their state and their E is assigned from it every step, so an E write or rounding leaves no static offset. The instantaneous operator stays Hermitian with eigenvalues in (0, 1]. Resident CPU, Torch CUDA, fused CUDA and tensor cohorts run it; two dispersive materials in one node cell, a dispersive surface within one window of a nonperiodic boundary, `pml_dispersion='frozen'` with a dispersive structure, and soft E sources, TFSF face neighbourhoods and one-way injection neighbourhoods on D-driven samples are refused, where subpixel previously refused every dispersive material. `summary['subpixel']['dispersive']['device_bytes']` models the state's device memory and the resident estimate adds an upper bound of it; the subpixel triplet, spectral-bounding and degenerate-normal counts leave out the node triplets the dispersive tensors replace. Dielectric-only subpixel scenes are unchanged bit for bit ([SUBPIXEL_INTERFACES.md](SUBPIXEL_INTERFACES.md#dispersive-interfaces), this commit).

## 0.17.1 (2026-09-26)

### Added

- `Region.pml_dispersion='absorber'`: every PML face whose layer rows hold a material sample of an enabled dispersive (Drude/Lorentz/multipole) structure becomes an adiabatic absorber of the same depth, and the other faces keep the CPML. The absorber is a graded, matched electric and magnetic conductivity, updated trapezoidally; pole cells solve their ADE together with an E loss matched to Re ε at the source centre, and only the pole samples with that loss carry its coefficients. Where it runs: the resident CPU and CUDA solvers (torch and fused kernels) and `run_tensor_batch`, whose summaries list `absorber_faces`. The resolved plan describes the faces, the losses and each reference permittivity, and `verify_grid` checks them. The run and tile signatures that match frequency-plane references include the faces. The estimate counts the absorber's device arrays (`absorber_estimated_bytes`) and the host transient of building them. What it refuses: the differentiable, plane-adjoint, streamed and reversible solvers refuse it when it would add absorber faces, and the paths whose oscillators are parameter tensors (`DispersiveSimulation`, `DispersivePlaneSimulation`, `StreamedDispersiveSimulation`) refuse every mode other than `'ade'`. Absorber faces are refused next to PMC/symmetric faces, with subpixel interfaces, and with stretching (`kappa` other than 1 or `alpha` above its default). A soft sheet with `extend_through_pml` across an absorber face is refused at planning, in the tiled mode's admission and by `run_tiled` before any tile runs (measured error 27 to 37 percent). What it fixes: the divergence of dispersive media in the PML, now reproduced and explained. A SiN or Drude post filling the outer five cells of a CPML corner grows by e^0.057 per step, in float64 and float32 alike, in the pole's negative-permittivity band; a SiN post or film entering the corner layers from the interior grows by e^0.10 and e^0.076, and a Drude bar crossing a layer by e^0.0011. It is an instability of the stretched-coordinate PML around negative-permittivity inclusions, not a coupling defect, and it survives mesh refinement. Evidence: case `DISPERSIVE_PML_ABSORBER`. The SiN and Drude posts and the 6 um SiN pillar array stay stable for 20,000 steps (float64 CPU; float32 CUDA fused, torch kernel and tensor batch), and every structure above decays with the absorber. A homogeneous SiN fill through 40 absorber layers reflects 1.6e-8 at normal incidence, against a limit of 1e-6. The one-step operator of a corner post has spectral radius about 1 + 1e-3 with the CPML and within 1e-13 of 1 with the absorber. Cost: the absorber reflects far more than the CPML at oblique incidence, where a transverse interface crosses it and in strongly dispersive fills. Those numbers are recorded, not judged. Record `docs/validation/dispersive_pml_absorber.json`, tables in [DISPERSIVE_PML_ABSORBER.md](DISPERSIVE_PML_ABSORBER.md), description in [BOUNDARIES.md](BOUNDARIES.md#dispersive-materials-inside-pml) (344fdf1, 639d3ff, 8afce59, e7c8970, 7a66082, b207083).

### Changed

- The plane adjoints (`DifferentiablePlaneSimulation` and its subclasses) and every other `_System`-based solver refuse `pml_dispersion='frozen'` like `DifferentiableSimulation` when a dispersive structure has a material sample in a PML layer, instead of running the plain CPML/ADE update. A project without one runs as before in every mode (344fdf1, e7c8970, b207083).
- The validation warning for dispersive structures inside a PML separates three cases. It recommends `pml_dispersion='absorber'` for a structure whose Re ε turns negative in the band of the grid and that has an end inside a layer, claims no stability for such a structure that crosses a layer, and for a material whose Re ε stays positive states the absorber's reflection cost and advises keeping the CPML. A structure reaches a layer when it covers a material sample in the layer's rows, with Yee or cell sampling (e7c8970, b207083).

## 0.17.0 (2026-09-26)

### Added

- `torchfdtd serve --memory-admission` and `create_app(memory_admission=True)`: the workbench server admits scenes by the memory estimate and the caps a project carries, as the Python API does, instead of `SERVER_LIMITS`, in its requests, job threads and modal worker. Every list keeps a ceiling checked before its items are validated (200,000 structures, 10,000 sources and monitors, 1000 materials, 10,000 refinement boxes, 1,000,000 frequency points and signal samples; `torchfdtd.models.MEMORY_ADMISSION_LIMITS`), so a 32 MB request validates in at most about 3.3 GB. The input limits (request and upload sizes, FSP and GDS parser limits, text caps, route bounds, one million cells per axis, the 2^31 index bound) and the loopback, `Host` and `Origin` checks stay. `/api/health` reports `admission` and `server_limits`, and the execution panel shows the admission. The default is unchanged; the mode is meant for a single user on their own machine ([SECURITY.md](SECURITY.md#memory-admission), this commit).
- `DELETE /api/jobs/{key}` releases a finished job's results and files; while a result file is in use it answers 409 and keeps the job (this commit).
- `ReversibleCPMLOptions(diagnostic_chunk_elements=...)`, 65536 (the previous fixed value) through 2**26, sets the real lanes per chunk of the recorded-CPML drift diagnostic and of the finite and material checks; the report and the reservation carry it (`diagnostic_chunk_elements`, 24 bytes of scratch per lane in `diagnostic_reservation_bytes`). The default reproduces earlier reports bitwise. A larger chunk cuts the number of small reductions (146,224 per 1200-step forward of a 920 x 920 x 125 grid with 99 interior planes at the default, 570 at 2**24) and changes only the float64 summation order of the reported drift L2 values, not signals, spectra or gradients ([REVERSIBLE_CPML.md](REVERSIBLE_CPML.md#what-is-recorded-and-reconstructed), this commit).

### Changed

- Under memory admission the workbench server checks, from counts alone and where planning or running starts (never in model validation), the host memory that `estimate()`, `resolve_plan` and the resolver will take (`torchfdtd.solver.admit_planning`, `preadmission_bytes`: steps, source terms, monitor frequencies, plane points, Bloch sheet cells and list items) against 80% of the available host memory before any array is built; 10**12 steps, frequencies or plane points answer 422 in either mode, under the fixed limits through the limits. `valid_scene` checks the temporal Nyquist limit and `estimate()` counts frequencies and plane points without building them. The source preview covers the first 100,000 steps of a longer run (`preview_steps`). A finished job keeps its point-monitor series and plane flux strided to at most 400,000 values each and rendered in the route (`spectrum_stride`, `trace_stride`, `flux_stride`), `GET /api/jobs` lists flux planes by name, `GET /api/jobs/{key}/field-monitors/{id}` sends a plane strided along its axes to at most 512 x 512 points (`full_shape`, `stride`), and the CSV exports stream, `spectra.csv` and `monitors.csv` from the saved result with every spectrum sample; the NPZ download keeps every array (this commit).
- The host estimate (`host_estimated_mb`, and the CPU estimate) counts 7 KiB of plan record per structure beyond the first 4096, which the recorded margins cover, so Auto streams a scene with GDS-scale structure counts instead of admitting a resident run that fails (this commit).
- `ReversibleCPMLSimulation` and `ReversibleCPMLPlaneSimulation` run a call that cannot request a gradient (under `torch.no_grad()` or `torch.inference_mode()`, or with an `epsilon` that does not require gradients) forward only: the recorded forward's updates, source injections, observations and DFT blocks in the same order, scalar or diagonal epsilon, CPU or fused CUDA, without the boundary trace, the terminal interior copy or the 64-step reconstruction scale. Signals and spectra are bitwise equal to the recorded forward's. The report gains `forward_only`; on a forward-only call `sampled_forward_peak` and `sampled_forward_l2` are None, `terminal_copies` is 0, and the observations and the final E and H fields are checked for non-finite values. Admission is unchanged. The new option `ReversibleCPMLOptions(forward_only='never')` (default `'auto'`) records every call as before ([REVERSIBLE_CPML.md](REVERSIBLE_CPML.md#forward-only-calls), this commit).

### Performance

- The validity checks of recorded CPML (finite observations and boundary trace, finite `epsilon >= 1` in both material maps) combine their chunks into one device flag and read it once per tensor instead of once per chunk; every chunk is still checked. A recorded forward of the 96-step test fixture makes 8 scalar reads instead of 21 (`tests/test_reversible_cpml_fast_paths.py`, this commit).
- `SpectralObservation` indexes its E and H observer groups with index tensors built once per observation instead of Python lists converted on every DFT block, in the online accumulation and in the adjoint transpose. The gathered elements and their order are unchanged, so spectra and gradients are bitwise equal; every online-spectrum path uses it, including the plane simulations and recorded CPML (`tests/test_adjoint_spectrum_index.py`, this commit).

### Fixed

- A frequency-plane monitor was built point by point before its sample limit was checked, so a plane of 10**12 points answered 500 on `/api/validate` and `/api/jobs`; the points are counted from the mesh nodes and the request answers 422 (this commit).

### Security

- The workbench server limits the cells of the complex Bloch source sheets to 8,000,000 and the plane points x recorded components over every frequency plane to 12,000,000 (`SERVER_LIMITS` `sheet_cells` and `plane_points`), counted before anything is built where planning starts; the other limits left both open, and a 30000 x 30000-cell Bloch sheet took about 34 GB in `/api/validate` (this commit).
- Under the workbench server the `state_directory` of a design configuration names a subdirectory of `<results>/design-state` with forward slashes; a control character, a backslash, a colon, a leading slash, a component over 255 characters or a name resolving outside answers 422 on every platform, where the server used to read and write the path the client chose (this commit).

## 0.16.1 (2026-09-26)

Patch release: the `torchfdtd` package is identical to 0.16.0 apart from its version string.

### Added

- The drivers and records of a tiled 1 mm x 1 mm SiN metalens: `benchmarks/paper_review/lens1mm/` (the tile driver and the stitching and angular-spectrum propagation) and `docs/validation/paper_review/lens1mm-*` (post widths and the compact record of the run on an RTX 5880 Ada) (38c2086).

### Documentation

- README speed table: Meep at its fastest rank count (4 ranks), a double-precision A100 row, and the FDTDX full-solve and stepping ranges over all four scenes, each recomputed from its record by `tests/test_readme_measurements.py` (dd08d4f).
- Citation of the TorchFDTD paper (arXiv:2609.30039) and the Zenodo version DOI of 0.16.0 (70c7bd7).
- The interim release procedure before 1.0.0 (4443b48).

## 0.16.0 (2026-09-26)

### Behaviour change

- The Python API has no fixed size caps. Resident execution is admitted by memory instead of the 8,000,000-cell limit: `Simulation` and the Auto policy against 75% of the free device memory and 80% of the available host memory for the run's host arrays (80% of the available host memory on the CPU, which `Simulation` now also checks), the adjoint entry points against their reservations, the tensor batch against its `memory_fraction` (0.6 by default, at most 0.9), and `BatchRunner` divides 80% of the available host memory among its CPU workers. Also lifted: 1000 structures, 512 sources, 512 monitors, 100 materials, 64 mesh refinements, 12,000,000 samples per frequency plane, 100,000 steps, 2001 frequency points or custom frequencies, 100,000 samples of a sampled source, and the 1,000,000-vertex default of `GDSLimits` (now `None`; `max_structures` may exceed 1000). Monitors, sources, materials and the step count enter the estimate. Resident execution still refuses a grid whose 3 x cells (6 x for complex fields) reach 2^31, the range of the fused CUDA kernels' signed 32-bit field index, on every backend. A script that relied on an early refusal now runs or fails the memory admission; the workbench server keeps every limit (Security below) ([EXECUTION_MODES.md](EXECUTION_MODES.md#size-limits), this commit).
- Full-autograd reference oracles (`DifferentiableSimulation.reference`, which `StreamedSimulation` and `_ModalSimulation` inherit, `DispersiveSimulation.reference`, `TensorDispersiveSimulation.reference`, `SourceWaveformSimulation.reference`, `ModeInjectedPlaneSimulation.reference`) no longer refuse above a fixed product of two million cell-steps (pole-cell-steps for the ADE oracles). They admit the retained autograd graph by a memory estimate instead: per step one restart state (fields, CPML memories, stored PMC faces, pole banks, at the field element size), the reciprocal and scaled permittivity of every material element, and for ADE the coefficients a, d, 4d and k of every oscillator element (per-cell and per-component parameters included), times a measured factor (tensor ADE counts each operator application), against 80% of free CUDA memory (the smaller of the CUDA runtime and NVML readings) or of available host memory; the graph nodes, a base per step plus 32 KiB per source term, against 80% of available host memory, with the device graph added under Windows, where WDDM commits host memory for device allocations. The Yee and modal oracles refuse permittivity whose dtype differs from the project precision, as the checkpointed path does, and the tensor ADE oracle admits before it validates or packs. The new keyword `graph_budget_bytes` caps the estimate, and a refusal names the estimate, the memory it was compared with and that keyword. The factors bound the peaks measured on CPU and on the RTX 3060, held-out cases with a 10% margin ([validation/oracle_graph_memory.json](validation/oracle_graph_memory.json), `benchmarks/oracle_graph_memory.py`) (this commit).
- `EndpointSimulation`, `EndpointCPMLSimulation` and `EndpointProject` (`endpoint_from_project`) default `tensor_budget_bytes` to None instead of 256 MB, and `EndpointProject` defaults `host_preparation_budget_bytes` to None instead of 64 MB. None derives the budget at every admission for the bytes admitted: 80% of free CUDA memory (the smaller of the CUDA runtime and NVML readings, after releasing unused cache when that makes the payload fit) on CUDA, 80% of available host memory on CPU and for the host preparation budget; a refusal names the derived value and the keyword that overrides it. An integer still overrides it. The budgets only admit a planned payload and set no chunk or checkpoint count; run times with the old and new defaults and the peak against available memory are in [validation/endpoint_budget_defaults.json](validation/endpoint_budget_defaults.json) (`benchmarks/endpoint_budget_defaults.py`) (this commit).

### Added

- Optional user caps: `Region.resident_cell_limit` and `Project.limits` (`max_structures`, `max_sources`, `max_monitors`, `max_materials`, `max_mesh_refinements`, `max_monitor_samples`), `None` by default and written to JSON only when set, so existing projects serialize, hash and load as before; the tiles of `plan_tiles` inherit them (1e51bb2, this commit).
- `scripts/record_platform_g4.py` records a full G4 run on a platform other than the one of the gate evidence (every G4 task's command and the `gpu-nightly` suite) from its JUnit reports into `docs/validation/platforms/g4/<id>.json`, with the reports copied beside it and the gate file untouched; `tests/test_platform_matrix.py` re-parses the copies and fails on a failure, an error, a skip other than an optional platform check, or a G4 required test the record does not name. First platform: WSL2 Ubuntu 22.04 on the RTX 3060 (`rtx3060-wsl2-ubuntu2204` in PLATFORM_MATRIX.md, case `G4-01r2_platform_matrix`) (371341f).

### Changed

- The resident estimate of `backend="cuda"` with `cuda_kernel="fused"` uses a device model calibrated against measured peaks (`docs/validation/resident_memory_fused_3060.json`, which also states the estimate of the 4.33e8-cell RTX 5880 metalens tile) instead of the 200 bytes per cell (FP32) of the tensor-expression bound, so resident admission and the Auto policy accept fused grids that fit; a plane on the fused monitor kernel is counted by its own buffers instead of the Torch-kernel bound. Every estimate adds the source waveforms (`source_waveform_estimated_bytes`); `memory_model` names the model (1e51bb2, this commit).

### Fixed

- CUDA admission (resident, tensor and grouped batches, `BatchRunner`, the Auto policy, propagation, endpoint and oracle budgets) reads the smaller of the CUDA runtime free memory and the device-wide NVML free memory (`torchfdtd.cuda_memory.cuda_mem_info`). Under the Windows WDDM driver `cudaMemGetInfo` of one process ignores the allocations of another: with 2 GiB held by a second process on the RTX 3060 the runtime reading did not drop at all, so admission could accept work into memory another process held (f446a9a).
- On Linux the process I/O deltas of the memory report (`process_io_delta_bytes` of `scratch_disk_written_bytes` and `scratch_disk_read_bytes`) count the bytes passed through read and write calls, `/proc/self/io` `rchar` and `wchar`, as the Windows transfer counters do; they were `read_bytes` and `write_bytes`, storage traffic that counts a page rewritten while dirty once and a cached read not at all, so the written delta of a disk-bank run fell below the bytes the bank files received. Found by the G5-02 test in the WSL2 gpu-nightly run; Windows numbers are unchanged (this commit).
- `scripts/platform_report.py` writes the interpreter path with the home directory replaced by `<user home>`, as the evidence recorder does; a venv under the home directory, as on a Linux host, was written verbatim into the platform record (827acfd).

### Security

- The workbench server applies `SERVER_LIMITS` (8,000,000 resident cells, 1000 structures, 512 sources, 512 monitors, 100 materials, 64 mesh refinements, 12,000,000 samples per frequency plane, 100,000 steps, 2001 frequency points, 100,000 source-signal samples) inside `server_limits()` to every request, job thread and modal worker, whatever caps a submitted project carries, and GDS uploads keep the 1,000,000-vertex limit ([SECURITY.md](SECURITY.md), 1e51bb2, this commit).

## 0.15.0 (2026-09-23)

### Security

- `torchfdtd serve --host` accepts loopback addresses only; a chunked request body answers 411, a malformed `Content-Length` 400, a `NaN` or `Infinity` in a JSON body 422 instead of a server error, and the static file mount rejects drive-letter and UNC paths. Model in [SECURITY.md](SECURITY.md) (4c5a871).
- Third-party notices and an SBOM are generated by `scripts/provenance_inventory.py`, which also scans the tracked tree for credentials and private paths; the workstation account path was redacted from three beyond-VRAM records (5f80df3, 356a923).

### Results change

- Float32 quadrant intensity allocation at DFT field scales: fields and areas are scaled before the ratio, so ratios and gradients that underflowed to zero or non-finite values are now finite and match the FP64 closed form. Affects `quadrant_intensity_allocation` on float32 inputs of order 1e-14 and below; earlier numbers from that path should be re-run (f3efd34, case `G1-03_quadrant_allocation_scaling`).

### Added

- FSP native import: paired Bloch boundaries (saved `BCType` 5) map to native Bloch faces with the phase per period from the saved wavevector in bandstructure or SI units; scripted structure groups import the objects their script last generated as ordinary structures (translated by the group, clipped to the region, never written back); sampled-data materials (type 7) are fitted from their embedded samples over the FSP global source limits (else the union of the enabled source ranges) with the band and the fit residual reported; enabled analysis groups contribute their members as ordinary sources and monitors (stored global coordinates, scripts informational, an error naming the group above the 512-source/monitor limits, never written back) and specified-position point monitors are sampled at the nearest Yee cell with a warning; model scripts, unmapped object classes, disabled groups, disabled unmappable instruments and z-normal 2D frequency planes are listed as warnings instead of blocking the scene, and source limits fall back to the explicit global source range when no ranged source is imported ([FSP_NATIVE.md](FSP_NATIVE.md), this commit).
- Restart journal hardening: every record array carries its SHA-256, dtype, shape and byte count and is verified on every read; one earlier record per kind is kept and a damaged newest record is rolled back to it with the reason named in `report['restart_rollbacks']`; `owner.json` gives a run exclusive ownership with dead-owner takeover; `status.json` distinguishes completed, cancelled, failed and partial runs and `inspect_journal` reads them without owning the journal; renames are write-through (`MoveFileExW` on Windows, directory `fsync` elsewhere) with power-loss durability stated as a separate, unexercised level. `StreamedSimulation(..., cancel=event)` stops at block boundaries with `StreamCancelled` after recording the boundary. `torchfdtd.design_checkpoint.DesignCheckpoint` checkpoints an optimization loop (parameters, Adam state, projection and continuation, generator states, effective waveform, `restart_key` fingerprint) and refuses incomplete or foreign checkpoints by name. `benchmarks/restart_soak.py` and [RESTART_SOAK.md](RESTART_SOAK.md) record the 1e5-step, repeated-run and 100-update soak ([STREAMED_RESTART.md](STREAMED_RESTART.md), this commit).
- Internal validation report, rendered by `scripts/build_validation_report.py` from the gate file, the evidence runs, the platform, clean-install, G3, cross-solver and Meep records, the suite policy and the version strings, with a consistency section that reports version, README-number and support-table mismatches; the verification cells and the new stage-status table of RELEASE_SCOPE.md are rendered from the gate file by the same run, and [validation/known_limitations.json](validation/known_limitations.json) lists the known limitations it prints (this commit).
- Gate tooling hardening from the evidence review: the recorder refuses a JUnit report older than the source commit (`--allow-precommit-junit "<reason>"` stores the fact) and a dirty required test, code path or case file (`--allow-dirty "<reason>"`, failed by the judge); it enumerates file-level `required_tests` with `pytest --collect-only` so a partial run is NOT_RUN, allows `optional platform check:` skips inside them, hashes each task's `watch_paths` (data files the tests read) and records the `fdtd` and `torchfdtd` locations, the original JUnit path and whether the case was committed before the run. The judge re-parses the copied JUnit and its hash, marks changed or new watched files STALE, and warns on runs that predate their commit, unverified declaration order and scope changes (revised cases, limits looser than the program thresholds) without `scope_change_approval`; the validation report lists those warnings and pending approvals (this commit).
- `scripts/rerecord_gates.py` re-records every replayable gate task on one commit from its newest evidence (command, environment prefix, case file, scope) and, with `--wheel`, with the installed wheel from a fresh `.local/venvs/rc` environment; `scripts/record_gate_evidence.py --interpreter` records the environment of that interpreter and `--platform` the host's platform id, which the report uses to list the G4 evidence per platform record. The release-candidate run, including the regeneration of the notices and SBOM before the wheel is built, is written down in RELEASE_PROCEDURE.md (this commit).
- Validation warns when an enabled dispersive (Drude/Lorentz/multipole) structure reaches a PML layer while `pml_dispersion='ade'`: `/api/validate` and the run summary printed by `torchfdtd run` carry a warning that names the structures and the faces and suggests `pml_dispersion='frozen'` or ending the structure before the PML (`torchfdtd/stability_checks.py`, wired through the server and the CLI only; `Simulation.run` and `estimate()` are unchanged). Nothing is rejected (this commit).
- `benchmarks/stability_sweep.py`: a 20,000-step field-energy stability matrix (vacuum, n=3.5, Drude, two-pole Lorentz and Drude-metal slabs crossing the lateral PML with `ade` and `frozen`, the documented 20 nm SiN post array, admitted and rejected tensor media in CPML, PEC/PMC walls, Bloch at 30 degrees, graded mesh, subpixel, four CPML profiles, sheet/one-way/TFSF sources, the reversible, streamed and tensor-batch forwards, and CUDA float32 fused rows) declared in `docs/validation/cases/STABILITY_SWEEP.json`, recorded in `docs/validation/stability_sweep_3060.json` and rendered in [STABILITY_SWEEP.md](STABILITY_SWEEP.md); `tests/test_stability_sweep.py` re-derives every verdict from the samples (this commit).
- `benchmarks/adjoint_leak_soak.py`: 150 forward+backward+Adam iterations of the checkpointed (fused and torch backward), plane, reversible, dispersive, tensor-table, streamed host-bank and source-waveform adjoints, sampling device, CuPy, RSS, private, gc-object, live-tensor, CUDA-graph, cache and state-holder counts, declared in `docs/validation/cases/ADJOINT_LEAK_SOAK.json`, recorded in `docs/validation/adjoint_leak_soak_3060.json` and rendered in [ADJOINT_LEAK_SOAK.md](ADJOINT_LEAK_SOAK.md) with a statement of every module-level container of the package. No path retains device memory, tensors, cache entries or solver objects per iteration; three paths are recorded as failing the 2 MiB host allowance by a single one-time step (2.0 to 31.8 MiB) that is flat afterwards. `tests/test_adjoint_leak_soak.py` adds 30-iteration CPU regressions of all seven differentiable families (this commit).
- `DifferentiablePlaneSimulation` builds its observer table with vectorised NumPy unique/inverse maps instead of a Python loop over every interpolation index; a 1050x1050-point plane with six components previously took more than ten minutes of single-core setup while the GPU idled. Observer numbering (first occurrence per component) and results are unchanged (this commit).
- Chunked HDF5 result files: `Result.save(path, format='hdf5')` (or a `.h5` path) writes the NPZ members as chunked datasets, one frame, one field component per x plane and one frequency and component of a plane monitor per chunk, with complex arrays, mesh coordinates and units; `Result.open(path)` reads frames, plane slices, point spectra and plane-monitor components without loading the volume, and `Result.load` reads a `.h5` file whole. Optional extra `torchfdtd[hdf5]` (h5py); HDF5 was chosen over Zarr, see `torchfdtd/result_store.py`. Layout in [COMPATIBILITY.md](COMPATIBILITY.md) (this commit).
- Project JSON version fields `revision` (edit counter) and `content_sha256` (content hash), `Project.content_hash`, `stamped` and `content_matches`; `/api/validate` returns `revision`, `content_sha256` and `stored_content_sha256_matches`, and a job carries the `plan_hash` and `revision` of the project it ran (this commit).
- Workbench editing: Ctrl+click multi-selection with Duplicate all, Copy (Ctrl+C), Paste (Ctrl+V) and Delete all; numeric fields refuse non-finite and out-of-range values with a message under the field, a toast and a log line while the project keeps its value; the project title shows the revision; a reloaded page reports the recovered autosaved project and its revision; results of the last run stay listed after Layout and are marked stale, in the results tree and in the field visualizer, whenever the current project's plan hash from `/api/validate` differs from the run's (this commit).
- Workbench GDS export: the Export GDS dialog writes the enabled rectangles and polygons to one cell through `POST /api/gds/export` and downloads the layer-stack sidecar next to the file (this commit).
- Browser journeys `tests/ui/g8-journey.spec.js` (GDS import to exports on a CPU-only server) and `tests/ui/g8-editing.spec.js` (six editing behaviours), recorded by `scripts/run_workbench_journeys.py` into `docs/validation/workbench/` and checked by `tests/test_workbench_journeys.py` (this commit).
- Material import workflow `import_material_table`: a raw n/k or permittivity table is hashed into `MaterialProvenance` (source, licence, SHA-256, file, columns, unit, date) on the `Material`, fitted with the existing passive fitter over the declared band, and reported with its residual, the ADE n/k error at a timestep (`discretization_report`) and the extrapolation warning `MaterialBandWarning` shared with the estimate (`fit_band_extrapolation`); the workbench materials dialog gains source and licence inputs, `/api/materials/provenance`, and a provenance and fitted-band panel showing the discretization error and the validation's band warnings; the project JSON keeps the provenance (this commit).
- Source preview reports the polarization vector, the source cells with their amplitude and Bloch spatial phase per axis, the effective bandwidth (1 percent of the peak amplitude, declared) and the incidence definition: every oblique source is fixed k_parallel with the angle range across the band, and a fixed-angle request is refused with the registry message of the new `incidence` block of `torchfdtd.capabilities` (`preview_source(..., incidence=...)`, `?incidence=` on the preview route, an incidence selector and a spatial-phase tab in the source dialog) (this commit).
- `torchfdtd.results`: `ResultRecord` with units, calibration, validity and reasons; `reflection_transmission` (R, T, A from a closed box or `not measured`, `1 - R - T` as a balance), `s_parameters` (phase and group delay from a mode-port sweep), `mode_decomposition`, `diffraction_record`, `farfield_record`, `nearzone_record`; [RESULTS.md](RESULTS.md) (this commit).
- Numerical guards: `guarded_ratio` refuses or flags zero and weak references, reference backflow, backflow through a monitor and non-finite input with a reason; `normalize_flux` and `/api/jobs/{key}/normalize-flux` return `reasons`; evanescent orders, orders at cutoff, phases without magnitude support, unresolved phase steps and too few frequencies for a group delay are named in the records; the table of paths, thresholds and tests is [NUMERICAL_GUARDS.md](NUMERICAL_GUARDS.md) (this commit).
- Per-port mode diagnostics `torchfdtd.ports`: mode tracking across a wavelength band by overlap matching with a reported minimum overlap, the normalization convention as data, reference-plane shifts and S-matrix de-embedding with the mode's own propagation constant, forward/backward separation on a plane, degenerate clusters with the overlap matrix, confinement factors with a weak-mode warning, and `FixedPortSectionError` for a port section that carries a Torch graph. Document [PORTS.md](PORTS.md) (this commit).
- Minimal high-level design interface `DesignProblem` with `Continuation`: objective, parameterization, optimizer step, history, checkpoint and bitwise-reproducible resume, fabrication checks, binary export as structures and GDS, re-import and final evaluation at a finer mesh with the thresholding, smoothing and GDS differences recorded; `bounded_density_layer` for a design box inside a fixed epsilon; morphological `measure_feature_sizes`, `fabrication_perturbation` and `binary_structures` in `torchfdtd.fabrication`; the examples `design_metagrating.py` and `design_mode_coupler.py` with their three-start records in [DESIGN_WORKFLOW.md](DESIGN_WORKFLOW.md) (this commit).
- `Region.pml_dispersion = 'frozen'` removes the Drude/Lorentz pole (ADE) update from PML cells and gives them the real permittivity at the source centre frequency, for the resident CPU/CUDA solvers and `run_tensor_batch`. Pole cells in the outer, high-conductivity part of the CPML diverge after about 1500 steps on grids larger than a few micrometres, and neither a CFS `alpha` profile nor freezing the wall layer alone prevents it; the default `'ade'` is unchanged and the differentiable/streamed solvers reject `'frozen'`. Evidence and limits in [BOUNDARIES.md](BOUNDARIES.md#dispersive-materials-inside-pml) (this commit).
- Same-hardware comparison of TorchFDTD with Meep 1.34 and FDTDX 0.6.2 on one RTX 3060 workstation, with drivers, fixtures, records and [CROSS_SOLVER_COMPARISON.md](CROSS_SOLVER_COMPARISON.md) (fa57986), and its ratios in the README table, the manuscript and the FDTDX parity document (this commit).
- Three worked comparisons with Meep 1.34.0 (microring resonator, 2D ridge and 3D pillar metalens, metagrating with an RCWA oracle) under `examples/meep_comparison/`, each with a shared geometry file, pre-declared criteria, records, a figure rendered from the records and a test; `scripts/render_meep_comparison.py` renders [MEEP_COMPARISON.md](MEEP_COMPARISON.md) and the README "Compared with Meep" block from the records (this commit).
- Angular-spectrum propagation of a recorded output plane into sections, volumes and points with a shared transfer function and first-order gradients: `plane_spectrum`, `propagate_section`, `propagate_volume`, `propagate_points`; `propagate_plane` now delegates to it (8283506).
- Tiled approximate execution mode in the workbench and an execution-modes README section (f09ec94).
- Overlapping-tile decomposition with near-field stitching, angular-spectrum propagation and a tiled plane adjoint: `plan_tiles`, `run_tiled`, `stitch_planes`, `propagate_plane`, `TiledPlaneSimulation` (c10175b).
- Workbench execution modes with a GPU switch and automatic streaming selection (b93b2f6).
- Completion program adopted as the specification of record with a machine-readable gate file, release scope, pre-declared cases, an evidence recorder and a judge (14f02fd, 76c549e, 79597c5).
- Tensor pole strengths whose lowest eigenvalue is rounding noise are admitted (86bcec4).
- Tensor poles entering CPML require proportional axis-aligned dispersion (cfc1569).
- Full-tensor media streamed through X slabs with a doubled halo (c15fba1).
- Full-tensor trapezoidal ADE with an explicit transpose and material VJP (e98456d).
- Tensors admitted into CPML only under the geometric PML stability criterion (65cbb87).
- PEC wall closure and tensor media extending into CPML (f65815d).
- ADE polarization banks carried on stored PMC/symmetric faces (bee7d1d).
- PMC/symmetric faces admitted in the Yee adjoint, streamed and tensor-batch paths (2a7a3e5).
- N-port aperture mode networks, streamed modal injection and a full-autograd modal oracle (1951bbe, 580c03a).
- Differentiable polygon and spline solids with a recorded shape-gradient convergence (3cbebb4).
- Per-frequency exteriors and k-space observation directions for the far field (e59a726).
- Canonical polarization basis for degenerate waveguide modes (06d54eb).
- Lossy exterior and open-surface projection modes (2e6efd8).
- Polygon holes in the browser CAD and GDS etch pairs (6b072e7).
- Tapered GDS sidewalls staircased per native z slice (b750d3e).
- GDS polygons with holes, layer etch subtraction and one-call two-port networks (bf9978c).
- Finite-distance near-zone projection, observation grids and TFSF admission (ed87202).
- Durable restart journal for streamed adjoints with a contract check and per-phase pointer files (4dc3024).
- Measured file-bank and dense-parameter host memory reservations for streamed adjoints (98029a3).
- Metadata-only streamed work planner (815db6f).
- Checkpointed material and soft-source waveform adjoints (2bc2ada).
- Stored six-face radiation connected to Python NPZ and browser workflows (9ec5173).
- Native CAD mode networks in Python and browser workflows (8c11f05).
- Fixed open CPML mode ports and material adjoints (874c32b).
- Recorded CPML adjoints connected to the periodic design API and UI (ed7e8f5).
- Async Bloch CPML reconstruction and online spectral planes (23b71ab).
- Recorded-interface CPML reconstruction with bounded admission (ef1b158).
- Scoped periodic reversible adjoint with memory admission (282a13a).
- Native tensor materials in the GUI and in differentiable projects (d942f2f).
- Unequal fixed ports and native PMC CPML workflows (f355601).
- Mixed PMC CPML adjoints and stored-field diffraction workflows (b68bb0b).
- GDS mode ports (99c61c7).
- Native PMC workflows and tensor CPML with bounded gradients (6fa0c35).
- Opposing multimode networks, a PMC project adapter and a distributed launcher (ec3a28f).
- Checkpointed PMC and tensor APIs and a distributed slab foundation (887694a).
- Validated GDS, density, modal and radiation workflows (d2a4092).
- Streamed periodic density materials, vector ports and PMC foundations (d88c9a8).
- Streamed parameterized materials and exact PEC boundaries (5b2c35e).
- Bounded geometry VJP for tensor-valued analytic solids (dd1eb4b).
- Periodic inverse-design workbench with matched GPU measurements (d123966).
- Exact periodic responses reused with seeded density gradients; periodic memory tiers selected without calibration solves (71f8242, 398effd).
- Restartable full-schedule periodic density optimization (a708ab3).
- Periodic density design connected to budgeted hierarchical adjoints (dc5edd3).
- Bounded dense real adjoint observation kernels with indexed groups (f47cae9).
- Budgeted shared adjoint case replay (bf28a6a).
- Fixed-plane adjoint execution selection (642f972).
- Fused resident memory planning from array ownership; resident adjoints admitted by explicit byte budgets before field allocation (5e396ff, d16579f, 2a8d698).
- Resident and streamed adjoints selected with measured policies and bounded transfer budgets (780d0aa).
- One-cell Yee dependency cone for lossless streamed halos (d4dd7c2).
- Dispersive streaming selections and material-aware policy calibration (981b0c3, 7781699).
- Dispersive material states and adjoints streamed through bounded CUDA slabs; fused resident dispersive CUDA adjoints (d77e958, 3e06b66).
- Checkpointed dispersive material adjoints and spectral plane objectives (d94e784, b4a2059).
- Spectral memory planning in the geometry optimization example (cad8db0).
- Admitted DRAM or disk storage selected without domain allocation; allocation-free streamed memory admission (80f85a1, 37cd382).
- Complex streamed checkpoint and spectral gradients; fused complex CUDA slabs with asynchronous staging (722720d, 149ee26).
- Fused complex Bloch forward updates and complex adjoints (2b3e7ba, d9ad2b9).
- Fixed spectral references cached within a CPU budget (fd59931).
- Bounded spectral pupil FDTD replay connected to information objectives (31d17a5).
- Pixel-origin controls for periodic density seeds (aa591f9).
- Spectral electron conversion connected to exposure-weighted target information (4d0b32e).
- Coherent spectral polarization calibration (d6363ee).
- Differentiable detector intensity allocation with fixed midpoint quadrature (b0a92a1).
- Sequential recomputed case VJPs for coupled design objectives (fe5249f).
- Resident complex Bloch discrete adjoint (70e5cd7).
- Differentiable joint target information (315ac53).
- Differentiable spectral planes and reference-normalized power (961abc8).
- Bounded online spectral observations and a discrete transpose (954f357).
- Lossless file-backed spatial adjoint state banks (e12da1f).
- Compact streamed host initialization (894dfef).
- Streamed policies calibrated on whole temporal blocks; local adjoint replay bounded with budgeted tile checkpoints; streamed replay costs modelled (d6892a9, c61fea4, caec62f).
- Slab buffer reuse and asynchronous streaming policy tuning (d061561).
- Fused adjoint and DRAM space-time slab differentiation (7ea5cb4).
- Bounded Torch adjoint and hierarchical checkpoint prototype (3bfc8ce).
- Experimental dielectric subpixel interfaces (88d1de7).
- Passive optical-data fitting of Drude and Lorentz poles from pasted samples (b61af1b).
- Experimental Python and CUDA FDTD workbench: Yee/CPML solver on the fdtd grid, browser CAD, job API and NPZ results (3301e38).

### Changed

- Projects hold up to 512 sources and 512 monitors instead of 32; point traces and their spectra now enter the resident estimate (`point_trace_estimated_bytes` in `/api/validate`), so a run whose trace storage exceeds the device or host budget is refused by the admission check instead of the count ([MONITORS.md](MONITORS.md), this commit).
- Stored frames must resolve the carrier: `/api/validate` returns `snapshot` (stored frames per optical period of the shortest source wavelength, the effective interval under the 100-frame cap) with a warning below four frames per period, the region panel shows the number next to "snapshot every" and warns that the playback will look like backward motion, the field visualizer marks aliased frames, and the examples store a frame every 5 steps (3 for the PMC cavity) instead of 20 (this commit).
- The cylinder example launches a one-way sheet toward +x (periodic in y) instead of a soft sheet whose backward half ran into the left PML, and the waveguide example is excited by a soft sheet across the guide cross-section instead of a point source (the Project schema has no eigenmode source, so the launch stays bidirectional); the layout views draw a propagation arrow on every plane source, one way for one-way planes and both ways for soft sheets (this commit).
- Every object in the workbench can be deleted where it is shown: a Delete button next to Duplicate in the property panel of a structure, source or monitor, and a trash button on each tree row (visible on hover or keyboard focus); both run the same undoable action as the ribbon tool, so Ctrl+Z restores the object and results become stale (this commit).
- The workbench's automatic memory policy is resident, then DRAM banks, then the approximate tiles only when the new `Region.tiling.allow_approximate` consent is set for a planar device, then a refusal naming the options; disk streaming stays available as the explicit `streamed_disk` mode (1.9 to 2.4 times the DRAM time in the records) but Auto never selects it, and `/api/validate` reports the rungs it walked ([EXECUTION_MODES.md](EXECUTION_MODES.md), this commit).
- Restart journal layout: `meta.json` array descriptions gained `file` and `sha256`, pointers gained `previous`, and `owner.json` and `status.json` were added; journals written before this change are rejected by the runtime contract as before, and the previous record of a kind is now kept until the next one is published, within the unchanged reservation (this commit).
- The workbench's Layout button no longer clears the results of the last run; they stay visible and are marked stale as soon as the project plan differs from the run (this commit).
- Project JSON files written by the workbench or `Project.stamped` carry `revision` and `content_sha256`; builds before this commit refuse those keys (schema 1 keeps its number because a file without them loads unchanged) (this commit).
- Project and distribution renamed from PhotonWeave to TorchFDTD; `PHOTONWEAVE_*` environment names remain accepted during migration (377eb04).
- Dispatch-time PMC rejections are returned as 422 instead of a server fault; the PMC demo cavity keeps a short PML (f6aacf3).
- The plane solver stays on the planned auto mesh and planes are signed by realized nodes (832e6e1).
- Open-ended source slices count as the full axis in the tensor-batch face admission (a879e1b).
- The 2D PMC rejection is restored and four boundary tests align with the admission (232f4c6).
- README replaced with a concise overview; the measurement record moved to docs (37352e6).
- The quick start runs the measured 3D fused path and the two beyond-VRAM rows are separated (ca79616).
- Periodic inverse design defaults to a single FP32 path (355fa2a).
- Colour-router application runs are deferred behind simulator completion (d5b0fce).
- `psutil` is part of the `dev` extra (c0de6cf).
- The private research directory is ignored so evidence records see a clean tree (1be01cc).

### Fixed

- The validation report no longer depends on its own gate (G9-07): that task is shown without its run and judgement and is judged after the render, so recording it leaves the committed report consistent (this commit).
- Restore the metagrating resume test that an earlier edit had folded into the pickled-state refusal test; the release-candidate judge found it absent from the required tests (this commit).
- The test suite runs against an installed wheel as well as the checkout: the repository-only packages are appended to the path after the installed package is imported, and the SBOM check treats another interpreter environment on the same platform with the portable comparison (this commit).
- The evidence recorder no longer refuses a run whose own command writes a measurement record (a `TORCHFDTD_*_RECORD` prefix); those files are outputs of the run, are excluded from the dirty guard and are hashed with the evidence (this commit).
- The propagated beyond-VRAM driver runs its finite-difference forwards in child processes, because the parent keeps its heap high-water mark after the backward and the operating system counts it as used memory, which failed the in-process forwards' host admission on a tight host (`--fd-in-process` keeps the old behaviour) (this commit).
- The streamed backward counts the forward's retained host banks of the same run as available when it admits its reservation, so a run whose forward was admitted no longer fails at the backward on a host where those banks left less free memory than the reservation (this commit).
- `DesignCheckpoint.load` and `DesignProblem.load` read their files with `torch.load(..., weights_only=True)` instead of an unrestricted unpickle: the checkpoint stores the NumPy generator key as a tensor so both files hold tensors and plain containers only, and a file that carries any other pickled object is refused with `ValueError` before anything in it runs; a `checkpoint.pt` written before this change carries a NumPy array in its generator state and is refused the same way (remove it to start the loop over), while earlier `DesignProblem` state files load unchanged (this commit).
- `Region.pml_dispersion` enters the plan's `exterior` section, so the frozen and ADE absorber updates no longer share a plan hash, reference, cache or restart key (this commit).
- `pml_dispersion='frozen'` refuses a dispersive material inside the PML whose real permittivity at the reference frequency is not positive, naming the material, the frequency and the value, instead of clamping to 1e-3 and diverging (this commit).
- The capability registry checks the tensor material before complex fields for the tensor batch and lets tensor materials with Bloch faces reach `run_tensor` under the fused kernel choice, as the code does (this commit).
- `ReversibleSimulation`, `ReversibleCPMLSimulation`, `TensorDielectricSimulation`, `ModeNetwork` and `run_endpoint` apply the resident contract (byte budget or the eight-million-cell guard) at construction or dispatch, before any allocation, since Region validation applies it only to `execution_mode='resident'` (this commit).
- The streamed restart journal hashes the scene through the identity field selection of `torchfdtd.identity`, so a workbench save (revision, content hash, placement, labels) between an interruption and the resume no longer refuses the journal (this commit).
- `scripts/run_readme_examples.py` records a block timeout as a failed block with the captured output instead of dying on the text-mode output (this commit).
- `torchfdtd doctor` probes every installed `cupy*` distribution and reports its import failure as an error; the "not installed" notice is kept only when no CuPy distribution exists (this commit).
- The execution preflight reports `memory_mode='budgeted'` as the dispatch refusal it would be, `/api/validate` shows the error and `/api/jobs` refuses a scene the preflight rejects with 422 instead of queuing a job that fails at dispatch (this commit).
- The provenance scan decodes JSON `\uXXXX` and percent-encoded paths before matching and recognises drive-less, UNC administrative-share and macOS home forms of the private user paths (this commit).
- `/api/health` and `torchfdtd hardware` report CPU execution when torch says CUDA is available but no device is visible (`CUDA_VISIBLE_DEVICES=""`), instead of failing on the device query (this commit).
- The README "Compared with Meep" block renders the solver precisions and the Meep rank count from the records instead of fixed strings; the tests refuse a rank or precision token that is not a record value (this commit).
- The server's `Host` allowlist is the loopback names only; the test suite admits `testserver` through `TORCHFDTD_ALLOWED_HOSTS` from `tests/conftest.py` (this commit).
- The run-control settings the automatic shutoff reads enter the plan's `time` section, so `auto_shutoff` and its decay settings change the plan hash and every identity key; the divergence checks stay outside (this commit).
- `ResultFile` closes the HDF5 handle when a metadata attribute fails to parse after the format check (this commit).
- The metagrating and metalens comparison scripts import torchfdtd from the checkout that holds them, as the microring script does, and exit with the imported path named instead of a bare assertion (this commit).
- Plane fingerprints split; the solver time base and Yee positions are checked (c05d0ff).
- Pre-existing geometry gradients compared at round-off tolerance instead of bitwise (b12fb6d).
- Torch default dtype restored after the PEC boundary tests and after the CUDA subpixel lifetime test (da848f7, 50fa68b).
- Existing journal records count toward the reservation on a beyond-VRAM resume (c5e83c8).
- Streamed-density configuration snapshots restored (17fd8fa).
- Mixed tensor dtypes preserved in internal tile transport (0c72990).
- Complex disk states preserved and field storage accounted (9e57f0a).
- Fused Bloch CI contract and complex tuning reservation updated (db4b0f1).

### Performance

- Adjoint file reads reduced (dd61307).
- Lossless tile packets reused in bounded host and CUDA staging pools (2b1b99f).
- Mesh strides reused during dense adjoint observation preparation (b7fbf64).
- Only owned endpoint adjoints transferred to CUDA tiles (eba6010).
- Intermediate gathers avoided for contiguous slab packets (7807342).
- Identity Bloch transforms skipped on interior slabs (692a6e5).
- CUDA admission rechecked after releasing the unused allocator cache (45d9e5c).
