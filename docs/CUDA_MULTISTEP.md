# Several time steps per CUDA launch

A resident CUDA run can advance up to four time steps in one kernel launch, in 2D up to eight. Fields, point traces, plane spectra and frames are the ones of the per-step kernels, bit for bit, and so are the checks of the field energy, except that some of them wait for the end of a launch ([Supported runs](#supported-runs)). Runs with Bloch fields agree with them to rounding.

```python
from torchfdtd import Project, Simulation

project = Project.load("scene.json")
result = Simulation(project).run()                      # steps_per_launch="auto"
print(result.summary["steps_per_launch"], result.summary["seconds"])

result = Simulation(project).run(steps_per_launch=3)     # three steps per launch from the first run on
```

| `steps_per_launch` | Meaning |
| --- | --- |
| `"auto"` (default) | In 3D four steps in FP32 and two in FP64. On small FP32 grids two or three, where the blocks of a longer launch compute too many cells twice. In 2D four steps in FP32, six from 2^20 cells (1 million) and eight from 2^22 cells (4.2 million) on, and in FP64 three, four from 2^20 cells on. Fewer where these do not fit. The run changes over once the time saved is expected to exceed the time to compile the kernel. Equal runs of one process count together, so a sweep of short runs changes over after some cases. |
| `1` | The per-step kernels. |
| `2` to `4`, in 2D to `8` | This number of steps. A scene or a GPU that does not support it raises a `ValueError` that names the reason. |

Compiling takes 0.6 to 3.3 s on a GH200. The kernel is compiled once per process for a grid shape, its boundaries, sources and monitors.

A run with `"auto"`, and every long run, starts with a few trial passes over empty fields. They choose the length of the thread blocks along x, and with `"auto"` they are compared with the per-step kernels, which stay where they are faster. Runs of at least 250 launches keep the chosen length for later runs of the same grid. Without one, shorter runs with `"auto"` repeat the trial. FP32 grids of 2^25 cells (34 million) and more skip the comparison.

## Supported runs

- FP32 and FP64 fields with the fused kernels, in 2D and 3D, on uniform, graded and explicit meshes.
- Complex fields of [Bloch faces](BLOCH_ADJOINT.md) on any axes with dielectric materials, and CPML, absorber, periodic, PEC and antisymmetric faces on the others. The kernel takes frequency planes with `cuda_monitor_kernel="auto"`.
- In 2D, Ez, Hx, Hy and Hz, Ex, Ey do not act on each other and are computed apart. Three components without a source stay zero and take no time. The per-step kernels can give such zeros a minus sign in an absorber.
- CPML, periodic, PEC and antisymmetric faces, and [absorber faces](BOUNDARIES.md#absorber-faces-for-long-runs) along one axis.
- Soft and one-way point, sheet and plane sources, point monitors and frequency planes with the fused monitor kernel: at most 32 source terms (a one-way source has at least two) and 32 recorded points, and any number of planes.
- Frames, progress callbacks, decay shutoff and field checks. They stop the kernel at the same steps as before, with a shorter launch where the number of steps is not a multiple. A cancellation token is read between groups of at most 64 steps. With `monitors_only=True` and without decay shutoff, a check waits for the end of the launch that contains its step, so its record can name a step up to three later, in 2D up to seven.

Dispersive and tensor materials, subpixel interfaces, nonlocal operators, TFSF sources, absorber faces along several axes, PMC and symmetric faces and the Torch kernels keep the per-step kernels, as do tensor batches, adjoints and streamed runs. The [spectral adjoint](SPECTRAL_ADJOINT.md) computes gradients of frequency planes on the kernels of several steps. With `"auto"` such a run needs no change. The tiles of a tiled run are runs of their own and can take several steps per launch. Bloch fields with dispersive materials or subpixel interfaces run on the Torch kernels.

The kernel keeps the values of neighbouring threads and the table of materials in shared memory. In FP32 a block of a 3D run takes about 52 KiB with periodic x or walls on x, and about 52, 76 or 100 KiB for two, three or four steps with CPML on x. An absorber on x, the recorded points and each group of sources or planes add 1 to 3 KiB. Where a GPU has less, such as the 99 KiB of GeForce RTX 30 and 40, a layout with 84 KiB takes four steps. FP64 needs about twice as much. If no regular 3D tile fits, both resident runs and the spectral adjoint try a smaller tile. In a two-step FP64 run with CPML on x and Bloch faces on y and z, this reduces the shared memory per block from 104 to 56 KiB.

## Large and long runs

- Frequency planes that need every step cost more than thinned ones. `time_downsample` records every n-th step where the spectrum allows it. With `monitors_only=True` and without decay shutoff, a multiple of the steps per launch costs least: the kernel then records nothing, and the samples are copied from the fields after a launch.
- Every check, frame, progress callback and save of `checkpoint_interval` ends a launch. Checks and frames cause no shorter launches with two, three, four, six or eight steps where `check_interval` and the interval of the frames, the larger of `snapshot_interval` and a hundredth of the steps, are multiples of 48, such as 960. `monitors_only=True` takes no frames. A long run whose intervals are not multiples compiles a second kernel for the shorter launches.
- On 3D FP32 grids below 2^24 cells (17 million) `"auto"` estimates the work of two, three and four steps from the sizes of the grid and of its tiles. On 89 grids measured on a GH200 its choice took 1.4% longer than the fastest one on average, and 16% at most. Planes that record every step can shift the fastest number. Time the three once before a long campaign on such a grid.
- `steps_per_launch=4` in place of `"auto"` raises an error instead of falling back when the second copy of the fields does not fit the GPU.
- A 3D grid can have any number of cells below 2^31 (2.1 billion), counted with the last axis filled up to a multiple of 16 and to at least 48. The per-step kernels address each value of a field with 32 bits and end at a third of that, so larger grids need a [supported run](#supported-runs) and any setting but `1`. Other runs of this size are refused before they start. The memory is the limit in practice: 1056 × 1056 × 1100 cells (1.2 billion) took 74 GB on a GH200.
- A run can save its state at intervals or at a time limit and continue later ([Stopping and continuing a run](RUN_CONTROL_AND_CONVERGENCE.md#stopping-and-continuing-a-run)).

## Memory

The kernel reads one copy of E and H and writes a second one. `estimate()` does not include what a run needs in addition:

- 6 reals per cell for the second copy, and both copies fill up the last axis to a multiple of 16 cells, in 2D of 4,
- one byte per cell for the material codes, or 3 reals per cell with more than 191 different permittivities in FP32 and 95 in FP64 (with Yee sampling, combinations of the three permittivities of a cell). In FP32 grids of 2^25 cells and more the codes take the place of the permittivity array, which `estimate()` counts with 3 reals per cell,
- 8 reals per CPML cell of each axis, and none for absorber cells,
- twice the fields, CPML memory and samples with Bloch fields, which are complex. The material codes stay the same,
- up to 64 samples of every frequency plane, 32 for spectra in FP64 and fewer where the memory is short, and an index and a weight for each of the up to 8 interpolation corners of a plane point and component (64 bytes in FP32, 96 in FP64).

`"auto"` takes the kernel only when 80% of the free GPU memory holds them.

## Speed

Billions of cell updates per second in FP32 on one NVIDIA GH200 with the per-step kernels and with the fastest number of steps per launch, medians of nine runs ([record](validation/multistep_kernels_gh200.json)). Loop is the ratio of the times of the time loop, Whole run the ratio of the times of `run()` with setup and transfers. The first run of each setting, which compiles its kernel, is excluded. Larger scenes and TorchFDTD 1.8.2 are in the [README](../README.md#how-much-faster).

| Grid | Boundaries | Per-step kernels | Best | Steps per launch | Loop | Whole run |
|---|---|---:|---:|---:|---:|---:|
| 64 × 64 × 64 | CPML | 12.9 | 28.8 | 3 | 2.23× | 1.97× |
| 96 × 96 × 96 | CPML | 21.4 | 45.9 | 4 | 2.14× | 1.92× |
| 128 × 128 × 128 | CPML | 21.9 | 65.5 | 3 | 3.00× | 2.64× |
| 192 × 192 × 192 | CPML | 27.4 | 92.3 | 4 | 3.37× | 2.92× |
| 256 × 256 × 256 | CPML | 30.0 | 105.3 | 4 | 3.52× | 2.96× |
| 192 × 192 × 192 | CPML, two frequency planes | 21.5 | 77.9 | 4 | 3.62× | 2.26× |
| 256 × 64 × 64 | CPML in x, periodic in y and z, two frequency planes | 17.7 | 55.0 | 4 | 3.11× | 2.31× |
| 256 × 50 × 50 | CPML in x, periodic in y and z, two frequency planes | 17.2 | 40.2 | 3 | 2.33× | 1.85× |
| 1024 × 480 | 2D, CPML | 22.6 | 88.5 | 4 | 3.92× | 3.33× |

Bloch fields, medians of seven runs in billions of cell updates per second on the same GPU type ([record](validation/bloch_multistep_gh200.json)). A cell of a Bloch run holds twice the values of a real one, so half the speed of real fields is about what this kernel can reach.

| Grid | Bloch axes | Torch kernels | Per-step kernels | Four steps, in FP64 two | Real fields, periodic |
|---|---|---:|---:|---:|---:|
| 512 × 192 × 192 | y, z | 2.2 | 21.7 | 67.3 | 184.5 |
| 512 × 192 × 192, FP64 | y, z | 1.15 | 11.2 | 18.5 | 50.6 |
| 256 × 512 × 512 | y, z | | | 68.9 | 158.2 |
| 192 × 192 × 512 | x, y | | | 75.5 | 155.7 |
| 192 × 192 × 512, two frequency planes | x, y | | | 60.6 | 128.2 |

The gain comes from the memory traffic. A per-step update reads and writes 84 bytes per cell in FP32, and the memory bandwidth of the GPU limits it. The fields of one launch take 49 bytes per cell for all of its steps.

## Method

The cross-section is cut into overlapping tiles. A block of threads holds one tile and moves along x. At each position it computes the first step on the entering plane, the second step one plane behind it, and so on, with the planes in between in registers and the values for neighbouring threads in shared memory or, along the last axis, passed on within a warp. The outer cells of a tile are computed from incomplete neighbours and dropped, and another tile stores them. In 3D a tile has 32 × 32 cells, four for each thread. Tiles at CPML along y and z are 16 cells wide with two cells for each thread, as are all tiles of FP32 grids below 2^19 cells (524,288) where this takes less time. In 2D a tile is up to 128 cells of one row, and a block holds the three components of one polarization.

Tiles at CPML and walls run their own code. Along x a block changes between a loop for positions with CPML or walls, a loop for positions with sources, recorded points or planes, and a loop for all others, which has all registers for the fields. Before its first position each thread works out what the sources and monitors ask of it and keeps the answer in shared memory. The recorded values of the frequency planes wait in a ring of up to 64 samples, or 32 for spectra in FP64. A second kernel then adds them to the spectra: a block interpolates the samples of 128 values and adds them to four frequencies at a time, or two in FP64.

Fields and material codes are loaded one or two planes ahead of their use, which hides the latency of the memory. In 3D FP32 tiles with four cells for each thread the values move from one step to the next in registers as x + (-0), which keeps every bit and runs at twice the rate of a move. During a run the fields of a 3D grid lie in strips of 16 cells along the last axis, each with all of its planes along x. A block then reads from the same few memory pages on its whole way along x, and 16 cells in FP32 are the 64 bytes that the memory delivers at once. The expressions and their order are those of the per-step kernels, so rounding does not change.

Bloch fields are complex, but every coefficient of the update is real. The real and the imaginary part therefore do not act on each other inside the grid, and each block advances one of them with the kernel of real fields. They meet only at a Bloch seam, where the values beyond it are the stored ones times exp(±i phase). A tile that crosses the seam loads the same cells of the other part as well and combines the two as they enter. After that it computes the cells beyond the seam like all others, so a seam costs loads in the tiles at the edge and no arithmetic in between. The combination rounds once per launch and not once per step, which is why the results agree with the per-step kernels to rounding and not bit for bit. The phases and the source amplitudes are arguments of the kernel, so a sweep over the Bloch phase compiles it once.

## Tests and reproduction

```bash
python -m pytest tests/test_cuda_multistep.py tests/test_bloch_multistep.py
python -m benchmarks.multistep_kernels --output multistep.json
```

The tests compare the kernel with the per-step kernels from random fields over boundaries, sizes, meshes and both precisions, and whole runs with sources, monitors, frames and checks.
