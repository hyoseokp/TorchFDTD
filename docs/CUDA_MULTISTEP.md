# Several time steps per CUDA launch

A resident CUDA run can advance up to four time steps in one kernel launch, in 2D up to eight. Fields, point traces, plane spectra and frames are the ones of the per-step kernels, bit for bit, and so are the checks of the field energy, except that some of them wait for the end of a launch ([Supported runs](#supported-runs)).

```python
from torchfdtd import Project, Simulation

project = Project.load("scene.json")
result = Simulation(project).run()                      # steps_per_launch="auto"
print(result.summary["steps_per_launch"], result.summary["seconds"])

result = Simulation(project).run(steps_per_launch=3)     # three steps per launch from the first run on
```

| `steps_per_launch` | Meaning |
| --- | --- |
| `"auto"` (default) | In 3D four steps in FP32 and two in FP64. In 2D four in FP64, six in FP32 and eight on FP32 grids of 2^22 cells (4.2 million) and more. Fewer where these do not fit. The run changes over once the time saved is expected to exceed the time to compile the kernel. Equal runs of one process count together, so a sweep of short runs changes over after some cases. |
| `1` | The per-step kernels. |
| `2` to `4`, in 2D to `8` | This number of steps. A scene or a GPU that does not support it raises a `ValueError` that names the reason. |

Compiling takes 0.3 to 2.5 s on a GH200. The kernel is compiled once per process for a grid shape, its boundaries, sources and monitors.

A run with `"auto"`, and every long run, starts with a few trial passes over empty fields. They choose the length of the thread blocks along x, and with `"auto"` they are compared with the per-step kernels, which stay where they are faster. The choice is kept for later runs of the same grid. FP32 grids of 2^25 cells (34 million) and more skip the comparison.

## Supported runs

- Real FP32 and FP64 fields with the fused kernels, in 2D and 3D, on uniform, graded and explicit meshes.
- In 2D, Ez, Hx, Hy and Hz, Ex, Ey do not act on each other and are computed apart. Three components without a source stay zero and take no time. The per-step kernels can give such zeros a minus sign in an absorber.
- CPML, periodic, PEC and antisymmetric faces, and [absorber faces](BOUNDARIES.md#absorber-faces-for-long-runs) along one axis.
- Soft and one-way point, sheet and plane sources, point monitors and frequency planes with the fused monitor kernel: at most 32 source terms (a one-way source has at least two) and 32 recorded points, and any number of planes.
- Frames, progress callbacks, decay shutoff and field checks. They stop the kernel at the same steps as before, with a shorter launch where the number of steps is not a multiple. A cancellation token is read between groups of at most 64 steps. With `monitors_only=True` and without decay shutoff, a check waits for the end of the launch that contains its step, so its record can name a step up to three later, in 2D up to seven.

Bloch fields, dispersive materials, subpixel interfaces, TFSF sources, absorber faces along several axes, PMC and symmetric faces and the Torch kernels keep the per-step kernels, as do tensor batches, adjoints, streamed and tiled runs. With `"auto"` such a run needs no change.

The kernel keeps the values of neighbouring threads and the table of materials in shared memory. In FP32 a 3D run needs at most 52 KiB per block with periodic x or walls on x, and 52, 76 or 100 KiB for two, three or four steps with CPML on x. Where a GPU has less, such as the 99 KiB of GeForce RTX 30 and 40, a layout with 84 KiB takes four steps. FP64 needs about twice as much: 100 KiB for two steps with CPML on x, which data center GPUs from the A100 on have. FP64 gains only on GPUs with fast double precision.

## Large and long runs

- Frequency planes that need every step cost more than thinned ones. `time_downsample` records every n-th step where the spectrum allows it. With `monitors_only=True` and without decay shutoff, a multiple of the steps per launch costs least: the kernel then records nothing, and the samples are copied from the fields after a launch.
- Every check, frame and progress callback ends a launch. A `check_interval` that is a multiple of 48, such as 960, leaves no shorter launches with two, three, four, six or eight steps. A long run whose interval is not a multiple compiles a second kernel for the shorter launches.
- Large cross-sections run fastest with a multiple of 16 cells along the last axis.
- Small cross-sections, and planes that record every step, can be faster with two or three steps than with four ([Speed](#speed)). Time them once before a long campaign.
- `steps_per_launch=4` in place of `"auto"` raises an error instead of falling back when the second copy of the fields does not fit the GPU.
- A 3D grid can have up to 2^31 cells (2.1 billion), counted with the last axis filled up to a multiple of four. The per-step kernels address each value of a field with 32 bits and end at a third of that, so larger grids need a [supported run](#supported-runs) and any setting but `1`. Other runs of this size are refused before they start. The memory is the limit in practice: 1040 × 1032 × 1032 cells (1.1 billion) took 57 GB on a GH200.
- A run can save its state at intervals or at a time limit and continue later ([Stopping and continuing a run](RUN_CONTROL_AND_CONVERGENCE.md#stopping-and-continuing-a-run)).

## Memory

The kernel reads one copy of E and H and writes a second one. `estimate()` does not include what a run needs in addition:

- 6 reals per cell for the second copy, or 12 when the last axis is not periodic and its length is not a multiple of four,
- one byte per cell for the material codes, or 3 reals per cell with more than 191 different permittivities in FP32 and 95 in FP64. In FP32 grids of 2^25 cells and more the codes take the place of the permittivity array, which `estimate()` counts with 3 reals per cell,
- 8 reals per CPML cell of each axis, and none for absorber cells,
- up to 64 samples of every frequency plane, 32 for spectra in FP64 and fewer where the memory is short, and an index and a weight for each of the up to 8 interpolation corners of a plane point and component (64 bytes in FP32, 96 in FP64).

`"auto"` takes the kernel only when 80% of the free GPU memory holds them.

## Speed

Billions of cell updates per second in FP32 on one NVIDIA GH200 with the per-step kernels and with the fastest number of steps per launch, medians of three runs ([record](validation/multistep_kernels_gh200.json)). Loop is the ratio of the times of the time loop, Whole run the ratio of the times of `run()` with setup and transfers. The first run of each setting, which compiles its kernel, is excluded. Larger scenes and TorchFDTD 1.8.2 are in the [README](../README.md#how-much-faster).

| Grid | Boundaries | Per-step kernels | Best | Steps per launch | Loop | Whole run |
|---|---|---:|---:|---:|---:|---:|
| 64 × 64 × 64 | CPML | 13.5 | 18.5 | 2 | 1.38× | 1.32× |
| 96 × 96 × 96 | CPML | 22.6 | 41.1 | 4 | 1.82× | 1.67× |
| 128 × 128 × 128 | CPML | 22.2 | 56.9 | 3 | 2.56× | 2.25× |
| 192 × 192 × 192 | CPML | 27.8 | 83.4 | 4 | 3.00× | 3.19× |
| 256 × 256 × 256 | CPML | 29.8 | 91.8 | 4 | 3.08× | 2.47× |
| 192 × 192 × 192 | CPML, two frequency planes | 21.8 | 45.9 | 2 | 2.10× | 1.64× |
| 256 × 64 × 64 | CPML in x, periodic in y and z, two frequency planes | 18.4 | 33.9 | 2 | 1.84× | 1.65× |
| 256 × 50 × 50 | CPML in x, periodic in y and z, two frequency planes | 17.8 | 24.6 | 2 | 1.38× | 1.28× |
| 1024 × 480 | 2D, CPML | 23.9 | 62.9 | 3 | 2.63× | 2.38× |

The gain comes from the memory traffic. A per-step update reads and writes 84 bytes per cell in FP32, and the memory bandwidth of the GPU limits it. The fields of one launch take 49 bytes per cell for all of its steps.

## Method

The cross-section is cut into overlapping tiles. A block of threads holds one tile and moves along x. At each position it computes the first step on the entering plane, the second step one plane behind it, and so on, with the planes in between in registers and the values for neighbouring threads in shared memory or, along the last axis, passed on within a warp. The outer cells of a tile are computed from incomplete neighbours and dropped, and another tile stores them. In 2D a tile is 128 cells of one row, and a block holds the three components of one polarization. Tiles at CPML and walls run their own code, and so do the positions along x with sources, recorded planes or points. Sources and planes that touch every position along x at every step have a loop of their own. Fields and material codes are loaded one or two planes ahead of their use, which hides the latency of the memory. In FP32 the values move from one step to the next in registers as x + (-0), which keeps every bit and runs at twice the rate of a move. During a run they lie in strips of about 16 cells along the last axis where its length is a multiple of such a number, each with all of its planes along x. A block then reads from the same few memory pages on its whole way along x, and 16 cells in FP32 are the 64 bytes that the memory delivers at once. The expressions and their order are those of the per-step kernels, so rounding does not change.

## Tests and reproduction

```bash
python -m pytest tests/test_cuda_multistep.py
python -m benchmarks.multistep_kernels --output multistep.json
```

The tests compare the kernel with the per-step kernels from random fields over boundaries, sizes, meshes and both precisions, and whole runs with sources, monitors, frames and checks.
