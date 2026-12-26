# Nonlocal Hodge time stepping (experimental, Python)

## Design and scope

[Park & Park, arXiv:2612.15160v2](https://arxiv.org/pdf/2612.15160v2),
Methods and Supplementary Notes 1–5, define the update. Source baselines were
TorchFDTD b0a6ae3 (also checked against release/1.6.0 at 3c2251e) and
[SPLG-FDTD 6a75cfc](https://github.com/hyoseokp/SPLG-FDTD/tree/6a75cfc/code).
The integration boundary is the material operator. No model, weights, training
framework or SPLG import lives in TorchFDTD. Choose the update on
`Simulation(project, operator=...)`. Omitting the keyword selects Yee.
The project JSON is unchanged. A Yee run compiles no filter kernel and
allocates no stencil buffer.

## Resident project support

[examples/hodge.py](../examples/hodge.py) runs a corrected project. Replace
the source and monitors with ordinary project items to measure a different
experiment. For `GENERAL` use a cubic 3D mesh and
`courant_factor=0.42 * math.sqrt(3)`. Each call returns the usual `Result`
or, with `monitors_only=True`, a `MonitorResult`.

| Project feature | `yee` | `corrected` and `hodge` |
| --- | --- | --- |
| Mesh | Existing 2D/3D uniform, rectangular and graded grids | Resident 3D with one common cell width, including equal explicit spacings. Each dimension needs at least two cells. |
| Soft injection | Project sources | Multiple electric or magnetic points and finite or full sheets, Gaussian pulses, continuous waves and declared broadband pulses. Sampled drives have no declared fit band. |
| One-way or TFSF | Scalar incident Yee line | Filtered line at normal incidence. Keep three homogeneous background cells around each cut. TFSF still needs PML on all sides, a one-way sheet needs periodic transverse axes. |
| Measurements | Project monitors | Multiple time traces, interpolated frequency planes, signed flux and Poynting components. Standard units, quadrature, temporal downsampling and apodization. |
| Exterior | Existing boundary choices | Per-face CPML on any axis. A physical `pec` wall truncates filter taps. An `antisymmetric` wall reflects them. Periodic and Bloch seams wrap, with complex NumPy or Torch fields for Bloch phases. |
| PMC or symmetric walls | Native endpoint dispatch | Stored upper face and edge samples, point sources and monitors, nondispersive Yee material sampling. Use project materials because the external layout lacks the extra PMC rows. |
| Dielectric and dispersive media | Existing material paths | Staircase cell or Yee sampling. Project trapezoidal ADE, including fused CUDA ADE, requires a closed domain. Nonlocal K₀ additionally requires one dispersive material on every edge. Conductivity absorbers and subpixel corrections are excluded. |
| External tensors | Separate node-tensor path | `hodge` accepts one `Metric` on an empty vacuum project and optional lossless `Lorentz` weights. Choose either project ADEs or explicit poles. |
| Execution | Existing backend choices | CPU, Torch CUDA and real fused CUDA, CUDA step graphs, run control, snapshots, progress and cancellation. The operator keyword is Python-only. |

A nonuniform grid has no single h or translation-invariant discrete wave
number for the fitted polynomial. Applying the same taps across unequal
cells would also invalidate the bound below. Such meshes are rejected
before allocation. A zero-coefficient `corrected` fit uses the original
Yee solver, including its full range of meshes and material options.

On the real fused CUDA path a block computes the CPML-corrected curl
and the 25-point material filter together. It applies `S K₀ S + O` on
electric edges and `N₀` on magnetic faces. A radius-four halo covers
the nested pole-current and material filters. Only the owner of a
derivative updates its next CPML value. Neighbouring blocks read the
previous value until the entire half step finishes. The resident loop
still owns source injection, the post-source ADE update, diagnostics,
DFTs and field storage. `Result.summary` reports `operator_kernel`
(`"fused_tile"` or `"torch"`) and `operator_cpml_extra_bytes`.

Bloch taps pick up one phase factor per seam on the complex Torch path.
At a `pmc` or `symmetric` wall the weighted curl continues evenly at
nodes and oddly at half cells. An `antisymmetric` wall has the opposite
parity, with a zero tangential E and normal H node at the mirror. The
fused kernel reflects taps at the same staggered coordinates as Torch
and reads stored upper PMC values from the resident face blocks.
This parity also applies to the lossless pole drive and returned current.
Constrained tangential currents vanish at PEC walls.

A local trapezoidal ADE correction need not commute with a nonlocal
electric filter. A passive column can grow despite passing the vacuum CFL
test. The [independent ADE check](validation/filtered-ade.md) describes the
counterexample and the admitted cases. A magnetic-only filter permits
localized project poles on closed domains. For localized project poles
with CPML use `operator="yee"`. The separate lossless bound below applies
to explicit `Lorentz` weights.

The plan caches external coefficient digests until a tensor's identity or
in-place revision changes. Inference tensors have no revision counter and
are rechecked to avoid stale hashes.

The TFSF correction is the difference between masking the filtered curl
and applying that curl to the masked incident field. A radius-two filter
followed by a first difference can read up to three cells across a face.
The surface map therefore combines up to six samples of the live line
per target. The line uses the same transverse polynomial as the volume.
The [resident tests](../tests/test_resident_hodge.py) check empty-box
leakage, both one-way directions and scattering on CPU and CUDA.

For a physical check, the [sphere example](../examples/tfsf_sphere.py)
compares the integrated scattered flux to the Mie series. The sphere has
radius 0.3 µm and index 1.5. On RTX 3060 with `operator="corrected"`,
`GENERAL`, FP32, 120 fs and nine wavelengths from 1.3 to 1.8 µm, the largest
relative error was 3.588% at 100 nm spacing, 1.962% at 50 nm and 0.432% at
25 nm. The largest empty-box cross section was 3.108e-13 µm². The
[50 nm regression](../tests/test_tfsf.py) uses the same 2.5% tolerance as
the Yee calculation. To repeat the sweep, set the example's Courant factor
before recomputing `steps = math.ceil(120e-15 / region.time_step)`. Measure
the sample and the empty box with the same operator and settings.

### Yee regression check

The [RTX 3060 measurements](validation/resident-operators-rtx3060.json)
compare this resident loop to `dd3fecc` with the dielectric and dispersive
spheres in `python -m benchmarks.monitor_outputs --repeats 9`. Each version
ran two blocks in reverse order on the second pass, with one warm-up per
setting per block. These are medians of 18 samples in ms, FP32, 96³ cells,
800 steps, torch 2.10.0+cu126, CuPy 13.6.0.

| Full output | Baseline loop | Resident loop | Baseline wall | Resident wall |
| --- | ---: | ---: | ---: | ---: |
| Dielectric | 269.289 | 268.942 | 309.426 | 309.393 |
| Dispersive | 307.352 | 307.197 | 352.958 | 351.199 |

Across all seven output settings the largest absolute loop change was
0.129% and the largest wall-time change was 0.939%. SHA-256 matched for
all 31 arrays (signals, times and power for every case, plus E, H, epsilon,
frames and frame steps for both full runs). The comparison covers the
unchanged Yee mode. No RTX 5080 comparison was made for this change.

### Reading the research implementation

* `yee3d_torch.py` is the independent autograd reference, including the
  principal-submatrix z stencil. Applying a finite Laplacian twice loses the
  outside-and-back path at the first and last planes.
* `cuda_yee.py` separates the four field kernels, transposes, pole kernels and
  reverse record. `general/solver.py` adds transverse profiles, Bloch rotations,
  damping and tapering. Its default 60 nm coefficients can be the SiN fit.
  Select the general coefficients explicitly for dielectric comparisons.
* `prep_cuda.py` computes octant means, an anisotropic inverse and the
  Cholesky correction. `general/closure.py` subtracts the uniform-medium
  features. Keep that trainable map outside the engine.
* `general/fit_stencils.py` minimizes the worst transverse phase error by
  sequential linear programming. Its sampled constraints motivate an
  independent whole-zone bound at admission.
* `sin.py` fits discrete poles and linearizes subpixel averaging at the
  reference wavelength. `train_sin.py` corrects tensors and caps pole weights.
  These material-specific fits, network windows and optimization stay upstream
  of the solver in SPLG.

### Units and stability

Let h be the cubic cell size and d = c dt/h. In cell units the source-free
step is E' = E + d K CᵀH, H' = H − d N C E'. H is already at the half step.
Changing h preserves the fit only at fixed d and dimensionless wavelength.
For the general pair use d = 0.42, 1 ≤ n ≤ 3.5 and
λ₀/h ≥ max(410/60, 3.5 n). This checks the declared band, not the tails of
a finite pulse. The reference fitting code can be rerun for a new band.
A stable time step alone gives no accuracy guarantee. For a different Courant
number or band, fit a new pair outside the engine. The companion
[SPLG refit tool](https://github.com/hyoseokp/SPLG-FDTD/blob/codex/torchfdtd-engine/code/general/refit.py) records its
dimensionless calibration, sampled phase error and a separate
stability bound. To load its output, use
`fit = Fit(**json.loads(path.read_text())["calibration"])` and pass
`fit=fit, courant=fit.courant` to HodgeGrid.

For sᵢ = 4 sin²(kᵢ/2), the filter is
1 + c₀sₚ + c₁(sₐ+sᵦ) + c₂sₚ² + c₃(sₐ²+sᵦ²) + c₄sₚ(sₐ+sᵦ) + c₅sₐsᵦ.
The component direction p is the edge tangent or face normal. Expand once,
then truncate the resulting 25 taps. The real even extension is symmetric.
A positive symbol remains positive under compression to the z interval.
Bound the lossless step by d² ‖K‖ max[(Σsᵢ) fN]/4 < 1 (Note 2, S4).
Bounds on the polynomial over the entire cube use Bernstein coefficients
on sub-boxes. A sampled maximum or a power iterate alone is not a certificate.
Absorbers and explicit pole blocks require separate checks.

Gauss constraints apply to displacement and magnetic **flux**, not directly
to E and H. In the source-free interior their increments are curls, so their
divergences vanish. On the PEC subspace a conserved quadratic form is
EᵀK⁻¹E + HᵀN⁻¹H + d HᵀCE. Undo H first and then E. CPML, driving,
damping and conductor surface charges are outside this statement.

## Choosing an operator

* `Simulation(project)` and `Simulation(project, operator="yee")` run the
  standard solver. A `Fit` belongs to the two nonlocal operators.
* `operator="corrected"` applies K₀ and N₀ to the diagonal project material.
  Set `fit=GENERAL` (the default) or supply a calibrated `Fit`. With all
  twelve coefficients zero, `Simulation` takes exactly the Yee path, including
  the return type, material arithmetic, source, CPML and monitor conventions.
  `DifferentiableSimulation(project, operator="corrected", fit=zero_fit)`
  retains the plane schedule, its calibration checks and its raw staggered
  complex DFT, even for an identity fit. Switching that call to the Yee
  adjoint would change its input layout and return point signals instead.
  Use `operator="yee"` for gradients of point traces on a project grid.
* `operator="hodge"` also accepts `metric=Metric(index, octants=T)` or
  `metric=Metric(index, scales=(sx,sy,sz), pairs=O)` and optional
  `poles=Lorentz(...)`. Declare the maximum physical index before the
  anisotropic correction. S alone cannot determine it.
* For gradients use `DifferentiableSimulation`. A tensor grid holds the fit
  and takes the waveform explicitly. Pass three **relative permittivity**
  tensors (finite and at least one) for scales `rsqrt(epsilon)`, or pass
  the metric and pole objects to the module at each evaluation. The PyTorch
  engine works without CuPy.

```python
import torch
from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import HodgeGrid, Metric, classical

g = HodgeGrid((10, 8, 32), 0.060, 120, 7, 25, (0.48, 0.55, 0.66), pml=4)
t = torch.arange(g.steps, dtype=torch.float64) - 24
wave = torch.cos(0.29*t) * torch.exp(-(t/8)**2)
sim = DifferentiableSimulation(g, operator="corrected", wave=wave, chunk=12)
edges = tuple(torch.full(s, 2.25, dtype=wave.dtype, requires_grad=True)
              for s in g.edge_shapes())
field = sim(edges)
d_epsilon = torch.autograd.grad(field.abs().square().sum(), edges)

# Alternative material, three fine voxels per coarse cell in every direction.
eps = torch.full((1, 96, 24, 30), 2.25, dtype=wave.dtype)
eps[:, 36:60, :, :15] = 1
full = DifferentiableSimulation(g, operator="hodge", wave=wave, chunk=12)
out = full(metric=Metric(1.5, octants=classical(eps)))
```

Lengths are in µm, shape is (nx,ny,nz), and input planes are indexed from
the lower z boundary. Arrays use (batch,z,y,x). The source is an additive
electric field sample at each time step. An optional real taper multiplies
the quadrature weights. The output is a complex (batch,frequency,2,ny,nx)
tensor in input wavelength order, containing staggered Ex and Ey, without
normalization or an impedance conversion. For transmission divide by the
corresponding incident-only calculation. The sign is exp(+iωt), starting at
t = dt. Use `engine="cuda"` with FP32 or FP64 CUDA tensors and CuPy for the
fused path. `engine="torch"` works on CPU and CUDA. Engine selection is explicit.

On Windows, if the temporary directory has a non-ASCII path, the CUDA plane kernels
compile in memory. The first run in each process can take longer. Later calls reuse
the compiled modules on the same device. No change to the temporary directory or
the CuPy cache settings is needed.

A `HodgeGrid` and `wave` select staggered plane observations for all
three operators. Yee sets both polynomial corrections to zero on the
same grid. Alternatively pass `CUDAOptions()` to
`DifferentiableSimulation(project, options, operator=...)` to request the
plane schedule explicitly. This binds a fixed uniform 3D project with
periodic xy, matching z PEC or CPML (κ = 1), one soft Ex/Ey sheet and
one node-aligned xy field plane. The output contains two staggered
electric components without spatial interpolation. The original
`DifferentiableSimulation(project)` call uses the Yee point-signal API.

### CPML and the zero-coefficient control

The default tensor CPML and resident grid now omit the z derivative outside
the last half cell and keep the lower electric node. The tensor storage
still includes one inert upper node. `BoundaryDescription.endpoint_cpml`
supplies the project's derivative coefficients, and `uniform_cpml` supplies
the same grading on a standalone tensor grid. The reproduction option
`HodgeGrid(..., pml_profile="symmetric")` keeps both the paper grading and
the original PEC closure.

On CPU and CUDA the identity `Fit` in `Simulation` gives bit-identical
fields, snapshots, traces and DFTs to Yee for PEC and CPML. The previous
tensor PEC closure caused a relative L2 discrepancy of 1.8954e-4 at four
CPML layers and 7.4288e-9 at ten. For the FP64 plane wave in
[the example](../examples/hodge.py), after matching the ends the zero-fit
CPU differences are 2.8241e-15 with PEC, 2.9427e-15 with four CPML layers
and 2.8367e-15 with ten (z span 2.52 µm for ten layers). Across these
three boundaries, CPU and RTX 3060, and both the identity and GENERAL
fits, the largest relative difference was 3.2020e-15. The comparison
multiplies the resident DFT by 1e15 to match fs quadrature. The field is
laterally uniform, so interpolation to the monitor centres is exact.

### Low-level research interface

For a comparison with a pre-existing drive, `sim.schedule()` exposes
the fixed wave, DFT weights and CPML coefficients. Treat them as read-only.
`torchfdtd.hodge.cuda.CudaYee(sim.schedule(), fit.k0, fit.n0)` accepts
these samples, with `cuda.run_edges(cy,kx,ky,kz)` for **inverse** relative
permittivities, `cuda.run(cy,T)` for octants or extruded quadrants, and
`cuda.run_planes` for already packed inputs. These functions check layout,
device and reconstruction restrictions. The caller owns stencil calibration,
passivity, the spectral bound, physical support and normalization. Use the
public simulation for general material admission. The low-level entry points,
including the symmetry hooks under `cuda.adjoint`, are experimental.
The optional `cy.mirror_halo(arrays, axis, kinds)` kernel reflects three
staggered field workspaces on a symmetry-reduced domain. It compiles on
first use. SPLG supplies the D4 geometry, component parities and objective
weights. This hook is independent of the project PMC and symmetric faces.

## Material and transpose

The resident grid registers a single `MaterialADE` bank for the spatial
weights. It owns P, the current and a cached sum of the currents for the
next electric curl. The sum is checked for finiteness and does not add a
second contribution to the diagnostic norm. Captured steps reset those
same storage addresses. Use `fused_ade=True` with the real fused CUDA
kernel to combine the pole update, the filtered drive and current sum.
The fused post-source drive uses the same mirror taps as the current.

The time discretization is part of the input contract. Project poles
store `Q = dt dP/dt` and solve the trapezoidal correction before injecting
the source. Spatial weights store the half-step current J in the Q slot
and advance it with the **injected** E field. Both update P by its
increment first and use the matching transpose. Converting W directly
to a trapezoidal strength would change the very first step. The return
current is subtracted before applying the electric metric. A zero weight
may still have a nonzero derivative.

[The reference fixture](../tests/fixtures/symmetric_ade/README.md) records
the complete output and seven input gradients at symmetric CPML, and
both precisions of a project ADE case before consolidation. Run
`python -m benchmarks.operator_timing --output timing.json` on an idle
CUDA device to measure setup-independent bulk and lens-size field loops.
For pre-tile comparisons use the script at `a7ea58c`. Add
`--without-fused-weights` when testing earlier revisions without the
spatial fusion option. The 234 × 234 × 110 lens-size case uses synthetic S, O and
two oscillator weights, with the extent of a 10 µm diameter, 3.84 µm
stack on a 60 nm grid with 2 µm lateral margins. It measures solver
throughput and does not load a network or evaluate a design objective.

[RTX 3060 spatial-pole measurements](validation/spatial-ade-rtx3060.md)
compare the project and staggered schedules before and after the ADE change.

An octant tensor has shape (B,nz+1,8,6,ny,nx). The six coefficients are
xx, yy, zz, xy, xz, yz of a symmetric inverse tensor. Bits 0, 1 and 2
select the backward x, y and z edge. At each vertex gather three edges
per octant, multiply and scatter with weight 1/8. The square roots of the
accumulated diagonal form S. Pack the remaining products as twelve pairs
(four each for xy, xz, yz, low bit for the first axis). O has shape
(B,nz+1,12,ny,nx). Each pair acts in **both** directions. The classical
constructor averages permittivity and its inverse in the local normal
frame, rescales to smoothed edge diagonals by congruence and caps the
octant eigenvalues. Input z is continued, x and y are periodic. The local
3×3 operations do not assemble the global Maxwell matrix.

For octants, the code checks Sylvester minors after allowing for any
undershoot of K₀ below one and verifies the vacuum cap (1.001 including
tolerance). For raw S,O it uses a sufficient absolute row-sum test on O.
This may reject admissible metrics. Supply the parent tensors when possible.
A `Lorentz(coefficients, weights, m)` object contains positive lossless
(strength, resonance²) pairs in h/c units, three nonnegative staggered W
arrays shared by the poles and six coefficients of M. In each step form
g = CᵀH − MΣJ, then update E, then P′ = P + dJ,
J′ = J + d(strength W M E′ − resonance² P′). The same even M occurs in
both equations. A norm bound includes the pole block. If it is too loose
a 48-step Lanczos screen of the coupled lossless system emits a warning
and rejects estimates ≥ 0.98. This is a numerical screen, **not a proof**
of long-time stability. The general resident path requires the sufficient
bound because the plane screen assumes periodic xy and a PEC slab.
Recheck each new material and band.

Write u = Sg and q = K₀u. With v the incoming cotangent of the metric
output, the reverse pass adds v⊙q + g⊙K₀(Sv) to the scale gradient.
Each pair (i,j) gets vᵢgⱼ + vⱼgᵢ. The cotangent of g is K v. The full
transpose also reverses the filter on magnetic faces, the two different
incidences, CPML recurrences, PEC projection, DFT and every ADE substep.
The pole drive contributes d strength (M E′)⊙J̄′ to W. Autograd then carries
these gradients through square roots, packing and external material code.
The CUDA adjoint supports first derivatives of material inputs only. Re-run
the forward pass for each backward through a recorded or profiled solve. Use
the PyTorch path for differentiable drives or tapers.

### Storage and parallelism

The resident checkpoint and recorded solvers share forward ordering,
descending observations, DFT block regeneration and boundary transport.
Staggered planes use the same time driver with a different record layout
and field transpose. The tensor run owns a single adjoint tape. Run a
fresh forward pass before each backward, even if PyTorch retained the
graph. Legacy point and recorded interfaces preserve multiple seeds.

```python
from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import CUDAOptions

# g, wave and edges from the example above. Choose any of the three operators.
model = DifferentiableSimulation(g, operator="yee", wave=wave.cuda(), engine="cuda")
inputs = tuple(e.detach().cuda().requires_grad_() for e in edges)
schedule = CUDAOptions(reverse="auto", trace="auto", segments=2, strips=2)
field = model(inputs, cuda=schedule)
```

A strip owns at least two y rows. The count must divide ny. `strips=2`
splits one device into two logical strips, each with its own state and
intermediate exchanges. Use the low-level communicator for multiple GPUs.
Graph replay requires one strip, one segment and a device record. A
pending gradient keeps its graph lease until consumption or release.
An overlapping solve uses an independent eager record. CUDA differentiates
materials only. Waveform, taper and calibration gradients are rejected.

The default uses chunk recomputation with a full-domain gradient. Pick
`chunk` to balance snapshots against per-chunk work. No field history at
every time step is required. For an interior design only, pass
`cuda=CUDAOptions(reverse=(a,b), trace="device", segments=1, graph=True)`.
Indices are inclusive. S gradients are reconstructed on a through b.
Use only **a+1 through b** for trainable octants, since an octant touches
the previous z half-edge. Keep all W support strictly inside the interval.
Include the entire dependence of any material preprocessing in this region.
A separate `active=(lo,hi)` restricts pair and pole work and their gradients.
It must include nonzero O and W plus the two-plane M radius for W, and O
must vanish on plane lo, whose octants couple to the z half-edge below it.
Use checkpoints for gradients throughout the domain.

The CUDA plan fixes the forward storage layout before it allocates any
field state. There is no per-step choice of kernels in Python.

| Calculation | Forward layout |
| --- | --- |
| Real fused nonlocal resident project, including spatial weights | Shared tile |
| Staggered FP32 plane with any active CPML row or a nonzero K₀ or N₀ correction | Staged curl |
| Staggered FP32 plane with local K₀ and N₀ and no active CPML rows | Shared tile |
| Staggered FP64 plane | Shared tile |

The staging rule follows the [3060 measurements](validation/tiles-rtx3060.md).
In the FP32 filtered and absorbing plane runs, writing each curl once
avoids repeating the halo calculation in adjacent blocks. The staged
layout reuses **one** workspace of 3P−1 planes per batch element for both
staggerings, where P = nz + 1. This scratch space is excluded from all
snapshots. The tiled layout has no global curl workspace. Both layouts
share the same incidence, CPML recurrence, filter coefficients, pair
couplings, source and DFT updates. The post-source pole update needs the
new electric field and remains a separate operation.

Plane field transposes use one shared tile kernel per half step in both
layouts, except with a filtered pole coupling M, where both run as plane
kernels. The magnetic transpose stores cbar, then applies its curl, CPML and
monitor terms. In the electric transpose the first kernel stores gbar once
per edge, the second adds the pair terms, the third applies the transpose of
M to the pole currents, and the last applies the curl and CPML transposes.
The pair and pole kernels visit the active planes only. A single tile would recompute the metric on
3.5 (FP32) or 6 (FP64) times its own cells. A tile uses
16×6×6 threads in FP32 (up to 48,000 bytes of shared memory) or 8×4×4 in
FP64 (up to 36,864 bytes).
The inner tile holds three components with two halo cells per side.
A scalar scratch tile with four halo cells covers nested stencils.
Once the current has been filtered, its storage holds the three inner
scales. Retaining the scales separately from the curl preserves the
order of multiplication and addition during reverse reconstruction.
For each current component the load barrier also checks the complete
tile, including the four-cell halo. An all-zero component needs no
current filter. The adjoint still evaluates derivatives at zero
weight. A local diagonal update reads only each thread's own curl.
During the backward pass, chunk replay retains the electric driving field for material
gradients. Pole transposes can also require a three-component temporary,
and a filtered coupling M a second one for the stored cbar and gbar.

A domain with exchanged ghost cells needs four per side. With the staged
FP32 layout and a filtered M, `cy.narrow_halo = True` also pauses the step
generators at the stored curls and cotangents (`g`, `c`, `cbar`, `gbar`),
and two ghost cells per side suffice. The caller refills them at each pause.

For P = nz + 1 and e, h active node and half-plane CPML counts, a
forward state holds 6P−3 field planes and 4(e+h) auxiliary planes
per batch element. This includes two banks of compact CPML rows.
A plane has nx × ny real scalars. Coefficients, DFT accumulators,
gradients, poles, snapshots, graphs and allocator reserves are extra.
The resident project adds one bank of its own CPML slabs, including
any stored transverse PMC endpoints.

The curl reaches one plane beyond the radius-two stencil. Save six field
components on three planes per side per step, i.e. 36 B nx ny scalar
entries per step. Reinsert tangential/normal samples at their own time
levels. Never run the absorbing recurrence backward. `trace="cpu"` streams
through two reusable pinned transfer blocks. For the plane schedule
`"auto"` chooses device storage only below 40% of physically free
device memory. Segmentation recomputes each segment from a snapshot and
reduces the temporal extent of the record. Graph replay requires one
device segment. The first call warms up, the next captures, and a pending
gradient keeps its own record. Check reverse drift against checkpoint
gradients in the intended precision, especially on long runs.

`torchfdtd.hodge.strips` exposes experimental single-domain y decomposition.
Each side exchanges four periodic ghost rows at the field and summed
current updates, and at the corresponding transpose operations. Two
or three owned rows require two rounds to reach all four neighbours.
Reconstruction exchanges the retained electric drive when needed.
The tests compare logical strips to a full calculation on one GPU. NCCL multi-device execution
has not been validated here. `profiles.ProfiledCUDA` supports square
transverse profiles, optional Bloch rotations and lateral damping with
a checkpoint adjoint. This research interface currently excludes poles,
profile gradients, graph replay and strip decomposition.

## Reproducing the checks

```sh
python -m pytest -q tests/test_hodge.py
python -m pytest -q tests/test_hodge_cuda.py
python examples/hodge.py
python benchmarks/hodge.py --fp32-widths 64 144 192 256 --output hodge.json
```

The CPU tests check symbol dispersion, finite-interval stencils, flux
divergence, conservation of the staggered invariant, reciprocity, reverse
stepping, directional derivatives and project acceptance. CUDA tests cover
both precisions, checkpoint and reconstructed gradients, graph replay,
segmentation, host records, strips, Bloch profiles and inference.

Use `python -m benchmarks.operator_timing --output timing.json` to
measure the bulk and synthetic lens cases on an idle GPU. The plane
benchmark times preallocated CUDA graph replays. The resident benchmark
uses the result's time loop, which includes sources and monitor updates.
Compare like schedules across revisions. The synthetic lens has the
target grid size and uses deterministic coefficients.

[RTX 3060 results for both layouts](validation/tiles-rtx3060.md)
include the step times, peak allocation, long PEC run and cross-revision
comparison of 104 output and derivative arrays.

### Earlier split-kernel measurements

The [historical RTX 5080 sample](validation/hodge-rtx5080.json) predates
the shared-memory tiles. It used PyTorch 2.11.0, CUDA 12.8, a 96×96×48
grid with six CPML planes per side, three frequencies, random octants,
no poles, 32 preallocated steps per graph replay and seven timed replays.
Times are medians in ns per cell-step. They exclude setup, material
construction and gradient recording.

| Thread block | FP32 | FP64 |
| --- | ---: | ---: |
| 16×8×1 | 0.186 | 0.872 |
| 32×1×8 | 0.155 | 0.912 |
| 32×2×4 | 0.142 | 0.904 |
| 32×4×2 | 0.145 | 0.887 |
| 64×2×2 | 0.169 | 0.909 |

These values describe the previous kernels. The former FP32 FE2
register override and block sweep do not apply to the fused tiles.

A separate 256 MiB device copy measured 799.5 GB/s counting read and write,
and enqueuing an empty CuPy kernel cost 8.75 µs. These calibrations do not
measure solver DRAM traffic. Hardware counters were unavailable. In a separate
16×16×24 undriven PEC test with random positive octants the maximum sampled
field L2 ratio over 60,000 steps was 1.1401 in FP32 and 1.1377 in FP64.
This Euclidean norm is not the conserved staggered energy.
