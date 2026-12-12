# Nonlocal Hodge time stepping (experimental, Python)

## Design and scope

[Park & Park, arXiv:2612.15160v2](https://arxiv.org/pdf/2612.15160v2),
Methods and Supplementary Notes 1–5, define the update. Source baselines were
TorchFDTD b0a6ae3 (also checked against release/1.6.0 at 3c2251e) and
[SPLG-FDTD 6a75cfc](https://github.com/hyoseokp/SPLG-FDTD/tree/6a75cfc/code).
The integration boundary is the material operator. No model, weights, training
framework or SPLG import lives in TorchFDTD. Choose the update on
`Simulation(project, operator=...)`. Omitting the keyword selects Yee.
The project JSON is unchanged. The default solver compiles no extra kernels and allocates no stencil
buffers. The research repository retains a frozen comparison path.

| Area | Existing TorchFDTD | SPLG and the integrated path |
| --- | --- | --- |
| Staggering, memory | Reduced E on edges and H on faces, xyz-component arrays, general meshes and endpoint variants | Same incidence, separate contiguous B,z,y,x tensors, Ex/Ey/Hz have nz+1 planes and Ez/Hx/Hy have nz. Retain both conducting endpoints and x-fast coalescing. |
| Curl and CUDA | Grid-specialized fused half steps, per-face CPML, one-cell halo | Materialize each curl once. A second kernel reads 25 neighbours of the curl, forming scaled products in registers. Recomputing 25 curls inside a fused Yee half step would duplicate differences and CPML writes. |
| Metrics, subpixel | Scalar/component inverse epsilon, local interface/tensor paths | Independent electric and magnetic filters. Eight anisotropic node tensors reduce to three edge scales and twelve reciprocal pairs, never a global matrix. |
| Dispersion | Project ADEs including lossy materials and fused ADE work on 1.6 | Explicit lossless staggered Lorentz oscillators. Apply the same M to the drive and returned current. Ordinary project pole coefficients are not interchangeable. |
| Injection, observations | Project terms, TFSF, ports, traces and frequency planes | Soft tangential electric sheet, exit-plane complex DFT after injection, positive exponential, dt in fs. No interpolation of Ex and Ey to cell centres. |
| Reverse mode | Recorded CPML interface and Yee transpose, streamed options | Transpose through both factors of S and every paired edge. Replay chunks or record three planes per side for a design confined to the lossless interior. |
| Memory and parallelism | Resident, tiled or streamed, step graphs, experimental one-row slabs | Device tensors, optional segmented or pinned records and static replay. Two y ghosts suffice **only** with exchanges after intermediate curls and other neighbour reads. |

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
the lower z conductor. Arrays use (batch,z,y,x). The source is an additive
electric field sample at each time step. An optional real taper multiplies
the quadrature weights. The output is a complex (batch,frequency,2,ny,nx)
tensor in input wavelength order, containing staggered Ex and Ey, without
normalization or an impedance conversion. For transmission divide by the
corresponding incident-only calculation. The sign is exp(+iωt), starting at
t = dt. Use `engine="cuda"` with FP32 or FP64 CUDA tensors and CuPy for the
fused path. `engine="torch"` works on CPU and CUDA. Engine selection is explicit.

[examples/hodge.py](../examples/hodge.py) runs
`Simulation(project, operator="corrected").run()`. In this initial entry
integration, nonlocal updates use the same raw field tensor as above.
`DifferentiableSimulation(project, operator="hodge")` binds the same samples
for repeated evaluations. The adapter validates a copy and reuses the
project rasterizer, source samples, z CPML tables and monitor schedule.
A whole external metric requires
an empty vacuum project. This adapter supports only resident, uniform cubic
3D grids with fixed time, periodic xy, matching z PEC or equally thick z CPML
(κ = 1), staircase dielectrics, one full soft Ex/Ey plane, and one full
node-aligned xy DFT plane recording both electric components at every
sample. Explicitly set the Courant factor to `0.42 * sqrt(3)` for GENERAL.
Set `cuda_kernel="fused"` with CUDA to request CuPy. The project adapter
does not implement TFSF, finite apertures, mode launches, lossy ADEs,
anisotropic project materials, flux, time traces, nonuniform meshes,
automatic run termination, streaming, or arbitrary Bloch/PML faces.
Unsupported options raise errors. Both paths take z CPML coefficients from
the shared boundary module. `BoundaryDescription.endpoint_cpml` places the
project's own derivative coefficients on the two staggerings. The tensor
interface defaults to the same grading as a default project PML face
(`BoundaryDescription.uniform_cpml`). `HodgeGrid(..., pml_profile="symmetric")`
selects the paper's profile (`BoundaryDescription.symmetric_cpml`, sampled at
integer and half nodes) to reproduce published results. At normal incidence
(0.45–0.75 µm, 0.06 µm cells) the default reflected 1.2–2.4 times less than
the paper's profile with 4 to 16 layers.
### Zero-coefficient control

On CPU and CUDA the identity `Fit` in `Simulation` gives bit-identical
fields, snapshots, traces and DFTs to Yee for PEC and CPML. The raw tensor
schedule still has an extra z node and closes the outer CPML edge with PEC.
The project curl instead omits the outgoing difference at the last half
cell. The CPML recurrence coefficients agree. For the FP64 plane wave in
[the example](../examples/hodge.py), the relative L2 differences between
the zero-fit tensor DFT and the Yee DFT were 2.8241e-15 with z PEC,
1.8954e-4 with four CPML layers and 7.4288e-9 with ten (z span 2.52 µm
for ten layers). The comparison multiplies the monitor result by 1e15
to match fs quadrature. In this laterally uniform case interpolation from
the staggered edges to the monitor centres does not change the field.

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
weights. This does not add a project symmetry mode.

## Material and transpose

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
of long-time stability. Recheck each new material and band.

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

For P = nz + 1 and e, h active node and half-plane CPML counts, CUDA
stores 2(e+h) auxiliary planes per batch element per state. Before
packing, these took 4P−2 planes. A single allocation of 3P−1 planes
holds the two curls at different points in the step. Chunk replay uses
a separate copy for retained curls. For the 96×96×48 experiment below
the live fields, absorbers and curl workspace take 16.91 MiB in FP32
(27.28 MiB with both curls and dense CPML). This excludes coefficients,
DFT accumulators, gradients, poles, graphs and allocator reserves.
Only the boundary planes launch the CPML-specific transpose.

The curl reaches one plane beyond the radius-two stencil. Save six field
components on three planes per side per step, i.e. 36 B nx ny scalar
entries per step. Reinsert tangential/normal samples at their own time
levels. Never run the absorbing recurrence backward. `trace="cpu"` streams
through two pinned transfer blocks, `"auto"` chooses device or host based
on free memory. Segmentation recomputes each segment from a snapshot and
reduces the temporal extent of the record. Graph replay requires one
device segment. The first call warms up, the next captures, and a pending
gradient keeps its own record. Check reverse drift against checkpoint
gradients in the intended precision, especially on long runs.

`torchfdtd.hodge.strips` exposes experimental single-domain y decomposition.
Two periodic ghost rows must be exchanged after each neighbour-dependent
intermediate, including curls and summed pole currents and their transposes.
A single exchange per time step is insufficient. The tests compare two
logical strips to a full calculation on one GPU. NCCL multi-device execution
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

The [RTX 5080 sample](validation/hodge-rtx5080.json) uses PyTorch 2.11.0,
CUDA 12.8, a 96×96×48 grid with six CPML planes per side, three frequencies,
random octants, no poles, 32 preallocated steps per graph replay and seven
timed replays. Times are medians in ns per cell-step. They exclude setup,
material construction and gradient recording.

| Thread block | FP32 | FP64 |
| --- | ---: | ---: |
| 16×8×1 | 0.186 | 0.872 |
| 32×1×8 | 0.155 | 0.912 |
| 32×2×4 | 0.142 | 0.904 |
| 32×4×2 | 0.145 | 0.887 |
| 64×2×2 | 0.169 | 0.909 |

The default block remains 32×2×4. A second experiment at this block
interleaved FE2 register caps at fixed shape. The FP32 medians with 48
registers versus uncapped, in ns per cell-step, were 0.187/0.163 at
width 64, 0.166/0.178 at 96, 0.329/0.299 at 144, 0.243/0.233 at 192 and
0.274/0.265 at 256. The two 96-wide measurements show the variability
of short runs on a desktop GPU. On this card FE2 uses 80 registers and
zero local bytes uncapped, versus 104 local bytes at 48 registers. Only
the RTX 5080 uses this FP32 override. FP64 uses 86 registers and zero
local bytes. The kernels use contiguous warps and L1/L2 cache reuse.
No explicit shared-memory tile was benchmarked.

A separate 256 MiB device copy measured 799.5 GB/s counting read and write,
and enqueuing an empty CuPy kernel cost 8.75 µs. These calibrations do not
measure solver DRAM traffic. Hardware counters were unavailable. In a separate
16×16×24 undriven PEC test with random positive octants the maximum sampled
field L2 ratio over 60,000 steps was 1.1401 in FP32 and 1.1377 in FP64.
This Euclidean norm is not the conserved staggered energy.
