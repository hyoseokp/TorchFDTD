# Nonlocal Hodge time stepping (experimental, Python)

## Design and scope

[Park & Park, arXiv:2612.15160v2](https://arxiv.org/pdf/2612.15160v2),
Methods and Supplementary Notes 1–5, define the update. Source baselines were
TorchFDTD b0a6ae3 (also checked against release/1.6.0 at 799daab) and
[SPLG-FDTD 6a75cfc](https://github.com/hyoseokp/SPLG-FDTD/tree/6a75cfc/code).
The integration boundary is the material operator. No model, weights, training
framework or SPLG import lives in TorchFDTD. The existing project schema and
Simulation remain the standard Yee path. A separate experimental simulation
class keeps the extra endpoint, time convention and differentiable results
explicit. The default solver compiles no extra kernels and allocates no stencil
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
Accuracy outside the fit is independent of CFL stability.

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
