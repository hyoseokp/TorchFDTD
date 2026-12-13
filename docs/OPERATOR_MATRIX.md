# FP64 operator and derivative support

Use [`DifferentiableSimulation`](design/1.8-simulation-api.md) for every
row below. The capability query
`torchfdtd.capabilities.fp64_adjoint_solver(operator, dispersion, execution,
gradient, device)` returns this entry or raises a specific `ValueError`
before allocation. Supply the matching options at construction and the
actual tensors at evaluation. The entry also validates the geometry,
sources, monitors and storage. A
forward-only calculation or an existing FP32 adjoint may support additional
combinations.

| Operator | Dispersion | Execution | Checkpoint | Reverse | Graph |
| --- | --- | --- | --- | --- | --- |
| Yee | None | Resident | CPU, CUDA | CUDA planes | CUDA planes |
| Yee | Project ADE | Resident | CPU, CUDA | FP32 only | Forward only |
| Yee | None or project ADE | Streamed | CPU, CUDA | Error | Error |
| Yee | None | Tiled | CPU, CUDA | Error | Error |
| Corrected | None | Resident | CPU, CUDA | CUDA | CUDA |
| Hodge | None or spatial Lorentz | Resident | CPU, CUDA | CUDA | CUDA |

All omitted rows raise an error. In particular, spatial weights require
`hodge`, nonlocal derivatives require resident execution, and the restricted
[filtered project ADE forward](validation/filtered-ade.md) has no nonlocal
project ADE derivative. The nonlocal derivatives observe a raw staggered
plane as described in [HODGE.md](HODGE.md).

## Checks

[One parametrized test](../tests/test_operator_matrix.py) covers all
3 × 3 × 3 × 3 combinations for each device. On CPU, 8 cells compute
derivatives and 73 verify a specific refusal. The CUDA set has 16 numerical
cells and 65 refusals. Unsupported cells test both the query and the
public input path. For a combination with several conflicts, the entry
can reject the requested schedule before receiving a pole tensor.
Each numerical case checks a forward reference, a
nonzero central finite difference with relative error at most 1e-7 and,
on CUDA, the CPU output and gradient. Graph cases warm up, capture and
replay. The JUnit properties record the refusal or largest relative error.

* Yee checkpoint point cases compare the native project output and full-time Torch
  autograd. The streamed input lives on the host. Tiled output is checked
  against native monitoring on the same two overlapping tiles because
  tiling changes the optical boundary problem.
* The plane cases for all three operators compare raw adjoint observations to a separate xyz
  resident run. Transverse uniformity removes interpolation error. The
  conversion from seconds to fs is explicit. Permittivity, reciprocal
  edge pairs and pole weights are perturbed independently in the recorded
  interior. CUDA cells with learned weights also compare the fused
  project ADE against the same FP64 reference.
* [The filtered ADE check](../tests/test_filtered_ade_reference.py) uses a
  dense implicit reference, a lossless 8,192-step run and an unstable
  inclusion that the solver must reject.

Run `python scripts/run_suite.py cpu-pr tests/test_operator_matrix.py tests/test_filtered_ade_reference.py`
for the CPU gate. Both files are included in `release-full`. To exercise just
these cases on a CUDA machine, replace `cpu-pr` with `release-full`.
