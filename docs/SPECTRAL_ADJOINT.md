# Spectral adjoint: gradients on the kernels of several steps

`DifferentiableSimulation(..., gradient="spectral")` computes the derivative of a loss of frequency planes with respect to
the permittivity from two ordinary simulations. Both advance up to four time steps per CUDA launch
([CUDA_MULTISTEP.md](CUDA_MULTISTEP.md)), which the recorded and the checkpointed adjoint do not. The feature is experimental
and opt-in: the default gradient is unchanged.

```python
from torchfdtd import DifferentiableSimulation, SpectralAdjointOptions

# epsilon is differentiated in the cells 40 to 74 along z, over all of x and y
options = SpectralAdjointOptions(design_cells=(None, None, (40, 75)))
model = DifferentiableSimulation(project, options)
plane = model(epsilon, frequency_hz)["monitor-id"]       # DifferentiablePlaneResult, as with the other gradients
loss = plane.fields.abs().square().sum()
loss.backward()
print(plane.report["forward_residual"], plane.report["last_backward"]["residual"])
```

## Which gradient to choose

| | `checkpoint`, `reverse` | `spectral` |
|---|---|---|
| Derivative of | the sums over the steps that ran | the steady state that these sums approach as the fields decay |
| Error | rounding | grows with the field that is left in the design cells at the end |
| Fields left at the end of the run | no restriction | have to be small |
| GPU memory | depends on the trace or the checkpoints | grows with design cells × frequencies |
| Observations | points and planes | planes |

Use `spectral` for optimizations with short pulses, a design region that is a small part of the grid, and few frequencies.
Use the others for resonators, for structures with modes at a cutoff inside the band of the pulse, and to check a result.

## Accuracy

The spectral solver uses IEEE FP32 for CUDA matrix products and a fixed summation order for
cells shared by several monitor points. Overlapping solver calls keep each PyTorch setting
until the last call using it finishes. These settings are process-wide. Other PyTorch work
in the same process can observe the temporary settings while a call is running.

The forward run records the transforms of E in the design cells. The backward run drives the cells of the planes with pulses
whose spectra at the requested frequencies are the derivatives of the loss, and the gradient is the product of both transforms.
For decayed fields sampled at every step, reciprocity of the discrete Yee update with its CPML gives the discrete derivative.

Sampling the design cells every `d` steps can fold other frequencies into the gradient even when both fields have decayed.
The output planes always sample every step. The automatic stride for the forward run uses the source spectrum down to
1e-5 of its weakest requested amplitude. If the structure amplifies a weak frequency, check the gradient with `sample_every=1`.

The backward pulse can have a much wider spectrum than the forward source. For a requested transform `B` at frequency
`f`, the solver sets the contribution from each of the `d` groups of steps with the same remainder modulo `d` to `B/d`.
At `f + j/(d*dt)` the contributions have equally spaced phases and sum to zero for `j = 1, ..., d-1`. This cancels the
aliases of the drive. The solver shortens the automatic stride if a group cannot resolve the requested frequencies.
The two strides are in `report["sample_every"]` and `report["last_backward"]["sample_every"]`.

In the tests with decayed fields the gradient agrees with the checkpointed adjoint to better than 0.2%, and in FP64 with finite
differences to 0.2%. Runs that end earlier have a larger error. On a periodic metalens tile of 20 nm cells with nine wavelengths from 420
to 670 nm the gradient differs by 3 to 6% (L2 norm) from that of the truncated sums after 1200 steps, at whose end 11 to 16% of the peak
field is left, and by 0.5 to 1% after 9600 steps.

`report["forward_residual"]` and `report["last_backward"]["residual"]` give the largest field in the design cells in the last
samples over its peak. Above 20% a warning is issued. More steps reduce the error, `adjoint_steps` sets those of the backward run.

## Options

- `design_cells`: for x, y and z the first cell and the end (exclusive) of the differentiated box, or `None` for the whole
  axis. The box holds no source and no CPML cell. **Outside of it the gradient is zero, whatever the derivative is.**
- `adjoint_steps`: steps of the backward run, by default those of the project, rounded up to a multiple of the sampling stride.
- `source_steps`: length of the pulses of the backward run, at most its steps. By default the shortest that separates the frequencies well.
  Frequencies that are too close to each other for the length of the run are refused.
- `sample_every` sets one stride for both runs. The automatic choice takes at most 16 steps between samples.
  An explicit stride must fit the forward run and keep all frequencies below `1/(2*sample_every*dt)`.
  The solver warns if the forward drive could still alias and refuses a stride that the backward pulse cannot resolve.
- `gpu_budget_bytes`: limit of the estimated memory, besides 80% of the free GPU memory. `report["gpu_reservation_bytes"]`
  holds the estimate, with several devices that of the largest slab.
- `devices`: number of CUDA devices, or their indices, that share both runs ([MULTI_GPU.md](MULTI_GPU.md)). The spectra are divided among them.

The spectra of the design cells take 24 bytes × cells × frequencies in FP32 and twice that in FP64.
The backward pass reuses these spectra and counts them once against the total budget. Calls under
`torch.no_grad()` or with a fixed permittivity skip the design samples and spectra.

## Supported runs

CUDA with CuPy, 3D, a uniform mesh, `material_sampling="yee"`, FP32 and FP64, periodic, PEC and CPML faces, a scalar or diagonal
real permittivity, soft and one-way sources outside the design box, and frequency planes of any normal with E and H.
`DifferentiableSimulation` raises an error that names what it does not support, such as the CPU, 2D grids, graded meshes, PMC,
symmetric and Bloch faces, dispersive and tensor materials, point observations and second derivatives. `fixed_epsilon` does
not apply: pass the whole permittivity and choose the design box.

## Speed

These timings and errors are from the original 1.11.0 sampling rule. Choosing a shorter stride can increase the time and change the error.

One gradient of a periodic metalens tile on a GH200, FP32, nine wavelengths, forward and backward together. Both take a time
proportional to the steps, and the memory of the spectral adjoint does not depend on them.

| Cells | Steps | Reference | Spectral adjoint | Field left | Cosine | L2 difference |
|---|---:|---:|---:|---:|---:|---:|
| 730 × 730 × 125 | 1200 | 7.8 s, 16.9 GiB | 2.2 s, 12.3 GiB | 11% | 0.9994 | 3.6% |
| 730 × 730 × 125 | 2400 | 15.5 s, 26.4 GiB | 3.9 s, 12.3 GiB | 3.8% | 0.9997 | 2.6% |
| 730 × 730 × 125 | 4800 | 54 s, 7.9 GiB, host trace | 7.4 s, 12.3 GiB | 1.8% | 0.9999 | 1.7% |
| 580 × 580 × 125 | 9600 | 61 s, 5.1 GiB, host trace | 9.2 s, 7.7 GiB | 0.4% | 0.99999 | 0.5% |
| 1130 × 1130 × 125 | 1200 | 33 s, 18.4 GiB, host trace | 6.4 s, 29.4 GiB | 13% | 0.9984 | 5.7% |
| 1130 × 1130 × 125 | 4800 | 346 s, 40.2 GiB, checkpointed | 17.8 s, 29.4 GiB | 1.9% | 0.9996 | 2.8% |
| 1130 × 1130 × 125 | 9600 | 752 s, 40.2 GiB, checkpointed | 37.6 s, 29.4 GiB | 0.4% | 0.99995 | 1.0% |

The reference is the recorded adjoint. Its trace grows with the steps: rows with "host trace" kept it in host memory, which is
slower. For the longest runs of the large tile the trace fitted neither, and the reference is the adjoint with six checkpoints.
Only the first two rows compare with the recorded adjoint at its full speed. The field left is that of the forward run.

The loss is that of a lens. The recorded adjoint is `ReversibleCPMLOptions` with split updates, the faster of its settings here.
Times are of one gradient or medians of two, after a first one that compiles the kernels, except for the checkpointed ones. Memory is the peak of the PyTorch allocator with
the tensors of the caller. The GPU ran jobs of other users at the same time, so the times scatter.

```sh
python -m benchmarks.spectral_adjoint --core 11 --modes split all spectral --output spectral.json
```

`--core 8` and `--core 19` give the other tiles, `--steps` the length and `--trace cpu` the trace in host memory. The tests are in `tests/test_spectral_adjoint.py`.
