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

The forward run records the transforms of E in the design cells. The backward run drives the cells of the planes with pulses
whose spectra at the requested frequencies are the derivatives of the loss, and the gradient is the product of both transforms.
The discrete Yee update with its CPML is reciprocal, so this product is the exact discrete derivative once the fields of both
runs have decayed.

In the tests with decayed fields the gradient agrees with the checkpointed adjoint to better than 0.2%, and in FP64 with finite
differences to 0.2%. Runs that end earlier have a larger error. On a periodic metalens tile of 20 nm cells with nine wavelengths from 420
to 670 nm and 1200 steps, at whose end 11 to 16% of the peak field is left, the gradient differs by 3 to 6% (L2 norm) from that of the
truncated sums, with a cosine of 0.9998 or more.

`report["forward_residual"]` and `report["last_backward"]["residual"]` give the largest field in the design cells in the last
samples over its peak. Above 20% a warning is issued. More steps reduce the error, `adjoint_steps` sets those of the backward run.

## Options

- `design_cells`: for x, y and z the first cell and the end (exclusive) of the differentiated box, or `None` for the whole
  axis. The box holds no source and no CPML cell. **Outside of it the gradient is zero, whatever the derivative is.**
- `adjoint_steps`: steps of the backward run, by default those of the project.
- `source_steps`: length of the pulses of the backward run. By default the shortest that separates the frequencies well.
  Frequencies that are too close to each other for the length of the run are refused.
- `sample_every`: steps between two samples of the design cells. By default chosen from the spectrum of the sources, at most 16.
- `gpu_budget_bytes`: limit of the estimated memory, besides 80% of the free GPU memory. `report["gpu_reservation_bytes"]`
  holds the estimate.

The spectra of the design cells take 24 bytes × cells × frequencies in FP32 and twice that in FP64.

## Supported runs

CUDA with CuPy, 3D, a uniform mesh, `material_sampling="yee"`, FP32 and FP64, periodic, PEC and CPML faces, a scalar or diagonal
real permittivity, soft and one-way sources outside the design box, and frequency planes of any normal with E and H.
`DifferentiableSimulation` raises an error that names what it does not support, such as the CPU, 2D grids, graded meshes, PMC,
symmetric and Bloch faces, dispersive and tensor materials, point observations and second derivatives. `fixed_epsilon` does
not apply: pass the whole permittivity and choose the design box.

## Speed

One gradient of a periodic metalens tile on a GH200, FP32, 1200 steps, nine wavelengths, forward and backward together:

| Cells | Recorded adjoint | Spectral adjoint | Ratio | Cosine | L2 difference |
|---|---:|---:|---:|---:|---:|
| 730 × 730 × 125 | 9.9 s, 16.9 GiB | 2.9 s, 12.3 GiB | 3.4 | 0.9999 | 3.6% |
| 1130 × 1130 × 125 | 40.3 s, 18.4 GiB (trace in host memory) | 6.2 s, 29.4 GiB | 6.5 | 0.9998 | 5.7% |

The two ratios are not comparable: the second recorded run kept its trace in host memory, because its trace did not fit the
memory limit of the shared GPU. With the trace in host memory the recorded adjoint of the smaller tile took 14.4 s and 7.9 GiB.

The loss is that of a lens. The recorded adjoint is `ReversibleCPMLOptions` with split updates, the faster of its settings here.
Times are medians of two or three gradients after a first one, which compiles the kernels. Memory is the peak of the PyTorch allocator with
the tensors of the caller. The GPU ran jobs of other users at the same time, so the times scatter.

```sh
python -m benchmarks.spectral_adjoint --core 11 --modes split all spectral --output spectral.json
```

`--core 19 --trace cpu` gives the second row. The tests are in `tests/test_spectral_adjoint.py`.
