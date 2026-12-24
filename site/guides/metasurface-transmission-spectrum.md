---
title: "Transmission spectrum of a periodic metasurface in Python: FDTD or RCWA?"
description: Compute broadband transmission and reflection of a periodic nanostructure on a GPU or CPU with open-source FDTD, check energy conservation, and know when RCWA is the better tool.
updated: 2026-12-24
image: assets/guide-metasurface.png
---
For a periodic structure under a plane wave both methods give the same answer, and the better choice depends on the structure:

| Your case | Better start |
|---|---|
| A few layers with vertical walls, moderate index contrast, one angle, few wavelengths | RCWA, for example [TORCWA](https://github.com/kch3782/torcwa) |
| Metals or high contrast where the number of Fourier orders does not converge | FDTD |
| A broad spectrum | FDTD, one pulse covers the band |
| Curved or slanted shapes, many layers | FDTD |
| Oblique incidence at a fixed angle over a broad band | RCWA; in FDTD a Bloch phase fixes the in-plane wavevector, so the angle changes with wavelength |
| Very sharp resonances | RCWA, FDTD needs a long run |
| Finite devices, such as a whole lens | FDTD |

## Transmission and reflection of a silicon disc array

One unit cell with periodic sides, a pulse from below and two monitor planes. A second run without the disc gives the incident power.

```python
import numpy as np
from torchfdtd import (Boundaries, BoundaryFace, FieldMonitor, Material, Project, Region, Simulation, Source,
                       SpectrumSettings, Structure, normalize_flux)

period, height = 0.6, 0.4                                # silicon discs in silica, um
spectrum = SpectrumSettings(sampling="wavelength", wavelength_start=1.28, wavelength_stop=1.6,
                            frequency_points=65, apodization="none")
periodic = BoundaryFace(kind="periodic")
plane = lambda name, z: FieldMonitor(id=name, normal="z", center=(0, 0, z), size=(period, period, 0), spectrum=spectrum)

cell = Project(
    name="silicon metasurface",
    region=Region(dimension="3d", size=(period, period, 4), mesh=0.025, pml_cells=24, steps=24000,
                  background_index=1.444,
                  boundaries=Boundaries(x_min=periodic, x_max=periodic, y_min=periodic, y_max=periodic)),
    materials=[Material(name="Si", index=3.48)],
    structures=[Structure(name="disc", kind="circle", radius=0.2, center=(0, 0, 0), size=(0.4, 0.4, height), material="Si")],
    sources=[Source(kind="plane", normal="z", center=(0, 0, -1.1), size=(period, period, 0), component="Ex",
                    wavelength=1.45, pulse_cycles=2)],
    monitors=[plane("reflection", -0.8), plane("transmission", 0.8)])
empty = cell.model_copy(deep=True)
empty.structures = []

sample, reference = Simulation(cell).run(), Simulation(empty).run()
ratio = lambda name, **options: normalize_flux(sample.field_monitor(name), reference.field_monitor(name), **options)
T = ratio("transmission")
R = -ratio("reflection", subtract_incident=True)["ratio"]
wavelength = 299792458 / T["frequency_hz"] * 1e6
for i in range(0, 65, 8):
    print(f"{wavelength[i]:.3f} um  T {T['ratio'][i]:.3f}  R {R[i]:.3f}  T+R {T['ratio'][i] + R[i]:.3f}")
```

```text
1.280 um  T 0.254  R 0.747  T+R 1.001
1.320 um  T 0.134  R 0.865  T+R 0.999
1.360 um  T 0.017  R 0.983  T+R 1.000
1.400 um  T 0.018  R 0.982  T+R 1.000
1.440 um  T 0.139  R 0.861  T+R 1.000
1.480 um  T 0.310  R 0.688  T+R 0.998
1.520 um  T 0.482  R 0.520  T+R 1.002
1.560 um  T 0.620  R 0.379  T+R 0.999
1.600 um  T 0.731  R 0.268  T+R 0.999
```

![Transmission and reflection of the silicon disc array from 1.28 to 1.6 µm](assets/guide-metasurface.png)

The whole band comes from one pulse. The script runs on a CPU in several minutes, and on an NVIDIA GPU without changes once CUDA PyTorch and `torchfdtd[cuda-kernels]` are installed.

## Three checks before you trust the spectrum

1. **T + R = 1.** The materials here have no loss, so any difference is numerical error, most often a run that stopped before a resonance had decayed. In the figure the sum stays within 0.5% of 1 except at 1.50 µm, where it misses by 2%: a narrow resonance there is still ringing when the run ends. Raise `steps` until such a feature stops changing, and sample it more finely.
2. **Mesh.** Halve `mesh` and compare the wavelength of the resonances. A resonance shifts long before the off-resonant transmission does.
3. **Distance.** Monitors that are too close to the structure see its near field, and an absorber too close to it takes power out of the resonance.

## Many geometries

To sweep radius or period, build a list of projects and run them as a [batch](docs/PYTHON_BATCH.md). Structures on the same grid can share one kernel launch as a [tensor batch](docs/TENSOR_BATCH.md).

## Diffraction orders

With a period larger than the wavelength, total transmission is not enough. `diffraction_efficiency` splits the power into orders. In a [metagrating comparison](examples/meep_comparison/metagrating) TorchFDTD, Meep and the RCWA code TORCWA were run on the same grating, and the order efficiencies of TorchFDTD and Meep agree within 2.0e-04.

Next: let the optimizer choose the structure, alone as in the [metalens guide](metalens-inverse-design-gpu.md) or [together with a neural network](neural-network-metasurface-pytorch.md).
