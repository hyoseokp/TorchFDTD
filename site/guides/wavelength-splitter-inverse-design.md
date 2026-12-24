---
title: Inverse design of a wavelength splitter with PyTorch and FDTD
description: Topology optimization of a photonic wavelength demultiplexer in Python. The FDTD adjoint is a PyTorch backward pass, and the example runs on a CPU in about half an hour.
updated: 2026-12-24
image: assets/adjoint-inverse-design.png
---
The device has one input waveguide, a 3 × 3 µm design region and two output waveguides. The optimizer finds a two-material pattern that sends 1.31 µm light to the upper guide and 1.55 µm light to the lower one.

![Initial and optimized wavelength splitter, field maps at 1.31 and 1.55 µm and the transmission during the optimization](assets/adjoint-inverse-design.png)

After 60 updates the thresholded design sends **97.5%** of the 1.31 µm light up and **93.2%** of the 1.55 µm light down, relative to a straight guide. The wrong guide receives 1.0% and 0.2%. The run took 35 minutes on eight threads of a desktop CPU.

## Run it

```sh
pip install torchfdtd matplotlib
git clone https://github.com/hyoseokp/TorchFDTD
cd TorchFDTD/examples/adjoint_inverse_design
python optimize.py --iterations 60 --check-gradient --output results/wavelength-splitter
```

The script writes the design, the field maps and a project that opens in the browser workbench (`torchfdtd serve`).

## How the optimization works

Every update is ordinary PyTorch:

```text
optimizer.zero_grad(set_to_none=True)
epsilon, density = material(theta, project, beta, background)
t = transmissions(model, epsilon, project, incident)    # [port, wavelength]
loss = -objective(t)
loss.backward()                                         # adjoint FDTD run
optimizer.step()
```

- **Parameters.** 5,625 numbers, one per 40 nm cell of the design region. A sigmoid keeps them between 0 and 1.
- **Filter and projection.** A 60 nm Gaussian filter removes single-pixel features. A tanh projection becomes steeper during the run and pushes every cell towards one of the two materials.
- **Simulation.** `DifferentiableSimulation(project, observation="plane")` returns the fields on the output planes at both wavelengths from one run.
- **Gradient.** `loss.backward()` runs the discrete adjoint of the time stepping, so all 5,625 derivatives cost one more simulation, whatever their number. `--check-gradient` compares one of them with a finite difference; the recorded run agreed to 1.1e-9.

## Adapt it to your device

1. Change the guides, wavelengths and monitors in `make_project`.
2. Change `objective`. Any differentiable function of the transmissions works, such as the worst case over a band.
3. Keep the final test: threshold the design and simulate it again. The grey design during the optimization usually performs better than the device you can make.

This tutorial is two-dimensional and its mesh is coarse. For a device to fabricate, continue in 3D on a GPU, add a minimum feature size ([design parameterization](docs/DESIGN_PARAMETERIZATION.md)) and repeat the final design on a finer mesh. For S-parameters of the result see [S-parameters from GDS](silicon-photonics-s-parameters-gds.md).
