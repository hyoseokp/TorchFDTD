---
title: Train a metasurface and a neural network together in PyTorch
description: End-to-end optimization of optics and a decoder network. A differentiable FDTD simulation becomes a layer of the PyTorch model, with a runnable spectrometer example.
updated: 2026-12-24
image: assets/guide-network.png
---
In a camera, spectrometer or colour router with a neural network behind it, the best optics depends on what the network can undo. Training both together needs the gradient of the loss with respect to the structure. With a differentiable FDTD solver this is one `loss.backward()`.

## The idea in a few lines

```text
response = camera(ridges)                         # FDTD: power per wavelength and detector pixel
signal   = spectra @ response + noise             # what the detector sees
loss     = (decoder(signal) - spectra).square().mean()
loss.backward()                                   # through the network, the noise model and Maxwell's equations
```

`ridges` holds the widths and positions of the metasurface as `torch.nn.Parameter`s, next to the weights of the decoder.

The cost is lower than it looks. The detector signal is linear in the spectrum, so one simulation gives the response for all wavelengths, and thousands of training spectra are a matrix product. Each update of the optics takes one forward and one adjoint simulation, whatever the batch size.

## A complete example

[examples/metasurface_with_network.py](examples/metasurface_with_network.py) designs a small spectrometer. Six ridges of index 2 per 2.4 µm period, 0.6 µm high, spread light of six wavelengths from 450 to 650 nm over eight detector pixels, and a network with one hidden layer recovers the six intensities from noisy signals.

```sh
pip install torchfdtd
git clone https://github.com/hyoseokp/TorchFDTD && cd TorchFDTD
python examples/metasurface_with_network.py   # add --device cuda with torchfdtd[cuda-kernels]
```

It first trains the network alone behind a random layer of ridges, then both together from that start:

| | RMS error of the spectrum |
|---|---|
| Network only, start layer | 0.146 |
| Network and metasurface, 24 updates | **0.084** |
| The same layer on half the mesh, decoder trained again | 0.093 |

![Error of the recovered spectrum during joint training, and the pixel response of the final metasurface](assets/guide-network.png)

The intensities lie between 0 and 1, so guessing the mean would give 0.29. Twelve other random layers gave 0.10 to 0.17 with the best linear decoder, so the optimized layer is better than all of them. The run took about four minutes on four CPU threads. The 25 nm mesh is coarse for 450 nm light in index 2, which is why the error changes on the finer one; use the finer mesh for a design you want to build.

## Turn your structure into a PyTorch layer

`DifferentiableSimulation` maps a permittivity tensor to the fields on the monitor planes. Everything before and after it is your own PyTorch code:

```python
import torch
from torchfdtd import AdjointOptions, DifferentiableSimulation, FieldMonitor, Project, Region, Source

project = Project(
    region=Region(dimension="2d", size=(3, 3, 0.05), mesh=0.05, pml_cells=10, steps=400, backend="cpu"),
    sources=[Source(kind="plane", normal="y", center=(0, -0.8, 0), size=(1.8, 0, 0.05), component="Ez", wavelength=1.0)],
    monitors=[FieldMonitor(id="detector", normal="y", center=(0, 0.8, 0), size=(1.8, 0, 0.05), inherit_apodization=False)])
simulation = DifferentiableSimulation(project, AdjointOptions(checkpoints=16), observation="plane")

epsilon = torch.full(project.region.shape, 1.5, requires_grad=True)
plane = simulation(epsilon, [299792458 / 1.0e-6])["detector"]
power = plane.poynting() * plane.weights            # [frequency, point]
power.sum().backward()
print(epsilon.grad.shape)
```

## Practical advice

- **Pretrain or over-train the network.** Its updates cost almost nothing next to a simulation. The example takes 100 network updates for each update of the optics.
- **Train with the noise you expect.** Without noise in the loss the optimizer finds responses that only a noiseless detector could invert.
- **Compare with the network alone,** and with more than one unoptimized layer, because random layers differ a lot.
- **Prefer edges to pixels when the shape allows it.** The parameters here are ridge edges, and a cell that an edge crosses takes its filled fraction. The layer is always one that can be made. We first optimized a grey density of 50 nm pixels: it reached a low error while grey and lost the whole gain when it was made binary.
- **3D colour routers** use the same calls with a 3D region and x- and y-polarized sources. They need a GPU; for large periodic cells see the [memory-saving adjoint](docs/REVERSIBLE_CPML.md).

The gradient is that of the discrete time stepping itself, checked against finite differences ([differentiable FDTD](docs/DIFFERENTIABLE_FDTD.md)).
