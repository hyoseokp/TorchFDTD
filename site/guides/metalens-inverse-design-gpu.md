---
title: Metalens inverse design on a GPU with open-source Python
description: Optimize a metalens with adjoint gradients and PyTorch. FDTD covers only the lens, the angular spectrum reaches the focus, and one backward pass gives every derivative.
updated: 2026-12-24
image: assets/guide-metalens.png
---
A metalens is usually built from a library of pillars that are simulated one at a time. Inverse design optimizes the whole lens in one simulation instead, so the coupling between neighbours is part of the design. This guide does it with full-wave gradients, first in 2D on any computer, then at the scale of a real lens.

```sh
pip install torchfdtd
git clone https://github.com/hyoseokp/TorchFDTD && cd TorchFDTD
python examples/metalens_inverse_design.py                   # CPU
python examples/metalens_inverse_design.py --device cuda     # needs torchfdtd[cuda-kernels]
```

![Binary silicon metalens and its focus, and the focal intensity during the optimization](assets/guide-metalens.png)

## What the example does

[examples/metalens_inverse_design.py](examples/metalens_inverse_design.py) designs a cylindrical lens of silicon ridges on silica for 1.55 µm: 12 µm wide, 0.9 µm high, focal length 10 µm, 240 pixels of 50 nm with mirror symmetry.

- After 36 updates the binary lens puts **6.4 times** the intensity of the bare substrate on the focus. An ideal lens of this size would reach about 9.3.
- On half the mesh the same lens gives 6.5, so the result does not hang on the grid.
- The width of the focus is 1.4 µm (FWHM), and 71% of the incident power passes the lens.
- The optimization took about four minutes on two CPU threads.

Two things in the figure are worth knowing. The brightest point lies at 8.5 µm, in front of the design plane, as is usual for a lens only a few wavelengths wide. And some ridges are a single 50 nm pixel wide, which you could not etch 0.9 µm deep. For a lens to fabricate, use wider pixels or a [minimum feature size](docs/DESIGN_PARAMETERIZATION.md) and expect a lower number.

## How it works

**Keep the air out of the grid.** The simulated region ends half a micrometre above the lens. The field on that line is carried to the focus by the angular spectrum, which is exact in free space and differentiable:

```text
plane = model(epsilon, frequency)["out"]                        # FDTD through the lens
focus = propagate_points(plane, [[x0, y_focus, 0]], components=("Ez",), pad=4)
loss  = -torch.log(focus.fields.abs().square().sum()) + penalty * grey
loss.backward()                                                 # one adjoint run for all pixels
```

A longer focal length therefore costs nothing extra.

**Make it binary slowly.** A filter and a tanh projection turn the free parameters into a density, and the projection sharpens from update to update. That alone is not enough: the optimizer can keep pixels grey at the steepest point of the projection. A growing penalty on grey pixels removes them, which causes the dip in the middle of the curve.

**Judge the binary lens.** The script thresholds the design, simulates it again, and repeats that on half the mesh.

## From 2D to a real lens

- **3D.** The calls are the same with `dimension="3d"` and an `(x, y)` density. A 6 µm pillar lens on a 50 nm mesh has 3.4 million cells, and its 2,500 steps take 0.17 s on one NVIDIA GH200 ([comparison with Meep](examples/meep_comparison/metalens)).
- **Memory.** The adjoint needs the history of the fields. [Reversible adjoints](docs/REVERSIBLE_CPML.md) rebuild it backwards instead of storing it, and [streaming](docs/STREAMED_FDTD.md) keeps the grid in host memory when the GPU is too small.
- **Large apertures.** The [paper](https://arxiv.org/abs/2609.30039) optimizes a 200 µm freeform lens for nine wavelengths from 420 to 670 nm by splitting it into overlapping tiles. [Code, configurations and layouts](examples/full-aperture-tiled-adjoint) are in the repository. Those runs used several data-centre GPUs.
- **Rotational symmetry.** A lens of rings can be solved on one (r, z) plane ([cylindrical coordinates](docs/CYLINDRICAL.md), experimental).

## Common mistakes

- Reporting the efficiency of the grey design. Only the binary one can be made.
- Optimizing on one mesh and never repeating the result on a finer one.
- Comparing focal intensity without a limit. A perfect 2D lens of width D reaches about D²/(λf) times the incident intensity, 9.3 here.

The optics can also be trained [together with a neural network](neural-network-metasurface-pytorch.md).
