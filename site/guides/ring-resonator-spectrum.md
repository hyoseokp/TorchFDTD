---
title: Ring resonator transmission spectrum with FDTD in Python
description: Simulate a ring coupled to a bus waveguide in open-source Python, normalise the spectrum, find the resonances and check that the run was long enough.
updated: 2026-12-24
image: assets/guide-ring.png
---
A ring resonator needs a long run, because light circulates many times before it leaves. This guide computes the through-port spectrum in 2D and shows how to tell whether the run was long enough.

## The script

```python
import numpy as np
from torchfdtd import (FieldMonitor, Material, Project, Region, Simulation, Source, SpectrumSettings,
                       Structure, normalize_flux)

spectrum = SpectrumSettings(sampling="wavelength", wavelength_start=1.50, wavelength_stop=1.60,
                            frequency_points=401, apodization="none")
bus = Structure(name="bus", center=(0, -3.12, 0), size=(12, 0.44, 1), material="core")
ring = Structure(name="ring", kind="ring", center=(0, 0, 0), radius=2.8, inner_radius=2.4,
                 size=(1, 1, 1), material="core")            # 0.1 um gap to the bus

device = Project(
    name="ring resonator",
    region=Region(dimension="2d", size=(9, 9.6, 0.04), mesh=0.04, pml_cells=20, steps=100000),
    materials=[Material(name="core", index=2.83)],
    structures=[bus, ring],
    sources=[Source(kind="plane", normal="x", center=(-3.4, -3.12, 0), size=(0, 0.44, 1),
                    component="Ez", wavelength=1.55, pulse_cycles=4)],
    monitors=[FieldMonitor(id="through", normal="x", center=(3.2, -3.12, 0), size=(0, 1.6, 1),
                           spectrum=spectrum)])
straight = device.model_copy(deep=True)
straight.structures = [bus]                    # same run without the ring

through = [Simulation(p).run().field_monitor("through") for p in (device, straight)]
flux = normalize_flux(*through)
wavelength = 299792458 / flux["frequency_hz"] * 1e6
T = flux["ratio"]
for i in range(1, len(T) - 1):
    if T[i] < T[i-1] and T[i] < T[i+1] and T[i] < 0.9:
        print(f"dip at {wavelength[i]:.4f} um, T = {T[i]:.3f}")
```

```text
dip at 1.5365 um, T = 0.370
dip at 1.5388 um, T = 0.375
dip at 1.5870 um, T = 0.623
```

![Through-port transmission of the ring from 1.50 to 1.60 µm after 60,000 and 100,000 time steps](assets/guide-ring.png)

The core index of 2.83 stands for the effective index of a thin silicon slab, the usual way to reduce such a ring to 2D. The surroundings are air to keep the example small.

## Was the run long enough?

The figure shows the same ring after 60,000 and 100,000 steps (5.6 and 9.3 ps). The shorter run already has the dips at the right wavelengths, but the dip at 1.587 µm reaches 0.56 instead of 0.62 and ripples surround it.

- **Ripple beside a dip and values above 1** come from cutting the ring-down off. The spectral resolution of a run of duration t is about λ²/(c·t).
- **Double the steps.** If a dip becomes deeper or narrower, the first run was too short.
- **A split dip can be real.** The pair at 1.537 µm stays when the run gets longer. The ring is not perfectly round, here because of the staircase of the mesh, and this couples the two directions of circulation. A square mesh has fourfold symmetry, so it splits only the resonances with an even number of wavelengths around the ring. That is why the neighbouring dip is single.

For a very high Q, do not wait for the ring-down. Fit the decay of a point monitor inside the ring instead.

## Then check the mesh

The resonance wavelength follows the effective index, and the effective index follows the mesh. Repeat the run on a finer mesh before you quote a wavelength, and expect the free spectral range to settle first.

## A validated reference

The repository has a [larger ring, computed with TorchFDTD and Meep](examples/meep_comparison/microring) on the same grid: 469,500 cells and 89,219 steps. The resonance wavelengths of the two solvers agree within 5.6e-05 nm. The time stepping takes 0.72 s on one NVIDIA GH200.

For a 3D ring with complex S-parameters use [`device_s_parameters`](silicon-photonics-s-parameters-gds.md) and set `region.steps` to cover the ring-down.
