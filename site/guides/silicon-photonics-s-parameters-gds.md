---
title: S-parameters of a silicon photonic device from a GDS file in Python
description: Read a GDS layout, check the waveguide mode and compute complex S-parameters with 3D FDTD in open-source Python, ready for SAX or another circuit simulator.
updated: 2026-12-24
---
This guide takes a component layout, such as a splitter, bend, crossing or coupler, to the complex S-matrix between its waveguide ports with a 3D FDTD run.

```sh
pip install "torchfdtd[gds]"      # add cuda-kernels for the GPU: "torchfdtd[gds,cuda-kernels]"
```

## 1. Read the layout

```python
from torchfdtd import Material, Project, Region, device_s_parameters, waveguide_modes
from torchfdtd.gds import GDSLayer, import_gds

layout = import_gds("chip.gds", cell="splitter", unmapped="report",
                    layers=[GDSLayer(layer=1, datatype=0, z_min=-0.11, z_max=0.11, material="Si")])
project = layout.add_to(Project(
    region=Region(dimension="3d", size=(7.2, 5.2, 2.8), mesh=0.05, pml_cells=8, background_index=1.444),
    materials=[Material(name="Si", index=3.476)]))
```

Lengths are in micrometres. The region is centred on (0, 0), so draw the device around the origin, and let every waveguide with a port run straight out to the edge of the region.

## 2. Check the waveguide mode

```python
for mode in waveguide_modes(project, coordinate_um=-3, wavelength_um=1.55, mesh_um=0.02)["modes"]:
    print(mode["index"], round(mode["neff"], 3), mode["electric_fraction"])
```

For a 500 × 220 nm silicon strip in oxide this gives an effective index of 2.457 for the TE-like mode and 1.777 for the TM-like one. It takes seconds, so use it to choose the mesh before the expensive run.

## 3. Compute the S-parameters

```python
ports = [dict(name="o1", center_um=(-2.6, 0, 0), orientation=180),
         dict(name="o2", center_um=(2.6, 1.1, 0), orientation=0),
         dict(name="o3", center_um=(2.6, -1.1, 0), orientation=0)]
result = device_s_parameters(project, ports, wavelengths_um=(1.53, 1.55, 1.57))
print(abs(result.s[1, 1, 0])**2)      # power from o1 to o2 at 1.55 um
print(result.reciprocity_error)
```

`orientation` is the direction in which the port faces out of the device, in degrees. `result.s[f, i, j]` is the outgoing amplitude in channel i for unit power into channel j.

The [1x2 splitter example](examples/pic_splitter.py) has these ports. On its 50 nm mesh it sends 45.6% of the power into each arm and reflects 1.0%, with a reciprocity error of 8.8e-04. That mesh is for a first look.

## 4. Use the matrix in a circuit simulator

```python
names = [port for port, mode in result.channels]
sdict = {(a, b): result.s[:, i, j] for i, a in enumerate(names) for j, b in enumerate(names)}
```

This is the dictionary format of [SAX](https://github.com/flaport/sax), which uses the same phase sign. Touchstone files need the complex conjugate.

## Before you quote a number

- **Refine the mesh.** The materials are sampled as a staircase, so a coarse grid changes the width of the guide by up to a cell. Phase, coupling length and resonance wavelength feel this more than the transmission of a smooth device does.
- **Give rings time.** The run length covers one pass of the pulse. For a resonator set `region.steps` and double it until S stops changing.
- **Know the limits.** Ports face ±x or ±y, and the materials must be lossless and nondispersive.

The [photonic integrated circuit page](docs/PIC.md) has the convergence table, the checks and all limits. An AI agent can run the same steps through the [MCP server](fdtd-mcp-server.md). To optimize the device instead, see the [wavelength splitter](wavelength-splitter-inverse-design.md).
