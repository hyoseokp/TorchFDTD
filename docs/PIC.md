# Photonic integrated circuits

From a waveguide layout to complex S-parameters: check the guided mode, place ports on the
waveguides, run, and hand the matrix to a circuit simulator. Lengths are in micrometres.

| Device | Route |
|---|---|
| Straight guide, taper, bend, crossing, splitter, coupler or ring whose ports are apart | `device_s_parameters`, this page |
| Two opposing ports that share one plane, for example several modes of a wide guide with open sides | `run_mode_network`, [OPEN_MODE_PORTS.md](OPEN_MODE_PORTS.md) |
| Transmission as power only, or materials with dispersion | plane source, flux monitors and `normalize_flux` or the MCP tool `flux_ratio` |
| Inverse design of a coupler or splitter | `ModeBranchNetwork` with gradients, [OPEN_MODE_PORTS.md](OPEN_MODE_PORTS.md#n-port-aperture-networks), [adjoint_inverse_design](../examples/adjoint_inverse_design) |

## Example

[examples/pic_splitter.py](../examples/pic_splitter.py) computes a 1x2 splitter of 500 x 220 nm silicon guides in oxide:

```sh
python examples/pic_splitter.py
```

```text
input mode 0: neff 2.6260, |E|^2 along y 0.99
input mode 1: neff 1.9615, |E|^2 along y 0.03
1.5500 um, power from o1: o1 0.0098  o2 0.4560  o3 0.4560
reciprocity error 8.8e-04, 3131 steps on cuda
```

This took 47 s on an RTX 3060. The 50 nm mesh is for a first look, not for final numbers (see [Mesh](#mesh)).

## Build the device

Draw it with `Structure`, or read a layout (`pip install "torchfdtd[gds]"`):

```python
from torchfdtd import Material, Project, Region, device_s_parameters, waveguide_modes
from torchfdtd.gds import GDSLayer, import_gds

layout = import_gds("chip.gds", cell="splitter", unmapped="report",
                    layers=[GDSLayer(layer=1, datatype=0, z_min=-0.11, z_max=0.11, material="Si")])
project = layout.add_to(Project(
    region=Region(dimension="3d", size=(7.2, 5.2, 2.8), mesh=0.05, pml_cells=8, background_index=1.444),
    materials=[Material(name="Si", index=3.476)]))
```

- The region is centred on the origin and `import_gds` keeps the coordinates of the file, so the device must be drawn
  around (0, 0). The MCP tool `project_from_gds` moves a chosen point there with `center_um`.
- `background_index` is the cladding. Enter each index at the wavelength of interest.
- Every waveguide with a port must run straight through the PML to the region face. Extend the layout if it stops short.

## Check the mode

```python
waveguide_modes(project, coordinate_um=-3, wavelength_um=1.55, mesh_um=0.02)
```

returns neff, whether the mode is guided, and the share of the transverse |E|² along each axis, which separates TE-like
modes (in-plane) from TM-like ones (z). It takes seconds, so use it to choose the mesh.

## Ports and S-parameters

```python
ports = [dict(name="o1", center_um=(-2.6, 0, 0), orientation=180),
         dict(name="o2", center_um=(2.6, 1.1, 0), orientation=0),
         dict(name="o3", center_um=(2.6, -1.1, 0), orientation=0)]
result = device_s_parameters(project, ports, wavelengths_um=(1.53, 1.55, 1.57))
result.s[1, 2, 0]        # second wavelength, from o1 to o3
result.channels          # (("o1", 0), ("o2", 0), ("o3", 0))
```

- `orientation` is the angle at which the port faces out of the device: 0, 90, 180 or 270 degrees.
- Each port launches and measures the guided mode of its own window, `aperture_um=(2.0, 1.5)` in-plane and along z. The
  mode must decay inside the window, otherwise the call stops and asks for a larger one. Windows of two ports may not
  overlap, so bring the output guides at least one window apart before the ports.
- The mode is launched four cells outside the port and needs two more cells before the PML, so keep a port at least six
  cells from it. `pml_cells` counts cells: raise it on a finer mesh to keep the PML as thick.
- `num_modes=2` adds the second mode of every port as its own channel.
- `s[f, i, j]` is the outgoing amplitude in channel i for unit power into channel j. `column_power` is the guided power
  leaving for each input. Reflection is measured against a matched straight guide, so a straight guide gives exactly 0.
  What is missing from the column power went into radiation or into modes that were not selected.
- The run length covers the pulse and one pass through the device. A ring needs its ring-down as well: set
  `region.steps` and repeat with twice the steps until S stops changing.
- The cost is two field simulations per channel and wavelength.

The phase follows exp(-iωt): a straight guide of length L gives exp(+iβL). Circuit tools that use the same sign, such as
SAX, take the values as they are. Touchstone files and RF tools use exp(+jωt) and need the complex conjugate.

```python
names = [port for port, mode in result.channels]
sdict = {(a, b): result.s[:, i, j] for i, a in enumerate(names) for j, b in enumerate(names)}
```

Group delay and group index come from a sweep through `torchfdtd.results.s_parameters`, which wants rising frequencies. It needs at
least three wavelengths, spaced so that the phase between ports changes by less than π/2 from one to the next:

```python
from torchfdtd.results import s_parameters

frequency = 299792458e6/result.wavelength_um[::-1]
delay = s_parameters(frequency, result.s[::-1], channels=names)["group_delay_s"]
```

## Mesh

Ports need a uniform mesh, and materials are sampled as a staircase: a cell is either core or cladding. An edge that falls
on a grid line can count on either side, so a coarse mesh changes the width of the guide by up to a cell. For the
500 x 220 nm silicon strip in oxide at 1.55 µm, neff of the first mode was

| Mesh (µm) | Edges on grid lines | Guide moved by a quarter cell |
|---|---:|---:|
| 0.05 | 2.626 | 2.401 |
| 0.04 | 2.408 | 2.562 |
| 0.025 | 2.500 | 2.472 |
| 0.02 | 2.457 | 2.451 |
| 0.01 | 2.459 | 2.447 |

Transmission of a smooth device depends on this less than phase, coupling length and resonance wavelength do. Before
quoting any of these, repeat the run on a finer mesh and report the change.

## Limits

- Lossless, nondispersive, isotropic materials. For a sweep, a constant index leaves material dispersion out of the group
  index; run each wavelength with its own index to include it.
- Ports face ±x or ±y, on the straight part of a guide. Angled ports are not supported.
- Slanted sidewalls work through `GDSLayer(sidewall_angle_deg=...)` ([GDS.md](GDS.md)), sampled as a staircase.
- Everything around the core is one background index unless you draw it. A slab or a substrate that crosses a port window
  belongs to the section of that port, and its mode must still decay inside the window.

## Checks

On the 50 nm mesh above (RTX 3060, 1.55 µm): a 1.6 µm straight guide gave |S21|² = 1.000005 and the phase βL of its mode; a
0.5 to 0.8 µm taper gave 0.9935 and 0.9964 in its two directions, as the open-port solver of `run_mode_network` did; a 90° bend of 1.5 µm
radius gave 0.929 with a reciprocity error below 1e-6. A sweep of the straight guide from 1.54 to 1.56 µm gave a group
index of 4.18. For a ring of 1.5 µm radius beside a bus, away from resonance, |S21|² went from 0.9957 to 1.0000 when the run
grew from 4000 to 8000 steps, which is the ring-down described above. The splitter of the example read from GDS gave 0.464 per
arm instead of 0.456, because its edges fall on grid lines (see [Mesh](#mesh)). `tests/test_pic.py` repeats the straight guide on the CPU, drawn and
read from GDS.

## From an AI agent

The MCP server covers the same route: `inspect_gds` → `project_from_gds` → `waveguide_modes` → `device_s_parameters`. The
last one saves the matrix as NPZ (`wavelength_um`, `s`, `port`, `mode`, `neff`, `mesh_um`, `steps`, `port_name`,
`port_center_um`).
