# Cylindrical coordinates

`CylindricalSimulation` solves Maxwell's equations on a Yee grid in (r, phi, z). A structure with rotational symmetry needs only one (r, z) plane, so a lens 20 um wide and 24 um long takes seconds on a desktop GPU. A structure with n-fold symmetry can be solved on one sector.

The solver is **experimental**: its names and arguments may change in a minor version. It is a Python interface separate from `Project`, and the browser workbench does not show it.

![Intensity behind a glass Fresnel lens at 450, 550 and 650 nm](figures/cylindrical-lens.png)

*Output of [examples/cylindrical_lens.py](../examples/cylindrical_lens.py): a blazed glass lens designed for 550 nm. White lines show the relief, dotted lines the design focus.*

## Example

```python
import torch
from torchfdtd import CylindricalRegion, CylindricalSimulation

region = CylindricalRegion(radius=4, length=6, dr=0.025, dz=0.025, m=1)
sim = CylindricalSimulation(region, wavelengths_um=[0.5, 0.6])

# A disk of index 2, 1 um in radius and 0.5 um thick, in vacuum
disk = sim.sample(lambda r, phi, z: torch.where((r < 1) & (z > 1.5) & (z < 2), 4.0, 1.0))
source = sim.plane_wave(z=1.0, radius=2, taper=1)

empty = sim.run(1.0, source, planes=[4])
result = sim.run(disk, source, planes=[4])
print(result.flux(radius=1) / empty.flux(radius=1))     # [plane, wavelength]
```

## Region

`CylindricalRegion` covers 0 <= r <= `radius` and 0 <= z <= `length` in um with the cell sizes `dr` and `dz`.

| Argument | Meaning |
|---|---|
| `m` | Azimuthal order: every field carries exp(i m phi). A plane wave along z has `m = 1` or `m = -1`, and an axial dipole has `m = 0` |
| `n_phi` | `1` (default) solves the order `m` alone, for structures with rotational symmetry. At least 4 cells resolve one sector |
| `n_fold` | The sector spans 2 pi / `n_fold` and carries the orders `m` + k `n_fold` |
| `boundary_r`, `boundary_z` | `'pml'` (default) or `'pec'`; z can also be `'periodic'` |
| `pml_cells` | Absorber thickness in cells, inside `radius` and `length` |
| `courant_factor` | Fraction of the stability limit, 0.9 by default and at most 0.99 |
| `precision`, `backend` | As in `Region` |

## Structure

`epsilon` is a number or a tensor `[3, nr, n_phi, nz]` with the relative permittivity at the positions of Er, Ep and Ez. `sim.sample(function)` builds it from a function of (r, phi, z) and averages over each cell.

Dispersive materials are passed to the simulation, and their fill fractions to `run`:

```python
metal = CylindricalSimulation(region, [0.5, 0.6], materials=[gold])
post = metal.sample(lambda r, phi, z: torch.where((r < 0.1) & (z > 1.5) & (z < 2), 1.0, 0.0))
result = metal.run(1.0, source, fill=post, planes=[4])
```

`gold` is any Drude, Lorentz or multipole `Material` ([MATERIALS.md](MATERIALS.md)). Inside the absorbers the poles are switched off and the material keeps its real permittivity at the centre frequency, because continued poles can make the fields grow ([BOUNDARIES.md](BOUNDARIES.md)). A value below 1, as in a metal, is replaced by 1, so a metal film ends at the absorber and reflects its surface waves there.

## Sources

- `plane_wave(z, radius, taper)`: a circularly polarized beam with |E| = 1 in vacuum, sent in both directions. It is uniform up to `radius` and falls to zero over `taper`. The edge diffracts, so keep it outside the structure and the taper at least a wavelength wide. In a structure with rotational symmetry, the transmitted power and the azimuthal mean of the intensity are the same as for linear polarization.
- `dipole(z)`: a unit current element on the axis, along z for `m = 0` and circular in the plane for `m = 1` or `-1`.
- `sheet(z, Er, Ep, Ez)`: any current profile over r. The profiles are added to curl H, so they equal minus the current density. With `n_phi = 1`, Ep is given divided by i and all profiles are real.

Positions are rounded to the nearest sample. Er and Ep lie at multiples of `dz`, and Ez lies half a cell higher. The default pulse covers the wavelengths of the simulation, and `signal` replaces it with a function of the time in seconds.

## Results

Phasors follow exp(-i omega t) and are divided by the spectrum of the pulse, so they describe a source of unit amplitude at each wavelength.

- `fields[component]`: `[plane, wavelength, nr, n_phi]` for all six components on the requested planes. Each keeps its own r and phi positions (`sim.positions`). Ep and Hr on the axis are filled in from Er and Hp half a cell away.
- `volume[component]`: `[wavelength, nr, n_phi, nz]` for Er, Ep and Ez, with `volume=True`.
- `flux(radius)`: power toward +z through each plane within a radius.
- `residual`: field energy at the last step relative to its peak. Without `steps`, a run ends when it falls below `decay` (1e-6), or with a warning at `max_steps`. A run with fixed `steps` warns above 1e-3.

With `n_phi = 1` the factor exp(i m phi) is left out of the phasors.

## Gradients

The phasors are differentiable with respect to `epsilon`, `fill` and the source amplitude. The time steps are checkpointed, so memory grows with the square root of their number. A fixed `steps` is required.

```python
height = torch.full((region.shape[0], 1, 1), 0.3, dtype=torch.float64, requires_grad=True)
fill = torch.sigmoid((1.5 + height - sim.positions("Er")[2].cpu()) / 0.02)
epsilon = (1 + 3 * fill).expand(3, *region.shape)
result = sim.run(epsilon, source, planes=[4], steps=2000)
result.flux(radius=0.5).sum().backward()
```

## Limits

- **A resolved sector needs many time steps.** Its time step scales with dr dphi / 2, set by the cells next to the axis. With square cells of size h at the rim R, it takes about 1.15 R/h times the steps of a 3D Cartesian grid: 577 times for R = 10 um and h = 20 nm. Use sectors for structures up to a few wavelengths wide and the Cartesian solver for wider ones. `n_phi = 1` does not have this cost for small `m`.
- **Some high-index waveguides carry backward waves**, for example a metal pipe around a rod of permittivity 12, or several concentric rings. A perfectly matched layer amplifies these waves, so the fields never decay. The run then warns that the energy stays high, and `residual` is near 1; do not use its spectrum.
- A sector also needs enough cells in phi. With 24 cells per period of exp(i m phi), the flux differed from the single-order result by 2 to 3%, and the difference falls with the square of the cell size.
- Incidence along z only. An oblique plane wave needs a sum over many orders `m`, one run each.
- Uniform mesh, one device, PyTorch kernels without fused CUDA kernels.
- `sample` takes the arithmetic mean of the permittivity, which is first-order accurate for the field normal to a sharp interface. Check the mesh convergence of each design.

## Validation

Recorded by [scripts/validate_cylindrical.py](../scripts/validate_cylindrical.py) in [validation.json](validation/cylindrical/validation.json) on an RTX 3060. [tests/test_cylindrical.py](../tests/test_cylindrical.py) covers the other rows.

| Check | Result |
|---|---|
| Dipole at the centre of a sphere (index 2, radius 0.5 um, 500 to 700 nm), radiated power against the exact value, largest error | m = 0: 38, 8.6 and 1.9%; m = 1: 20, 3.9 and 0.7% at 40, 20 and 10 nm cells |
| Four pillars on a sector against the 3D Cartesian solver, complex field at five wavelengths, both extrapolated in the cell size, largest difference | 1.2%; without extrapolation 7.8% at 20 nm cells |
| Same pillars at 33 nm cells, side absorber moved from 0.9 to 1.8 um | 0.11% change |
| Reflection of the side absorber for cylindrical waves, m = 0, 1 and 4, 450 to 650 nm | below 1e-3 in amplitude |
| TE mode of a patterned sector, error when the cells are halved | falls by a factor of about 4 |
| Power through successive planes of a loaded metal pipe, and power delivered by the source | equal within 1e-5 |
| Light trapped between metal plates, side absorber moved from 1.2 to 1.8 um | equal within 0.5% |
| Gradients against finite differences | equal within 1e-6 |

| Grid (r, phi, z) | Order | Dispersive poles | Time per step | Mcells/s | Peak memory per cell |
|---|---|---|---|---|---|
| 1000 x 1 x 1000 | 1 | 0 | 2.6 ms | 390 | 147 bytes |
| 2000 x 1 x 2000 | 1 | 0 | 9.1 ms | 440 | 136 bytes |
| 2000 x 1 x 2000 | 1 | 1 | 13.8 ms | 291 | 256 bytes |
| 200 x 64 x 200 | 0 | 0 | 6.8 ms | 374 | 152 bytes |
| 200 x 64 x 200 | 1 | 0 | 12.7 ms | 201 | 268 bytes |

Float32 on an RTX 3060, median of three runs of 400 steps. Below about 40,000 cells the CPU is as fast.
