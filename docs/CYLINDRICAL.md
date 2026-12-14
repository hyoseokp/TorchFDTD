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

## Annular sectors on the Cartesian kernels

`BandSimulation` solves one sector of an annulus, from `r_min` to `radius`, of a structure with `n_fold`-fold symmetry and angular order `m`. Away from the axis the cells next to it no longer limit the time step, so a band at a large radius steps like a Cartesian grid. The sector (r, phi, z) is mapped to a Cartesian box (r, r_ref phi, z) with r_ref = dr / dphi. The fields become E' = (Er, h Ep, Ez) and H' = (Hr, h Hp, Hz) with h = r / r_ref, and the media become eps' = eps (h, 1/h, h) and mu' = (h, 1/h, h). On the Yee grid this is the update of `CylindricalSimulation`, and it runs on the fused CUDA kernels of `Simulation`: the E update reads eps' per cell as before, and the H update reads mu' per radius. The phi seam is a Bloch boundary with phase 2 pi m / n_fold, or periodic with real fields when `m` is a multiple of `n_fold`. Both radii and both ends in z are CPML.

```python
import torch
from torchfdtd import BandRegion, BandSimulation

region = BandRegion(r_min=400, radius=406.4, length=2.64, n_fold=6283, n_phi=20, m=0, dr=0.02, dz=0.02)
sim = BandSimulation(region, wavelengths_um=[0.53])
pillars = sim.sample(lambda r, phi, z: torch.where(((r - 400) % 0.4 < 0.24) & (z > 0.9) & (z < 1.7), 4.0, 1.0))
source = sim.sheet(0.5, Er=torch.ones(region.shape[:2], dtype=sim.dtype, device=sim.device))
result = sim.run(pillars, source, planes=[2.0])
power = sim.flux_between(result, 401, 405)                  # [plane, wavelength], all sectors
```

`run` returns the phasors of Er, Ep, Ez, Hr, Hp and Hz on each plane (and of E in a z range with `volume`) with the normalization of `CylindricalSimulation`. `gradient(epsilon, source, objective, plane=..., design=(z_lo, z_hi))` returns a real objective of the plane phasors and its derivative by the permittivity from one forward and one adjoint run (two adjoint runs for real fields); both runs must decay.

- Keep structures about a wavelength away from the radial absorbers. With pillars 80 nm from a 16-cell radial CPML the plane fields changed by 4.4e-3 of the field scale when the absorber moved out; 0.72 um from it, by 1.8e-3. `radial_pml` and `axial_pml` take the grading of a CPML face.
- Non-dispersive media, uniform mesh, one device. `flux` of the parent is replaced by `flux_between`.

[tests/test_cylindrical_band.py](../tests/test_cylindrical_band.py) checks one mapped step against the update of `CylindricalSimulation` (equal within 1e-12 in float64), the fused kernels against the Torch update, and the adjoint gradient against finite differences (the test asks for 1e-3; a longer check gave 1.4e-4 for real fields and 8.4e-5 for m = 1). [benchmarks/cylindrical_band_vs_cartesian.py](../benchmarks/cylindrical_band_vs_cartesian.py) solves one pillar lattice with both solvers on 320 x 200 x 132 cells ([band_vs_cartesian.json](validation/cylindrical_band/band_vs_cartesian.json)). At r_min = 1e5 um the transmitted Er of the band and Ex of `Simulation` differ by 2.7e-3 (relative rms). The interfaces lie a quarter cell from the samples so that both solvers sample the same media.

| Float32, RTX 3060, ns per cell and step | Band | Cartesian |
|---|---|---|
| update_E + update_H, real fields | 0.313 | 0.312 |
| update_E + update_H, complex fields | 0.668 | 0.667 |
| Whole run, m = 0 / periodic seam | 0.320 | 0.319 |
| Whole run, m = 1 / Bloch seam | 0.676 | 5.51 (Torch kernels) |

Best of five alternating runs of 1000 steps, setup excluded.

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
