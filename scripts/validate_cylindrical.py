"""Validation record of the cylindrical solver: docs/validation/cylindrical/validation.json.

1. A dipole at the centre of a dielectric sphere against the exact radiated power (m = 0 and m = 1).
2. Four pillars with fourfold symmetry against a 3D Cartesian run of TorchFDTD, both extrapolated in the cell size.
3. Time per step and peak memory.

    python scripts/validate_cylindrical.py          # about 15 minutes on an RTX 3060
"""
import json
import math
from pathlib import Path

import numpy as np
import scipy.special as special
import torch

from torchfdtd import (CylindricalRegion, CylindricalSimulation, DifferentiableSimulation, Material, Monitor, Project,
                       Region, Source)
from torchfdtd.solver import field_axes

OUTPUT = Path(__file__).resolve().parents[1]/'docs/validation/cylindrical/validation.json'
C_UM = 299792458e6


def sphere_power(index, radius, wavelength):
    """Power of a dipole at the centre of a sphere in vacuum, relative to the same dipole in the unbounded sphere material."""
    inner, outer = 2*np.pi*index*radius/wavelength, 2*np.pi*radius/wavelength
    regular = lambda x: special.spherical_jn(1, x)
    outgoing = lambda x: special.spherical_jn(1, x)+1j*special.spherical_yn(1, x)
    d_regular = lambda x: regular(x)+x*special.spherical_jn(1, x, True)
    d_outgoing = lambda x: outgoing(x)+x*(special.spherical_jn(1, x, True)+1j*special.spherical_yn(1, x, True))
    matrix = [[regular(inner), -outgoing(outer)], [d_regular(inner)/index**2, -d_outgoing(outer)]]
    return 1+np.linalg.solve(matrix, [-outgoing(inner), -d_outgoing(inner)/index**2])[0].real


def sphere_case(step, m, index=2., radius=.5, wavelengths=(.5, .6, .7), backend='cuda', half=1.2, absorber=.3):
    """Radiated power in a sphere over the homogeneous value, from the field at the dipole."""
    cells = max(12, round(absorber/step))
    region = CylindricalRegion(radius=round(half/step+cells)*step, length=2*round(half/step+cells)*step, dr=step, dz=step, m=m,
                               pml_cells=cells, precision='float64', backend=backend)
    sim = CylindricalSimulation(region, wavelengths)
    source = sim.dipole(region.length/2+(step/2 if m == 0 else 0))
    centre = source.index*step+(step/2 if m == 0 else 0)
    component, name = (2, 'Ez') if m == 0 else (0, 'Er')
    volume = math.pi*step**3*(.25 if m == 0 else 1)
    powers = []
    for n in (1., index):
        epsilon = sim.sample(lambda r, phi, z: torch.where(r**2+(z-centre)**2 < radius**2, n*n, 1.), 8)
        result = sim.run(epsilon, source, volume=True)
        powers.append((.5*source.amplitude[component, 0, 0]*result.volume[name][:, 0, 0, source.index].real*volume).cpu().numpy())
    vacuum = (2*np.pi/np.asarray(wavelengths))**2/(12*np.pi)
    return powers[0]/vacuum, powers[1]/powers[0]/index, result


WAVELENGTHS, DISTANCE = np.array([.45, .5, .55, .6, .65]), .7


def pillars(x, y, z):
    edge, total = lambda d: torch.sigmoid(d/.03), 0.
    for a, b in ((.4, 0), (0, .4), (-.4, 0), (0, -.4)):
        total = total+edge(.17-torch.sqrt((x-a)**2+(y-b)**2+1e-12))
    return 1+3*total*edge(.3-z.abs())


def pillars_cartesian(cells, half=.9, absorber=.3):
    """On-axis transverse field behind the pillars over the field without them, for an on-axis transverse dipole."""
    h = DISTANCE/cells
    n, layers = 2*round((half+absorber)/h), round(absorber/h)
    region = Region(dimension='3d', size=((n+1)*h, n*h, n*h), mesh=h, backend='cuda', pml_cells=layers,
                    steps=int(14/(h/math.sqrt(3)*.99)))
    project = Project(region=region, sources=[Source(kind='point', component='Ex', center=(0, 0, -DISTANCE), size=(0, 0, 0),
                                                     wavelength=.54, pulse_cycles=2)],
                      monitors=[Monitor(name='axis', component='Ex', center=(0, 0, DISTANCE))])
    axes = [[torch.tensor(np.asarray(a), device='cuda', dtype=torch.float32) for a in field_axes(region, c)] for c in ('Ex', 'Ey', 'Ez')]
    offsets = [float(a.abs().min()) for a in axes[0][:2]]+[float((axes[0][2]-DISTANCE).abs().min())]
    assert max(offsets) < 1e-5, offsets
    epsilon = torch.stack([pillars(*torch.meshgrid(*a, indexing='ij')) for a in axes], -1)
    times = np.arange(region.steps)*region.time_step
    kernel = np.exp(2j*np.pi*C_UM/WAVELENGTHS[:, None]*times)
    with torch.no_grad():
        device, empty = (kernel@DifferentiableSimulation(project)(e).signals.double().cpu().numpy().reshape(region.steps)
                         for e in (epsilon, torch.ones_like(epsilon)))
    return device/empty


def pillars_cylindrical(cells, n_phi, half=.9, side=.9, absorber=.3):
    h = DISTANCE/cells
    layers = round(absorber/h)
    region = CylindricalRegion(radius=(round(side/h)+layers)*h, length=2*(round(half/h)+layers)*h, dr=h, dz=h, m=1, n_phi=n_phi,
                               n_fold=4, pml_cells=layers)
    sim, middle = CylindricalSimulation(region, WAVELENGTHS), region.length/2
    epsilon = sim.sample(lambda r, phi, z: pillars(r*torch.cos(phi), r*torch.sin(phi), z-middle), 1)
    phase = torch.exp(-1j*sim.positions('Er')[1])
    amplitudes = []
    for e in (epsilon, 1.):
        result = sim.run(e, sim.dipole(middle-DISTANCE), planes=[middle+DISTANCE], decay=1e-7)
        amplitudes.append((result.fields['Er'][0, :, 0]*phase).mean(-1).cpu().numpy().astype(complex))
    return amplitudes[0]/amplitudes[1], result


def extrapolate(coarse, fine):
    (a, x), (b, y) = coarse, fine
    return (y*b**2-x*a**2)/(b**2-a**2)


def main():
    record = {'kind': 'cylindrical_validation', 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__}

    def save(key, value):
        record[key] = value
        print(key, json.dumps(value), flush=True)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(record, indent=1)+'\n', encoding='utf-8', newline='\n')
    numbers = lambda z: {'abs': np.abs(z).round(5).tolist(), 'deg': np.degrees(np.angle(z)).round(3).tolist()}
    percent = lambda a, b: round(100*float(np.abs(a/b-1).max()), 3)

    wavelengths = (.5, .6, .7)
    exact = np.array([sphere_power(2., .5, w) for w in wavelengths])
    rows = []
    for step in (.04, .02, .01):
        for m in (0, 1):
            empty, filled, result = sphere_case(step, m, wavelengths=wavelengths)
            rows.append({'cell_um': step, 'm': m, 'vacuum_over_exact': empty.round(5).tolist(), 'sphere': filled.round(5).tolist(),
                         'largest_error_percent': percent(filled, exact), 'steps': result.steps})
    save('dipole_in_sphere', {'index': 2., 'radius_um': .5, 'wavelengths_um': wavelengths, 'exact': exact.round(5).tolist(), 'runs': rows})

    speed = []
    glass = Material(name='Lorentz', model='lorentz', epsilon_inf=2., delta_epsilon=1.5, resonance_rad_s=1.2e16, linewidth_rad_s=1e13)
    for n, n_phi, m, materials in ((1000, 1, 1, ()), (2000, 1, 1, ()), (2000, 1, 1, (glass,)), (200, 64, 0, ()), (200, 64, 1, ())):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        region = CylindricalRegion(radius=n*.02, length=n*.02, dr=.02, dz=.02, m=m, n_phi=n_phi, n_fold=4, backend='cuda')
        sim = CylindricalSimulation(region, [.5, .6], materials)
        fill = torch.zeros((1, 3, *region.shape), device='cuda') if materials else None
        source = sim.sheet(n*.005, Er=torch.ones(n))
        sim.run(1., source, fill=fill, steps=20)
        times = [sim.run(1., source, fill=fill, steps=400, planes=[n*.015]).seconds for _ in range(3)]
        cells = math.prod(region.shape)
        speed.append({'cells': region.shape, 'm': m, 'poles': len(materials), 'ms_per_step': round(sorted(times)[1]/.4, 2),
                      'mcells_per_s': round(cells*400/sorted(times)[1]/1e6), 'peak_bytes_per_cell': round(torch.cuda.max_memory_allocated()/cells)})
        del fill, source, sim
    save('speed', speed)

    cartesian = {n: pillars_cartesian(n) for n in (40, 56)}
    reference = extrapolate((40, cartesian[40]), (56, cartesian[56]))
    save('pillars_cartesian', {'wavelengths_um': WAVELENGTHS.tolist(), 'extrapolated': numbers(reference),
                               **{f'cell_{700/n:.1f}_nm': numbers(v) for n, v in cartesian.items()}})
    sector, rows = {}, []
    for n, n_phi in ((21, 18), (28, 24), (35, 30)):
        sector[n], result = pillars_cylindrical(n, n_phi)
        rows.append({'cell_nm': round(700/n, 1), 'n_phi': n_phi, 'ratio': numbers(sector[n]), 'steps': result.steps,
                     'largest_difference_percent': percent(sector[n], reference)})
    wide, _ = pillars_cylindrical(21, 18, side=1.8)
    final = extrapolate((28, sector[28]), (35, sector[35]))
    save('pillars_cylindrical', {'runs': rows, 'extrapolated': numbers(final), 'largest_difference_percent': percent(final, reference),
                                 'side_wall_0.9_to_1.8_um_change_percent': percent(sector[21], wide)})


if __name__ == '__main__':
    main()
