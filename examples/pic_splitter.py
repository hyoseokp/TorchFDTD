"""S-parameters of a 1x2 silicon splitter: 500 x 220 nm guides in oxide, three ports.

python examples/pic_splitter.py                    # one wavelength, about a minute on a GPU
python examples/pic_splitter.py --wavelengths 1.53 1.55 1.57 --mesh 0.04

The same calls work on a layout: replace the structures by torchfdtd.gds.import_gds (docs/PIC.md).
"""
import argparse

import numpy as np

from torchfdtd import Material, Project, Region, Structure, device_s_parameters, waveguide_modes


def splitter(mesh=.05, width=.5, height=.22, offset=1.1, bend=4.):
    """Input taper from x = -2.5 to -1.5, then two arms that part to y = +-offset at x = 2.5."""
    x = np.linspace(0, 1, 41)
    center = width/2+(offset-width/2)*(1-np.cos(np.pi*x))/2

    def polygon(points, **extra):
        points = np.array(points)
        middle = (points.min(0)+points.max(0))/2
        return Structure(material='Si', kind='polygon', center=(*middle, 0), size=(*np.ptp(points, axis=0), height),
                         vertices=[tuple(p) for p in points-middle], **extra)

    def arm(sign):
        path = np.c_[-1.5+bend*x, sign*center]
        half = np.array([0, width/2])
        return polygon(np.r_[path-half, (path+half)[::-1]], id=f'arm{sign}')

    box = lambda name, x0, x1, y: Structure(id=name, material='Si', center=((x0+x1)/2, y, 0), size=(x1-x0, width, height))
    return Project(name='1x2 splitter',
        region=Region(dimension='3d', size=(7.2, 5.2, 2.8), mesh=mesh, pml_cells=8, background_index=1.444),
        materials=[Material(name='Si', index=3.476)],
        structures=[box('in', -5, -2.5, 0), box('up', 2.5, 5, offset), box('down', 2.5, 5, -offset), arm(1), arm(-1),
                    polygon([(-2.5, -width/2), (-1.5, -width), (-1.5, width), (-2.5, width/2)], id='taper')])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--wavelengths', type=float, nargs='+', default=[1.55])
    parser.add_argument('--mesh', type=float, default=.05)
    parser.add_argument('--output', default='splitter.npz')
    args = parser.parse_args()
    project = splitter(args.mesh)
    for mode in waveguide_modes(project, coordinate_um=-3)['modes']:
        print(f"input mode {mode['index']}: neff {mode['neff']:.4f}, |E|^2 along y {mode['electric_fraction']['y']:.2f}")
    ports = [dict(name='o1', center_um=(-2.6, 0, 0), orientation=180),
             dict(name='o2', center_um=(2.6, 1.1, 0), orientation=0),
             dict(name='o3', center_um=(2.6, -1.1, 0), orientation=0)]
    result = device_s_parameters(project, ports, wavelengths_um=args.wavelengths)
    names = [port for port, _ in result.channels]
    for wavelength, s in zip(result.wavelength_um, result.s):
        power = '  '.join(f'{name} {value:.4f}' for name, value in zip(names, abs(s[:, 0])**2))
        print(f'{wavelength:.4f} um, power from o1: {power}')
    print(f'reciprocity error {result.reciprocity_error:.1e}, {result.steps} steps on {result.device}')
    np.savez(args.output, wavelength_um=result.wavelength_um, ports=names, s=result.s)


if __name__ == '__main__':
    main()
