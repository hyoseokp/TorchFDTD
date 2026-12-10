"""Glass Fresnel lens solved as a body of revolution.

A 20 um wide blazed lens (index 1.46) focuses a plane wave 15 um behind its surface. Order m = 1 carries the whole
problem, so the 3D field costs one (r, z) plane.

    python examples/cylindrical_lens.py --output lens.png
"""
import argparse
import math

import torch

from torchfdtd import CylindricalRegion, CylindricalSimulation

RADIUS, FOCUS, INDEX, DESIGN = 10., 15., 1.46, .55  # um
SURFACE, HEIGHT = 1.8, DESIGN/(INDEX-1)              # z where the relief starts, and its height for a phase of 2 pi


def lens(r, phi, z):
    """Glass below the relief. The height wraps the phase of a converging spherical wave into one period."""
    waves = (torch.sqrt(r**2+FOCUS**2)-FOCUS)/DESIGN
    height = HEIGHT*torch.where(r < RADIUS, 1-waves % 1, 0.)
    return torch.where(z < SURFACE+height, INDEX**2, 1.)


def solve(mesh=.025, wavelengths=(.45, .55, .65), backend='auto'):
    region = CylindricalRegion(radius=11.5, length=24., dr=mesh, dz=mesh, m=1, pml_cells=round(.5/mesh), backend=backend)
    sim = CylindricalSimulation(region, wavelengths)
    source = sim.plane_wave(1., radius=RADIUS-.5, taper=1.)
    focus = SURFACE+HEIGHT+FOCUS
    glass = sim.run(INDEX**2, source, planes=[1.4])
    result = sim.run(sim.sample(lens), source, planes=[focus], volume=True)
    airy = [1.22*w/(2*math.sin(math.atan(RADIUS/FOCUS))) for w in wavelengths]
    share = [float(result.flux(3*a)[0, i]/glass.flux()[0, i]) for i, a in enumerate(airy)]
    return region, result, share


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mesh', type=float, default=.025, help='cell size in um')
    parser.add_argument('--backend', default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--output', help='write the intensity map to this image')
    args = parser.parse_args()
    region, result, share = solve(args.mesh, backend=args.backend)
    print(f'{region.shape[0]} x {region.shape[2]} cells, {result.steps} steps, {result.seconds:.1f} s')
    for wavelength, value in zip(result.wavelengths_um, share):
        print(f'{wavelength:.2f} um: {100*value:.1f}% of the incident power within three Airy radii at the design focus')
    if args.output:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, len(share), figsize=(10, 4), sharey=True, constrained_layout=True)
        r = torch.linspace(0, RADIUS, 2000)
        relief = SURFACE+HEIGHT*(1-((torch.sqrt(r**2+FOCUS**2)-FOCUS)/DESIGN) % 1)
        for axis, wavelength, *fields in zip(axes, result.wavelengths_um, *(result.volume[c] for c in ('Er', 'Ep', 'Ez'))):
            intensity = sum(f[:, 0].abs()**2 for f in fields).cpu()
            intensity = intensity/intensity.max()
            image = axis.imshow(torch.cat((intensity.flip(0), intensity)).T, origin='lower', cmap='inferno',
                                norm=matplotlib.colors.PowerNorm(.5, 0, 1), extent=(-region.radius, region.radius, 0, region.length))
            for sign in (-1, 1):
                axis.plot(sign*r, relief, color='white', lw=.8)
            axis.axhline(SURFACE+HEIGHT+FOCUS, color='white', lw=.6, ls=':')
            axis.set(title=f'{wavelength*1000:.0f} nm', xlabel='r (um)')
        axes[0].set_ylabel('z (um)')
        figure.colorbar(image, ax=axes, shrink=.85, label='|E|$^2$ / maximum')
        figure.savefig(args.output, dpi=160)


if __name__ == '__main__':
    main()
