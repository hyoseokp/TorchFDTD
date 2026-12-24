"""Inverse design of a 2D cylindrical metalens: gradients through the lens and the air behind it.

A row of silicon ridges on silica turns a plane wave at 1.55 um into a focus. FDTD covers only the
lens and half a micrometre of air above it. The angular spectrum carries the output line to the focus, so the
focal length does not add cells. One backward pass gives the gradient for every pixel of the density.

python examples/metalens_inverse_design.py                 # CPU, a few minutes
python examples/metalens_inverse_design.py --device cuda   # needs torchfdtd[cuda-kernels]
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from torchfdtd import (AdjointOptions, DifferentiableSimulation, FieldMonitor, Project, Region, Source,
                       propagate_points, propagate_section)

WAVELENGTH = 1.55
FREQUENCY = [299792458./(WAVELENGTH*1e-6)]
EPS_SI, EPS_SIO2 = 3.48**2, 1.444**2
APERTURE, HEIGHT = 12., .9               # lens width and ridge height, um
PIXEL = .05                              # density pixel, um: a ridge can be this narrow
LENS_Y, OUT_Y = -.8, .6                  # lens bottom and output line, um


def make_project(mesh, device):
    return Project(name='2D metalens inverse design',
        region=Region(dimension='2d', size=(APERTURE+3., 4., mesh), mesh=mesh, pml_cells=round(.5/mesh), steps=round(45/mesh),
                      precision='float32', backend=device, material_sampling='yee'),
        sources=[Source(kind='plane', normal='y', center=(0, -1.3, 0), size=(APERTURE, 0, mesh), component='Ez',
                        wavelength=WAVELENGTH, pulse_cycles=4)],
        monitors=[FieldMonitor(id='out', normal='y', center=(0, OUT_Y, 0), size=(APERTURE+1.8, 0, mesh),
                               inherit_apodization=False)])


class Lens:
    def __init__(self, project, focal, device):
        self.model = DifferentiableSimulation(project, AdjointOptions(checkpoints=40), observation='plane')
        nodes = [torch.as_tensor(np.array(project.region.mesh_nodes[a][:project.region.shape[a]]), dtype=torch.float32, device=device)
                 for a in (0, 1)]
        self.y = nodes[1]
        self.pixels = round(APERTURE/PIXEL)
        self.index = torch.floor((nodes[0]+APERTURE/2)/PIXEL+1e-3).long()
        self.inside = (self.index >= 0) & (self.index < self.pixels)
        self.centre = float(nodes[0][self.inside].mean())
        self.distance = focal-(OUT_Y-LENS_Y-HEIGHT)              # from the output line to the focus
        with torch.no_grad():
            bare = self.model(self.epsilon(torch.zeros(self.pixels, device=device)), FREQUENCY)['out']
        self.incident = bare.flux()[0]
        self.scale = self.intensity(bare).detach()

    def epsilon(self, density):
        """Silica below the lens, air above, ridges in between."""
        column = torch.where(self.inside, density[self.index.clamp(0, self.pixels-1)], 0.)
        layer = (self.y >= LENS_Y-1e-6) & (self.y < LENS_Y+HEIGHT-1e-6)
        background = torch.where(self.y < LENS_Y-1e-6, EPS_SIO2, 1.)
        return (background[None]+(EPS_SI-1)*column[:, None]*layer[None])[..., None]

    def run(self, density):
        return self.model(self.epsilon(density), FREQUENCY)['out']

    def intensity(self, plane):
        field = propagate_points(plane, [[self.centre, OUT_Y+self.distance, 0.]], components=('Ez',), pad=4)
        return field.fields.abs().square().sum()

    @torch.no_grad()
    def report(self, density):
        """Figures of merit and the |Ez|^2 map between the output line and twice the focal distance."""
        plane = self.run(density)
        section = propagate_section(plane, torch.linspace(.5, 2*self.distance, 400), section='xy', components=('Ez',), pad=4)
        image, across, along = (v.cpu().numpy() for v in (section.intensity()[0], section.a_um, section.z_um))
        line = image[np.argmin(abs(along-self.distance))]
        above = across[line > line.max()/2]
        above = above[abs(above-across[line.argmax()]) < 2*WAVELENGTH]
        figures = dict(gain=float(self.intensity(plane)/self.scale), fwhm_um=float(np.ptp(above)),
                       transmission=float(plane.flux()[0]/self.incident),
                       peak_from_lens_um=float(along[image[:, abs(across) < 1].max(1).argmax()]+OUT_Y-LENS_Y-HEIGHT))
        return figures, dict(x_um=across, distance_um=along, intensity=image)


def project_density(theta, beta):
    """Mirror symmetry, a three-pixel filter and a tanh projection that beta sharpens towards 0 and 1."""
    rho = torch.sigmoid(theta)
    rho = torch.cat([rho, rho.flip(0)])
    rho = torch.nn.functional.conv1d(torch.nn.functional.pad(rho[None, None], (1, 1), mode='replicate'),
                                     torch.tensor([[[.25, .5, .25]]], device=rho.device))[0, 0]
    half = torch.tanh(torch.tensor(beta/2))
    return .5+.5*torch.tanh(beta*(rho-.5))/half


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--focal', type=float, default=10.)
    parser.add_argument('--mesh', type=float, default=.05)
    parser.add_argument('--iterations', type=int, default=36)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--output', type=Path, default=Path('results/metalens-inverse-design'))
    args = parser.parse_args()
    lens = Lens(make_project(args.mesh, args.device), args.focal, args.device)
    torch.manual_seed(args.seed)
    theta = (.5*torch.randn(lens.pixels//2)).to(args.device).requires_grad_()
    optimizer = torch.optim.Adam([theta], lr=.1)
    history, started = [], time.perf_counter()
    for step in range(args.iterations):
        beta = 2.*2.**(5*step/args.iterations)              # the projection sharpens from 2 to 60
        optimizer.zero_grad()
        density = project_density(theta, beta)
        gain = lens.intensity(lens.run(density))/lens.scale
        grey = (4*density*(1-density)).mean()                    # 0 for a binary lens. Its weight grows, or grey pixels stay
        (-torch.log(gain)+3*step/args.iterations*grey).backward()
        optimizer.step()
        history.append(float(gain))
        print(f'{step:3d}  beta {beta:5.1f}  focal intensity {history[-1]:.2f} x the bare substrate, grey {float(grey):.2f}', flush=True)
    binary = (project_density(theta.detach(), 64.) > .5).float()
    summary, field = lens.report(binary)
    summary.update(history=history, seconds=time.perf_counter()-started)

    fine = Lens(make_project(args.mesh/2, args.device), args.focal, args.device)      # the same ridges on half the mesh
    summary['half_mesh'] = fine.report(binary)[0]
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output/'lens.npz', density=binary.cpu().numpy(), pixel_um=PIXEL, **field)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=1))
    print({k: v for k, v in summary.items() if k != 'history'})


if __name__ == '__main__':
    main()
