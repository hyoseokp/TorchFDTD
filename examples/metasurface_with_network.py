"""Train a metasurface and a neural network together: a spectrometer that a small decoder reads.

Six silicon nitride ridges per period spread light of six wavelengths over eight detector pixels. A network
recovers the spectrum from the noisy pixel signals. The loss of the network goes back through the pixels, the
field solver and the ridge edges, so one loss trains both. Each update needs one forward run and one adjoint run
for all wavelengths and all training spectra, because the pixel response is linear in the spectrum.

python examples/metasurface_with_network.py                 # CPU, a few minutes
python examples/metasurface_with_network.py --device cuda   # needs torchfdtd[cuda-kernels]
"""
import argparse

import torch

from torchfdtd import (AdjointOptions, Boundaries, BoundaryFace, DifferentiableSimulation, FieldMonitor, Project,
                       Region, Source)

WAVELENGTHS = torch.linspace(.45, .65, 6)                # um
PERIOD, HEIGHT, PIXELS, RIDGES = 2.4, .6, 8, 6
NARROWEST, SHIFT = .06, .04                              # um, of a ridge or a gap; largest move of a ridge
EPS_SIN = 2.0**2


class Ridges(torch.nn.Module):
    """Widths and positions of the ridges; any value of the parameters is a layer that keeps NARROWEST."""
    def __init__(self):
        super().__init__()
        self.width, self.shift = (torch.nn.Parameter(torch.randn(RIDGES)) for _ in range(2))

    def edges(self):
        pitch = PERIOD/RIDGES
        width = NARROWEST+(pitch-2*NARROWEST-2*SHIFT)*torch.sigmoid(self.width)
        center = (torch.arange(RIDGES, device=width.device)+.5)*pitch+SHIFT*torch.tanh(self.shift)
        return center-width/2, center+width/2

    def forward(self, cells):
        """Filled fraction of each cell along x. It changes smoothly as an edge moves through a cell."""
        left, right = self.edges()
        mesh = PERIOD/cells
        x = torch.arange(cells, device=left.device)[:, None]*mesh
        return ((torch.minimum(x+mesh, right)-torch.maximum(x, left)).clamp(min=0)/mesh).sum(1)


class Camera(torch.nn.Module):
    """Power on each detector pixel per unit incident power, [wavelength, pixel]."""
    def __init__(self, device, mesh=.025):
        super().__init__()
        periodic = BoundaryFace(kind='periodic')
        project = Project(
            region=Region(dimension='2d', size=(PERIOD, 4., mesh), mesh=mesh, pml_cells=round(.5/mesh), steps=round(40/mesh),
                          precision='float32', backend=device, material_sampling='yee',
                          boundaries=Boundaries(x_min=periodic, x_max=periodic)),
            sources=[Source(kind='plane', normal='y', center=(0, -1.3, 0), size=(PERIOD, 0, mesh), component='Ez',
                            wavelength=.54, pulse_cycles=1.5)],
            monitors=[FieldMonitor(id='pixels', normal='y', center=(0, 1.4, 0), size=(PERIOD, 0, mesh), inherit_apodization=False)])
        self.model = DifferentiableSimulation(project, AdjointOptions(checkpoints=40), observation='plane')
        self.frequency = (299792458e6/WAVELENGTHS.double()).tolist()
        self.shape = project.region.shape
        rows = torch.as_tensor(project.region.mesh_nodes[1][:self.shape[1]], device=device)
        self.layer = ((rows > -.8-mesh/4) & (rows < -.8+HEIGHT-mesh/4)).float()[None, :, None]
        with torch.no_grad():
            self.incident = self.power(torch.ones(self.shape, device=device)).sum(1, keepdim=True)

    def power(self, epsilon):
        plane = self.model(epsilon, self.frequency)['pixels']
        flux = plane.poynting()*plane.weights
        return flux.reshape(len(self.frequency), PIXELS, -1).sum(-1)

    def forward(self, ridges):
        return self.power(1+(EPS_SIN-1)*ridges(self.shape[0])[:, None, None]*self.layer)/self.incident


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--iterations', type=int, default=24)
    parser.add_argument('--noise', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    camera, ridges = Camera(args.device), Ridges().to(args.device)
    decoder = torch.nn.Sequential(torch.nn.Linear(PIXELS, 64), torch.nn.GELU(), torch.nn.Linear(64, len(WAVELENGTHS))).to(args.device)
    optics = torch.optim.Adam(ridges.parameters(), lr=.2)
    network = torch.optim.Adam(decoder.parameters(), lr=3e-3)

    def loss_of(response, batch=4096):
        spectra = torch.rand(batch, len(WAVELENGTHS), device=args.device)
        signal = spectra@response                         # [batch, pixel]
        return (decoder(signal+args.noise*torch.randn_like(signal))-spectra).square().mean()

    def train_network(response, updates):
        for _ in range(updates):
            network.zero_grad()
            loss_of(response).backward()
            network.step()

    def report(name, response):
        with torch.no_grad():
            print(f'{name:28s} rms error {float(loss_of(response, 65536))**.5:.4f}  transmission {float(response.sum(1).mean()):.2f}', flush=True)

    with torch.no_grad():
        start = camera(ridges)
    train_network(start, 2000)
    report('network only, start layer', start)            # the baseline: what the network does without the optics
    for step in range(1, args.iterations+1):
        optics.zero_grad()
        response = camera(ridges)
        torch.log(loss_of(response)).backward()           # network, noise and field solver
        optics.step()
        train_network(response.detach(), 100)             # the network is cheap: many updates on the same optics
        if step % 4 == 0:
            report(f'both, update {step}', response.detach())
    for mesh in (.025, .0125):                            # the final layer, and the same layer on half the mesh
        with torch.no_grad():
            response = Camera(args.device, mesh)(ridges)
        train_network(response, 2000)
        report(f'final layer, mesh {mesh*1000:g} nm', response)
    left, right = ridges.edges()
    print('ridges (um):', '  '.join(f'{a:.3f}-{b:.3f}' for a, b in zip(left.tolist(), right.tolist())))


if __name__ == '__main__':
    main()
