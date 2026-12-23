"""Reflection of a CPML and of an absorber layer for plane waves and for waves that decay towards the layer.

Run python -m benchmarks.absorber_layer [--layers 48] [--cells 20]. No time stepping: the two outward waves of one
transverse wave number are followed through the coefficients that the solver holds for a face (PEC behind the layer,
vacuum in front of it), so the numbers hold for the discrete equations. Columns: the reflected power at angles to the
face normal, its mean over directions with evenly spread transverse wave vectors (such as the diffraction orders of a
large period), and the largest feedback: the power that returns from the layer for a wave that decays towards it, in
units of its decay constant times |E|^2 at the layer. A positive value is energy that the layer supplies."""
from __future__ import annotations

import argparse

import fdtd
import numpy as np

from torchfdtd import Boundaries, BoundaryFace, Region
from torchfdtd.boundaries import CURL_TERMS, YeeGrid, chosen_absorber_faces

ANGLES = 0, 30, 45, 60, 75


def lower_layer(layers, **face):
    """Loss and CPML rows (b, c, 1/kappa) of a lower face at the (integer, half) nodes from the wall on, and the Courant number."""
    face = BoundaryFace(layers=layers, **face)
    region = Region(dimension='2d', size=(.5, .1*(2*layers+8), .1), mesh=.1, backend='cpu', precision='float64', boundaries=Boundaries(
        x_min=BoundaryFace(kind='periodic'), x_max=BoundaryFace(kind='periodic'), y_min=face, y_max=face))
    fdtd.set_backend('numpy')
    fdtd.backend.float = np.float64
    grid = YeeGrid(region, chosen_absorber_faces(region))
    loss = grid.absorber[1] if grid.absorber else (np.zeros(region.shape[1]),)*2
    rows = np.zeros((2, layers+4, 3))
    rows[:, :, 2] = 1
    component = next(term[1] for term in CURL_TERMS if term[0] == 1)
    for half in (False, True):
        for part in grid.cpml.get((half, 1, component), []):
            if part['side'] == 0:
                start = part['slice'][1].start+(not half)       # the backward derivative starts at node 1
                values = np.asarray(part['profile']).reshape(3, -1).T
                rows[int(half), start:start+len(values)] = values
    return [np.asarray(values)[:layers+4] for values in loss], rows, float(grid.courant_number)


def reflection(layer, frequency, transverse):
    """Amplitudes (E along the face, H along the face) of the reflected waves at the edge of the layer.

    frequency: phase per time step. transverse: squared wave number along the face (discrete, cells^-2)."""
    loss, rows, courant = layer
    edge = len(loss[0])-4
    turn = np.exp(-1j*frequency)
    # e^{iwt}: (1+s) F(n+1) - (1-s) F(n) = courant*curl, and a stretched derivative d*(1/kappa + c/(1-b/e^{iwt})).
    rate = [[(2j*np.sin(frequency/2)+2*s*np.cos(frequency/2))/courant for s in values] for values in loss]
    stretch = [[k+c/(1-b*turn) for b, c, k in values] for values in rows]
    vacuum = (2/courant*np.sin(frequency/2))**2
    out = []
    # E along the face at integer nodes, zero at the wall; flux = its stretched difference over the rate of H.
    last, value = np.zeros_like(turn), np.ones_like(turn)
    flux = stretch[1][0]*(value-last)/rate[1][0]
    for k in range(1, edge+2):
        flux = flux+(rate[0][k]+transverse/rate[0][k])*value/stretch[0][k]
        last, value = value, value+flux*rate[1][k]/stretch[1][k]
        size = np.abs(value)
        last, value, flux = last/size, value/size, flux/size
    out.append((last, value, 0))
    # H along the face at half nodes; flux = E along the face, zero at the wall.
    last = value = np.ones_like(turn)
    flux = np.zeros_like(turn)
    for k in range(edge+1):
        flux = flux+(rate[1][k]+transverse/rate[1][k])*value/stretch[1][k]
        last, value = value, value+flux*rate[0][k+1]/stretch[0][k+1]
        size = np.abs(value)
        last, value, flux = last/size, value/size, flux/size
    out.append((last, value, .5))
    # Beyond the layer the field is A u^m + B u^-m with u + 1/u = 2 + transverse - vacuum and |u| >= 1.
    half = (transverse-vacuum)/2
    u = np.where(half > 0, 1+half+np.sqrt(np.maximum(half*(half+2), 0)), 1+half+1j*np.sqrt(np.maximum(-half*(half+2), 0)))
    waves = []
    for at_edge, beyond, shift in out:
        # at_edge at node edge+1 (E) or edge+1/2 (H): in units of the incident wave at the edge of the layer.
        incident = (beyond-at_edge/u)/(u-1/u)
        waves.append((at_edge-incident)/incident*u**(2*(1-shift)))
    return waves


def row(name, layer, cells):
    courant = layer[2]
    frequency = 2*np.arcsin(courant*np.sin(np.pi/cells))                   # a wave of `cells` cells along an axis
    vacuum = (2*np.sin(np.pi/cells))**2
    power = lambda squared: np.max([np.abs(r)**2 for r in reflection(layer, np.full(squared.shape, frequency), squared)], axis=0)
    angles = power(vacuum*np.sin(np.radians(ANGLES))**2)
    mean = np.mean([np.abs(r)**2 for r in reflection(layer, np.full(400, frequency), vacuum*(np.arange(400)+.5)/400)])
    near = np.linspace(.8, 1.2, 9)*frequency
    omega, decay = (v.ravel() for v in np.meshgrid(near, np.geomspace(1e-5, 1.5, 700)))
    squared = (2/courant*np.sin(omega/2))**2+4*np.sinh(decay/2)**2
    feedback = max(float(np.imag(r).max()) for r in reflection(layer, omega, squared))
    print(f'| {name} | '+' | '.join(f'{v:.1e}' for v in (*angles, mean))+f' | {feedback:.1e} |', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', type=int, default=48)
    parser.add_argument('--cells', type=float, default=20, help='cells per wavelength')
    args = parser.parse_args()
    print('| Layer | '+' | '.join(f'{a} deg' for a in ANGLES)+' | Mean | Largest feedback |')
    print('|---|'+'---:|'*(len(ANGLES)+2))
    n = args.layers
    row(f'CPML, {n} cells', lower_layer(n), args.cells)
    row(f'CPML, {n} cells, alpha 0.3, sigma_scale 2', lower_layer(n, alpha=.3, sigma_scale=2), args.cells)
    for cells, tau in ((n, 2), (n, 3), (n, 4), (n, 6), (n, None), (n//2, 3), (2*n, 3)):
        scale = 1 if tau is None else tau*(cells+1)*4/(40*cells)
        row(f'Absorber, {cells} cells, sigma_scale {scale:.3g}', lower_layer(cells, absorber=True, sigma_scale=scale), args.cells)


if __name__ == '__main__':
    main()
