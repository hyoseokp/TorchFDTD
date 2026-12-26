"""Power in the diffraction orders of a 2D dielectric grating.

Bars of index 2, 0.8 um wide and 0.6 um high, repeat every 2 um along x in air. A plane wave of 1.55 um travels along
+y with E along the bars. An air run with the same planes gives the incident power, so the values are efficiencies.

For inverse design, pass the planes of DifferentiableSimulation(project, options, observation='plane') to the same
diffraction_efficiency call: it keeps the gradient (docs/RADIATION.md). Gradients need interface_method='staircase'.
"""
import argparse
import json

from torchfdtd import (Boundaries, BoundaryFace, FieldMonitor, Material, Project, Region, Simulation, Source, SpectrumSettings,
                       Structure, diffraction_efficiency, native_radiation_plane)

PERIOD, WIDTH, HEIGHT, INDEX, WAVELENGTH = 2., .8, .6, 2., 1.55
C0 = 299792458.
FIELDS = ('Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz')


def make_project(mesh=.04, path_um=300., backend='auto'):
    periodic = BoundaryFace(kind='periodic')
    spectrum = SpectrumSettings(sampling='custom', custom_frequencies_hz=[C0/(WAVELENGTH*1e-6)], apodization='none')
    # Each plane spans one full period in the air between the bar and the PML.
    planes = [FieldMonitor(id=name, name=name, normal='y', center=(0, y, 0), size=(PERIOD, 0, 1), record_fields=FIELDS,
                           spectrum=spectrum) for name, y in (('reflected', -.88), ('transmitted', .88))]
    # At most 50 PML cells: below a mesh of 16 nm the layer gets thinner than 0.8 um.
    project = Project(
        name='Grating orders',
        region=Region(size=(PERIOD, 5.2, 1), mesh=mesh, pml_cells=min(50, round(.8/mesh)), backend=backend,
                      material_sampling='yee', interface_method='subpixel', snapshot_interval=10000,
                      boundaries=Boundaries(x_min=periodic, x_max=periodic)),
        materials=[Material(name='bar', index=INDEX)],
        structures=[Structure(name='bar', size=(WIDTH, HEIGHT, 1), material='bar')],
        sources=[Source(kind='plane', normal='y', center=(0, -1.4, 0), size=(PERIOD, 0, 0), wavelength=WAVELENGTH, pulse_cycles=3)],
        monitors=planes)
    # Long enough for slow resonances: light travels path_um. Repeat with a longer path to check.
    project.region.steps = round(path_um*1e-6/C0/project.region.time_step)
    return project


def order_efficiencies(project, orders=(-1, 0, 1)):
    """{'T': {order: efficiency}, 'R': {...}} of a project from make_project."""
    air = Project.model_validate(project.model_dump())
    air.structures = []
    runs = [Simulation(p).run(monitors_only=True) for p in (project, air)]
    result = {}
    for key, name, options in (('T', 'transmitted', {}), ('R', 'reflected', dict(direction='backward', subtract_incident=True))):
        sample, reference = (native_radiation_plane(run.field_monitor(name)) for run in runs)
        values = diffraction_efficiency(sample, reference, list(orders), period_um=PERIOD, **options)[0]
        result[key] = dict(zip(orders, values.tolist()))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh', type=float, default=.04)
    parser.add_argument('--backend', default='auto', choices=['auto', 'cpu', 'cuda'])
    args = parser.parse_args()
    result = order_efficiencies(make_project(args.mesh, backend=args.backend))
    print(json.dumps(dict(result, total=sum(result['T'].values())+sum(result['R'].values())), indent=2))


if __name__ == '__main__':
    main()
