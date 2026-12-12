"""A dielectric sheet experiment in micrometres. Run with python examples/hodge.py."""

import math

import torch
from torchfdtd import Project, Region, Source, FieldMonitor
from torchfdtd.hodge import HodgeSimulation


def project(backend="cpu"):
    periodic = {key: {"kind": "periodic"} for key in ("x_min", "x_max", "y_min", "y_max")}
    return Project(
        region=Region(
            dimension="3d",
            size=(0.60, 0.60, 1.80),
            mesh=0.06,
            steps=150,
            pml_cells=4,
            boundaries=periodic,
            backend=backend,
            material_sampling="yee",
            courant_factor=0.42 * math.sqrt(3),
            run_control={"divergence_check": False},
        ),
        sources=[
            Source(
                kind="plane",
                normal="z",
                size=(0.60, 0.60, 0),
                center=(0, 0, -0.48),
                component="Ex",
                pulse="broadband",
                time_definition="wavelength",
                wavelength_start=0.48,
                wavelength_stop=0.68,
            )
        ],
        monitors=[
            FieldMonitor(
                normal="z",
                size=(0.60, 0.60, 0),
                center=(0, 0, 0.48),
                record_fields=("Ex", "Ey"),
                record_flux=False,
                record_poynting=(),
                spectrum={
                    "sampling": "frequency",
                    "wavelength_start": 0.48,
                    "wavelength_stop": 0.68,
                    "frequency_points": 3,
                    "apodization": "none",
                },
            )
        ],
    )


if __name__ == "__main__":
    with torch.no_grad():
        sim = HodgeSimulation.from_project(project())
        print(sim.grid.wavelengths, sim.run()[0, :, 0].abs().mean((-2, -1)))
