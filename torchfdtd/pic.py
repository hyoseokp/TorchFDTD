"""Photonic integrated circuits: guided modes and port S-parameters of a Project.

``waveguide_modes`` solves one cross-section. ``device_s_parameters`` places ports on
the waveguides of a device, runs ``ModeBranchNetwork`` once per wavelength and returns
the complex S matrix. The geometry is the Project's own, drawn by hand or read from GDS
with ``import_gds``.
"""
import math
from types import SimpleNamespace

import numpy as np
import torch

from .models import Project, Source
from .solver import C0, voxelize

FACING = {0: (0, 1), 90: (1, 1), 180: (0, -1), 270: (1, -1)}   # outward angle: (axis, sign)
MAX_SECTION_POINTS = 60_000


def _checked(project):
    project = Project.model_validate(project.model_dump() if isinstance(project, Project) else project)
    if project.region.dimension != '3d':
        raise ValueError('Waveguide modes and ports need a 3D project.')
    used = {s.material for s in project.structures if s.enabled}
    if any(m.model != 'dielectric' or m.oscillators for m in project.materials if m.name in used):
        raise ValueError('Waveguide modes and ports need nondispersive materials: enter the index at the wavelength.')
    return project


def waveguide_modes(project, *, normal='x', coordinate_um=0., wavelength_um=1.55, num_modes=2, mesh_um=None):
    """Modes of the project's cross-section at one plane: effective index and polarization.

    The section is sampled like the solver samples it, at the project's own steps, or at
    ``mesh_um`` along both axes to check convergence. ``electric_fraction`` is the share of the transverse
    |E|^2 along each axis. ``guided`` means that neff is above the background index.
    """
    from .mode_network_project import _section
    from .mode_ports import solve_waveguide_modes
    project = _checked(project)
    region = project.region
    if mesh_um is None and region.mesh_type != 'uniform':
        raise ValueError('The mode solver needs a uniform section: pass mesh_um for a project with a nonuniform mesh.')
    if mesh_um is not None and not (math.isfinite(mesh_um) and mesh_um > 0):
        raise ValueError('mesh_um must be positive.')
    w = 'xyz'.index(normal)
    axes = (w+1) % 3, (w+2) % 3
    steps = tuple(region.axis_steps[a] if mesh_um is None else mesh_um for a in axes)
    shape = tuple(round(region.actual_size[a]/step) for a, step in zip(axes, steps))
    if math.prod(shape) > MAX_SECTION_POINTS:
        raise ValueError(f'The {shape[0]} x {shape[1]} section exceeds {MAX_SECTION_POINTS} points; '
                         'use a smaller region or a coarser mesh.')
    modes = solve_waveguide_modes(_section(project, normal, coordinate_um), shape=shape, spacing_um=steps,
                                  wavelength_um=wavelength_um, normal=normal, num_modes=num_modes, precision='float64')
    rows = []
    for index, mode in enumerate(modes):
        energy = [float((abs(mode.fields[..., a])**2).sum()) for a in axes]
        rows.append(dict(index=index, neff=float(mode.neff), guided=float(mode.neff) > region.background_index,
                         electric_fraction={'xyz'[a]: e/sum(energy) for a, e in zip(axes, energy)}))
    return dict(wavelength_um=wavelength_um, normal=normal, coordinate_um=coordinate_um, mesh_um=list(steps),
                shape=list(shape), modes=rows)


def _mode_port(region, port, aperture_um, num_modes, source_cells):
    """A ModePort on the grid: the plane moves to an E node, the aperture edges to cell edges."""
    from .mode_branches import ModePort
    try:
        axis, outward = FACING[port['orientation'] % 360]
        name, center = port['name'], [float(v) for v in port['center_um']]
    except (KeyError, TypeError) as error:
        raise ValueError("A port needs name, center_um and orientation: the outward angle 0, 90, 180 or 270.") from error
    if len(center) != 3:
        raise ValueError('center_um needs x, y and z.')
    size, spans = [0., 0., 0.], {1-axis: aperture_um[0], 2: aperture_um[1]}
    for a in range(3):
        nodes = region.mesh_nodes[a]
        near = lambda v: float(nodes[int(np.argmin(abs(nodes-v)))])
        if a == axis:
            center[a] = near(center[a])
        else:
            low, high = near(center[a]-spans[a]/2), near(center[a]+spans[a]/2)
            center[a], size[a] = (low+high)/2, high-low
    placed = ModePort(name, 'xyz'[axis], -outward, tuple(center), tuple(size), source_cells*region.axis_steps[axis],
                      tuple(range(num_modes)))
    for a in range(3):
        low, high = region.interior_bounds(a)
        middle = placed.source_coordinate_um if a == axis else center[a]
        if a == axis:
            margin = 2*region.axis_steps[a]     # the launch needs two interior cells beside its plane
            if middle-margin < low-1e-7 or middle+margin > high+1e-7:
                raise ValueError(f"Port {name} launches at {'xyz'[a]} = {middle:.3f} um, {source_cells} cells outside the port, and needs "
                                 f'two more cells before the PML, but the region without PML is {low:.3f} to {high:.3f}. Move the port '
                                 f'inwards or enlarge the region.')
        if middle-size[a]/2 < low-1e-7 or middle+size[a]/2 > high+1e-7:
            raise ValueError(f"Port {name} needs {middle-size[a]/2:.3f} to {middle+size[a]/2:.3f} um along {'xyz'[a]}, but the "
                             f'region without PML is {low:.3f} to {high:.3f}. Enlarge the region or reduce aperture_um.')
    return placed


def _grid_section(region, epsilon, port):
    """The port's cross-section read from the voxelized device, so both agree in every cell."""
    w, (u, v) = port.axis, port.transverse_axes
    plane = np.moveaxis(epsilon.take(int(np.argmin(abs(region.mesh_nodes[w]-port.center_um[w]))), axis=w),
                        (0, 1), (0, 1) if u < v else (1, 0))

    def section(a, b):
        # In half cells an E component sits at an odd index along its own axis and an even one across it.
        i, j = (np.rint(2*(np.asarray(x)-region.mesh_nodes[axis][0])/region.axis_steps[axis]).astype(int)
                for x, axis in ((a, u), (b, v)))
        i, j = np.broadcast_arrays(i, j)
        return plane[i//2, j//2, np.where(i % 2 == 1, u, np.where(j % 2 == 1, v, w))]
    return section


def device_s_parameters(project, ports, *, wavelengths_um=(1.55,), num_modes=1, aperture_um=(2., 1.5),
                        source_cells=4, on_progress=None):
    """Complex S matrix between waveguide ports of a 3D Project, one network solve per wavelength.

    Each port is a mapping with ``name``, ``center_um`` and ``orientation``, the angle in
    degrees at which the port faces out of the device: 0 (+x), 90 (+y), 180 (-x) or 270 (-y).
    From one cell inside the port to the region face the waveguide must run straight.
    ``aperture_um`` is the (in-plane, z) window of every port. It must hold the mode, and
    the windows of two ports must not overlap.

    ``s[f, i, j]`` is the outgoing amplitude in channel i for unit power entering channel j,
    with the phase exp(+i beta L) of a straight guide. A channel is (port name, mode index).
    ``neff[f, i]`` is the index of the launched mode on the 3D grid, which is where beta comes from.
    The project's sources and monitors are not used. Materials are sampled as a staircase.
    ``region.steps`` is raised, if needed, to the pulse plus one transit; a resonator needs more.
    """
    from .cuda_kernels import fused_kernels_available
    from .differentiable import AdjointOptions
    from .memory_profile import host_memory
    from .mode_branches import ModeBranchNetwork
    project = _checked(project)
    used = {s.material for s in project.structures if s.enabled}
    project.materials = [m for m in project.materials if m.name in used]
    wavelengths = [float(v) for v in wavelengths_um]
    if not wavelengths or not all(math.isfinite(v) and v > 0 for v in wavelengths):
        raise ValueError('Provide at least one positive wavelength.')
    region = project.region
    if region.mesh_type != 'uniform':
        raise ValueError('Ports need a uniform mesh.')
    region.material_sampling, region.interface_method, region.precision = 'yee', 'staircase', 'float32'
    placed = [_mode_port(region, p, aperture_um, num_modes, source_cells) for p in ports]
    if len(placed) < 2:
        raise ValueError('Provide at least two ports.')
    index = max([region.background_index, *(m.instantaneous_epsilon**.5 for m in project.materials)])
    # Eight pulse widths, then the in-plane size of the region at 1.5 times the largest index as group index.
    seconds = (8*2*max(wavelengths)+1.5*index*sum(region.actual_size[:2]))*1e-6/C0
    region.steps = max(region.steps, math.ceil(seconds/region.time_step))
    first = placed[0]
    template = Source(id='port-pulse', name='Port pulse', kind='plane', normal=first.normal, pulse_cycles=2,
                      center=first.center_um, size=first.size_um)
    project.sources, project.monitors = [template], []
    device = region.backend
    if device == 'auto':
        device = 'cuda' if fused_kernels_available() else 'cpu'
    grid = voxelize(project)[0]
    sections = {p.name: _grid_section(region, grid, p) for p in placed}
    epsilon = torch.tensor(grid, device=device)
    budget = int(host_memory()['available_bytes'] or 2**34)
    matrices, power, neff = [], [], []
    for number, wavelength in enumerate(wavelengths):
        template.wavelength = wavelength
        network = ModeBranchNetwork(project, placed, options=AdjointOptions(checkpoints=0), num_modes=num_modes,
                                    port_permittivities=sections, network_budget_bytes=budget)
        with torch.no_grad():
            result = network(epsilon)
        matrices.append(result.s.cpu().numpy())
        power.append(result.report['column_power'])
        neff.append([launch.mode.beta_per_um*wavelength/(2*np.pi) for launch in network._launches])
        if on_progress is not None:
            on_progress(dict(completed=number+1, total=len(wavelengths), wavelength_um=wavelength))
    s = np.array(matrices)
    return SimpleNamespace(wavelength_um=np.array(wavelengths), channels=network.channels, s=s, neff=np.array(neff),
                           column_power=np.array(power), reciprocity_error=float(abs(s-s.transpose(0, 2, 1)).max()),
                           ports=placed, shape=region.shape, mesh_um=list(region.axis_steps), steps=region.steps, device=device)
