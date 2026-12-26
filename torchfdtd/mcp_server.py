"""Model Context Protocol server: TorchFDTD as tools for AI agents.

Start it over stdio with `torchfdtd mcp` after `pip install "torchfdtd[mcp]"`, or register
that command in an MCP client (Claude Code, Claude Desktop, Cursor, VS Code). The tools are
plain functions of this module, so they also work, and are tested, without the MCP package:
they validate and run a Project exactly as a workbench job does (torchfdtd.server).
Results are written under $TORCHFDTD_RESULTS/mcp (default ./results/mcp).
"""
from __future__ import annotations

import functools
from inspect import signature
import json
import os
import re
from pathlib import Path

from fastapi.encoders import jsonable_encoder

from . import __version__
from .models import Project, Region, demo_project
from .solver import hardware

EXAMPLES = {'waveguide': '2D silicon nitride waveguide with a source and two point monitors',
            'scatterer': '2D cylinder scattering',
            '3d': '3D dielectric sphere',
            'pmc': '3D cavity with a PMC wall'}
DOCS = 'https://github.com/hyoseokp/TorchFDTD'
CITATION = ('If results go into a paper, report or thesis, cite the TorchFDTD paper (arXiv:2609.30039, '
            'doi:10.48550/arXiv.2609.30039) and the software (doi:10.5281/zenodo.22928834); BibTeX is in the README '
            'section "Citing TorchFDTD" and in CITATION.cff.')
MAX_TRACE_VALUES = 200


def _json(value):
    from .server import _finite
    return jsonable_encoder(value, custom_encoder={float: _finite})


def results_root():
    root = Path(os.environ.get('TORCHFDTD_RESULTS', 'results')).resolve() / 'mcp'
    root.mkdir(parents=True, exist_ok=True)
    return root


def _stem(name, default):
    return re.sub(r'[^A-Za-z0-9_.-]', '_', name)[:64] or default


def _project(value):
    """A Project from its JSON object or from the path of a project file, such as project_from_gds saves."""
    if not isinstance(value, str):
        return Project.model_validate(value)
    if Path(value).suffix.lower() != '.json' or not Path(value).is_file():
        raise ValueError(f'{value} is not a saved project (.json).')
    return Project.load(value)


def environment() -> dict:
    """TorchFDTD version, the device a run would use, example names, documentation and how to cite."""
    return dict(version=__version__, hardware=hardware(), examples=EXAMPLES, documentation=DOCS,
                agent_guide=f'{DOCS}/blob/main/AGENTS.md', units='lengths and wavelengths in micrometres', citation=CITATION)


def example_project(name: str) -> dict:
    """A complete, runnable Project as JSON, to edit into the user's device. Names: waveguide, scatterer, 3d, pmc."""
    if name not in EXAMPLES:
        raise ValueError(f'Unknown example {name!r}; choose one of {", ".join(EXAMPLES)}.')
    return demo_project(name).model_dump(mode='json')


def project_schema() -> dict:
    """JSON schema of a Project: region, materials, structures, sources and monitors, with units and limits."""
    return Project.model_json_schema()


def validate_project(project: dict | str) -> dict:
    """Check a Project (JSON object or project file path) before running it: cells, memory estimate, time step,
    warnings and the execution mode."""
    from .server import validation_report
    report = validation_report(_project(project), results_root())
    report.pop('project', None)
    return _json(report)


def run_project(project: dict | str, name: str = 'run') -> dict:
    """Run a Project (JSON object or project file path) and return its summary, point-monitor spectra and flux
    spectra; the full result is saved as NPZ.

    Load the NPZ with torchfdtd.Result.load(path), which reads it without unpickling.
    """
    from .server import execute_project
    from .stability_checks import stability_warnings
    parsed = _project(project)
    root = results_root()
    result, execution = execute_project(parsed, root)
    path = root / f"{_stem(name, 'run')}.npz"
    result.save(path)
    summary = dict(result.summary, warnings=list(result.summary['warnings']) + stability_warnings(parsed))
    monitors = result.monitor_data(max_values=MAX_TRACE_VALUES) if len(result.times) > 1 else []
    return _json(dict(output=str(path), execution=execution, summary=summary, point_monitors=monitors,
                      flux_monitors=result.flux_data(max_values=MAX_TRACE_VALUES), citation=CITATION))


def flux_ratio(sample_result: str, sample_monitor: str, reference_result: str, reference_monitor: str) -> dict:
    """Signed flux through a field monitor of one run divided by the flux through a field monitor of a reference run.

    Use it for transmission normalised by a reference without the device, for example a bend's output arm against
    a straight guide: run both with the same sources, mesh, time step and step count, then pass the NPZ paths that
    run_project returned and the field-monitor names. The two planes may differ. A negative ratio means power crossed
    the plane against its normal. Frequencies where the reference flux is below 1% of its peak are marked invalid.
    For reflection with incident-field subtraction on identical planes, use torchfdtd.normalize_flux in Python.
    """
    import numpy as np
    from .solver import Result
    runs = []
    for path in (sample_result, reference_result):
        path = Path(path)
        if path.suffix.lower() not in ('.npz', '.h5', '.hdf5') or not path.is_file():
            raise ValueError(f'{path} is not a saved TorchFDTD result (.npz, .h5 or .hdf5).')
        runs.append(Result.load(path))
    sample, reference = runs
    a, b = sample.field_monitor(sample_monitor), reference.field_monitor(reference_monitor)
    if a['flux'] is None or b['flux'] is None:
        raise ValueError('Both field monitors need recorded flux.')
    if np.shape(a['frequency_hz']) != np.shape(b['frequency_hz']) or not np.allclose(a['frequency_hz'], b['frequency_hz'], rtol=1e-10, atol=0):
        raise ValueError('The two monitors must sample the same frequencies.')
    for label, first, second in (('sources', [s.model_dump() for s in sample.project.sources], [s.model_dump() for s in reference.project.sources]),
                                 ('mesh', sample.project.region.mesh, reference.project.region.mesh),
                                 ('step count', sample.summary['steps'], reference.summary['steps']),
                                 ('time step', sample.summary['dt_fs'], reference.summary['dt_fs'])):
        if first != second:
            raise ValueError(f'The sample and reference runs differ in their {label}; normalise only runs with the same {label}.')
    flux, ref = np.asarray(a['flux'], dtype=float), np.asarray(b['flux'], dtype=float)
    valid = np.abs(ref) >= 0.01 * np.abs(ref).max()
    ratio = np.where(valid, flux / np.where(valid, ref, 1.0), np.nan)
    return _json(dict(wavelength_um=(299792458.0 / np.asarray(a['frequency_hz']) * 1e6).tolist(), ratio=ratio.tolist(),
                      valid=valid.tolist(), sample_normal=a['normal_axis'], reference_normal=b['normal_axis']))


def python_script(project: dict | str) -> str:
    """The equivalent standalone Python script of a Project (JSON object or project file path), using the torchfdtd API."""
    return _project(project).python_script()


def inspect_gds(path: str) -> dict:
    """Cells of a GDS layout, to choose the cell, the layers and center_um of project_from_gds and the ports.

    Every cell lists its (layer, datatype) pairs, the extent of each pair in um, its text labels with their
    positions, which often mark the ports, and the cells it references. Coordinates are those of the file.
    """
    from .gds_service import MAX_UPLOAD_BYTES, inspect_gds as inspect
    path = Path(path)
    if path.suffix.lower() not in ('.gds', '.gdsii', '.gds2') or not path.is_file():
        raise ValueError(f'{path} is not a GDS file.')
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError('The GDS file exceeds 32 MB.')
    return _json(inspect(path.read_bytes()))


def project_from_gds(path: str, cell: str, layers: list[dict], materials: list[dict], region: dict,
                     center_um: tuple[float, float] = (0., 0.), unmapped: str = 'error', name: str = 'layout') -> dict:
    """Extrude the layers of a GDS cell into a 3D Project, save it and return its path for the other tools.

    layers: [{layer, datatype, z_min, z_max, material}] in um, optionally with sidewall_angle_deg from vertical, materials: [{name, index}] with the index at the
    wavelength. region: Region fields, at least size (three lengths), mesh and background_index (the cladding).
    The region is centred on the origin, and center_um is the GDS point placed there; put the core around z = 0.
    Let every waveguide with a port run straight out of the region. unmapped='report' skips other layers.
    """
    from .gds import GDSLayer, import_gds
    from .gds_service import SERVER_GDS_LIMITS
    region = Region.model_validate({**region, 'dimension': '3d'})
    layout = import_gds(path, cell=cell, layers=[GDSLayer(**row) for row in layers], unmapped=unmapped,
                        limits=SERVER_GDS_LIMITS, sidewall_z_nodes_um=region.mesh_nodes[2])
    shift = lambda point: (point[0]-center_um[0], point[1]-center_um[1], point[2])
    structures = [s.model_copy(update=dict(center=shift(s.center))) for s in layout.structures]
    project = Project.model_validate(dict(name=name[:100] or 'layout', region=region.model_dump(), materials=materials,
                                          structures=[s.model_dump() for s in structures], sources=[], monitors=[]))
    saved = results_root() / f"{_stem(name, 'layout')}.json"
    project.save(saved)
    return _json(dict(project=str(saved), structures=len(structures), shape=project.region.shape,
                      bounds_um=[[float(v) for v in shift(point)] for point in layout.report['bounds_um']],
                      ignored_geometry=layout.report['ignored_geometry']))


def waveguide_modes(project: dict | str, normal: str = 'x', coordinate_um: float = 0., wavelength_um: float = 1.55,
                    num_modes: int = 2, mesh_um: float | None = None) -> dict:
    """Modes of a waveguide cross-section of a 3D Project at x, y or z = coordinate_um: neff and polarization.

    electric_fraction tells TE-like modes (in-plane) from TM-like ones (z). mesh_um overrides the mesh of the project
    to check the convergence of neff in seconds, before any field simulation. A section holds at most 60,000 points,
    so check a fine mesh_um on a region that is small across the guide.
    """
    from .pic import waveguide_modes as solve
    return _json(solve(_project(project), normal=normal, coordinate_um=coordinate_um, wavelength_um=wavelength_um,
                       num_modes=num_modes, mesh_um=mesh_um))


def device_s_parameters(project: dict | str, ports: list[dict], wavelengths_um: list[float], num_modes: int = 1,
                        aperture_um: tuple[float, float] = (2., 1.5), name: str = 'sparameters') -> dict:
    """Complex S-parameters between the waveguide ports of a 3D photonic circuit element, saved as NPZ.

    ports: [{name, center_um: [x, y, z], orientation}], where orientation is the angle in degrees at which the port
    faces out of the device: 0, 90, 180 or 270. The guides must run straight from the ports out of the region.
    Keep every port at least 6 cells inside the PML along its guide: the mode is launched 4 cells outside the port.
    aperture_um is the (in-plane, z) window of a port and must hold its mode. power[f][i][j] is |S|^2 from channel j to
    channel i, phase_rad the phase, exp(+i beta L) for a straight guide, and s the complex value as [real, imaginary].
    neff is that of the launched mode with the grid's dispersion, so it differs from waveguide_modes on a coarse mesh.
    Port centres move to the nearest grid lines; ports returns where they are. Reflection is measured against a
    matched straight guide, so a straight guide gives exactly 0. The cost is two field simulations per channel and
    wavelength: seconds to minutes on a GPU, often 10 minutes or more on a CPU, without progress messages. Start
    with one wavelength. The result depends on the mesh, the phase most of all: repeat on a finer mesh, and scale
    pml_cells with it to keep the PML as thick. The sources and monitors of the project are not used. A resonator
    needs region.steps long enough for its ring-down: repeat with twice the steps.
    """
    import numpy as np
    from .pic import device_s_parameters as solve
    result = solve(_project(project), ports, wavelengths_um=wavelengths_um, num_modes=num_modes, aperture_um=aperture_um)
    path = results_root() / f"{_stem(name, 'sparameters')}.npz"
    np.savez(path, wavelength_um=result.wavelength_um, s=result.s, port=[c[0] for c in result.channels],
             mode=[c[1] for c in result.channels], neff=result.neff, mesh_um=result.mesh_um, steps=result.steps,
             port_name=[p.name for p in result.ports], port_center_um=[p.center_um for p in result.ports])
    return _json(dict(output=str(path), channels=result.channels, wavelength_um=result.wavelength_um.tolist(),
                      s=np.stack((result.s.real, result.s.imag), -1).tolist(), power=(abs(result.s)**2).tolist(), phase_rad=np.angle(result.s).tolist(),
                      column_power=result.column_power.tolist(), neff=result.neff.tolist(), reciprocity_error=result.reciprocity_error,
                      ports=[dict(name=p.name, center_um=p.center_um, size_um=p.size_um) for p in result.ports],
                      shape=result.shape, mesh_um=result.mesh_um, steps=result.steps, device=result.device, citation=CITATION))


TOOLS = (environment, example_project, project_schema, validate_project, run_project, flux_ratio, python_script,
         inspect_gds, project_from_gds, waveguide_modes, device_s_parameters)


def _reporting(tool, error_type):
    """The tool with its exceptions as ToolError: mcp 2 hides the message of any other exception from the client."""
    @functools.wraps(tool)
    def call(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except Exception as error:
            raise error_type(str(error) or type(error).__name__) from error
    return call


def build_server():
    try:
        from mcp.server.mcpserver import MCPServer as Server     # mcp 2
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:
        from mcp.server.fastmcp import FastMCP as Server         # mcp 1
        from mcp.server.fastmcp.exceptions import ToolError
    version = dict(version=__version__) if 'version' in signature(Server.__init__).parameters else {}
    server = Server('torchfdtd', instructions=(
        'TorchFDTD is a GPU FDTD electromagnetic simulator for photonics (lengths in micrometres). Start from '
        'example_project, edit the structures, sources and monitors, call validate_project, then run_project. '
        'For transmission, also run a reference without the device and call flux_ratio. Check the result on a finer '
        'mesh before quoting numbers. For photonic integrated circuits, build a 3D project (project_from_gds reads a '
        'layout), check the guide with waveguide_modes and get complex port S-parameters from device_s_parameters, '
        'which launches the guided modes itself. The sources of run_project are point, plane (sheet) and TFSF. Use '
        'python_script to hand the user a reproducible script. ' + CITATION), **version)
    for tool in TOOLS:
        server.tool()(_reporting(tool, ToolError))
    return server


def main():
    try:
        server = build_server()
    except ImportError as exc:
        raise SystemExit('The MCP server needs the optional dependency: pip install "torchfdtd[mcp]"') from exc
    server.run()


if __name__ == '__main__':
    main()
