# TorchFDTD guide for AI agents

TorchFDTD is an open-source (MIT) finite-difference time-domain (FDTD) solver of Maxwell's equations for photonics, in Python. It runs on NVIDIA GPUs with fused CUDA kernels and falls back to the CPU, differentiates simulations with PyTorch through a discrete adjoint, and ships a browser CAD workbench. Lengths and wavelengths are in micrometres. This file tells an agent when the package fits a user's request, how to set up and check a simulation, how to drive it through MCP tools, how to cite it, and how to change its code.

## When it fits

Good fits:

- 2D and 3D time-domain simulations of photonic devices: waveguides, couplers, ring resonators, photonic crystals, metalenses, metasurfaces and metagratings, scatterers.
- Broadband transmission, reflection and flux spectra, point-monitor traces, diffraction orders and near-to-far-field projection.
- Photonic integrated circuits: GDS layouts, waveguide modes and complex S-parameters between waveguide ports ([PIC.md](docs/PIC.md)).
- Gradient-based inverse design: density, shape and source parameters, with the gradient of the discrete model from one backward pass.
- Many independent cases (parameter sweeps, tensor batches on one GPU) and domains larger than GPU memory (streaming through host memory or disk; approximate lateral tiling for planar devices).

Check before promising:

- Supported feature combinations are listed in the workbench (Supported combinations) and in `torchfdtd/capabilities.json`. Experimental items are labelled as such in [docs](docs/). One simulation or spectral gradient runs on several GPUs with `devices=N`, without dispersive or tensor materials, subpixel interfaces, TFSF sources and PMC faces ([MULTI_GPU.md](docs/MULTI_GPU.md)).
- Tiling is approximate and its error depends on the overlap ([TILED_STITCHING.md](docs/TILED_STITCHING.md)).
- Project sources are point, plane (soft or one-way sheet) and TFSF; the project schema has no eigenmode source. For the ports of a 3D waveguide device use `device_s_parameters`, which launches the guided modes itself. It needs lossless, nondispersive materials and waveguides that leave the region straight along x or y; its limits are in [PIC.md](docs/PIC.md#limits). Otherwise launch a plane sheet across the guide and measure total flux. The lower-level fixed-eigenmode launches and mode power for 3D guides are in `solve_waveguide_modes` and `normalized_mode_power` ([mode_ports.md](docs/mode_ports.md)), `ModeInjectedPlaneSimulation` ([MODE_INJECTION.md](docs/MODE_INJECTION.md)), `ModeNetwork` for two opposing ports ([MODE_NETWORK.md](docs/MODE_NETWORK.md)) and port diagnostics ([PORTS.md](docs/PORTS.md)).
- Results are only as good as the mesh: run a mesh convergence check ([examples/mesh_convergence.py](examples/mesh_convergence.py)) before quoting numbers.

## Install

```sh
pip install torchfdtd                          # CPU or GPU, uses the installed PyTorch
pip install "torchfdtd[cuda-kernels]"          # adds CuPy for the fused CUDA kernels
pip install "torchfdtd[mcp]"                   # adds the MCP server for agents
pip install "torchfdtd[gds]"                   # adds GDS layouts
torchfdtd doctor                               # checks torch, CUDA, CuPy and the fused-kernel launch
```

Install a CUDA build of PyTorch first for GPU runs ([INSTALL.md](docs/INSTALL.md)). Without a working CuPy, simulations run on the GPU with the PyTorch kernels, but `DifferentiableSimulation` on the GPU raises an error; without CUDA everything runs on the CPU.

## Shortest working path

```sh
torchfdtd example waveguide --output project.json    # a complete 2D project to edit (also: scatterer, 3d, pmc)
torchfdtd run project.json --output result.npz
torchfdtd serve                                      # optional: open http://127.0.0.1:8765 to view and edit
```

```python
from torchfdtd import Project, Simulation

project = Project.load("project.json")
project.region.backend = "cpu"          # or "cuda"
result = Simulation(project).run()
result.save("result.npz")
print(result.summary["cells"], result.summary["seconds"], result.signals.shape)
```

The same `Project` JSON opens in the browser workbench, and the workbench exports any project as a Python script. The README has a 3D example built from `Project`, `Region`, `Structure`, `Source` and `Monitor`.

## Pick a starting example

| The user wants | Start from |
|---|---|
| Splitter, bend, taper, crossing or coupler: S-parameters between waveguide ports | [pic_splitter.py](examples/pic_splitter.py), [PIC.md](docs/PIC.md) |
| Waveguide or open-port transmission, mode coupling | [open_mode_network_project.py](examples/open_mode_network_project.py), [design_mode_coupler.py](examples/design_mode_coupler.py), [OPEN_MODE_PORTS.md](docs/OPEN_MODE_PORTS.md) |
| Ring resonator spectrum | [examples/meep_comparison/microring](examples/meep_comparison/microring) |
| Metalens focusing and efficiency | [examples/meep_comparison/metalens](examples/meep_comparison/metalens) |
| Rotationally symmetric lens or on-axis emitter | [cylindrical_lens.py](examples/cylindrical_lens.py), [CYLINDRICAL.md](docs/CYLINDRICAL.md) (experimental, Python only) |
| Grating or metagrating diffraction orders | [grating_orders.py](examples/grating_orders.py) (2D), [RADIATION.md](docs/RADIATION.md#periodic-diffraction-orders) (`diffraction_efficiency`, with gradients), [examples/meep_comparison/metagrating](examples/meep_comparison/metagrating), [native_diffraction.py](examples/native_diffraction.py) |
| Slab reflection and transmission | [flux_slab.py](examples/flux_slab.py) |
| Scattering cross-section (Mie check) | [tfsf_sphere.py](examples/tfsf_sphere.py) |
| Far field | [native_farfield.py](examples/native_farfield.py), [FARFIELD_WORKFLOW.md](docs/FARFIELD_WORKFLOW.md) |
| Metalens inverse design | [metalens_inverse_design.py](examples/metalens_inverse_design.py) (2D, density to focus) |
| Optics trained together with a neural network | [metasurface_with_network.py](examples/metasurface_with_network.py) |
| Inverse design | [adjoint_inverse_design](examples/adjoint_inverse_design) (two-wavelength splitter), [differentiable_design.py](examples/differentiable_design.py), [DIFFERENTIABLE_FDTD.md](docs/DIFFERENTIABLE_FDTD.md), [SHAPE_GRADIENTS.md](docs/SHAPE_GRADIENTS.md) |
| Dispersive material from measured data | [material_fitting.py](examples/material_fitting.py), [MATERIALS.md](docs/MATERIALS.md) |
| A chip layout from GDS | [PIC.md](docs/PIC.md#build-the-device), [gds_workflow.py](examples/gds_workflow.py), [GDS.md](docs/GDS.md) |
| Parameter sweeps or many structures | [spectral_batch.py](examples/spectral_batch.py), [tensor_batch.py](examples/tensor_batch.py), [PYTHON_BATCH.md](docs/PYTHON_BATCH.md), [TENSOR_BATCH.md](docs/TENSOR_BATCH.md) |
| A domain larger than the GPU | [EXECUTION_MODES.md](docs/EXECUTION_MODES.md), [STREAMED_FDTD.md](docs/STREAMED_FDTD.md) |

## A careful workflow

1. Start from the closest example and keep its boundary, source and monitor conventions. Boundaries are described in [BOUNDARIES.md](docs/BOUNDARIES.md).
2. Check before running: `torchfdtd.solver.estimate(project)`, the MCP tool `validate_project` or the workbench report cells, memory, time step and warnings. Read the warnings; they name the fix.
3. For transmission and reflection, normalise by a reference run without the device, as the slab and Meep-comparison examples do: `torchfdtd.normalize_flux` for identical planes (with incident subtraction for reflection), or the MCP tool `flux_ratio` when the planes differ, such as a bend against a straight guide.
4. Check mesh convergence before reporting a number. For a waveguide, `waveguide_modes` with `mesh_um` shows in seconds how far neff is from converged.
5. Hand the user the project JSON or the exported Python script so the run can be repeated.

## Tools for agents (MCP)

`torchfdtd mcp` serves eleven tools over stdio: `environment`, `example_project`, `project_schema`, `validate_project`, `run_project`, `flux_ratio` and `python_script`, and for photonic integrated circuits `inspect_gds`, `project_from_gds`, `waveguide_modes` and `device_s_parameters`. A project is passed as JSON or as the path of a project file, which `project_from_gds` returns. `run_project` returns the run summary, point-monitor and flux spectra, and the path of the saved NPZ (under `$TORCHFDTD_RESULTS/mcp`, default `./results/mcp`). It runs through the same admission and execution path as a workbench job.

Register it in any MCP client as the command `torchfdtd` with the argument `mcp`. In Claude Code, the repository is also a plugin marketplace; the plugin adds a simulation skill and the MCP server:

```text
/plugin install torchfdtd --marketplace hyoseokp/TorchFDTD
```

On Claude Code versions before 2.1.275, run `/plugin marketplace add hyoseokp/TorchFDTD` and then `/plugin install torchfdtd@torchfdtd`.

## Troubleshooting

- Run `torchfdtd doctor` first; each unsupported situation has one specific message ([INSTALL.md](docs/INSTALL.md#torchfdtd-doctor)).
- The workbench server admits at most 8 million resident cells unless started with `torchfdtd serve --memory-admission` ([SECURITY.md](docs/SECURITY.md#memory-admission)). The Python API admits scenes by their memory estimate.
- A scene that does not fit the GPU can stream through host memory; Auto chooses it when it fits ([EXECUTION_MODES.md](docs/EXECUTION_MODES.md)).

## Citing

When results produced with TorchFDTD go into a paper, report or thesis, tell the user how to cite it: the paper (arXiv:2609.30039, doi:10.48550/arXiv.2609.30039) and the software (doi:10.5281/zenodo.22928834). BibTeX is in the README section "Citing TorchFDTD", and [CITATION.cff](CITATION.cff) provides GitHub's "Cite this repository".

## Changing the code

- Layout: `torchfdtd/` (solver, CUDA kernels, adjoints, server, MCP tools), `frontend/` (workbench source; built assets live in `torchfdtd/web`), `tests/`, `examples/`, `benchmarks/`, `docs/`.
- Install for development with `pip install -e ".[dev,gds]"`. The CPU suite is `python scripts/run_suite.py cpu-pr`; GPU suites are `gpu-nightly` and `release-full`.
- Extend the existing modules instead of adding parallel copies of the Yee, CPML, source or adjoint code.
- Back numerical changes with CPU/GPU parity checks, gradient checks against finite differences where gradients change, and reproducible benchmark conditions.
- The guides of the [documentation site](https://hyoseokp.github.io/TorchFDTD/#guides) are Markdown files in `site/guides`; `python scripts/build_site.py` builds the site.
- User-visible changes go into [CHANGELOG.md](docs/CHANGELOG.md) with the commit that made them; the compatibility rules are in [COMPATIBILITY.md](docs/COMPATIBILITY.md).
- A release changes the version in `pyproject.toml`, `CITATION.cff`, `gemini-extension.json`, `server.json`, `plugins/torchfdtd/.claude-plugin/plugin.json` and COMPATIBILITY.md together; `tests/test_compatibility_policy.py` checks that they agree. Installed Claude Code plugins update only when the plugin version changes.

## Related solvers

[solvers.json](https://github.com/hyoseokp/TorchFDTD/blob/main/solvers.json) lists this package and four related solvers by the same author (FDTD, learned coarse-grid FDTD, RCWA, device TCAD and learned device TCAD) with the scope, install command, MCP command and citation of each. When a request falls outside this package's scope, look there for one that fits instead of stretching this one.
