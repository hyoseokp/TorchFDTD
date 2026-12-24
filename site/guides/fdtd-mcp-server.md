---
title: "FDTD MCP server: run photonics simulations from Claude, Codex or Gemini"
description: Connect an AI agent to a local FDTD solver. TorchFDTD ships an MCP server that builds, checks and runs simulations and returns spectra, modes and S-parameters.
updated: 2026-12-24
---
TorchFDTD includes a [Model Context Protocol](https://modelcontextprotocol.io) server. An agent connected to it can set up a Maxwell simulation, check it, run it on your own GPU or CPU and read the spectra. Nothing is sent to a cloud solver and no licence or API key is needed.

## Install

```sh
pip install "torchfdtd[mcp]"
torchfdtd doctor        # checks PyTorch, CUDA and the fused kernels
```

For GPU runs install a CUDA build of PyTorch first and use `"torchfdtd[mcp,cuda-kernels]"` ([installation](docs/INSTALL.md)).

## Connect your agent

Claude Code, with a simulation skill included:

```text
/plugin install torchfdtd --marketplace hyoseokp/TorchFDTD
```

OpenAI Codex CLI and Gemini CLI:

```sh
codex mcp add torchfdtd -- torchfdtd mcp
gemini extensions install https://github.com/hyoseokp/TorchFDTD
```

Claude Desktop, Cursor and other clients with a JSON configuration:

```json
{"mcpServers": {"torchfdtd": {"command": "torchfdtd", "args": ["mcp"]}}}
```

If the client does not find the command, give the full path of `torchfdtd` in your Python environment.

## What the agent can do

| Tool | Result |
|---|---|
| `environment` | versions, GPU, available examples |
| `example_project`, `project_schema` | a complete project to edit, and every field with its limits |
| `validate_project` | cells, memory, time step and warnings before a run |
| `run_project` | run summary, monitor traces and flux spectra, and the saved NPZ |
| `flux_ratio` | transmission or reflection against a reference run |
| `python_script` | the same simulation as a Python script |
| `inspect_gds`, `project_from_gds` | a simulation from a chip layout |
| `waveguide_modes` | effective index and polarization of guided modes |
| `device_s_parameters` | complex S-parameters between waveguide ports |

## Requests that work well

- "Compute the transmission of a 200 nm thick film with index 2 from 1.3 to 1.8 µm, normalised by an empty run."
- "Here is `splitter.gds`. Layer 1 is 220 nm silicon in oxide. Give me the S-parameters at 1.55 µm for the three ports."
- "Run this again on half the mesh and tell me how much the result changed."

Ask for the last one every time. An agent can produce a plausible number from a mesh that is too coarse, and the convergence check is what shows it. Ask also for the Python script or the project file, so that you can repeat the run without the agent.

## Limits

The tools run forward simulations. Inverse design with gradients goes through the Python API: an agent that can write and run code can start from the [metalens](metalens-inverse-design-gpu.md) or [wavelength splitter](wavelength-splitter-inverse-design.md) example. The [agent guide](AGENTS.md) in the repository says what the solver supports and which example fits which task.
