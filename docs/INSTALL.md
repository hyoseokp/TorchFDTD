# Installation

TorchFDTD ships as one pure-Python wheel that carries the built browser
workbench under `torchfdtd/web`. An end user needs Python and a PyTorch build
for the machine; Node.js and a source checkout are only needed to change the
frontend. This page lists the versions that were actually installed and run,
the installation routes, `torchfdtd doctor`, and the maintainer steps that keep
the packaged assets current.

## Versions that were installed and run

Every row is an actual installation into a fresh virtual environment (no
system site-packages) followed by the listed check. Nothing outside this table
is claimed. The raw pip and probe logs of the trial rows are summarised in
[validation/clean_install/version_trials_2026-09-22.json](validation/clean_install/version_trials_2026-09-22.json);
the clean-install rows are the newest record under
[validation/clean_install/](validation/clean_install/), written by
`scripts/clean_install_check.py`.

| Python | torch | numpy | CuPy / CUDA | Check | Outcome |
| --- | --- | --- | --- | --- | --- |
| 3.10.2 | 2.2.2+cpu | 2.2.6 (pip's choice) | none | probe | **failed**: the 2D run passes but `torch.from_numpy` raises `RuntimeError: Numpy is not available` (Windows torch wheels before 2.4 were built against NumPy 1) |
| 3.10.2 | 2.2.2+cpu | 1.26.4 (`numpy<2`) | none | probe, CPU subset | passed; 31 passed, 5 CUDA skips |
| 3.10.2 | 2.3.1+cpu | 2.2.6 | none | probe | **failed**: same `Numpy is not available` |
| 3.10.2 | 2.4.1+cpu | 2.2.6 | none | probe, CPU subset | passed; 31 passed, 5 CUDA skips |
| 3.10.2 | 2.14.0+cpu | 2.2.6 | none | full clean install, README blocks | passed (clean-install record) |
| 3.10.2 | 2.10.0+cu126 | 2.2.6 | cupy-cuda12x 13.6.0, CUDA runtime 12.6, driver 591.86, RTX 3060 | full clean install with `[cuda-kernels]`, fused launch, README CUDA block | passed (clean-install record) |
| 3.12.7 (Anaconda base) | 2.14.0+cpu | 2.5.3 | none | probe, CPU subset | passed; 31 passed, 5 CUDA skips |
| 3.12.15 (Ubuntu 24.04) | 2.14.1+cpu | 2.5.3 | none | v1.1.7 from PyPI, CLI, packaged UI, 80-step CPU run and NPZ round trip | passed ([publication workflow](https://github.com/hyoseokp/TorchFDTD/actions/runs/37599084025)) |
| 3.12.14 (Ubuntu 22.04, WSL2) | 2.14.1+cu126 | 2.5.5 | cupy-cuda12x 13.6.0, CUDA runtime 12.6, RTX 3060 | v1.8.1 from PyPI with `[cuda-kernels]`, doctor, workbench, 3D CPU and fused CUDA runs | passed, with and without a system CUDA toolkit |
| 3.12.14 (Ubuntu 22.04, WSL2) | 2.15.0+cu132 (pip's choice) | 2.5.5 | cupy-cuda12x 13.6.0, CUDA runtime 13.2, RTX 3060 | same, without choosing a torch build first | **failed** without a system CUDA 12 toolkit: CuPy finds no `libnvrtc.so.12` and v1.8.1 stops instead of using the torch kernels. Later versions run the torch kernels. Passed with CUDA 12.8 installed |
| 3.12.14 (Ubuntu 22.04, WSL2) | 2.15.0+cu132 (pip's choice) | 2.5.5 | no CuPy, CUDA runtime 13.2, RTX 3060 | v1.8.1 from PyPI without extras, doctor, 3D CPU and CUDA runs | passed; CUDA runs use the torch kernels |
| 3.10.12 (Ubuntu 22.04, WSL2) | 2.14.1+cpu | 2.2.6 | none | v1.8.1 from PyPI, doctor, workbench, 3D CPU run | passed |
| 3.9 | any | any | none | none | not tried: the host has no 3.9 interpreter; the wheel metadata carries `Requires-Python >=3.10` |

The probe imports `torchfdtd` from the environment's own `site-packages`
(never from a checkout), runs a 20 x 20 cell, 80 step 2D scene on the CPU,
saves and reloads the NPZ result and converts a NumPy array through torch. The
CPU subset is `tests/test_solver.py tests/test_api.py tests/test_torch_interop.py
tests/test_project_compatibility.py tests/test_doctor.py`, run by the
environment's `pytest` entry point so that the checkout is not on `sys.path`.

Bounds in `pyproject.toml` that follow from the table:

- `torch>=2.4`: the oldest torch whose Windows wheel works with the NumPy 2
  that pip resolves. torch 2.2 and 2.3 run only with `numpy<2`, a combination
  pip does not pick by itself, so they are excluded rather than documented as
  a trap.
- `numpy>=1.24`: 1.26.4 (with torch 2.2.2), 2.2.6 (with every other torch on
  Python 3.10) and 2.5.3 (Python 3.12) were run; nothing between them was tried.
- `cupy-cuda12x>=13.6,<14`: 13.6.0 was run on CUDA runtimes 12.6 and 13.2. A CuPy
  build must match the CUDA major version of the torch wheel (`cupy-cuda12x`
  for `+cu12x` torch builds); `torchfdtd doctor` reports a mismatch.
- `requires-python >=3.10`: 3.10.2 carries every record; 3.12.7 passed the
  probe and the subset; 3.11 and 3.13 were not tried.

The v1.1.7 PyPI publication additionally verified an installed wheel on Ubuntu
24.04 with Python 3.12.15 and torch 2.14.1+cpu. PyPI's file digest and a fresh
download both matched the GitHub release wheel. The
[publication workflow](https://github.com/hyoseokp/TorchFDTD/actions/runs/37599084025)
records the actual installed `site-packages` path and CPU result.

The [Install workflow](../.github/workflows/install.yml) repeats the CPU part of
the clean install, with the workbench server, the doctor and the README
examples, on Ubuntu and Windows with Python 3.10 and 3.12 for every pull request
and every push to main. A manual run adds macOS (Apple silicon).

Not supported: Macs with Intel processors. PyTorch publishes no wheel newer than
2.2.2 for them, and TorchFDTD needs 2.4.

Not tried: other torch builds between 2.4.1 and 2.10.0 or between 2.10.0 and 2.14.0,
CUDA on x86-64 Linux outside WSL2, AMD and Apple GPUs (runs there use the CPU).

## Install from PyPI

With Python 3.10 or newer, install TorchFDTD and its Python dependencies:

```sh
pip install torchfdtd
torchfdtd doctor
torchfdtd serve
```

The package includes the browser workbench at `http://127.0.0.1:8765`. No
Node.js installation or source checkout is needed. Use a virtual environment
to keep this installation separate from other Python projects.

For NVIDIA GPU execution, install a CUDA 12 build of PyTorch first, then the
`cuda-kernels` extra, which installs CuPy for CUDA 12. The following is the
CUDA 12.6 installation route used by this project. On Windows, in CMD or
PowerShell:

```
python -m venv torchfdtd-env
.\torchfdtd-env\Scripts\python.exe -m pip install --upgrade pip
.\torchfdtd-env\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\torchfdtd-env\Scripts\python.exe -m pip install "torchfdtd[cuda-kernels]"
.\torchfdtd-env\Scripts\torchfdtd.exe doctor
.\torchfdtd-env\Scripts\torchfdtd.exe serve
```

On Linux:

```sh
python3 -m venv torchfdtd-env
torchfdtd-env/bin/python -m pip install --upgrade pip
torchfdtd-env/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
torchfdtd-env/bin/python -m pip install "torchfdtd[cuda-kernels]"
torchfdtd-env/bin/torchfdtd doctor
torchfdtd-env/bin/torchfdtd serve
```

Ubuntu packages `venv` separately: if the first command reports that `ensurepip`
is not available, run `sudo apt install python3-venv` and repeat it.

Do not skip the PyTorch line on Linux. A plain `pip install torch` there now
brings CUDA 13, whose libraries CuPy for CUDA 12 cannot use. Simulations then run
on the GPU with the slower torch kernels, and `torchfdtd doctor` reports the
fused kernels as an error. Gradients on the GPU (`DifferentiableSimulation`)
always need a working CuPy.

NVIDIA's PyTorch containers set `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`. FP32 matrix
products are then accurate to about three digits, and with them the spectra of
differentiable runs, near-to-far transforms and detector responses. The field
updates and frequency monitors do not use such products, and
`gradient="spectral"` computes its own in full FP32. Set the variable to 0
before Python starts; for Apptainer, on the host:
`export APPTAINERENV_TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`.

Use `https://download.pytorch.org/whl/cpu` and drop `[cuda-kernels]` on a
machine without an NVIDIA GPU; every simulation then runs on the CPU. Keep
the pip upgrade: pip 22.3 to 23.1, which Python 3.10.11 bundles, rejects wheels on
the PyTorch index and then fails with `No matching distribution found for flit_core`. Versioned wheels can also be taken from a
[GitHub release](https://github.com/hyoseokp/TorchFDTD/releases/latest) or built
from a checkout (below). To install a downloaded wheel, use
`python -m pip install "torchfdtd-1.1.7-py3-none-any.whl[cuda-kernels]"`.
`torchfdtd serve` listens on `http://127.0.0.1:8765` only.

Optional extras: `gds` (gdstk for GDS import and export), `dev` (pytest,
httpx, build, psutil), `benchmark` (psutil).

## Install from a checkout

```
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,cuda-kernels]"
npm.cmd ci
npm.cmd run build
.\.venv\Scripts\python.exe -m torchfdtd.cli serve
```

`--system-site-packages` reuses a CUDA torch that is already installed in the
base interpreter. Node.js 20.19+ / 22.12+ is needed only for `npm run build`,
which writes the workbench into `torchfdtd/web`; the committed copy there is
what the wheel ships, so a checkout runs the workbench without Node as long as
`frontend/` is unchanged.

## `torchfdtd doctor`

```
torchfdtd doctor          # text report
torchfdtd doctor --json   # the same report as JSON
```

The report lists Python and the platform, torch with its CUDA runtime and
whether a device is available, the NVIDIA driver and the highest CUDA version
it supports, CuPy and whether it imports, the device name, compute capability
and free memory, the result of compiling and launching the fused Yee/CPML
kernels on a 20 x 20 cell, 20 step grid, and the backend and kernel a project
with `backend="auto"` will use. Each check is `OK`, `NOTICE` (a supported
fallback: CPU execution without CUDA, the torch kernels without CuPy) or
`ERROR` (an installation that cannot run as configured: a CUDA torch with a
driver but no usable device, a driver older than the torch CUDA runtime, a
CuPy that does not import, a fused kernel that fails to compile or launch).
The exit code is 0 without errors and 1 otherwise. `tests/test_doctor.py`
covers each situation by monkeypatching, and the real launch runs on the
development GPU.

## Maintainer: frontend assets and the wheel

The wheel ships whatever is committed under `torchfdtd/web`. After any change
under `frontend/`, `vite.config.js`, `package.json` or `package-lock.json`:

```powershell
npm.cmd ci
npm.cmd run build          # vite build --outDir ../torchfdtd/web --emptyOutDir
git add torchfdtd/web
```

and commit the rebuilt assets together with the frontend change. On
2026-09-22 these two commands (Node 22.18.0, npm 10.9.3) in a fresh worktree of
2b64f91 reproduced the committed assets byte for byte, so the build is
deterministic for the locked dependency versions.
`scripts/clean_install_check.py` records `frontend_assets_current`, which is
false when a commit touched the frontend sources after the last commit that
touched `torchfdtd/web`, and `web_assets_match_committed`, which compares the
wheel's `torchfdtd/web` entries with git HEAD byte for byte;
`tests/test_clean_install.py` asserts both.

Build the wheel from a fresh staging copy so that a stale `build/` directory
cannot leak old files in:

```
.\.venv\Scripts\python.exe scripts/build_preview.py --output dist/private-preview
```

or run the full clean-install check, which builds the wheel the same way and
then installs it into a CPU-only and a CUDA environment, runs the server, the
doctor and every runnable README block, and writes the record that
`tests/test_clean_install.py` reads:

```
.\.venv\Scripts\python.exe scripts/clean_install_check.py --local-root ../torchfdtd-clean --find-links ../wheels --cuda-torch "torch==2.10.0+cu126"
```

`--local-root` holds the venvs, the wheel, the scratch directory and the pip
cache. It must lie outside the checkout, because the probes check that the
installed package does not resolve under it; the default is a sibling of the
checkout (`../TorchFDTD-clean`). `--find-links` points at a directory of already downloaded torch and
CuPy wheels so that nothing large is downloaded again; `--skip-cuda` omits the
CUDA environment (the record then fails the G8-05 tests). On Linux the same
command runs unchanged with a Linux `--local-root`. Rerun the check whenever
`pyproject.toml`, `torchfdtd/web`, the two scripts or a runnable README block
changes; the tests compare those inputs with the record.

README blocks: a fenced ```` ```python ```` block runs in the CPU environment
unless the nearest non-blank line above it is `<!-- readme-example: cuda -->`
(runs in the CUDA environment) or `<!-- readme-example: skip: reason -->`.
