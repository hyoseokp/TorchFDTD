"""Run the example's process-wide CUDA hooks outside the pytest process."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torchfdtd


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_example_solvers_match_recorded_planes_and_gradients(device, tmp_path):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        pytest.importorskip("cupy")
    root = Path(__file__).resolve().parents[1]
    script = root / "examples/full-aperture-tiled-adjoint/tools/check_solver.py"
    env = os.environ.copy()
    # Import the same package as pytest, whether from a checkout or a wheel.
    package_root = str(Path(torchfdtd.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (package_root, env.get("PYTHONPATH"))))
    env["FF_B200_ADJ_FAST"] = "1"
    env["FF_B200_BLOCK"] = "128"
    result = subprocess.run(
        [sys.executable, "-B", "-W", "error::DeprecationWarning", str(script),
         "--device", device, "--all-kernels"],
        cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert result.returncode == 0, result.stdout
