"""Frozen CPU references for both project and spatially weighted Lorentz poles."""

from pathlib import Path
import math

import numpy as np
import pytest
import torch

from torchfdtd import DifferentiableSimulation, Material, Monitor, Project, Region, Simulation, Source, Structure
from torchfdtd.hodge import HodgeGrid, Lorentz, Metric


FIXTURE = Path(__file__).parent / "fixtures" / "symmetric_ade" / "reference.npz"
CUDA = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
YEE_FIELDS = ("electric", "magnetic", "signals", "times", "frames", "frame_steps", "epsilon")


def _symmetric(factory, device):
    grid = HodgeGrid((4, 3, 12), .06, 37, 3, 8, (.53, .68), pml=2, pml_profile="symmetric")
    rng = np.random.RandomState(1718)

    def sample(shape, scale, offset=0.):
        return torch.from_numpy(rng.random_sample(shape) * scale + offset).to(device)

    wave = sample((grid.steps,), 1., -.5)
    scales = [sample(s, .18, .62).requires_grad_() for s in grid.edge_shapes()]
    pairs = sample((1, 13, 12, 3, 4), .04, -.02).requires_grad_()
    weights = [sample(s, .25, .03).requires_grad_() for s in grid.edge_shapes()]
    metric = Metric(1.7, scales=tuple(scales), pairs=pairs)
    poles = Lorentz(((.12, .3), (.18, .8)), tuple(weights), (.001, -.02, .001, .003, .004, .006))
    sim = factory(grid, wave=wave, polarization="y", chunk=8, engine="cuda" if device == "cuda" else "torch")
    out = sim(metric=metric, poles=poles)
    # A fixed complex cotangent exercises both polarizations and quadratures.
    seed = torch.complex(sample(out.shape, 1., -.5), sample(out.shape, 1., -.5))
    gradients = torch.autograd.grad(out, (*scales, pairs, *weights), seed)
    keys = ("field", "Sx", "Sy", "Sz", "O", "Wx", "Wy", "Wz")
    return {key: x.detach().cpu().numpy() for key, x in zip(keys, (out, *gradients), strict=True)}


def _yee(precision, backend, fused):
    # Powers of two for both local solves avoid backend-specific reciprocal rounding.
    dt = 2.0**-53
    h = 2 * dt * 299792458. * 1e6
    walls = {a + "_" + s: dict(kind="periodic") for a in "xyz" for s in ("min", "max")}
    r = Region(dimension="3d", mesh=h, size=(5*h,)*3, boundaries=walls, precision=precision,
               steps=10, snapshot_interval=2, field="Ex", slice_position=-.2*h,
               material_sampling="yee", backend=backend,
               cuda_kernel="fused" if backend == "cuda" else "torch",
               courant_factor=math.sqrt(3)/2)
    single = Material(name="single", model="lorentz", resonance_rad_s=1/dt, linewidth_rad_s=.75/dt,
                      epsilon_inf=2., delta_epsilon=16.)
    multi = Material(name="double", model="multipole", epsilon_inf=1., poles=[
        dict(resonance_rad_s=0., strength_rad_s_squared=4/dt**2, damping_rad_s=2/dt),
        dict(resonance_rad_s=1/dt, strength_rad_s_squared=4/dt**2, damping_rad_s=1.5/dt),
    ])
    point = (0., .2*h, .2*h)
    drive = Source(component="Ex", center=point, pulse="sampled",
                   signal=dict(time_s=[dt, 2*dt, 3*dt], amplitude=[1., -.5, .25], phase_rad=[math.pi/2]*3))
    p = Project(region=r, materials=[single, multi], sources=[drive],
                structures=[Structure(material="single", size=(6*h,)*3),
                            Structure(material="double", center=(h, 0., 0.), size=(1.5*h, 6*h, 6*h))],
                monitors=[Monitor(component="Ex", center=point),
                          Monitor(component="Hy", center=(h, .2*h, 0.))])
    assert r.time_step == dt
    result = Simulation(p).run(fused_ade=fused)
    assert result.summary["material_update"] == "trapezoidal ADE"
    if backend == "cuda":
        assert result.summary["cuda_kernel"] == "fused"
        assert result.summary.get("fused_ade", False) == fused
    return {name: getattr(result, name) for name in YEE_FIELDS}


def _hodge(grid, **kwargs):
    return DifferentiableSimulation(grid, operator="hodge", **kwargs)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_symmetric_cpml_matches_pre_unification_output_and_gradients(device):
    # Both historical CPU runs gave identical arrays. Compare complete VJPs
    # separately so that a small transverse weight gradient cannot be hidden.
    actual = _symmetric(_hodge, device)
    with np.load(FIXTURE, allow_pickle=False) as baseline:
        for name, value in actual.items():
            expected = baseline[name]
            assert value.shape == expected.shape and value.dtype == expected.dtype
            scale = np.linalg.norm(expected)
            assert scale > 0
            relative = np.linalg.norm(value - expected) / scale
            assert relative < 1e-13, (name, relative)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("backend,fused", [
    ("cpu", False),
    pytest.param("cuda", False, marks=CUDA),
    pytest.param("cuda", True, marks=CUDA),
])
def test_yee_project_ade_preserves_historical_bytes(precision, backend, fused):
    actual = _yee(precision, backend, fused)
    with np.load(FIXTURE, allow_pickle=False) as baseline:
        for name, value in actual.items():
            expected = baseline[f"{precision}_{name}"]
            assert value.shape == expected.shape, name
            if name == "frame_steps":
                # Older NumPy builds on Windows use 32-bit native indices.
                np.testing.assert_array_equal(value, expected)
            else:
                assert value.dtype == expected.dtype, name
                assert value.tobytes() == expected.tobytes(), name
