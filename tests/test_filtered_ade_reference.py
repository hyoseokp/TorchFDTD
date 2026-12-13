"""Independent FP64 amplification matrix for filtered project ADE (closed TE slice)."""

from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from torchfdtd import Material, Monitor, Project, Region, Simulation, Source, Structure
from torchfdtd.hodge import GENERAL
from torchfdtd.waveforms import source_time_signal


MAGNETIC_ONLY = replace(GENERAL, k0=(0.,) * 6)
CUDA = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def _project(case, backend="cpu", steps=96):
    walls = {a + "_" + s: dict(kind="periodic") for a in "xyz" for s in ("min", "max")}
    r = Region(dimension="3d", mesh=.06, size=(.30, .36, .30), boundaries=walls, steps=steps,
               precision="float64", backend=backend, cuda_kernel="fused" if backend == "cuda" else "torch",
               material_sampling="yee" if case == "multipole" else "cell",
               courant_factor=GENERAL.courant * math.sqrt(3), run_control={"divergence_check": False})
    dt = r.time_step
    if case == "multipole":
        m = Material(name="medium", model="multipole", epsilon_inf=2.25, poles=[
            dict(resonance_rad_s=0., strength_rad_s_squared=.07/dt**2, damping_rad_s=.02/dt),
            dict(resonance_rad_s=.42/dt, strength_rad_s_squared=.16/dt**2, damping_rad_s=.04/dt),
        ])
    else:
        m = Material(name="medium", model="lorentz", epsilon_inf=4., linewidth_rad_s=0.,
                     resonance_rad_s=math.sqrt(.4)/dt, delta_epsilon=10.)
    size = (.06, .06, .36) if case == "column" else (.84,) * 3
    # The line at (3, 2) excites all transverse wave vectors but only k_z = 0.
    center = (.06, -.04, 0.)
    source = Source(kind="plane", normal="y", size=(.04, 0., .30), center=center, component="Ex",
                    wavelength=.48, time_definition="standard", phase=90., pulse_length=1.5e-16,
                    pulse_offset=5e-16)
    return Project(region=r, materials=[m], sources=[source], monitors=[Monitor(component="Ex", center=center)],
                   structures=[Structure(size=size, center=(0., -.03, 0.), material=m.name)])


def _amplification(project, fit, column):
    """Solve L u' = R u for (Ex, Ey, Hz, P1, Q1, ...), Q = dt * dP/dt.

    Form polynomials of the periodic Laplacians directly. No sampled solver
    fields, stencil weights, ADE coefficients or time stepping enter L or R.
    See docs/validation/filtered-ade.md for the implicit equations.
    """
    nx, ny, _ = project.region.shape
    n = nx * ny
    eye = np.eye(n)
    dx = np.kron(np.roll(np.eye(nx), -1, axis=0), np.eye(ny)) - eye
    dy = np.kron(np.eye(nx), np.roll(np.eye(ny), -1, axis=0)) - eye
    curl = np.hstack((-dy, dx))
    x, y = dx.T @ dx, dy.T @ dy

    def electric(p, a):
        c = fit.k0
        return eye + c[0]*p + c[1]*a + c[2]*(p@p) + c[3]*(a@a) + c[4]*(p@a)

    k0 = np.block([[electric(x, y), 0*eye], [0*eye, electric(y, x)]])
    c = fit.n0
    n0 = eye + c[1]*(x+y) + c[3]*(x@x + y@y) + c[5]*(x@y)
    material, = project.materials
    # B scatters local oscillator components onto electric edges.
    sites = [2*ny + 2, n + 2*ny + 2] if column else np.arange(2*n)
    b = np.eye(2*n)[:, sites]
    m = b.shape[1]
    eps = np.ones(2*n)
    eps[sites] = material.epsilon_inf
    k = k0 / np.sqrt(np.outer(eps, eps))
    d = fit.courant
    dt = project.region.time_step
    e, h = slice(0, 2*n), slice(2*n, 3*n)
    left = np.eye(3*n + 2*m*len(material.oscillators))
    right = left.copy()
    right[e, h] = d * k @ curl.T
    left[h, e] = d * n0 @ curl
    for j, (omega, strength, gamma) in enumerate(material.oscillators):
        start = 3*n + 2*j*m
        p, q = slice(start, start+m), slice(start+m, start+2*m)
        for mat, sign in ((left, 1), (right, -1)):
            mat[e, p] = b / material.epsilon_inf
            mat[p, q] = -sign * .5 * np.eye(m)
            mat[q, p] = sign * .5 * (omega*dt)**2 * np.eye(m)
            mat[q, q] += sign * .5 * gamma*dt * np.eye(m)
            mat[q, e] = -sign * .5 * strength*dt**2 * b.T
    # The soft E increment comes after the local solve and before Faraday.
    drive = np.zeros(len(left))
    drive[3*ny + 2] = 1.
    drive[h] = -left[h, e] @ drive[e]
    return np.linalg.solve(left, right), drive


def _reference(project, fit, column):
    transition, drive = _amplification(project, fit, column)
    r = project.region
    samples = source_time_signal(project.sources[0], np.arange(1, r.steps+1)*r.time_step)
    state = np.zeros_like(drive)
    signal = np.empty(r.steps)
    nx, ny, _ = r.shape
    for i, value in enumerate(samples):
        state = np.einsum("ij,j->i", transition, state) + value*drive
        signal[i] = state[3*ny + 2]
    ex, ey, hz = state[:3*nx*ny].reshape(3, nx, ny)
    zero = np.zeros_like(hz)

    def volume(*components):
        return np.broadcast_to(np.stack(components, axis=-1)[:, :, None], (*r.shape, 3))

    return volume(ex, ey, zero), volume(zero, zero, hz), signal


@pytest.mark.parametrize("operator", ["corrected", "hodge"])
@pytest.mark.parametrize("case", ["multipole", "lossless", "column"])
@pytest.mark.parametrize("backend,fused", [
    ("cpu", False),
    pytest.param("cuda", False, marks=CUDA),
    pytest.param("cuda", True, marks=CUDA),
])
def test_filtered_project_ade_against_implicit_system(operator, case, backend, fused):
    column = case == "column"
    fit = MAGNETIC_ONLY if column else GENERAL
    steps = 8192 if case == "lossless" else 96
    p = _project(case, backend, steps)
    expected = _reference(p, fit, column)
    sim = Simulation(p, operator=operator, fit=fit)
    result = sim.run(fused_ade=fused, cuda_graph_steps=8 if backend == "cuda" else 1)
    assert result.summary["steps"] == steps
    assert result.summary["material_update"] == "trapezoidal ADE"
    if backend == "cuda":
        assert result.summary["cuda_kernel"] == "fused"
        assert result.summary["cuda_graph_replays"] > 0
        assert result.summary.get("fused_ade", False) == fused
    for actual, target in zip((result.electric, result.magnetic, result.signals[:, 0]), expected):
        scale = np.linalg.norm(target)
        assert scale > 1e-4
        assert np.linalg.norm(actual - target) / scale < (5e-12 if steps > 96 else 1e-13)
    if case == "lossless":
        peak = np.max(np.abs(result.signals[:512]))
        assert .2 * peak < np.max(np.abs(result.signals[-512:])) < 2 * peak


@pytest.mark.parametrize("operator", ["corrected", "hodge"])
def test_electric_filter_rejects_localized_ade_despite_vacuum_cfl(operator):
    p = _project("column")
    assert GENERAL.cfl() < 1
    transition, _ = _amplification(p, GENERAL, True)
    assert np.log(np.max(np.abs(np.linalg.eigvals(transition)))) == pytest.approx(.00201696863645)
    with pytest.raises(ValueError, match="Filtered project ADE"):
        Simulation(p, operator=operator, fit=GENERAL).run()


def test_filter_guard_checks_sampled_ownership_even_at_uniform_epsilon_inf():
    p = _project("lossless", steps=12)
    p.materials.append(Material(name="dielectric", index=2.))
    # Replacing just the pole response leaves epsilon_inf = 4 everywhere.
    p.structures.append(Structure(size=(.06, .06, .36), center=(0., -.03, 0.), material="dielectric"))
    with pytest.raises(ValueError, match="Filtered project ADE"):
        Simulation(p, operator="hodge").run()

    # After the later structure covers every edge the ADE is inactive.
    p.structures[-1].size = (.84,) * 3
    result = Simulation(p, operator="hodge").run()
    assert result.summary["material_update"] == "nondispersive"


@pytest.mark.parametrize("fit", [GENERAL, MAGNETIC_ONLY], ids=["both", "magnetic"])
@pytest.mark.parametrize("dispersion", ["ade", "frozen"])
def test_closed_domain_bound_excludes_cpml(fit, dispersion):
    p = _project("lossless")
    p.region.size = (.30, .36, .66)
    p.region.pml_cells = 3
    for face in p.region.boundaries.pair(2):
        face.kind = "pml"
    p.region.pml_dispersion = dispersion
    with pytest.raises(ValueError, match="Filtered project ADE"):
        Simulation(p, operator="corrected", fit=fit).run()
