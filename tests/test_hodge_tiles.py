"""Launch layout and numerical oracles for the shared Maxwell tiles."""

import math
import re
from types import SimpleNamespace

import pytest
import torch

from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import HodgeGrid, Lorentz, Metric
from torchfdtd.hodge._kernels import _SRC, _TILED_KERNELS
from torchfdtd.hodge._tile import tile_shape
from torchfdtd.hodge._transpose import _Adjoint
from torchfdtd.hodge.cuda import CudaYee, _TiledFields, _StagedFields, _field_layout


@pytest.mark.parametrize("platform, path, memory", [
    ("win32", "C:/test/temp", False),
    ("win32", "C:/test/실험/temp", True),
    ("linux", "/tmp/실험", False),
])
def test_nvrtc_path_selection(monkeypatch, platform, path, memory):
    from torchfdtd.hodge import _kernels
    monkeypatch.setattr(_kernels, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(_kernels, "tempfile", SimpleNamespace(gettempdir=lambda: path))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(_kernels, "_compile_module", lambda source, dtype, options, device, mode: (device, mode))
    assert _kernels._module(torch.float64) == (2, memory)


@pytest.mark.cuda
def test_hodge_compiles_in_memory_with_non_ascii_windows_temp(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from torchfdtd.hodge import _kernels
    monkeypatch.setattr(_kernels, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(_kernels, "tempfile", SimpleNamespace(gettempdir=lambda: "C:/test/실험/temp"))
    test_tile_edges_and_batch_tail((2, 3, 10), "default", torch.float64)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cpml", [False, True])
@pytest.mark.parametrize("nonlocal_fit", [False, True])
def test_forward_layout_is_a_plan_choice(dtype, cpml, nonlocal_fit):
    zero = (0.,)*6
    fit = (.1,) + (0.,)*5 if nonlocal_fit else zero
    expected = _StagedFields if dtype == torch.float32 and (cpml or nonlocal_fit) else _TiledFields
    assert _field_layout(dtype, fit, zero, cpml) is expected
    assert _field_layout(dtype, zero, fit, cpml) is expected


@pytest.mark.parametrize("dtype,layout", [
    (torch.float32, _StagedFields), (torch.float32, _TiledFields), (torch.float64, _TiledFields),
])
def test_ragged_launch_layout_and_cpml_banks(dtype, layout):
    # Exercise actual Python launch preparation with CPU tensors, stopping
    # before driver entry. No CUDA allocation or compiler is required.
    cy = CudaYee.__new__(CudaYee)
    cy.g = SimpleNamespace(nz=10, steps=2, courant=.42, spec={"k_src": 3, "k_mon": 7})
    cy.nx, cy.ny, cy.nq, cy.ne, cy.nh = 9, 7, 0, 3, 2
    cy.dev, cy.dtype, cy._fields = torch.device("cpu"), dtype, layout
    cy.active, cy.open_cpml = None, True
    cy.wave = (1., -.5)
    cy.dft = torch.ones((2, 2, 2), dtype=dtype)
    cy.wn = cy.wk = cy.be = cy.ae = cy.bh = cy.ah = cy.wm = None
    cy.e_rows = cy.h_rows = None
    tx, ty, tz = tile_shape(dtype)
    inner = (tx+4)*(ty+4)*(tz+4)
    outer = (tx+8)*(ty+8)*(tz+8)
    assert (3*inner + max(outer, 3*inner))*torch.empty((), dtype=dtype).element_size() <= 48*1024
    calls = []

    def capture(name, extent, *args):
        assert name in _TILED_KERNELS or name in _StagedFields.kernels
        decl = re.search(rf'__global__ void (?:TILE_BOUNDS )?{name}\(([^()]*)\)', _SRC)[1]
        a = dict(zip((entry.split()[-1] for entry in decl.split(",")), args, strict=True))
        assert (a["B"], a["P"], a["N"], a["NY"]) == (2, 11, 9, 7)
        assert extent == (9, 7, 2*tz*math.ceil(11/tz) if name in _TILED_KERNELS else 22)
        calls.append((name, a))

    cy._launch_ext = capture
    st = cy.new_state(2)
    # The Ritz metric concatenates the magnetic triplet and pole tuple.
    cy._launch = lambda name, *args: None
    magnetic = cy.mapply(*(st[name] for name in ("Hx", "Hy", "Hz")), magnetic=True)
    del cy._launch
    assert isinstance(magnetic, tuple) and magnetic[0].shape == st["Hx"].shape
    scales = tuple(torch.ones_like(st[name]) for name in ("Ex", "Ey", "Ez"))
    seed = torch.zeros((2, 2, 2, 2, 7, 9), dtype=dtype)
    for n in range(2):
        cy.step(st, n, scales, None, "x", seed)
    assert tuple(name for name, _ in calls) == st.kernels*2
    if layout is _StagedFields:
        assert st.c[0].data_ptr() == st.g[0].data_ptr()
        assert st.workspace_bytes == 2*(3*11-1)*9*7*4
        # A chunk snapshot copies only live fields and compact CPML.
        assert not {"c", "g"}.intersection(st)
        assert calls[0][1]["gx"] is calls[1][1]["gx"] is st.g[0]
        assert calls[2][1]["cz"] is calls[3][1]["cz"] is st.c[2]
    else:
        assert st.workspace_bytes == 0
        assert all(calls[0][1][k] is None for k in ("gx", "gy", "gz", "qx", "qy", "qz"))
    for name in ("Pex", "Phx"):
        first, second = [a for _, a in calls if name in a]
        assert first[name] is st[name]
        assert first["out"+name] is second[name] is st[name+"_next"]
        assert second["out"+name] is st[name]
    calls.clear()
    adj = _Adjoint(cy, 2, None)
    for n in (1, 0):
        adj.step(n, scales, None, seed, scales)
    assert [name for name, _ in calls] == ["tile_h_transpose", "tile_e_transpose"]*2
    for index, name in enumerate(("Pbhx", "Pbex")):
        assert calls[index][1][name] is calls[index+2][1]["out"+name]
        assert calls[index][1]["out"+name] is calls[index+2][1][name]
        assert calls[index][1][name] is not calls[index][1]["out"+name]


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape,profile", [((2, 3, 10), "default"), ((13, 9, 13), "symmetric")])
def test_tile_edges_and_batch_tail(shape, profile, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x, y, z = shape
    grid = HodgeGrid(shape, .06, 29, 3, z-3, (.53, .63), pml=2, pml_profile=profile)
    gen = torch.Generator().manual_seed(672)
    rand = lambda size: torch.rand(size, dtype=dtype, generator=gen)
    wave = rand((grid.steps,)) - .5
    inputs = tuple(.61 + .1*rand(s) for s in grid.edge_shapes(2))
    pairs = .003*rand((2, z+1, 12, y, x))
    weights = tuple(.12*rand(s) for s in grid.edge_shapes(2))

    def evaluate(device, engine):
        model = DifferentiableSimulation(grid, operator="hodge", wave=wave.to(device), engine=engine, chunk=8)
        values = tuple(v.to(device).requires_grad_() for v in (*inputs, pairs, *weights))
        mat = Metric(1.7, scales=values[:3], pairs=values[3])
        poles = Lorentz(((.12,.3),(.18,.8)), values[4:], (.001,-.02,.001,.003,.004,.006))
        out = model(metric=mat, poles=poles)
        loss = out.abs().square().sum() + out.imag.sum()
        return (out.detach(), *torch.autograd.grad(loss, values))

    expected, actual = evaluate("cpu", "torch"), evaluate("cuda", "cuda")
    for a, b in zip(expected, actual):
        rel, absolute = (5e-6, 4e-10) if dtype == torch.float32 else (1e-13, 1e-18)
        assert (a - b.cpu()).norm() <= rel * a.norm() + absolute


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_opposite_currents_at_outer_halo(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from torchfdtd.hodge.stencils import stencil

    grid = HodgeGrid((33, 13, 15), .06, 2, 3, 10, (.55,))
    wave = torch.zeros(grid.steps, dtype=dtype, device="cuda")
    sim = DifferentiableSimulation(grid, operator="hodge", wave=wave, engine="cuda")
    cy = CudaYee(sim.schedule(), grid.fit.k0, grid.fit.n0)
    m = (.001, -.02, .001, .003, .004, .006)
    cy.set_poles(((.12, .3),), m)
    # Exercise the tile vote at both precisions, including the explicit
    # FP32 tile used by the lossless stability screen.
    cy._fields = _TiledFields
    state = cy.new_state(1)
    scales = tuple(torch.ones_like(state[k]) for k in ("Ex", "Ey", "Ez"))
    # The block ending at x=15 has no local current. Its last edge
    # still depends on x=19, where the two currents sum to zero.
    j = state["JSZ"]
    j[0, 7, 2, 19] = 1.
    j[0, 7, 4, 19] = -1.
    expected = -grid.courant * stencil(stencil(j.cpu(), m, 2), grid.fit.k0, 2)
    far = (0, 7, [2, 4], 15)
    assert expected[far].abs().min() > 1e-7
    tol = 5e-6 if dtype == torch.float32 else 1e-13
    cy.e_half(state, 0, scales, None, None, scales, None, grid.courant, 0., -1, None, "x")
    actual = state["Ez"].cpu()
    # Compare both nonzero far taps separately. On the symmetry plane
    # a pointwise relative error would divide by a cancelling zero.
    torch.testing.assert_close(actual[far], expected[far], rtol=tol, atol=0)
    assert (actual - expected).norm() <= tol * expected.norm()
    j.zero_()
    cy.e_half(state, 1, scales, None, None, scales, None, grid.courant, 0., -1, None, "x")
    assert torch.equal(state["Ez"].cpu().view(torch.uint8), actual.view(torch.uint8))
    assert not state["Ex"].count_nonzero() and not state["Ey"].count_nonzero()


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tile_kernels_compiled_with_launch_bounds(monkeypatch, dtype):
    """A device on which a tile kernel cannot start a whole tile (FP32 transposes on sm_90) gets the bounded build."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import numpy as np
    from torchfdtd.hodge import cuda as hodge_cuda
    from torchfdtd.hodge._kernels import _TILED_KERNELS, _module
    from torchfdtd.hodge._tile import tile_shape

    threads = int(np.prod(tile_shape(dtype)))
    bounded = _module(dtype, bounded=True)
    assert all(bounded.get_function(n).attributes["max_threads_per_block"] >= threads for n in _TILED_KERNELS)
    monkeypatch.setattr(hodge_cuda, "_fits", lambda function, threads: False)
    test_tile_edges_and_batch_tail((13, 9, 13), "symmetric", dtype)


@pytest.mark.cuda
def test_two_ghost_cells_with_narrow_halo():
    """A periodic cell padded by two exchanged ghost cells repeats the native run and its gradients."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from torchfdtd.hodge._transpose import RevRun, interior_interval

    nx, ny, nz = 13, 11, 40
    grid = HodgeGrid((nx, ny, nz), .06, 30, 12, nz-12, (.53, .63), pml=8)
    gen = torch.Generator(device="cuda").manual_seed(91)
    rand = lambda *shape: torch.rand(shape, device="cuda", generator=gen)
    scales = [.61 + .1*rand(1, p, ny, nx) for p in (nz+1, nz+1, nz)]
    pairs = torch.zeros((1, nz+1, 12, ny, nx), device="cuda")
    pairs[:, 18:23] = .003*rand(1, 5, 12, ny, nx)
    weights = [torch.zeros_like(s) for s in scales]
    for w in weights:
        w[:, 18:22] = .12*rand(1, 4, ny, nx)
    seed = rand(1, 2, 2, 2, ny, nx) - .5
    sim = DifferentiableSimulation(grid, operator="hodge", wave=rand(grid.steps) - .5, engine="cuda")

    def evaluate(ghost):
        cy = CudaYee(sim.schedule(), grid.fit.k0, grid.fit.n0)
        cy.set_poles(((.12, .3), (.18, .8)), (.001, -.02, .001, .003, .004, .006))
        cy.nx, cy.ny, cy.active, cy.narrow_halo = nx + 2*ghost, ny + 2*ghost, (17, 23), ghost > 0
        x, y = (torch.arange(-ghost, n+ghost, device="cuda") % n for n in (nx, ny))
        pad = lambda v: v.index_select(-1, x).index_select(-2, y).contiguous()
        names = set()

        def drive(steps):
            for name, arrays in steps:
                names.add(name)
                for a in arrays:
                    a.copy_(pad(a[..., ghost:ghost+ny, ghost:ghost+nx]))

        run = RevRun(cy, [pad(v) for v in scales], None, pad(pairs), [pad(v) for v in weights], "x",
                     interior_interval(cy), "device", True)
        drive(run.forward())
        drive(run.backward(pad(seed)))
        assert {"g", "c", "cbar", "gbar"} <= names if ghost else not {"c", "cbar", "gbar"} & names
        return [v[..., ghost:ghost+ny, ghost:ghost+nx] for v in (run.acc, *run.grads) if v is not None]

    expected, actual = evaluate(0), evaluate(2)
    assert len(expected) == 8
    for a, b in zip(expected, actual):
        assert a.norm() > 0 and (a - b).norm() <= 2e-6 * a.norm()
