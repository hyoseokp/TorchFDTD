"""Check CUDA ADE argument layouts and strip synchronization without a GPU."""
import re
from types import SimpleNamespace

import pytest
import torch

from torchfdtd.cuda_material import _WEIGHTED_ADE, _weighted_source
from torchfdtd.hodge._kernels import _SRC
from torchfdtd.hodge._transpose import _Adjoint
from torchfdtd.hodge.cuda import CudaYee


def _arguments(source, name):
    declaration = re.search(rf'__global__ void (?:TILE_BOUNDS )?{name}\(([^()]*)\)', source)
    return [arg.split()[-1] for arg in declaration[1].split(',')]


@pytest.mark.parametrize("real", ["float", "double"])
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("mirrors", [(), ((2, -1, -1),)])
def test_weighted_resident_codegen(real, filtered, mirrors):
    source = _weighted_source((7, 6, 24), {0: 1, 1: 1}, real, 2, (2,),
                              filtered=filtered, mirrors=mirrors)
    assert _arguments(source, "advance_ade") == [
        "field", "weights", "coef", "wm", "dt", "p", "j", "current",
    ]
    assert _WEIGHTED_ADE.replace("REAL", real) in source
    assert _WEIGHTED_ADE in _SRC
    assert ("resident_filter(" in source) == filtered
    assert ("if (z < 0)" in source) == bool(filtered and mirrors)
    assert "REAL" not in source


@pytest.mark.parametrize("filtered,narrow", [(False, False), (True, False), (True, True)])
def test_plane_pole_launch_arguments_and_strip_exchanges(filtered, narrow):
    # Stop at the low-level launch boundary. All tensors are CPU placeholders.
    cy = CudaYee.__new__(CudaYee)
    cy.g = SimpleNamespace(nz=9, courant=.42, spec={"k_mon": 6})
    cy.nx, cy.ny, cy.nq = 7, 6, 2
    cy.dev, cy.dtype = torch.device("cpu"), torch.double
    cy.ne = cy.nh = 0
    cy.narrow_halo = narrow
    cy.active, cy.open_cpml = (2, 7), False
    cy.ade_coef = torch.zeros((2, 2))
    cy.wm = torch.ones(7) if filtered else None
    cy.wn = cy.wk = cy.be = cy.ae = cy.bh = cy.ah = cy.e_rows = cy.h_rows = None
    cy.dft = torch.zeros((1, 1, 2))
    calls = []

    def capture(name, extent, *args):
        if name not in ("adef", "adea", "tile_e_transpose", "mst") and not name.startswith("plane_"):
            return
        slots = dict(zip(_arguments(_SRC, name), args, strict=True))
        if name in ("plane_metric", "plane_curl_transpose", "plane_filter_transpose", "plane_magnetic_transpose"):
            assert extent == (cy.nx, cy.ny, slots["B"] * 10)
            calls.append((name, slots))
            return
        if name == "tile_e_transpose":
            assert extent == (cy.nx, cy.ny, slots["B"] * 12)
            assert (slots["K0"], slots["K1"]) == (2, 7)
        else:
            assert extent == (cy.nx, cy.ny, slots["B"] * slots["NK"])
            assert (slots["K0"], slots["NK"]) == (2, 6)
        assert slots["w" if name == "mst" else "wm"] is cy.wm
        if name != "mst":
            assert slots["NQ"] == cy.nq
        calls.append((name, slots))

    cy._launch_ext = capture
    state = cy.new_state(2)
    e = tuple(state[k] for k in ("Ex", "Ey", "Ez"))
    weights = tuple(torch.zeros_like(v) for v in e)
    for inverse in (0, 1):
        cy.pole_update(state, weights, cy.g.courant, inverse)
        name, args = calls.pop()
        assert name == "adef" and args["inverse"] == inverse
        assert args["Jz"] is state["JZ"] and args["JSx"] is state["JSX"]

    adjoint = _Adjoint(cy, 2, None, W=weights)
    exchanges = [label for label, _ in adjoint.part1_gen(0, None, e)]
    assert exchanges == ["cbar"]*narrow + ["t"]*filtered + ["Ebar"]
    if filtered:
        # cbar is stored before gbar in the same memory.
        (first, stored), (second, curl) = calls[:2]
        assert (first, second) == ("plane_filter_transpose", "plane_magnetic_transpose")
        assert stored["cz"] is curl["cz"] is adjoint.c[2]
        assert adjoint.c[0].data_ptr() == adjoint.m[0].data_ptr()
        del calls[:2]
    assert [name for name, _ in calls] == (["adea", "mst"] if filtered else ["adea"])
    args = calls[0][1]
    assert args["tx"] is (adjoint.t[0] if filtered else adjoint.adj["Ex"])
    assert args["dWz"] is adjoint.dW[2]
    calls.clear()
    assert [label for label, _ in adjoint.part2_gen(0, weights, None, e)] == ["gbar"]*narrow + ["Hbar"]
    if filtered:
        # The M transpose reads gbar stored once per cell by the metric launch.
        metric, current, curl = (args for _, args in calls)
        assert [name for name, _ in calls] == ["plane_metric", "plane_current_transpose", "plane_curl_transpose"]
        assert metric["Mbz"] is current["Mbz"] is curl["bz"] is adjoint.m[2]
        assert current["Jby"] is adjoint.adj["JY"] and curl["Hbx"] is adjoint.adj["Hx"]
    else:
        (name, args), = calls
        assert name == "tile_e_transpose" and args["Jby"] is adjoint.adj["JY"]
        assert adjoint.m is None
