"""Choose a Cartesian adjoint once, before material and field allocation."""

from dataclasses import dataclass

import torch

from .models import Project, Material


def _trainable(value):
    if isinstance(value, (list, tuple)):
        return any(_trainable(v) for v in value)
    return isinstance(value, torch.Tensor) and value.requires_grad


def fixed(value, name):
    """Tensor conversion must never silently discard a requested derivative."""
    if _trainable(value):
        kind = "observation " if name in ("frequency_hz", "window") else ""
        raise ValueError(f"{name} is a fixed {kind}setting and cannot require gradients.")


@dataclass(frozen=True)
class AdjointRoute:
    execution: str
    gradient: str
    observation: str
    kind: str

    @property
    def explicit_ade(self):
        return self.kind in ("ade", "tensor_ade")

    @property
    def accepts_waveforms(self):
        return (self.kind == "dielectric" and self.execution == "resident"
                and self.gradient == "checkpoint" and self.observation in ("point", "plane"))

    def arguments(self, epsilon, ade):
        """Keep the original tensors, including individual requires_grad flags."""
        if self.explicit_ade:
            if not isinstance(ade, (tuple, list)) or len(ade) != 3:
                raise ValueError("Supply ade=(strength, omega0, gamma) with epsilon infinity.")
            if any(isinstance(v, (list, tuple)) and _trainable(v) for v in ade):
                raise ValueError("Use torch.stack for trainable ADE vectors. A nested list would detach the gradient.")
            return (epsilon, *ade)
        if ade is not None:
            raise ValueError('Explicit ade inputs require material="ade" or "tensor_ade".')
        return (epsilon,)


def plane_gradient(options):
    from .hodge import CUDAOptions
    if not isinstance(options, CUDAOptions):
        raise TypeError("Expected CUDAOptions for a staggered schedule.")
    if options.graph:
        return "graph"
    return "checkpoint" if options.reverse is None else "reverse"


def select(project, options, *, operator, execution, gradient, observation, material, decomposition,
           quadrature_counts, launch, tile_plan, cancel, cpml_background_epsilon, cpml_material,
           wave, polarization, taper, chunk, engine):
    """Return the immutable choices, resolved options and any specialized driver.

    Point observations and the raw plane schedule live on DifferentiableSimulation
    itself. Other drivers adapt their own observation and material layouts.
    """
    from .differentiable import AdjointOptions
    from .hodge import CUDAOptions, HodgeGrid
    from .reversible import ReversibleOptions
    from .reversible_cpml import ReversibleCPMLOptions
    from .spectral_adjoint import SpectralAdjointOptions
    from .streamed import StreamedAdjointOptions

    grid = isinstance(project, HodgeGrid)
    if not grid and not isinstance(project, Project):
        raise TypeError("Expected a Project or HodgeGrid.")
    if not grid and (wave is not None or polarization != "x" or taper is not None or engine != "torch"):
        raise ValueError("A Project supplies the source, taper and backend. Use HodgeGrid for a custom wave.")

    streaming = isinstance(options, StreamedAdjointOptions)
    recorded = isinstance(options, ReversibleOptions)
    plane_options = isinstance(options, CUDAOptions)
    spectral = isinstance(options, SpectralAdjointOptions)
    if options is not None and not (streaming or recorded or plane_options or spectral or isinstance(options, AdjointOptions)):
        raise TypeError("Expected an adjoint options object.")
    if execution is None:
        if tile_plan is not None:
            execution = "tiled"
        elif streaming or (isinstance(material, str) and material in ("geometry", "density")
                           and not recorded and gradient in (None, "checkpoint")):
            execution = "streamed"
        else:
            execution = "resident"
    if observation is None:
        if grid or plane_options or operator != "yee":
            observation = "staggered"
        elif execution == "tiled" or launch is not None or spectral or gradient == "spectral":
            observation = "plane"
        else:
            observation = "point"
    staggered = observation == "staggered"
    plane = observation == "plane"
    if observation not in ("point", "plane", "staggered"):
        raise ValueError("Choose a point, plane or staggered observation.")

    inferred = plane_gradient(options) if plane_options else "reverse" if recorded else "spectral" if spectral else "checkpoint"
    if gradient is None:
        gradient = inferred

    # A reversible material may be selected by its project name. Resolve
    # this separately from the checkpoint input formats, even on name clashes.
    density = (gradient == "reverse" and not grid and not staggered and
               (isinstance(material, Material) or
                (isinstance(material, str) and any(m.name == material for m in project.materials))))
    kind = "mixture" if density else "dielectric" if material is None else material
    if not isinstance(kind, str) or kind not in (
            "dielectric", "tensor", "ade", "tensor_ade", "geometry", "density", "mixture"):
        raise ValueError("Unknown material input. Choose tensor, ade, tensor_ade, geometry or density.")
    if kind == "mixture" and not density:
        raise ValueError("Select a declared reversible oscillator material.")
    route = AdjointRoute(execution, gradient, observation, "modal" if launch is not None else kind)
    dispersion = "ade" if kind in ("ade", "tensor_ade") else "none"
    from .capabilities import _check_adjoint_axes
    if dispersion == "ade" and gradient == "reverse" and not grid and project.region.precision == "float32":
        raise ValueError("Recorded ADE gradients take density and a declared oscillator material.")
    _check_adjoint_axes(operator, dispersion, execution, gradient)
    if staggered and execution != "resident":
        raise ValueError("Staggered planes require resident execution.")
    if execution == "tiled" and tile_plan is None:
        raise ValueError("Tiled execution requires a tile_plan from plan_tiles().")
    if tile_plan is not None and execution != "tiled":
        raise ValueError("A tile_plan requires tiled execution.")
    if quadrature_counts is not None and (not plane or execution == "tiled"):
        raise ValueError("quadrature_counts requires interpolated plane monitors without a tile_plan.")
    if cancel is not None and (execution != "streamed" or plane or kind != "dielectric"):
        raise ValueError("cancel requires a streamed dielectric point calculation.")
    fixed(cpml_background_epsilon, "cpml_background_epsilon")
    if cpml_background_epsilon is not None and (kind != "tensor" or execution != "resident"):
        raise ValueError("cpml_background_epsilon requires a resident dielectric tensor.")
    if cpml_background_epsilon is not None and cpml_material == "tensor":
        raise ValueError("cpml_background_epsilon applies only to an isotropic CPML collar.")
    if cpml_material is not None and kind not in ("tensor", "tensor_ade"):
        raise ValueError("cpml_material requires a full tensor material.")
    if launch is not None and (not plane or kind != "dielectric" or gradient != "checkpoint"
                               or execution == "tiled" or decomposition is not None):
        raise ValueError("A fixed launch requires dielectric checkpoint planes on a resident or streamed grid.")
    if decomposition is not None and (execution != "resident" or kind in ("tensor", "tensor_ade", "ade")):
        raise ValueError("This material or execution layout does not support slab decomposition.")
    if not staggered and (grid or operator != "yee" or plane_options):
        raise ValueError("Use staggered observations for HodgeGrid, nonlocal operators and CUDAOptions.")
    if staggered:
        if material is not None:
            raise ValueError("Staggered observations take edge epsilon or a Hodge metric and optional poles.")
        if decomposition is not None or (options is not None and not plane_options):
            raise ValueError("Use chunk and CUDAOptions for staggered plane gradients.")
        if gradient != "checkpoint":
            device = engine if grid else project.region.backend
            if device == "cpu" or device == "torch":
                raise ValueError("Plane reconstruction and graph replay require CUDA.")
        if plane_options:
            if inferred != gradient:
                raise ValueError("gradient conflicts with CUDAOptions.")
            if options.graph and (options.reverse is None or options.strips != 1 or
                                  options.segments != 1 or options.trace != "device"):
                raise ValueError("Graph replay requires reverse reconstruction, one strip and a device record.")
        elif gradient != "checkpoint":
            options = CUDAOptions(reverse="auto", graph=gradient == "graph")
        return route, options, None

    if chunk != 32:
        raise ValueError("Use AdjointOptions for Yee checkpointing.")
    if options is not None and inferred != gradient:
        raise ValueError("gradient conflicts with the supplied adjoint options.")
    if gradient == "graph":
        raise ValueError("A graph VJP requires staggered observations on CUDA.")
    if gradient == "spectral":
        if not plane or kind != "dielectric" or decomposition is not None:
            raise ValueError("Spectral gradients require dielectric plane observations on a single domain.")
        from .spectral_adjoint import _SpectralPlaneSimulation
        driver = _SpectralPlaneSimulation(project, options, quadrature_counts=quadrature_counts)
        return route, driver.options, driver
    if gradient == "reverse":
        if kind not in ("dielectric", "mixture"):
            raise ValueError("Recorded reversal takes a dielectric or a declared oscillator material.")
        if options is None:
            pml = any(f.kind == "pml" for axis in range(3) for f in project.region.boundaries.pair(axis))
            options = ReversibleCPMLOptions() if pml else ReversibleOptions()
        driver = _reverse_driver(project, options, plane, material if density else None,
                                 decomposition, quadrature_counts)
        return route, options, driver

    if execution == "tiled":
        if not plane or kind != "dielectric":
            raise ValueError("Tiling requires dielectric plane observations.")
        from .tiled import TilePlan, _TiledPlaneSimulation
        if not isinstance(tile_plan, TilePlan):
            raise TypeError("tile_plan must be a TilePlan from plan_tiles().")
        if not tile_plan.tiles:
            raise ValueError("The supplied tile plan has no tiles.")
        return route, options, _TiledPlaneSimulation(project, tile_plan, options)

    if execution == "streamed":
        if options is None:
            backend = project.region.backend
            if backend == "auto":
                from .solver import hardware
                backend = "cuda" if hardware()["cuda"] else "cpu"
            options = StreamedAdjointOptions(device=backend)
        elif not streaming:
            raise ValueError("Streamed execution requires StreamedAdjointOptions.")
    elif streaming:
        raise ValueError("StreamedAdjointOptions conflict with resident execution.")
    driver = _checkpoint_driver(
        project, options, route, decomposition, quadrature_counts, launch, cancel,
        cpml_background_epsilon, cpml_material,
    )
    return route, options, driver


def _reverse_driver(project, options, plane, material, decomposition, quadrature_counts):
    from .reversible import _ReversibleSimulation
    from .reversible_cpml import ReversibleCPMLOptions
    if not isinstance(options, ReversibleCPMLOptions):
        if plane or decomposition is not None:
            raise ValueError("Periodic reversal requires point observations on a single domain.")
        return _ReversibleSimulation(project, options, material=material)
    args = dict(material=material, decomposition=decomposition)
    if plane:
        from .reversible_cpml_planes import _ReversibleCPMLPlaneSimulation
        return _ReversibleCPMLPlaneSimulation(project, options, quadrature_counts=quadrature_counts, **args)
    from .reversible_cpml import _ReversibleCPMLSimulation
    return _ReversibleCPMLSimulation(project, options, **args)


def _checkpoint_driver(project, options, route, decomposition, counts, launch, cancel, background, collar):
    """Use the established material admission and observation implementations."""
    streamed = route.execution == "streamed"
    plane = route.observation == "plane"
    kind = route.kind
    if kind in ("tensor", "tensor_ade"):
        if plane:
            raise ValueError("Node tensors require point or spectrum observations.")
        if kind == "tensor_ade":
            if streamed:
                raise ValueError("Tensor ADE requires resident execution.")
            from .anisotropy_dispersive import _TensorDispersiveSimulation
            return _TensorDispersiveSimulation(project, options, cpml_material="tensor" if collar is None else collar)
        if streamed:
            from .streamed_tensor import _StreamedTensorSimulation
            return _StreamedTensorSimulation(project, options, cpml_material="tensor" if collar is None else collar)
        from .anisotropy import _TensorDielectricSimulation
        return _TensorDielectricSimulation(project, options, cpml_background_epsilon=background,
                                          cpml_material="isotropic" if collar is None else collar)
    if kind in ("geometry", "density"):
        if not streamed:
            raise ValueError("Geometry and density packets require streamed execution.")
        if kind == "geometry":
            from .streamed_geometry import _StreamedGeometrySimulation as point_type
            from .streamed_geometry import _StreamedGeometryPlaneSimulation as plane_type
        else:
            from .streamed_density import _StreamedDensitySimulation as point_type
            from .streamed_density import _StreamedDensityPlaneSimulation as plane_type
        return plane_type(project, options, quadrature_counts=counts) if plane else point_type(project, options)
    if kind == "modal":
        from .mode_injection import ModalLaunch, _ModeInjectedPlaneSimulation
        if not isinstance(launch, ModalLaunch):
            raise TypeError("launch must be a prepared ModalLaunch.")
        return _ModeInjectedPlaneSimulation(project, launch, options, quadrature_counts=counts)
    if kind == "ade":
        if plane:
            from .dispersive_adjoint import _DispersivePlaneSimulation
            return _DispersivePlaneSimulation(project, options, quadrature_counts=counts)
        if streamed:
            from .streamed_dispersive import _StreamedDispersiveSimulation
            return _StreamedDispersiveSimulation(project, options)
        from .dispersive_adjoint import _DispersiveSimulation
        return _DispersiveSimulation(project, options, decomposition=decomposition)
    if plane:
        from .adjoint_planes import _DifferentiablePlaneSimulation
        return _DifferentiablePlaneSimulation(project, options, quadrature_counts=counts, decomposition=decomposition)
    if streamed:
        from .streamed import _StreamedSimulation
        return _StreamedSimulation(project, options, cancel=cancel)
    return None
