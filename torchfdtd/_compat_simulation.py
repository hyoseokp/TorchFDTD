"""Compatibility constructors retained through TorchFDTD 1.x."""

from functools import wraps
from inspect import signature
import warnings


def simulation_name(simulation):
    """Name the public solver in diagnostics, including calls through private drivers."""
    cls = type(simulation)
    if cls.__name__.startswith("_"):
        return getattr(cls, "_public_simulation_name", "DifferentiableSimulation")
    return cls.__name__


def legacy_simulation(replacement):
    """Warn at the public call site, including subclasses of a legacy solver.

    The first base is the implementation used by the new entry. A second
    base preserves the old public inheritance chain. Its constructor may
    run through super(), but only the most specific wrapper emits a warning.
    """
    def decorate(cls):
        implementation = cls.__bases__[0]
        implementation._public_simulation_name = cls.__name__
        cls.__doc__ = implementation.__doc__
        cls._legacy_constructor = cls

        @wraps(implementation.__init__)
        def __init__(self, *args, **kwargs):
            if type(self)._legacy_constructor is cls:
                warnings.warn(
                    f"{cls.__name__} is deprecated and will be removed in TorchFDTD 2.0. "
                    f"Use DifferentiableSimulation{replacement} instead.",
                    DeprecationWarning, stacklevel=2,
                )
            implementation.__init__(self, *args, **kwargs)

        __init__.__qualname__ = f"{cls.__qualname__}.__init__"
        # getfullargspec() deliberately does not follow functools.wraps.
        __init__.__signature__ = signature(implementation.__init__)
        cls.__init__ = __init__
        return cls

    return decorate


def build_adapter(factory, *args, **kwargs):
    """Keep adapter class hooks while calling the private initializer directly.

    Endpoint projects expose the prepared solver. Streamed tuning also
    accepts a substituted factory. Neither is a user call to a legacy API.
    """
    if getattr(factory, "_legacy_constructor", None) is not factory:
        return factory(*args, **kwargs)
    instance = factory.__new__(factory)
    factory.__init__.__wrapped__(instance, *args, **kwargs)
    return instance
