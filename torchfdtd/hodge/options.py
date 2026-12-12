"""Memory options for one Hodge calculation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CUDAOptions:
    """Default uses full-domain checkpoint gradients.

    reverse="auto" selects the largest admissible interval. With
    reverse=(a,b), optimize octants only on a+1 through b inclusive.
    Pole weights must vanish outside a+1 through b-1. With active=(lo,hi)
    all pair and pole gradients outside [lo,hi] are omitted.
    """

    reverse: tuple[int, int] | str | None = None
    trace: str = "device"
    segments: int = 1
    graph: bool = False
    active: tuple[int, int] | None = None
    strips: int = 1

    def apply(self, cy):
        if self.reverse is not None and not (isinstance(self.reverse, str) and self.reverse == "auto"):
            plane_interval(self.reverse)
        if type(self.graph) is not bool:
            raise ValueError("graph must be a boolean")
        if type(self.strips) is not int or self.strips <= 0:
            raise ValueError("strips must be a positive integer")
        if self.strips > 1 and (self.reverse is None or self.graph):
            raise ValueError("Strip runs require reverse reconstruction without graph replay")
        cy.graph = self.graph


def plane_interval(interval):
    """Check before converting any low-level kernel argument."""
    if not isinstance(interval, tuple) or len(interval) != 2 or any(type(k) is not int for k in interval):
        raise ValueError("Provide explicit integer plane intervals")
    return interval
