"""Memory options for one Hodge calculation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CUDAOptions:
    """Default uses full-domain checkpoint gradients.

    With reverse=(a,b), optimize octants only on a+1 through b inclusive.
    Pole weights must vanish outside a+1 through b-1. With active=(lo,hi)
    all pair and pole gradients outside [lo,hi] are omitted.
    """

    reverse: tuple[int, int] | None = None
    trace: str = "device"
    segments: int = 1
    graph: bool = False
    active: tuple[int, int] | None = None

    def apply(self, cy):
        for interval in (self.reverse, self.active):
            if interval is not None and (
                not isinstance(interval, tuple)
                or len(interval) != 2
                or any(type(k) is not int for k in interval)
            ):
                raise ValueError("Provide explicit integer plane intervals")
        cy.graph = self.graph
