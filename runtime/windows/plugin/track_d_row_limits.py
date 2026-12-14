"""Read explicit bounds for the graph-safe EXL3 MoE path."""

import dataclasses
import os

MAX_ROWS = 1024
MAX_ROUTE_SLOTS = 8192


@dataclasses.dataclass(frozen=True)
class RowLimits:
    """Keep the configured row and route bounds together."""

    rows: int
    route_slots: int

    @classmethod
    def from_environment(cls, environment=None):
        """Preserve the original bounds unless the config extends them."""
        source = os.environ if environment is None else environment
        rows = int(source.get("EXL3_MOE_GRAPH_MAX_ROWS", "128"))
        slots = int(source.get("EXL3_MOE_GRAPH_MAX_ROUTE_SLOTS", "1024"))
        if not 1 <= rows <= MAX_ROWS:
            raise ValueError("The MoE graph row bound exceeds its limit")
        if not 1 <= slots <= MAX_ROUTE_SLOTS:
            raise ValueError("The MoE graph route bound exceeds its limit")
        return cls(rows=rows, route_slots=slots)
