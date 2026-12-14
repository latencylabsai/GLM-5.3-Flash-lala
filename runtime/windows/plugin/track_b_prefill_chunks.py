"""Execute EXL3 prefill as fixed GPU chunks without host route reads."""

import collections
import dataclasses
import os

import track_d_row_limits

_NATIVE_MAX_TOPK = 32
_AUDIT_COUNTERS = collections.Counter()


def _record_call(layer, input_rows, topk, slices):
    """Count one completed host call from its input and chunk metadata."""
    if os.environ.get("EXL3_PREFILL_CHUNK_AUDIT") != "1":
        return
    key = (
        input_rows,
        topk,
        len(layer.exl3_moe_linears),
        tuple(stop - start for start, stop in slices),
    )
    _AUDIT_COUNTERS.update((key,))


def snapshot():
    """Return host dispatch counts without a tensor read or device wait.

    The counters describe completed host calls, including graph capture calls.
    Graph replay does not execute the Python helper or update these counters.
    """
    recorded = _AUDIT_COUNTERS.copy()
    counters = [
        {
            "input_rows": key[0],
            "topk": key[1],
            "local_experts": key[2],
            "chunk_rows": list(key[3]),
            "calls": calls,
        }
        for key, calls in sorted(recorded.items())
    ]
    return {
        "status": (
            "Enabled"
            if os.environ.get("EXL3_PREFILL_CHUNK_AUDIT") == "1"
            else "Disabled"
        ),
        "host_calls": sum(recorded.values()),
        "submitted_chunks": sum(
            len(key[3]) * calls for key, calls in recorded.items()
        ),
        "graph_replay_counts": None,
        "counters": counters,
    }


@dataclasses.dataclass(frozen=True)
class ChunkLimits:
    """Hold configured native row, route-slot, and top-k bounds."""

    max_rows: int
    max_route_slots: int
    max_topk: int

    def __post_init__(self):
        """Reject invalid bounds and maxima above the native contract."""
        for name, native_maximum in (
            ("max_rows", track_d_row_limits.MAX_ROWS),
            ("max_route_slots", track_d_row_limits.MAX_ROUTE_SLOTS),
            ("max_topk", _NATIVE_MAX_TOPK),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    f"EXL3 chunk {name} must be a positive integer"
                )
            if value > native_maximum:
                raise ValueError(
                    f"EXL3 chunk {name} exceeds native maximum {native_maximum}"
                )

    @classmethod
    def from_environment(cls, environment=None):
        """Read bounds from a supplied or current campaign environment."""
        source = os.environ if environment is None else environment
        native = track_d_row_limits.RowLimits.from_environment(source)
        if (
            int(source["EXL3_PREFILL_CHUNK_ROWS"]) > native.rows
            or int(source["EXL3_PREFILL_CHUNK_ROUTE_SLOTS"])
            > native.route_slots
        ):
            raise ValueError("The MoE chunks exceed the native graph bounds")
        return cls(
            max_rows=int(source["EXL3_PREFILL_CHUNK_ROWS"]),
            max_route_slots=int(source["EXL3_PREFILL_CHUNK_ROUTE_SLOTS"]),
            max_topk=int(source["EXL3_PREFILL_CHUNK_TOPK"]),
        )

    def chunk_rows(self, topk):
        """Derive the row bound from the configured route-slot capacity."""
        if (
            isinstance(topk, bool)
            or not isinstance(topk, int)
            or not 1 <= topk <= self.max_topk
        ):
            raise ValueError("EXL3 chunk top-k exceeds the configured bound")
        rows = min(self.max_rows, self.max_route_slots // topk)
        if rows < 1:
            raise ValueError("EXL3 chunk route slots cannot hold one row")
        return rows

    def slices(self, rows, topk):
        """Return fixed row slices from host shape metadata."""
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
            raise ValueError("EXL3 chunk rows must be a nonnegative integer")
        width = self.chunk_rows(topk)
        return tuple(
            (start, min(start + width, rows)) for start in range(0, rows, width)
        )


def apply_chunks(layer, inputs, weights, indices, bounded_apply, limits):
    """Execute consecutive chunks on the current routed CUDA stream.

    The caller must serialize all grouped callers that share native scratch.
    The callback must execute the existing bounded native path on this stream.
    Real expert IDs must be unique within each row.
    Remote sentinel IDs can repeat.
    A failed callback raises an error before any CPU reference fallback.
    """
    import torch  # pylint: disable=import-outside-toplevel

    for name in ("EXL3_FUSED_MOE_GRAPH", "EXL3_FUSED_MOE_DISPATCH"):
        if os.environ.get(name) != "1":
            raise RuntimeError(f"The GPU chunk candidate requires {name}=1")
    if os.environ.get("EXL3_PROFILE_MOE_DETAIL") == "1":
        raise RuntimeError("The GPU chunk candidate rejects the detail sync")
    if (
        inputs.ndim != 2
        or indices.ndim != 2
        or weights.shape != indices.shape
        or inputs.shape[0] != indices.shape[0]
    ):
        raise ValueError("EXL3 chunk inputs and routes need equal row counts")
    if (
        not inputs.is_cuda
        or inputs.device != indices.device
        or inputs.device != weights.device
    ):
        raise ValueError("EXL3 chunk tensors must share one CUDA device")
    if inputs.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("EXL3 chunk inputs must use FP16 or BF16")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("EXL3 chunk routes must use int32 or int64")
    if weights.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("EXL3 chunk weights must use FP16, BF16, or FP32")
    slices = limits.slices(inputs.shape[0], indices.shape[1])
    result = torch.empty_like(inputs)
    routed_stream = torch.cuda.current_stream(inputs.device)
    for start, stop in slices:
        if torch.cuda.current_stream(inputs.device) != routed_stream:
            raise RuntimeError("The EXL3 chunk stream changed before execution")
        chunk_inputs = inputs[start:stop].contiguous()
        chunk_weights = weights[start:stop].contiguous()
        chunk_indices = indices[start:stop].contiguous()
        output = bounded_apply(
            layer, chunk_inputs, chunk_weights, chunk_indices
        )
        if output is None:
            raise RuntimeError("The bounded EXL3 chunk callback declined")
        if (
            not isinstance(output, torch.Tensor)
            or output.shape != chunk_inputs.shape
            or output.dtype != inputs.dtype
            or output.device != inputs.device
        ):
            raise RuntimeError("The bounded EXL3 chunk output is invalid")
        if torch.cuda.current_stream(inputs.device) != routed_stream:
            raise RuntimeError("The EXL3 chunk callback changed the stream")
        result[start:stop].copy_(output, non_blocking=True)
    _record_call(layer, inputs.shape[0], indices.shape[1], slices)
    return result
