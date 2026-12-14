"""Move stable route metadata before the bounded MoE gather dependency wait."""

import collections
import functools
import importlib.metadata
import os

import moe_dispatch
import torch
import track_d_row_limits
import triton
import triton.language as tl
import triton.language.extra.cuda as cuda

_CAPABILITIES: dict[torch.device, tuple[int, int]] = {}
_LAUNCHES = collections.Counter()
_MODES = ("baseline", "metadata", "pdl")


@triton.jit
def _gather_metadata_kernel(
    scratch,
    flat_experts,
    inverse_order,
    output,
    hidden: tl.constexpr,
    topk: tl.constexpr,
    experts: tl.constexpr,
    columns: tl.constexpr,
    pdl: tl.constexpr,
):
    """Read stable route slots before the optional scratch dependency wait."""
    token = tl.program_id(0)
    column = tl.program_id(1) * columns + tl.arange(0, columns)
    slots = ()
    masks = ()
    for route in tl.static_range(topk):
        assignment = token * topk + route
        expert = tl.load(flat_experts + assignment)
        slot = tl.load(inverse_order + assignment)
        slots += (slot,)
        masks += ((expert >= 0) & (expert < experts),)
    if pdl:
        cuda.gdc_wait()
    total = tl.zeros((columns,), tl.float32)
    for route in tl.static_range(topk):
        value = tl.load(
            scratch + slots[route] * hidden + column,
            masks[route] & (column < hidden),
            other=0,
        )
        total = total + value
    tl.store(output + token * hidden + column, total, column < hidden)


@functools.cache
def _check_runtime():
    """Require the audited packages and native producer API before capture."""
    if (
        importlib.metadata.version("torch").split("+")[0] != "2.13.0"
        or torch.__version__.split("+")[0] != "2.13.0"
    ):
        raise RuntimeError("The MoE PDL candidate requires Torch 2.13.0")
    if (
        importlib.metadata.version("triton") != "3.7.1"
        or triton.__version__ != "3.7.1"
    ):
        raise RuntimeError("The MoE PDL candidate requires Triton 3.7.1")
    if torch.version.hip is not None:
        raise RuntimeError("The MoE PDL candidate requires the CUDA backend")
    from exllamav3.ext import (  # pylint: disable=import-outside-toplevel
        exllamav3_ext as extension,
    )

    if not callable(getattr(extension, "exl3_moe_pdl_launches", None)):
        raise RuntimeError("The native MoE PDL producer API is absent")


def configure(device):
    """Cache the B200 capability before a decode graph capture."""
    _check_runtime()
    selected = torch.device(device)
    if selected.type != "cuda" or selected.index is None:
        raise ValueError("The MoE PDL device needs an explicit CUDA index")
    if selected not in _CAPABILITIES:
        _CAPABILITIES[selected] = torch.cuda.get_device_capability(selected)
    if _CAPABILITIES[selected] != (10, 0):
        raise RuntimeError("The MoE PDL candidate requires B200 capability")


def snapshot():
    """Return host submission counts without a device call."""
    return {f"{mode}_launches": _LAUNCHES[mode] for mode in _MODES}


def _validate(scratch, routes, topk, dtype, block_columns):
    """Check only host tensor metadata for the bounded gather path."""
    if _CAPABILITIES.get(scratch.device) != (10, 0):
        raise RuntimeError("Configure the MoE PDL device before capture")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("The MoE PDL output needs FP16, BF16, or FP32")
    if block_columns not in (128, 256, 512):
        raise ValueError("The MoE PDL columns need 128, 256, or 512")
    if (
        not scratch.is_cuda
        or scratch.dtype != torch.float32
        or not scratch.is_contiguous()
        or scratch.ndim != 2
        or scratch.shape[1] < 1
    ):
        raise ValueError("The MoE PDL scratch needs contiguous FP32 rows")
    assignments = routes.flat_experts.numel()
    limits = track_d_row_limits.RowLimits.from_environment()
    if (
        not isinstance(topk, int)
        or isinstance(topk, bool)
        or not 1 <= topk <= 32
        or assignments % topk
        or not 1 <= assignments <= limits.route_slots
        or not 1 <= assignments // topk <= limits.rows
        or scratch.shape[0] != assignments
    ):
        raise ValueError("The MoE PDL routes exceed the bounded path")
    for tensor in (routes.flat_experts, routes.inverse_order):
        if (
            tensor.device != scratch.device
            or tensor.dtype != torch.int64
            or tensor.ndim != 1
            or tensor.numel() != assignments
            or not tensor.is_contiguous()
        ):
            raise ValueError("The MoE PDL route arrays need equal INT64 rows")
    counts = routes.expert_count
    if (
        counts.device != scratch.device
        or counts.dtype != torch.int64
        or counts.ndim != 1
        or not counts.is_contiguous()
        or not 2 <= counts.numel() <= 4097
    ):
        raise ValueError("The MoE PDL expert counts have invalid metadata")


def gather_weighted(scratch, routes, topk, dtype, block_columns=256, mode=None):
    """Preserve top-k order and the final cast for one bounded native tier.

    The producer must finish its incoming full dependency before its trigger.
    Route arrays must remain stable until this gather completes.
    The caller must serialize producers that share mutable native scratch.
    """
    selected = mode
    if selected is None:
        selected = (
            "pdl" if os.environ.get("EXL3_MOE_PDL") == "1" else "baseline"
        )
    if selected not in _MODES:
        raise ValueError("The MoE PDL mode needs baseline, metadata, or pdl")
    if selected == "baseline":
        output = moe_dispatch.gather_weighted(
            scratch, routes, topk, dtype, block_columns
        )
    else:
        _validate(scratch, routes, topk, dtype, block_columns)
        if selected == "pdl" and os.environ.get("EXL3_MOE_PDL") != "1":
            raise RuntimeError("The PDL gather requires EXL3_MOE_PDL=1")
        rows = routes.flat_experts.numel() // topk
        hidden = scratch.shape[1]
        output = torch.empty((rows, hidden), dtype=dtype, device=scratch.device)
        _gather_metadata_kernel[(rows, triton.cdiv(hidden, block_columns))](
            scratch,
            routes.flat_experts,
            routes.inverse_order,
            output,
            hidden,
            topk,
            routes.expert_count.numel() - 1,
            block_columns,
            selected == "pdl",
            launch_pdl=selected == "pdl",
            num_stages=1,
            enable_fp_fusion=False,
        )
    _LAUNCHES[selected] += 1
    return output
