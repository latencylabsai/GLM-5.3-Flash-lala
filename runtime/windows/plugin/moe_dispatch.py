"""Fuse bounded EXL3 route metadata and deterministic output conversion."""

import dataclasses

import torch
import track_d_row_limits
import triton
import triton.language as tl


@dataclasses.dataclass
class RouteState:
    """Hold the current native grouped MoE metadata layout."""

    flat_experts: torch.Tensor
    expert_count: torch.Tensor
    token_sorted: torch.Tensor
    weight_sorted: torch.Tensor
    inverse_order: torch.Tensor
    tables: torch.Tensor
    inputs: torch.Tensor | None = None


@triton.jit
def _route_kernel(
    ids,
    weights,
    flat_experts,
    expert_count,
    token_sorted,
    weight_sorted,
    inverse_order,
    tables,
    inputs,
    converted_inputs,
    input_elements: tl.constexpr,
    convert_inputs: tl.constexpr,
    input_block: tl.constexpr,
    assignments: tl.constexpr,
    topk: tl.constexpr,
    experts: tl.constexpr,
    block: tl.constexpr,
    bins: tl.constexpr,
):
    """Sort unique integer keys and construct all route metadata."""
    if tl.program_id(0) == 0:
        positions = tl.arange(0, block)
        active = positions < assignments
        expert = tl.load(ids + positions, active, other=experts + 1).to(
            tl.int32
        )
        keys = expert * (block + 1) + positions
        ordered = tl.sort(keys, descending=False) % (block + 1)
        selected_weights = tl.load(weights + ordered, active, other=0)
        counts = tl.histogram(expert, bins, mask=active)
        starts = tl.cumsum(counts, axis=0) - counts
        expert_positions = tl.arange(0, bins)
        valid_experts = expert_positions <= experts
        tl.store(flat_experts + positions, expert, active)
        tl.store(token_sorted + positions, ordered // topk, active)
        tl.store(weight_sorted + positions, selected_weights, active)
        tl.store(inverse_order + ordered, positions, active)
        tl.store(expert_count + expert_positions, counts, valid_experts)
        tl.store(tables + expert_positions, starts, valid_experts)
        tl.store(tables + experts + 1 + expert_positions, starts, valid_experts)
        tl.store(
            tables + 2 * (experts + 1) + expert_positions,
            counts > 0,
            valid_experts,
        )
    elif convert_inputs:
        input_positions = (tl.program_id(0) - 1) * input_block + tl.arange(
            0, input_block
        )
        input_active = input_positions < input_elements
        input_values = tl.load(inputs + input_positions, input_active, other=0)
        tl.store(converted_inputs + input_positions, input_values, input_active)


@triton.jit
def _gather_kernel(
    scratch,
    flat_experts,
    inverse_order,
    output,
    hidden: tl.constexpr,
    topk: tl.constexpr,
    experts: tl.constexpr,
    columns: tl.constexpr,
):
    """Sum weighted native slots in top-k order and cast once."""
    token = tl.program_id(0)
    column = tl.program_id(1) * columns + tl.arange(0, columns)
    total = tl.zeros((columns,), tl.float32)
    for route in tl.static_range(topk):
        assignment = token * topk + route
        expert = tl.load(flat_experts + assignment)
        slot = tl.load(inverse_order + assignment)
        valid = (expert >= 0) & (expert < experts) & (column < hidden)
        value = tl.load(scratch + slot * hidden + column, valid, other=0)
        total = total + value
    tl.store(output + token * hidden + column, total, column < hidden)


def prepare_routes(topk_ids, topk_weights, experts, inputs=None):
    """Create native metadata without host counts or separate dtype copies.

    Expert IDs range from zero to experts, which is the remote-route sentinel.
    """
    if not topk_ids.is_cuda or topk_ids.device != topk_weights.device:
        raise ValueError("EXL3 route tensors must share one CUDA device")
    if topk_ids.ndim != 2 or topk_ids.shape != topk_weights.shape:
        raise ValueError("EXL3 routes and weights must have equal 2D shapes")
    if not topk_ids.is_contiguous() or not topk_weights.is_contiguous():
        raise ValueError("EXL3 route tensors must be contiguous")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("EXL3 routes must use int32 or int64")
    if topk_weights.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("EXL3 route weights must use FP16, BF16, or FP32")
    rows, topk = topk_ids.shape
    assignments = topk_ids.numel()
    limits = track_d_row_limits.RowLimits.from_environment()
    if (
        not 1 <= rows <= limits.rows
        or not 1 <= topk <= 32
        or assignments > limits.route_slots
    ):
        raise ValueError("EXL3 fused route dimensions exceed the decode bound")
    if not 1 <= experts <= 4096:
        raise ValueError("EXL3 fused routes need between 1 and 4096 experts")
    if inputs is not None:
        if (
            inputs.ndim != 2
            or inputs.shape[0] != rows
            or inputs.device != topk_ids.device
            or not inputs.is_contiguous()
            or inputs.dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError("EXL3 route inputs need contiguous FP16 or BF16")
    convert_inputs = inputs is not None and inputs.dtype != torch.float16
    native_inputs = inputs
    if convert_inputs:
        native_inputs = torch.empty_like(inputs, dtype=torch.float16)
    input_elements = inputs.numel() if inputs is not None else 0
    input_block = 1024
    conversion_blocks = (
        triton.cdiv(input_elements, input_block) if convert_inputs else 0
    )
    options = {"dtype": torch.int64, "device": topk_ids.device}
    state = RouteState(
        torch.empty(assignments, **options),
        torch.empty(experts + 1, **options),
        torch.empty(assignments, **options),
        torch.empty(assignments, dtype=torch.float16, device=topk_ids.device),
        torch.empty(assignments, **options),
        torch.empty((3, experts + 1), **options),
        native_inputs,
    )
    _route_kernel[(1 + conversion_blocks,)](
        topk_ids,
        topk_weights,
        state.flat_experts,
        state.expert_count,
        state.token_sorted,
        state.weight_sorted,
        state.inverse_order,
        state.tables,
        inputs if inputs is not None else topk_ids,
        native_inputs if native_inputs is not None else topk_ids,
        input_elements,
        convert_inputs,
        input_block,
        assignments,
        topk,
        experts,
        triton.next_power_of_2(assignments),
        triton.next_power_of_2(experts + 1),
    )
    return state


def gather_weighted(scratch, routes, topk, dtype, block_columns=256):
    """Gather one bounded native tier directly into the model dtype."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("EXL3 gather output must use FP16, BF16, or FP32")
    if block_columns not in (128, 256, 512):
        raise ValueError("EXL3 gather columns must be 128, 256, or 512")
    if scratch.dtype != torch.float32 or not scratch.is_contiguous():
        raise ValueError("EXL3 gather scratch must use contiguous FP32")
    if scratch.ndim != 2 or scratch.device != routes.flat_experts.device:
        raise ValueError("EXL3 gather scratch has the wrong shape or device")
    assignments = routes.flat_experts.numel()
    if not 1 <= topk <= 32 or assignments % topk:
        raise ValueError("EXL3 gather top-k does not match the assignments")
    if scratch.shape[0] != assignments:
        raise ValueError("EXL3 gather needs one scratch row per assignment")
    rows = assignments // topk
    hidden = scratch.shape[1]
    output = torch.empty((rows, hidden), dtype=dtype, device=scratch.device)
    _gather_kernel[(rows, triton.cdiv(hidden, block_columns))](
        scratch,
        routes.flat_experts,
        routes.inverse_order,
        output,
        hidden,
        topk,
        routes.expert_count.numel() - 1,
        block_columns,
        enable_fp_fusion=False,
    )
    return output
