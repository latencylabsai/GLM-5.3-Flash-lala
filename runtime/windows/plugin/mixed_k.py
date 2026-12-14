"""Grouped mixed-K dispatch for EXL3 routed experts in the vLLM plugin.

Stock ExLlamaV3 MoE kernels (``exl3_moe``, ``exl3_moe_coop`` and
``exl3_moe_gather``) take one K for each projection of a layer. A layer whose
experts have different K is split into groups with equal (K gate, K up,
K down, codebook). Each group gets its own pointer tables and a route map
from layer expert IDs to group expert IDs. Routes to other groups go to the
group's sentinel bin (fused path) or get a zero weight (cooperative path).
The plugin then runs its unchanged native path once for each group and adds
the group outputs in FP32. All route maps are device lookups, so the path
does not read device data on the host and is safe for CUDA graph capture.

The optional unified path calls ``exl3_moe_mixedk`` from the JIT extension
``experimental.exl3_mixedk`` (one launch for all experts). Set
``EXL3_MIXED_K_UNIFIED=1`` to select it. It needs one codebook for the layer
and a K that the kernel takes: an integer K, or a half-integer K (1.5, 2.5,
3.5) with the mul1 codebook. The K arrays use the encoding of
``exl3_mixedk.encode_k`` (16 + KA for K = KA + 0.5), and ``k_max`` is the
largest K rounded up. Otherwise, or if the extension is not available, the
grouped path runs.

Provenance: original lab code. The grouping key follows the mixed-K MoE
approach of ``vcruz305/exllamav3`` commit ``785f206`` (MIT). No code comes
from ``vcruz305/vllm-exl3``.
"""

import dataclasses
import functools
import importlib
import math
import os
import types
from collections.abc import Callable

import torch

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
UNIFIED_ENV = "EXL3_MIXED_K_UNIFIED"
UNIFIED_MODULE_ENV = "EXL3_MIXED_K_UNIFIED_MODULE"
UNIFIED_MODULE = "experimental.exl3_mixedk"


def group_key(expert) -> tuple:
    """Return the (K, mcg, mul1) layout of each projection of one expert."""
    return tuple(
        (expert[name].K, expert[name].mcg, expert[name].mul1)
        for name in PROJECTIONS
    )


@functools.cache
def _unified_module(name):
    """Import the unified mixed-K extension, or return None."""
    try:
        module = importlib.import_module(name)
    except ImportError:
        return None
    return module if module.available() else None


@dataclasses.dataclass
class ExpertGroup:
    """Hold one K group: its layer expert IDs, route map and native view."""

    key: tuple
    experts: tuple[int, ...]
    route_map: torch.Tensor
    view: types.SimpleNamespace


@dataclasses.dataclass
class MixedState:
    """Replace the uniform fused state of a layer with mixed-K groups."""

    groups: list[ExpertGroup]
    native: Callable
    coop: Callable
    unified: types.SimpleNamespace | None = None
    unified_kernel: Callable | None = None

    @classmethod
    def build(cls, layer, linears, method):
        """Group experts by layout and build stock tables for each group.

        Args:
            layer: The vLLM layer that owns the experts.
            linears: One dict of ``LinearEXL3`` objects for each expert.
            method: The plugin ``Exl3MoEMethod`` class. Its static functions
                build the uniform tables and run one uniform layout.

        Returns:
            The mixed state for ``layer.exl3_fused_moe``.

        Raises:
            ValueError: A group uses different codebooks across projections.
        """
        device = linears[0]["gate_proj"].trellis.device
        members: dict[tuple, list[int]] = {}
        for expert_id, expert in enumerate(linears):
            members.setdefault(group_key(expert), []).append(expert_id)
        groups = []
        experts = len(linears)
        for key, ids in sorted(members.items(), key=lambda item: item[1][0]):
            if len({(mcg, mul1) for _, mcg, mul1 in key}) != 1:
                raise ValueError(
                    f"EXL3 mixed-K group {key}: projection codebooks differ"
                )
            # Index ``experts`` is the caller sentinel (EP remote routes).
            mapping = torch.full((experts + 1,), len(ids), dtype=torch.long)
            mapping[torch.tensor(ids)] = torch.arange(len(ids))
            local = [linears[index] for index in ids]
            view = types.SimpleNamespace(
                # pylint: disable-next=protected-access
                exl3_fused_moe=method._make_fused_state(local),
                exl3_moe_linears=local,
                swiglu_limit=layer.swiglu_limit,
            )
            groups.append(
                ExpertGroup(key, tuple(ids), mapping.to(device), view)
            )
        # pylint: disable-next=protected-access
        state = cls(groups, method._apply_fused_native, method._apply_coop)
        if os.environ.get(UNIFIED_ENV) == "1":
            state.unified, state.unified_kernel = _unified_view(
                layer, linears, method
            )
        return state

    def summary(self) -> list[dict]:
        """Describe each group for logs and probe receipts."""
        return [
            {
                "k": [entry[0] for entry in group.key],
                "codebook": "mul1" if group.key[0][2] else "mcg",
                "experts": len(group.experts),
            }
            for group in self.groups
        ]

    def apply(self, layer, x, topk_weights, topk_ids):
        """Run every group through the native fused path and add outputs.

        Args:
            layer: The vLLM layer. The group views hold the state it needs.
            x: Input rows, FP16 or BF16.
            topk_weights: Routing weights with the shape of ``topk_ids``.
            topk_ids: Layer expert IDs; the value ``len(experts)`` is a
                remote route.

        Returns:
            The MoE output in ``x.dtype``, or None when a group declines.
        """
        del layer
        if self.unified is not None:
            return self.native(
                self.unified,
                x,
                topk_weights,
                topk_ids,
                kernel=self.unified_kernel,
            )
        total = torch.zeros(
            (x.shape[0], x.shape[-1]), dtype=torch.float32, device=x.device
        )
        for group in self.groups:
            local = group.route_map[topk_ids.long()]
            output = self.native(
                group.view, x, topk_weights, local, out_dtype=torch.float32
            )
            if output is None:
                return None
            total.add_(output)
        return total.to(x.dtype)

    def apply_coop(self, layer, x, topk_weights, topk_ids):
        """Run every group through the cooperative decode kernel.

        Routes to other groups keep a valid expert ID and get a zero weight,
        so the kernel skips them.

        Returns:
            The MoE output in ``x.dtype``, or None when a group declines.
        """
        total = torch.zeros(
            (x.shape[0], x.shape[-1]), dtype=torch.float32, device=x.device
        )
        for group in self.groups:
            local = group.route_map[topk_ids.long()]
            inside = local < len(group.experts)
            group.view.exl3_coop_moe = layer.exl3_coop_moe
            output = self.coop(
                group.view,
                x,
                torch.where(inside, topk_weights, 0),
                torch.where(inside, local, 0),
                out_dtype=torch.float32,
            )
            if output is None:
                return None
            total.add_(output)
        return total.to(x.dtype)


def _unified_view(layer, linears, method):
    """Build one all-expert view for ``exl3_moe_mixedk``, or return Nones."""
    module = _unified_module(os.environ.get(UNIFIED_MODULE_ENV, UNIFIED_MODULE))
    keys = {group_key(expert) for expert in linears}
    codebooks = {(mcg, mul1) for key in keys for _, mcg, mul1 in key}
    encoded = _encoded_k(module, linears) if module is not None else None
    device = linears[0]["gate_proj"].trellis.device
    # The stock buffers hold the stock group count; the kernel needs no more.
    concurrency = module is not None and module.max_concurrency(
        device
    ) >= _stock_concurrency(device)
    if (
        module is None
        or len(codebooks) != 1
        or encoded is None
        or not concurrency
    ):
        print(
            "EXL3 mixed-K: the unified kernel is not usable "
            f"(module={module is not None}, codebooks={len(codebooks)}, "
            f"supported_k={encoded is not None}, "
            f"concurrency={concurrency}); the grouped path runs",
            flush=True,
        )
        return None, None
    # The first call allocates the lock buffer; do it before graph capture.
    module.prepare(device)
    # Per-expert K replaces the scalar K; the pointer tables are unchanged.
    projections = {}
    for projection in PROJECTIONS:
        group = [expert[projection] for expert in linears]
        projections[projection] = {
            "K": torch.tensor(encoded[projection], dtype=torch.int32).to(
                device
            ),
            "mcg": group[0].mcg,
            "mul1": group[0].mul1,
            **{
                suffix: torch.tensor(
                    [getattr(item, suffix).data_ptr() for item in group],
                    dtype=torch.long,
                ).to(device)
                for suffix in ("trellis", "suh", "svh")
            },
        }
    # The uniform builder gives the shared scratch buffers.
    first = linears[0]
    _, buffers = method._make_fused_state(  # pylint: disable=protected-access
        [first]
    )
    # The largest K rounded up selects the kernel instance (3.5 gives 4).
    k_max = math.ceil(
        max(
            float(expert[projection].K)
            for expert in linears
            for projection in PROJECTIONS
        )
    )
    view = types.SimpleNamespace(
        exl3_fused_moe=(projections, buffers),
        exl3_moe_linears=linears,
        swiglu_limit=layer.swiglu_limit,
    )
    kernel = functools.partial(_call_unified, module.exl3_moe_mixedk, k_max)
    return view, kernel


def _encoded_k(module, linears):
    """Return the encoded K of each projection and expert, or None.

    None means that the unified kernel cannot take a K of the layer, for
    example a half-integer K with the mcg codebook.
    """
    encode = getattr(module, "encode_k", None)
    if encode is None:
        return None
    try:
        return {
            projection: [
                encode(expert[projection].K, bool(expert[projection].mul1))
                for expert in linears
            ]
            for projection in PROJECTIONS
        }
    except ValueError:
        return None


def _stock_concurrency(device):
    """Return the expert group count of the stock ``exl3_moe`` kernel."""
    ext = importlib.import_module("exllamav3.ext").exllamav3_ext
    return ext.exl3_moe_max_concurrency(device.index)


def _call_unified(function, k_max, *args):
    """Append the mixed-K arguments to the stock ``exl3_moe`` arguments."""
    return function(*args, k_max, None)
