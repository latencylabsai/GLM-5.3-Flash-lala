"""Keep whole EXL3 experts on the vLLM expert-parallel ranks."""

import dataclasses
import os
from collections.abc import Callable

import exl3_plugin
import torch


def canonical_expert_map(layer):
    """Read the canonical buffer before vLLM assigns its quant method."""
    expert_map = getattr(layer, "_expert_map", None)
    if expert_map is None:
        raise ValueError("The canonical vLLM expert map is absent")
    return expert_map


@dataclasses.dataclass(frozen=True)
class ExpertPartition:
    """Map global checkpoint expert IDs to one rank's whole experts."""

    global_count: int
    global_ids: tuple[int, ...]
    global_to_local: tuple[int, ...]

    @classmethod
    def from_layer(cls, layer):
        """Use the vLLM map for this layer, including uneven partitions."""
        parallel = layer.moe_config.moe_parallel_config
        if not parallel.use_ep or parallel.ep_size <= 1:
            raise ValueError("EXL3 EP requires more than one expert rank")
        if parallel.tp_size != 1:
            raise ValueError("EXL3 EP requires whole expert projections")
        if any(
            getattr(parallel, name, 1) != 1
            for name in ("dp_size", "pcp_size", "sp_size")
        ):
            raise NotImplementedError("EXL3 EP requires DP=1, PCP=1, SP=1")
        if getattr(parallel, "enable_eplb", False):
            raise NotImplementedError("EXL3 EP does not support EPLB")
        expert_map = canonical_expert_map(layer)
        if expert_map is None:
            raise ValueError("The vLLM expert map is absent")
        mapping = tuple(int(value) for value in expert_map.cpu().tolist())
        if len(mapping) != layer.global_num_experts:
            raise ValueError("The vLLM expert map has the wrong global count")
        local_count = layer.local_num_experts
        if local_count <= 0:
            raise ValueError("Each EXL3 EP rank must have a local expert")
        global_ids = [-1] * local_count
        for global_id, local_id in enumerate(mapping):
            if local_id == -1:
                continue
            if not 0 <= local_id < local_count or global_ids[local_id] != -1:
                raise ValueError("The vLLM expert map has an invalid local ID")
            global_ids[local_id] = global_id
        if -1 in global_ids:
            raise ValueError("The vLLM expert map omits a local expert")
        return cls(len(mapping), tuple(global_ids), mapping)

    def local_id(self, global_id):
        """Return a local checkpoint ID or -1 for a remote expert."""
        if not 0 <= global_id < self.global_count:
            raise ValueError(f"EXL3 global expert ID is invalid: {global_id}")
        return self.global_to_local[global_id]

    def map_routes(self, expert_map, global_ids):
        """Map remote routes to the native grouped kernel's sentinel bin."""
        local_ids = expert_map[global_ids.long()].long()
        return local_ids.masked_fill(local_ids < 0, len(self.global_ids))


class Exl3ExpertParallelMethod(exl3_plugin.Exl3MoEMethod):
    """Compute local expert contributions for the vLLM late reduction."""

    def __init__(self, layer, modules):
        self.partition = ExpertPartition.from_layer(layer)
        if len(modules) != self.partition.global_count:
            raise ValueError("EXL3 EP global modules do not match the layer")
        local_modules = [modules[index] for index in self.partition.global_ids]
        super().__init__(layer.moe_config, local_modules)

    def _weight_loader(self, parameter_name) -> Callable[..., bool | None]:
        """Skip remote checkpoint weights without a tensor split."""
        load_local = super()._weight_loader(parameter_name)

        def load(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=False,
        ):
            local_id = self.partition.local_id(expert_id)
            if local_id < 0:
                return False if return_success else None
            return load_local(
                param,
                loaded_weight,
                weight_name,
                shard_id,
                local_id,
                return_success,
            )

        setattr(load, "supports_moe_loading", True)
        return load

    def apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
    ):
        """Return the local sum without a collective or new route weights."""
        del shared_experts, shared_experts_input
        local_ids = self.partition.map_routes(
            canonical_expert_map(layer), topk_ids
        )
        # The grouped kernel skips its sentinel bin without a host read.
        if hasattr(layer, "exl3_fused_moe"):
            fused = self._apply_fused(layer, x, topk_weights, local_ids)
            if fused is not None:
                return fused
        return self.apply_local_reference(layer, x, topk_weights, local_ids)

    @staticmethod
    def apply_local_reference(layer, x, weights, local_ids):
        """Compute local routes with the separate compressed projections."""
        result = torch.zeros_like(x)
        limit = layer.swiglu_limit
        routes: dict[int, tuple[list[int], list[int]]] = {}
        for token_id, selected in enumerate(local_ids.tolist()):
            for slot_id, expert_id in enumerate(selected):
                if expert_id == len(layer.exl3_moe_linears):
                    continue
                tokens, slots = routes.setdefault(expert_id, ([], []))
                tokens.append(token_id)
                slots.append(slot_id)
        for expert_id, (tokens, slots) in routes.items():
            expert = layer.exl3_moe_linears[expert_id]
            token_index = torch.tensor(tokens, device=x.device)
            slot_index = torch.tensor(slots, device=x.device)
            inputs = x[token_index].to(torch.float16).contiguous()
            gate = expert["gate_proj"].forward(inputs, {})
            up = expert["up_proj"].forward(inputs, {})
            if limit is not None:
                gate = torch.clamp(gate, max=limit)
                up = torch.clamp(up, min=-limit, max=limit)
            hidden = gate * torch.sigmoid(gate) * up
            output = expert["down_proj"].forward(hidden.contiguous(), {})
            weight = weights[token_index, slot_index, None]
            result.index_add_(
                0, token_index, (output.to(x.dtype) * weight).to(x.dtype)
            )
        return result


def create_moe_method(layer, modules):
    """Select local whole experts only when vLLM enables EP."""
    if layer.moe_config.moe_parallel_config.use_ep:
        if os.environ.get("EXL3_EP_PLACEMENT_PLAN"):
            # pylint: disable-next=import-outside-toplevel
            import track_d_expert_placement

            track_d_expert_placement.apply(layer)
        return Exl3ExpertParallelMethod(layer, modules)
    if os.environ.get("EXL3_MOE_TP") == "1" and layer.moe_config.tp_size > 1:
        import moe_tensor_parallel  # pylint: disable=import-outside-toplevel

        return moe_tensor_parallel.Exl3TensorParallelMoEMethod(layer, modules)
    return exl3_plugin.Exl3MoEMethod(layer.moe_config, modules)
