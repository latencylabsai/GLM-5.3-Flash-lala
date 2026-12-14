"""Partition every EXL3 expert on complete Hadamard blocks."""

import exl3_plugin
import tensor_parallel


def partition_experts(modules, rank, size):
    """Keep gate/up columns and the matching down-projection rows."""
    if size not in (4, 8) or not 0 <= rank < size:
        raise ValueError("The EXL3 expert partition requires TP4 or TP8")
    plans = []
    for expert in modules:
        gate = expert["gate_proj"]
        up = expert["up_proj"]
        down = expert["down_proj"]
        intermediate = gate.output_size
        if (
            up.input_size != gate.input_size
            or up.output_size != intermediate
            or down.input_size != intermediate
            or down.output_size != gate.input_size
            or intermediate % (128 * size)
        ):
            raise ValueError("The EXL3 expert widths lack an exact TP slice")
        first = rank * (intermediate // size)
        last = first + intermediate // size
        local = {
            name: tensor_parallel.partition_module(
                expert[name], 0, gate.input_size, ((first, last),)
            )
            for name in ("gate_proj", "up_proj")
        }
        local["down_proj"] = tensor_parallel.partition_module(
            down, first, last, ((0, down.output_size),)
        )
        plans.append(local)
    return plans


class Exl3TensorParallelMoEMethod(exl3_plugin.Exl3MoEMethod):
    """Compute each expert's local channels for the vLLM late reduction."""

    def __init__(self, layer, modules):
        parallel = layer.moe_config.moe_parallel_config
        if parallel.use_ep or any(
            getattr(parallel, name, 1) != 1
            for name in ("dp_size", "pcp_size", "sp_size")
        ):
            raise ValueError("The EXL3 expert TP path requires EP off and DP1")
        self.exl3_tp_size = parallel.tp_size
        self.partitions = partition_experts(
            modules, parallel.tp_rank, self.exl3_tp_size
        )
        local = [
            {name: plan.module for name, plan in expert.items()}
            for expert in self.partitions
        ]
        super().__init__(layer.moe_config, local)

    def _weight_loader(self, parameter_name):
        """Select packed checkpoint tiles before the existing local loader."""
        load_local = super()._weight_loader(parameter_name)
        suffix = parameter_name.split("_", 1)[1]

        def load(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=False,
        ):
            projection = {
                "w1": "gate_proj",
                "w2": "down_proj",
                "w3": "up_proj",
            }[shard_id]
            plan = self.partitions[expert_id][projection]
            source = plan.source.tensors[suffix]
            if tuple(loaded_weight.shape) != source.shape:
                raise ValueError("The source EXL3 expert tensor differs")
            return load_local(
                param,
                plan.tensor(suffix, loaded_weight),
                weight_name,
                shard_id,
                expert_id,
                return_success,
            )

        setattr(load, "supports_moe_loading", True)
        return load
