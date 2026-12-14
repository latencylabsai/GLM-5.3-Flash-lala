"""Out-of-tree EXL3 quantization adapter for vLLM."""

# pylint: disable=too-many-lines

import collections.abc
import importlib
import os
from pathlib import Path

import torch
import track_b_linear_input
import track_b_linear_output
import track_b_moe_pdl
import track_d_row_limits
from checkpoint import CheckpointLayout, ModuleSpec, checkpoint_names
from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
    RoutedExperts,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import (
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

_DTYPES = {
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
    "torch.int16": torch.int16,
    "torch.int32": torch.int32,
}

_PROFILE_MOE_DETAIL = os.environ.get("EXL3_PROFILE_MOE_DETAIL") == "1"
_MOE_DETAIL_SAMPLES = []


def _record_moe_detail(events):
    """Report CUDA time by fused-MoE stage in opt-in diagnostic runs."""
    if events is None:
        return
    _MOE_DETAIL_SAMPLES.append(events)
    if len(_MOE_DETAIL_SAMPLES) < 256:
        return
    torch.cuda.synchronize()
    totals = [0.0, 0.0, 0.0]
    for sample in _MOE_DETAIL_SAMPLES:
        for index in range(3):
            totals[index] += sample[index].elapsed_time(sample[index + 1])
    calls = len(_MOE_DETAIL_SAMPLES)
    print(
        "EXL3_MOE_DETAIL "
        f"calls={calls} setup_ms={totals[0] / calls:.4f} "
        f"kernel_ms={totals[1] / calls:.4f} "
        f"gather_ms={totals[2] / calls:.4f}",
        flush=True,
    )
    _MOE_DETAIL_SAMPLES.clear()


def cpu_staging_enabled() -> bool:
    """Select CPU buffer copies for GB10 or an explicit override."""
    override = os.environ.get("EXL3_CPU_STAGING")
    if override is not None:
        if override not in {"0", "1"}:
            raise ValueError("EXL3_CPU_STAGING must be 0 or 1")
        return override == "1"
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (
        12,
        1,
    )


def copy_staged(target: torch.Tensor, source: torch.Tensor) -> None:
    """Copy weights directly, or use CPU buffers on GB10."""
    if target.numel() != source.numel():
        raise ValueError("Source and target contain different element counts")
    if not cpu_staging_enabled():
        target.copy_(source.reshape_as(target))
        return
    destination = target.view(-1)
    origin = source.reshape(-1)
    chunk_size = max(1, (8 * 1024 * 1024) // source.element_size())
    for offset in range(0, origin.numel(), chunk_size):
        piece = origin[offset : offset + chunk_size]
        if piece.device.type == "cpu":
            piece = piece.clone()
        destination[offset : offset + chunk_size].copy_(piece)


def _native_linear(module: ModuleSpec, tensors: dict):
    """Wrap loaded EXL3 tensors in the upstream compressed CUDA kernel."""
    from exllamav3.modules.quant.exl3 import (  # pylint: disable=import-outside-toplevel
        LinearEXL3,
    )

    linear = LinearEXL3(
        config=None,
        in_features=module.input_size,
        out_features=module.output_size,
        suh=tensors.get("suh"),
        svh=tensors.get("svh"),
        trellis=tensors["trellis"],
        mul1=tensors.get("mul1"),
        mcg=tensors.get("mcg"),
        out_dtype=torch.float16,
        key=module.name,
    )
    track_b_linear_input.configure(linear)
    track_b_linear_output.configure(linear)
    return linear


class Exl3LinearMethod(LinearMethodBase):
    """Keep EXL3 trellis tensors packed and call ExLlamaV3 CUDA kernels."""

    def __init__(self, modules: tuple[ModuleSpec, ...]):
        self.modules = modules
        self._slices: dict[str, list[tuple[int, int]]] = {}
        self._output_sizes: list[int] = []
        self._loaded: set[tuple[str, int]] = set()

    def _weight_loader(self, suffix: str):
        """Return a vLLM loader for one EXL3 tensor suffix."""

        def load(param, loaded_weight, shard_id=None):
            index = 0 if shard_id is None else int(shard_id)
            spec = self.modules[index].tensors.get(suffix)
            if spec is None:
                raise ValueError(
                    f"{self.modules[index].name}: unexpected {suffix}"
                )
            if tuple(loaded_weight.shape) != spec.shape:
                raise ValueError(
                    f"{self.modules[index].name}.{suffix}: expected "
                    f"{spec.shape}, got {tuple(loaded_weight.shape)}"
                )
            if loaded_weight.dtype != _DTYPES[spec.dtype]:
                raise ValueError(
                    f"{self.modules[index].name}.{suffix}: expected "
                    f"{spec.dtype}, got {loaded_weight.dtype}"
                )
            offset, length = self._slices[suffix][index]
            copy_staged(
                param.data[offset : offset + length],
                loaded_weight.reshape(-1),
            )
            self._loaded.add((suffix, index))

        return load

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ) -> None:
        """Allocate compressed tensor parameters for vLLM's weight loader."""
        del input_size, output_size, params_dtype, extra_weight_attrs
        if layer.tp_size != 1:
            raise NotImplementedError("EXL3 currently requires TP=1")
        if len(output_partition_sizes) != len(self.modules):
            raise ValueError(
                f"{layer.prefix}: expected {len(self.modules)} output shards, "
                f"got {len(output_partition_sizes)}"
            )
        self._output_sizes = list(output_partition_sizes)
        for module, output_size in zip(
            self.modules, output_partition_sizes, strict=True
        ):
            if module.input_size != input_size_per_partition:
                raise ValueError(
                    f"{module.name}: input width {module.input_size} does "
                    f"not match vLLM width {input_size_per_partition}"
                )
            if module.output_size < output_size and not module.name.endswith(
                ".kv_a_proj_with_mqa"
            ):
                raise ValueError(
                    f"{module.name}: output width {module.output_size} is "
                    f"smaller than vLLM width {output_size}"
                )
        suffixes = set().union(*(m.tensors for m in self.modules))
        suffixes.discard("bias")
        for suffix in sorted(suffixes):
            slices = []
            offset = 0
            dtypes = {
                m.tensors[suffix].dtype
                for m in self.modules
                if suffix in m.tensors
            }
            if len(dtypes) != 1:
                raise ValueError(f"{layer.prefix}.{suffix}: mixed dtypes")
            for module in self.modules:
                spec = module.tensors.get(suffix)
                length = (
                    0
                    if spec is None
                    else spec.n_bytes // _DTYPES[spec.dtype].itemsize
                )
                slices.append((offset, length))
                offset += length
            self._slices[suffix] = slices
            parameter = torch.nn.Parameter(
                torch.empty(offset, dtype=_DTYPES[dtypes.pop()]),
                requires_grad=False,
            )
            set_weight_attrs(
                parameter,
                {"weight_loader": self._weight_loader(suffix)},
            )
            layer.register_parameter(suffix, parameter)

    def process_weights_after_loading(self, layer) -> None:
        """Construct native EXL3 kernel wrappers over loaded Parameters."""
        expected = {
            (suffix, index)
            for index, module in enumerate(self.modules)
            for suffix in module.tensors
            if suffix != "bias"
        }
        missing = expected - self._loaded
        if missing:
            raise ValueError(
                f"{layer.prefix}: {len(missing)} EXL3 tensors were not loaded; "
                f"first missing: {next(iter(sorted(missing)))}"
            )
        linears = []
        for index, module in enumerate(self.modules):
            tensors = {}
            for suffix, spec in module.tensors.items():
                if suffix == "bias":
                    continue
                offset, length = self._slices[suffix][index]
                data = getattr(layer, suffix).data
                tensors[suffix] = data[offset : offset + length].view(
                    spec.shape
                )
            linears.append(_native_linear(module, tensors))
        layer.exl3_linears = linears

    def apply(self, layer, x, bias=None):
        """Run each compressed projection and concatenate merged outputs."""
        source_dtype = x.dtype
        inputs = track_b_linear_input.prepare(x, layer.exl3_linears)
        kwargs = track_b_linear_output.prepare(x, inputs, layer.exl3_linears)
        outputs = []
        for linear, size in zip(
            layer.exl3_linears, self._output_sizes, strict=True
        ):
            output = linear.forward(inputs, {}, **kwargs)
            if output.shape[-1] < size:
                output = torch.nn.functional.pad(
                    output, (0, size - output.shape[-1])
                )
            outputs.append(output[..., :size])
        result = outputs[0] if len(outputs) == 1 else torch.cat(outputs, -1)
        result = result.to(source_dtype)
        if bias is not None:
            result = result + bias
        return result


class Exl3MoEMethod(FusedMoEMethodBase):
    """Correctness-first routed MoE over separate compressed projections."""

    def __init__(self, moe_config, modules: list[dict[str, ModuleSpec]]):
        super().__init__(moe_config)
        self.modules = modules
        self._slices: dict[str, dict[tuple[int, str], tuple[int, int]]] = {}
        self._loaded: set[tuple[int, str, str]] = set()

    def maybe_roundup_sizes(
        self,
        hidden_size,
        intermediate_size_per_partition,
        act_dtype,
        moe_parallel_config,
    ):
        """Keep the checkpoint's exact EXL3 tile dimensions."""
        del act_dtype, moe_parallel_config
        return hidden_size, intermediate_size_per_partition

    def _weight_loader(
        self, parameter_name: str
    ) -> collections.abc.Callable[..., bool | None]:
        """Return a loader indexed by routed expert and projection shard."""

        def load(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=False,
        ):
            del weight_name
            suffix = parameter_name.split("_", 1)[1]
            projection = {
                "w1": "gate_proj",
                "w2": "down_proj",
                "w3": "up_proj",
            }[shard_id]
            module = self.modules[expert_id][projection]
            spec = module.tensors.get(suffix)
            if spec is None or tuple(loaded_weight.shape) != spec.shape:
                raise ValueError(
                    f"{module.name}.{suffix}: unexpected tensor shape "
                    f"{tuple(loaded_weight.shape)}"
                )
            if loaded_weight.dtype != _DTYPES[spec.dtype]:
                raise ValueError(
                    f"{module.name}.{suffix}: expected {spec.dtype}, "
                    f"got {loaded_weight.dtype}"
                )
            offset, length = self._slices[parameter_name][
                (expert_id, projection)
            ]
            copy_staged(
                param.data[offset : offset + length],
                loaded_weight.reshape(-1),
            )
            self._loaded.add((expert_id, projection, suffix))
            return True if return_success else None

        setattr(load, "supports_moe_loading", True)
        return load

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ) -> None:
        """Allocate the routed-expert trellis and side tensors in place."""
        del params_dtype, extra_weight_attrs
        if num_experts != len(self.modules):
            raise ValueError("EXL3 expert count does not match vLLM")
        if layer.moe_config.tp_size != getattr(self, "exl3_tp_size", 1):
            raise NotImplementedError("The EXL3 MoE TP partition differs")
        for expert in self.modules:
            for projection, module in expert.items():
                expected_in = (
                    intermediate_size_per_partition
                    if projection == "down_proj"
                    else hidden_size
                )
                expected_out = (
                    hidden_size
                    if projection == "down_proj"
                    else intermediate_size_per_partition
                )
                if module.input_size != expected_in:
                    raise ValueError(f"{module.name}: unexpected input width")
                if module.output_size < expected_out:
                    raise ValueError(f"{module.name}: unexpected output width")
        for group, projections in (
            ("w13", ("gate_proj", "up_proj")),
            ("w2", ("down_proj",)),
        ):
            suffixes = set().union(
                *(
                    expert[name].tensors
                    for expert in self.modules
                    for name in projections
                )
            )
            suffixes.discard("bias")
            for suffix in sorted(suffixes):
                parameter_name = f"{group}_{suffix}"
                offsets = {}
                offset = 0
                dtypes = set()
                for expert_id, expert in enumerate(self.modules):
                    for projection in projections:
                        spec = expert[projection].tensors.get(suffix)
                        length = 0
                        if spec is not None:
                            dtypes.add(spec.dtype)
                            length = (
                                spec.n_bytes // _DTYPES[spec.dtype].itemsize
                            )
                        offsets[(expert_id, projection)] = (offset, length)
                        offset += length
                if len(dtypes) != 1:
                    raise ValueError(f"{parameter_name}: mixed dtypes")
                self._slices[parameter_name] = offsets
                param = torch.nn.Parameter(
                    torch.empty(offset, dtype=_DTYPES[dtypes.pop()]),
                    requires_grad=False,
                )
                set_weight_attrs(
                    param,
                    {"weight_loader": self._weight_loader(parameter_name)},
                )
                layer.register_parameter(parameter_name, param)

    def process_weights_after_loading(self, layer) -> None:
        """Build one upstream kernel wrapper per expert projection."""
        expected = {
            (expert_id, projection, suffix)
            for expert_id, expert in enumerate(self.modules)
            for projection, module in expert.items()
            for suffix in module.tensors
            if suffix != "bias"
        }
        missing = expected - self._loaded
        if missing:
            raise ValueError(
                f"{len(missing)} routed EXL3 tensors were not loaded; "
                f"first missing: {next(iter(sorted(missing)))}"
            )
        linears = []
        for expert_id, expert in enumerate(self.modules):
            projections = {}
            for projection, module in expert.items():
                group = "w2" if projection == "down_proj" else "w13"
                tensors = {}
                for suffix, spec in module.tensors.items():
                    if suffix == "bias":
                        continue
                    parameter_name = f"{group}_{suffix}"
                    offset, length = self._slices[parameter_name][
                        (expert_id, projection)
                    ]
                    data = getattr(layer, parameter_name).data
                    tensors[suffix] = data[offset : offset + length].view(
                        spec.shape
                    )
                projections[projection] = _native_linear(module, tensors)
            linears.append(projections)
        layer.exl3_moe_linears = linears
        if os.environ.get("EXL3_FUSED_MOE") == "1":
            layouts = {
                tuple((item.K, item.mcg, item.mul1) for item in expert.values())
                for expert in linears
            }
            if len(layouts) > 1:
                import mixed_k  # pylint: disable=import-outside-toplevel

                layer.exl3_fused_moe = mixed_k.MixedState.build(
                    layer, linears, Exl3MoEMethod
                )
                layer.exl3_mixed_k = True
            else:
                layer.exl3_fused_moe = self._make_fused_state(linears)
            if os.environ.get("EXL3_MOE_PDL") == "1":
                track_b_moe_pdl.configure(
                    linears[0]["gate_proj"].trellis.device
                )
            if os.environ.get("EXL3_COOP_MOE") == "1":
                layer.exl3_coop_moe = self._make_coop_buffers(linears)

    @staticmethod
    def _make_coop_buffers(linears):
        """Keep decode scratch per layer, as the upstream kernel does."""
        gate = linears[0]["gate_proj"]
        down = linears[0]["down_proj"]
        slots = 16
        hidden = gate.in_features
        intermediate = gate.out_features
        output_width = down.out_features
        device = gate.trellis.device
        had_g = torch.empty((slots, hidden), dtype=torch.half, device=device)
        gu_g = torch.empty(
            (slots, intermediate), dtype=torch.half, device=device
        )
        ctr_len = (
            slots * (intermediate // 128) + output_width // 128 + 3 + 2 * slots
        )
        return (
            had_g,
            torch.empty_like(had_g),
            gu_g,
            torch.empty_like(gu_g),
            torch.empty_like(gu_g),
            torch.empty(
                (slots, output_width), dtype=torch.float, device=device
            ),
            torch.zeros(ctr_len, dtype=torch.int, device=device),
        )

    @staticmethod
    def _make_fused_state(linears):
        """Build GPU pointer tables for ExLlamaV3's grouped MoE kernel."""
        from exllamav3.ext import (  # pylint: disable=import-outside-toplevel
            exllamav3_ext as ext,
        )
        from exllamav3.util.tensor import (  # pylint: disable=import-outside-toplevel
            g_tensor_cache,
        )

        device = linears[0]["gate_proj"].trellis.device
        projections = {}
        for name in ("gate_proj", "up_proj", "down_proj"):
            group = [expert[name] for expert in linears]
            sizes = {(item.in_features, item.out_features) for item in group}
            codebooks = {(item.K, item.mcg, item.mul1) for item in group}
            if len(sizes) != 1 or len(codebooks) != 1:
                raise ValueError(f"EXL3 {name} experts have mixed layouts")
            projections[name] = {
                "K": group[0].K,
                "mcg": group[0].mcg,
                "mul1": group[0].mul1,
                "trellis": torch.tensor(
                    [item.trellis.data_ptr() for item in group],
                    dtype=torch.long,
                    device=device,
                ),
                "suh": torch.tensor(
                    [item.suh.data_ptr() for item in group],
                    dtype=torch.long,
                    device=device,
                ),
                "svh": torch.tensor(
                    [item.svh.data_ptr() for item in group],
                    dtype=torch.long,
                    device=device,
                ),
            }
        hidden = linears[0]["gate_proj"].in_features
        intermediate = linears[0]["gate_proj"].out_features
        rows = 16
        concurrency = ext.exl3_moe_max_concurrency(device.index)
        buffers = (
            g_tensor_cache.get(
                device,
                (concurrency, rows, hidden),
                torch.half,
                "vllm_moe_state_g",
            ),
            g_tensor_cache.get(
                device,
                (concurrency, rows, hidden),
                torch.half,
                "vllm_moe_state_u",
            ),
            g_tensor_cache.get(
                device,
                (concurrency, rows, intermediate),
                torch.half,
                "vllm_moe_intermediate_g",
            ),
            g_tensor_cache.get(
                device,
                (concurrency, rows, intermediate),
                torch.half,
                "vllm_moe_intermediate_u",
            ),
        )
        return projections, buffers

    @staticmethod
    def _apply_fused(layer, x, topk_weights, topk_ids):
        """Dispatch prefill chunks before the unchanged native MoE path."""
        native = Exl3MoEMethod._apply_fused_native
        if getattr(layer, "exl3_mixed_k", False):
            native = layer.exl3_fused_moe.apply
        if os.environ.get("EXL3_PREFILL_GPU_CHUNKS") == "1":
            import track_b_prefill_chunks  # pylint: disable=import-outside-toplevel

            limits = track_b_prefill_chunks.ChunkLimits.from_environment()
            if x.shape[0] == 0 or x.shape[0] > limits.chunk_rows(
                topk_ids.shape[1]
            ):
                return track_b_prefill_chunks.apply_chunks(
                    layer,
                    x,
                    topk_weights,
                    topk_ids,
                    native,
                    limits,
                )
        return native(layer, x, topk_weights, topk_ids)

    @staticmethod
    def _apply_fused_native(
        layer, x, topk_weights, topk_ids, out_dtype=None, kernel=None
    ):
        """Run selected experts in the upstream deterministic fused path."""
        from exllamav3.ext import (  # pylint: disable=import-outside-toplevel
            exllamav3_ext as ext,
        )
        from exllamav3.util.tensor import (  # pylint: disable=import-outside-toplevel
            g_tensor_cache,
        )

        projections, buffers = layer.exl3_fused_moe
        # The mixed-K path adds FP32 group outputs or sets a unified kernel.
        dtype = x.dtype if out_dtype is None else out_dtype
        kernel = ext.exl3_moe if kernel is None else kernel
        assignments = topk_ids.numel()
        limits = track_d_row_limits.RowLimits.from_environment()
        prefill_enabled = os.environ.get("EXL3_FUSED_MOE_PREFILL") == "1"
        graph_enabled = os.environ.get("EXL3_FUSED_MOE_GRAPH") == "1"
        bounded = graph_enabled and x.shape[0] <= limits.rows
        if assignments > 16 and not bounded:
            if not prefill_enabled or assignments > 4096:
                return None
        detail_events = None
        if _PROFILE_MOE_DETAIL and assignments <= 16:
            detail_events = [
                torch.cuda.Event(enable_timing=True) for _ in range(4)
            ]
            detail_events[0].record()
        routes = None
        fused_dispatch = (
            bounded
            and os.environ.get("EXL3_FUSED_MOE_DISPATCH") == "1"
            and 1 <= x.shape[0] <= limits.rows
            and 1 <= topk_ids.shape[1] <= 32
            and assignments <= limits.route_slots
            and x.is_contiguous()
            and topk_ids.is_contiguous()
            and topk_weights.is_contiguous()
        )
        if fused_dispatch:
            from moe_dispatch import (  # pylint: disable=import-outside-toplevel
                prepare_routes,
            )

            routes = prepare_routes(
                topk_ids, topk_weights, len(layer.exl3_moe_linears), inputs=x
            )
            flat_experts = routes.flat_experts
            expert_count = routes.expert_count
        else:
            flat_experts = topk_ids.reshape(-1).long()
            expert_count = torch.zeros(
                len(layer.exl3_moe_linears) + 1,
                dtype=torch.long,
                device=x.device,
            )
            expert_count.scatter_add_(
                0, flat_experts, torch.ones_like(flat_experts)
            )
        capacity = 16
        tiers = [(-1, 1, 16, 16)]
        if assignments > 16:
            if bounded:
                # GLM top-k selects each expert at most once per row.
                if x.shape[0] <= 16:
                    capacity = 16
                elif x.shape[0] <= 64:
                    capacity = 64
                else:
                    capacity = 1 << (x.shape[0] - 1).bit_length()
                tiers = [(-1, 1, capacity, 16)]
            else:
                capacity = 64
                counts = expert_count[:-1].tolist()
                if max(counts) > capacity:
                    return None
                if not all(
                    projections[name]["mul1"]
                    for name in ("gate_proj", "up_proj", "down_proj")
                ):
                    return None
                tiers = [
                    (sum(1 <= count <= 16 for count in counts), 1, 16, 16),
                    (sum(17 <= count <= 32 for count in counts), 17, 32, 32),
                    (sum(33 <= count <= 64 for count in counts), 33, 64, 64),
                ]
        if capacity > 16:
            device = x.device
            hidden = x.shape[-1]
            intermediate = layer.exl3_moe_linears[0]["gate_proj"].out_features
            concurrency = ext.exl3_moe_max_concurrency(device.index)
            buffers = (
                g_tensor_cache.get(
                    device,
                    (concurrency, capacity, hidden),
                    torch.half,
                    "vllm_moe_prefill_state_g",
                ),
                g_tensor_cache.get(
                    device,
                    (concurrency, capacity, hidden),
                    torch.half,
                    "vllm_moe_prefill_state_u",
                ),
                g_tensor_cache.get(
                    device,
                    (concurrency, capacity, intermediate),
                    torch.half,
                    "vllm_moe_prefill_intermediate_g",
                ),
                g_tensor_cache.get(
                    device,
                    (concurrency, capacity, intermediate),
                    torch.half,
                    "vllm_moe_prefill_intermediate_u",
                ),
            )
        if routes is None:
            order = flat_experts.argsort()
            token = torch.arange(x.shape[0], device=x.device).repeat_interleave(
                topk_ids.shape[1]
            )
            token_sorted = token[order]
            weight_sorted = topk_weights.reshape(-1)[order].half().contiguous()
            inverse_order = torch.empty_like(order).scatter_(
                0, order, torch.arange(assignments, device=x.device)
            )
            expert_start = torch.cumsum(expert_count, 0) - expert_count
            tables = torch.stack(
                [expert_start, expert_start, (expert_count > 0).long()]
            )
        else:
            token_sorted = routes.token_sorted
            weight_sorted = routes.weight_sorted
            inverse_order = routes.inverse_order
            tables = routes.tables
        scratch = torch.empty(
            (assignments, x.shape[-1]), dtype=torch.float, device=x.device
        )
        allocate_output = torch.zeros if routes is None else torch.empty
        output = allocate_output(
            (x.shape[0], x.shape[-1]), dtype=torch.float, device=x.device
        )
        gate = projections["gate_proj"]
        up = projections["up_proj"]
        down = projections["down_proj"]
        kernel_args = (
            x.half().contiguous() if routes is None else routes.inputs,
            output,
            expert_count,
            token_sorted,
            weight_sorted,
            *buffers,
            0,
            gate["K"],
            up["K"],
            down["K"],
            gate["trellis"],
            gate["suh"],
            gate["svh"],
            up["trellis"],
            up["suh"],
            up["svh"],
            down["trellis"],
            down["suh"],
            down["svh"],
            gate["mcg"],
            gate["mul1"],
            up["mcg"],
            up["mul1"],
            down["mcg"],
            down["mul1"],
            layer.swiglu_limit or 0.0,
        )
        if detail_events is not None:
            detail_events[1].record()
        for active, low, high, tile in tiers:
            if active:
                kernel(
                    *kernel_args,
                    active,
                    scratch,
                    tables[0],
                    low,
                    high,
                    tile,
                )
        if detail_events is not None:
            detail_events[2].record()
        if routes is not None:
            result = track_b_moe_pdl.gather_weighted(
                scratch, routes, topk_ids.shape[1], dtype
            )
            if detail_events is not None:
                detail_events[3].record()
                _record_moe_detail(detail_events)
            return result
        ext.exl3_moe_gather(
            output,
            scratch,
            flat_experts,
            inverse_order,
            tables[1, :-1],
            tables[0, :-1],
            tables[2, :-1],
            weight_sorted,
        )
        if detail_events is not None:
            detail_events[3].record()
            _record_moe_detail(detail_events)
        return output.to(dtype)

    @staticmethod
    def _apply_coop(layer, x, topk_weights, topk_ids, out_dtype=None):
        """Use upstream decode-shaped EXL3 kernel for one token."""
        from exllamav3.ext import (  # pylint: disable=import-outside-toplevel
            exllamav3_ext as ext,
        )

        if x.shape[0] != 1 or topk_ids.numel() > 16:
            return None
        if getattr(layer, "exl3_mixed_k", False):
            return layer.exl3_fused_moe.apply_coop(
                layer, x, topk_weights, topk_ids
            )
        projections, _ = layer.exl3_fused_moe
        gate = projections["gate_proj"]
        up = projections["up_proj"]
        down = projections["down_proj"]
        if (
            gate["K"] != up["K"]
            or len({gate["mcg"], up["mcg"], down["mcg"]}) != 1
            or len({gate["mul1"], up["mul1"], down["mul1"]}) != 1
        ):
            return None
        hidden = layer.exl3_moe_linears[0]["gate_proj"].in_features
        intermediate = layer.exl3_moe_linears[0]["gate_proj"].out_features
        output_width = layer.exl3_moe_linears[0]["down_proj"].out_features
        if any(size % 128 for size in (hidden, intermediate, output_width)):
            return None
        result = torch.empty((1, hidden), dtype=torch.float, device=x.device)
        ext.exl3_moe_coop(
            x.half().contiguous(),
            topk_ids.long().contiguous(),
            topk_weights.half().contiguous(),
            -1,
            -1,
            hidden,
            gate["trellis"],
            gate["suh"],
            gate["svh"],
            up["trellis"],
            up["suh"],
            up["svh"],
            down["trellis"],
            down["suh"],
            down["svh"],
            None,
            None,
            None,
            gate["K"],
            up["K"],
            down["K"],
            gate["mcg"],
            gate["mul1"],
            0,
            layer.swiglu_limit or 0.0,
            True,
            *layer.exl3_coop_moe,
            result,
            None,
            None,
        )
        return result.to(x.dtype if out_dtype is None else out_dtype)

    def get_fused_moe_quant_config(self, layer):
        """Return the minimal MoE config for the routed-expert runner."""
        del layer
        return FusedMoEQuantConfig.make()

    def apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
    ):
        """Dispatch selected experts while preserving GLM SwiGLU math."""
        del shared_experts, shared_experts_input
        if hasattr(layer, "exl3_coop_moe"):
            cooperative = self._apply_coop(layer, x, topk_weights, topk_ids)
            if cooperative is not None:
                return cooperative
        if hasattr(layer, "exl3_fused_moe"):
            fused = self._apply_fused(layer, x, topk_weights, topk_ids)
            if fused is not None:
                return fused
        result = torch.zeros_like(x)
        limit = layer.swiglu_limit
        routes: dict[int, tuple[list[int], list[int]]] = {}
        for token_id, selected in enumerate(topk_ids.tolist()):
            for slot_id, expert_id in enumerate(selected):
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
            weight = topk_weights[token_index, slot_index, None]
            result.index_add_(
                0, token_index, (output.to(x.dtype) * weight).to(x.dtype)
            )
        return result


class Exl3Config(QuantizationConfig):
    """vLLM configuration for native EXL3 checkpoint weights."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.layout: CheckpointLayout | None = None

    @classmethod
    def get_name(cls) -> str:
        """Return the checkpoint quantization identifier."""
        return "exl3"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        """List activation types accepted through fp16 EXL3 kernels."""
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        """Require at least SM90 for the supported GPU builds."""
        return 90

    @staticmethod
    def get_config_filenames() -> list[str]:
        """Use the quantization_config embedded in config.json."""
        return []

    @classmethod
    def from_config(cls, config: dict) -> "Exl3Config":
        """Create the plugin config from Hugging Face model metadata."""
        return cls(config)

    def maybe_update_config(self, model_name, hf_config=None, revision=None):
        """Read the per-tensor EXL3 allocation manifest."""
        del hf_config, revision
        capability = current_platform.get_device_capability()
        if capability is None or capability.to_int() not in {90, 100, 121}:
            raise ValueError(
                f"EXL3 supports SM90, SM100, and SM121; got {capability}"
            )
        path = Path(model_name)
        if not path.is_dir():
            raise ValueError("EXL3 currently requires a local checkpoint")
        self.layout = CheckpointLayout.from_directory(path)

    def get_quant_method(self, layer, prefix):
        """Assign native methods to quantized vLLM layers."""
        if isinstance(layer, RoutedExperts):
            if self.layout is None:
                raise RuntimeError("EXL3 manifest has not been loaded")
            source = checkpoint_names(prefix.removesuffix(".routed_experts"))[0]
            modules = []
            for expert_id in range(layer.global_num_experts):
                expert = {}
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    name = f"{source}.{expert_id}.{projection}"
                    try:
                        expert[projection] = self.layout.modules[name]
                    except KeyError as exc:
                        raise ValueError(
                            f"{name}: EXL3 expert projection is missing"
                        ) from exc
                modules.append(expert)
            from expert_parallel import (  # pylint: disable=import-outside-toplevel
                create_moe_method,
            )

            return create_moe_method(layer, modules)
        if not isinstance(layer, (LinearBase, ParallelLMHead)):
            return None
        if self.layout is None:
            raise RuntimeError("EXL3 manifest has not been loaded")
        names = checkpoint_names(prefix)
        found = [self.layout.modules.get(name) for name in names]
        if all(module is None for module in found):
            return UnquantizedLinearMethod()
        if any(module is None for module in found):
            raise ValueError(f"{prefix}: partially quantized merged projection")
        from tensor_parallel import (  # pylint: disable=import-outside-toplevel
            Exl3TensorParallelLinearMethod,
        )

        return Exl3TensorParallelLinearMethod(
            tuple(module for module in found if module is not None)
        )


def register() -> None:
    """Register the EXL3 quantization method in every vLLM process."""
    for module in os.environ.get("EXL3_TIER0_HOOKS", "").split(","):
        if module:
            importlib.import_module(module).install()
    if os.environ.get("EXL3_PROFILE_METHODS") == "1":
        from profile_exl3_methods import (  # pylint: disable=import-outside-toplevel
            install,
        )
        from tensor_parallel import (  # pylint: disable=import-outside-toplevel
            Exl3TensorParallelLinearMethod,
        )

        install(Exl3TensorParallelLinearMethod, Exl3MoEMethod)
    register_quantization_config("exl3")(Exl3Config)
