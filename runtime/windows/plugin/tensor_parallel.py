"""Partition compressed EXL3 linears on Hadamard block boundaries."""

import dataclasses
import math

import torch
import track_b_linear_input
import track_b_linear_output
from checkpoint import ModuleSpec, TensorSpec
from exl3_plugin import _DTYPES, _native_linear, copy_staged
from vllm.model_executor.layers.linear import LinearMethodBase, ReplicatedLinear
from vllm.model_executor.utils import set_weight_attrs

_BLOCK = 128


@dataclasses.dataclass(frozen=True)
class OutputSpan:
    """A packed output interval and its requested logical interval."""

    first: int
    last: int
    trim: int
    width: int


@dataclasses.dataclass(frozen=True)
class LinearPartition:
    """The packed local projection and its output selection."""

    source: ModuleSpec
    module: ModuleSpec
    input_first: int
    input_last: int
    outputs: tuple[OutputSpan, ...]

    def tensor(self, suffix: str, value: torch.Tensor) -> torch.Tensor:
        """Select compressed tiles without dense reconstruction."""
        if suffix == "suh":
            return value[self.input_first : self.input_last].contiguous()
        if suffix in {"svh", "bias"}:
            pieces = [value[item.first : item.last] for item in self.outputs]
            return torch.cat(pieces).contiguous()
        if suffix == "trellis":
            rows = value[self.input_first // 16 : self.input_last // 16]
            pieces = [
                rows[:, item.first // 16 : item.last // 16]
                for item in self.outputs
            ]
            return torch.cat(pieces, dim=1).contiguous()
        return value

    def select(self, value: torch.Tensor) -> torch.Tensor:
        """Trim block overlap and preserve each merged projection's order."""
        offset = 0
        pieces = []
        for item in self.outputs:
            width = item.last - item.first
            piece = value[..., offset + item.trim : offset + width]
            piece = piece[..., : item.width]
            if piece.shape[-1] < item.width:
                piece = torch.nn.functional.pad(
                    piece, (0, item.width - piece.shape[-1])
                )
            pieces.append(piece)
            offset += width
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)


def partition_module(
    module: ModuleSpec,
    input_first: int,
    input_last: int,
    output_ranges: tuple[tuple[int, int], ...],
) -> LinearPartition:
    """Describe a local EXL3 projection with complete Hadamard blocks."""
    if not 0 <= input_first < input_last <= module.input_size:
        raise ValueError(f"{module.name}: invalid input partition")
    if input_first % _BLOCK or input_last % _BLOCK:
        raise ValueError(
            f"{module.name}: input partition splits a Hadamard block"
        )
    outputs = []
    for first, last in output_ranges:
        if first < 0 or last <= first or first >= module.output_size:
            raise ValueError(f"{module.name}: invalid output partition")
        block_first = first // _BLOCK * _BLOCK
        block_last = min(math.ceil(last / _BLOCK) * _BLOCK, module.output_size)
        outputs.append(
            OutputSpan(
                block_first, block_last, first - block_first, last - first
            )
        )
    width_in = input_last - input_first
    width_out = sum(item.last - item.first for item in outputs)
    tensors = {}
    for suffix, spec in module.tensors.items():
        shape = spec.shape
        if suffix == "suh":
            shape = (width_in,)
        elif suffix in {"svh", "bias"}:
            shape = (width_out,)
        elif suffix == "trellis":
            shape = (width_in // 16, width_out // 16, shape[2])
        count = math.prod(shape)
        tensors[suffix] = TensorSpec(
            shape, spec.dtype, count * _DTYPES[spec.dtype].itemsize
        )
    local = dataclasses.replace(module, tensors=tensors)
    return LinearPartition(
        module, local, input_first, input_last, tuple(outputs)
    )


def plan_linear(layer, modules, input_width, output_widths, full_input):
    """Match vLLM's local activation layout to packed EXL3 intervals."""
    if len(modules) != len(output_widths):
        raise ValueError(f"{layer.prefix}: merged projection count differs")
    rank = layer.tp_rank
    size = layer.tp_size
    if isinstance(layer, ReplicatedLinear):
        rank, size = 0, 1
    row_parallel = input_width != full_input
    plans = []
    for module, output_width in zip(modules, output_widths, strict=True):
        if module.input_size != full_input:
            raise ValueError(f"{module.name}: checkpoint input width differs")
        first_in = rank * input_width if row_parallel else 0
        last_in = first_in + input_width
        if row_parallel or size == 1:
            ranges = ((0, output_width),)
        elif module.name.endswith(".qkv_proj"):
            component = module.output_size // 3
            local_component = output_width // 3
            if component * 3 != module.output_size or output_width % 3:
                raise ValueError(f"{module.name}: invalid merged QKV width")
            ranges = tuple(
                (
                    index * component + rank * local_component,
                    index * component + (rank + 1) * local_component,
                )
                for index in range(3)
            )
        else:
            ranges = ((rank * output_width, (rank + 1) * output_width),)
        plans.append(partition_module(module, first_in, last_in, ranges))
    return tuple(plans)


class Exl3TensorParallelLinearMethod(LinearMethodBase):
    """Load packed local weights and preserve vLLM's collective ownership."""

    def __init__(self, modules: tuple[ModuleSpec, ...]):
        self.modules = modules
        self.partitions: tuple[LinearPartition, ...] = ()
        self._slices = {}
        self._loaded = set()

    def _weight_loader(self, suffix):
        """Return a loader for full source tensors and local packed storage."""

        def load(param, loaded_weight, shard_id=None):
            index = 0 if shard_id is None else int(shard_id)
            partition = self.partitions[index]
            spec = partition.source.tensors.get(suffix)
            if spec is None or tuple(loaded_weight.shape) != spec.shape:
                raise ValueError(f"{partition.source.name}.{suffix}: bad shape")
            if loaded_weight.dtype != _DTYPES[spec.dtype]:
                raise ValueError(f"{partition.source.name}.{suffix}: bad dtype")
            offset, length = self._slices[suffix][index]
            selected = partition.tensor(suffix, loaded_weight)
            copy_staged(param.data[offset : offset + length], selected)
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
    ):
        """Allocate only the compressed weights that this rank needs."""
        del output_size, params_dtype, extra_weight_attrs
        self.partitions = plan_linear(
            layer,
            self.modules,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
        )
        modules = [item.module for item in self.partitions]
        suffixes = set().union(*(item.tensors for item in modules)) - {"bias"}
        for suffix in sorted(suffixes):
            slices = []
            offset = 0
            dtypes = set()
            for module in modules:
                spec = module.tensors.get(suffix)
                length = 0
                if spec is not None:
                    dtypes.add(spec.dtype)
                    length = spec.n_bytes // _DTYPES[spec.dtype].itemsize
                slices.append((offset, length))
                offset += length
            if len(dtypes) != 1:
                raise ValueError(f"{layer.prefix}.{suffix}: mixed dtypes")
            self._slices[suffix] = slices
            parameter = torch.nn.Parameter(
                torch.empty(offset, dtype=_DTYPES[dtypes.pop()]),
                requires_grad=False,
            )
            set_weight_attrs(
                parameter, {"weight_loader": self._weight_loader(suffix)}
            )
            layer.register_parameter(suffix, parameter)

    def process_weights_after_loading(self, layer):
        """Construct native wrappers over the local packed parameters."""
        expected = {
            (suffix, index)
            for index, item in enumerate(self.partitions)
            for suffix in item.module.tensors
            if suffix != "bias"
        }
        if missing := expected - self._loaded:
            raise ValueError(f"{layer.prefix}: missing EXL3 tensors: {missing}")
        linears = []
        for index, item in enumerate(self.partitions):
            tensors = {}
            for suffix, spec in item.module.tensors.items():
                if suffix == "bias":
                    continue
                offset, length = self._slices[suffix][index]
                tensors[suffix] = (
                    getattr(layer, suffix)
                    .data[offset : offset + length]
                    .view(spec.shape)
                )
            linears.append(_native_linear(item.module, tensors))
        layer.exl3_linears = linears

    def apply(self, layer, x, bias=None):
        """Return local projections; the vLLM layer owns each collective."""
        inputs = track_b_linear_input.prepare(x, layer.exl3_linears)
        output_args = track_b_linear_output.prepare(
            x, inputs, layer.exl3_linears
        )
        pieces = [
            item.select(linear.forward(inputs, {}, **output_args))
            for item, linear in zip(
                self.partitions, layer.exl3_linears, strict=True
            )
        ]
        output = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
        output = output.to(x.dtype)
        return output if bias is None else output + bias
