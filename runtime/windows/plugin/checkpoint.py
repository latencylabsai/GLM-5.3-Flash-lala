"""Inspect an EXL3 checkpoint without loading its weight shards."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_DTYPE_BYTES = {
    "torch.bfloat16": 2,
    "torch.float16": 2,
    "torch.float32": 4,
    "torch.int16": 2,
    "torch.int32": 4,
}
_REQUIRED_EXL3_SUFFIXES = frozenset({"suh", "svh", "trellis"})
_MERGED_PROJECTIONS = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "fused_qkv_a_proj": ("q_a_proj", "kv_a_proj_with_mqa"),
    "wk_weights_proj": ("wk", "weights_proj"),
    "in_proj_qkvbfg_a": (
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "f_a_proj",
        "g_a_proj",
    ),
}


def checkpoint_names(vllm_prefix: str) -> tuple[str, ...]:
    """Map a vLLM GLM-5.3 linear prefix to EXL3 source prefixes."""
    if vllm_prefix == "language_model.lm_head":
        return ("lm_head",)
    if vllm_prefix.startswith("language_model.model."):
        vllm_prefix = vllm_prefix.replace(
            "language_model.model.", "model.language_model.", 1
        )
    elif vllm_prefix.startswith("model.layers."):
        vllm_prefix = vllm_prefix.replace(
            "model.layers.", "model.language_model.layers.", 1
        )
    vllm_prefix = vllm_prefix.replace(".mtp_block.", ".")
    parent, _, leaf = vllm_prefix.rpartition(".")
    leaves = _MERGED_PROJECTIONS.get(leaf, (leaf,))
    return tuple(f"{parent}.{name}" if parent else name for name in leaves)


@dataclass(frozen=True)
class TensorSpec:
    """Shape, dtype, and size of one checkpoint tensor."""

    shape: tuple[int, ...]
    dtype: str
    n_bytes: int

    @classmethod
    def from_dict(cls, value: dict) -> "TensorSpec":
        """Parse and validate one tensor descriptor."""
        shape = tuple(value["shape"])
        dtype = value["dtype"]
        n_bytes = value["n_bytes"]
        if dtype not in _DTYPE_BYTES:
            raise ValueError(f"Unsupported tensor dtype: {dtype}")
        expected = _DTYPE_BYTES[dtype]
        for dimension in shape:
            if not isinstance(dimension, int) or dimension < 0:
                raise ValueError(f"Invalid tensor shape: {shape}")
            expected *= dimension
        if expected != n_bytes:
            raise ValueError(
                f"Tensor byte count {n_bytes} does not match {shape} {dtype}"
            )
        return cls(shape, dtype, n_bytes)


@dataclass(frozen=True)
class ModuleSpec:
    """Stored tensors and bitrate for one EXL3 projection."""

    name: str
    bits_per_weight: float
    tensors: dict[str, TensorSpec]

    @classmethod
    def from_dict(cls, name: str, value: dict) -> "ModuleSpec":
        """Parse a projection and reject malformed EXL3 storage."""
        if value.get("quant_format") != "exl3":
            raise ValueError(f"{name}: not an EXL3 module")
        tensors = {
            key.removeprefix(name + "."): TensorSpec.from_dict(meta)
            for key, meta in value["stored_tensors"].items()
        }
        missing = _REQUIRED_EXL3_SUFFIXES - tensors.keys()
        if missing:
            raise ValueError(f"{name}: missing {sorted(missing)}")
        if not ("mul1" in tensors or "mcg" in tensors):
            raise ValueError(f"{name}: missing EXL3 codebook marker")
        if tensors["trellis"].dtype != "torch.int16":
            raise ValueError(f"{name}: trellis must be int16")
        if tensors["suh"].dtype != "torch.float16":
            raise ValueError(f"{name}: suh must be float16")
        if tensors["svh"].dtype != "torch.float16":
            raise ValueError(f"{name}: svh must be float16")
        if len(tensors["trellis"].shape) != 3:
            raise ValueError(f"{name}: trellis must be rank three")
        return cls(name, float(value["bits_per_weight"]), tensors)

    @property
    def input_size(self) -> int:
        """Padded input width expected by the EXL3 kernel."""
        return self.tensors["suh"].shape[0]

    @property
    def output_size(self) -> int:
        """Padded output width produced by the EXL3 kernel."""
        return self.tensors["svh"].shape[0]


@dataclass(frozen=True)
class CheckpointLayout:
    """Validated EXL3 metadata and its safetensors index."""

    path: Path
    modules: dict[str, ModuleSpec]
    weight_map: dict[str, str]
    indexed_weight_bytes: int

    @classmethod
    def from_directory(cls, path: Path) -> "CheckpointLayout":
        """Read the quantization manifest and safetensors index."""
        manifest = json.loads((path / "quantization_config.json").read_text())
        index = json.loads((path / "model.safetensors.index.json").read_text())
        if manifest.get("quant_method") != "exl3":
            raise ValueError("Checkpoint quantization method is not EXL3")
        modules = {
            name: ModuleSpec.from_dict(name, value)
            for name, value in manifest["tensor_storage"].items()
            if value.get("quant_format") == "exl3"
        }
        weight_map = index["weight_map"]
        missing = {
            name
            for module in modules.values()
            for name in (f"{module.name}.{key}" for key in module.tensors)
            if name not in weight_map
        }
        if missing:
            raise ValueError(
                f"{len(missing)} EXL3 tensors missing from the index; "
                f"first: {min(missing)}"
            )
        return cls(
            path,
            modules,
            weight_map,
            int(index["metadata"]["total_size"]),
        )

    def verify_shards(self) -> list[str]:
        """Return missing shard filenames without reading model weights."""
        return sorted(
            name
            for name in set(self.weight_map.values())
            if not (self.path / name).is_file()
        )

    def category_counts(self) -> Counter:
        """Summarize projection classes for loader planning."""
        counts: Counter = Counter()
        for name in self.modules:
            if ".mlp.experts." in name:
                counts["routed_expert"] += 1
            elif ".mlp.shared_experts." in name:
                counts["shared_expert"] += 1
            elif ".mlp." in name:
                counts["dense_mlp"] += 1
            elif ".self_attn." in name:
                counts["attention"] += 1
            else:
                counts["other"] += 1
        return counts
