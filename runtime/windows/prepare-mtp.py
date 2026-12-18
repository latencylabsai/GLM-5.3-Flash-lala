"""Prepare vLLM's EXL3 MTP assets without changing the checkpoint or image."""

import hashlib
import json
from pathlib import Path
import struct
import sys

from plugin.checkpoint import ModuleSpec


LOADER_SHA256 = "55f33f9912c7fd127aaf914df21b060113e04b7d6d1686ab982e1d5b288b1c10"
DTYPES = {
    "I16": "torch.int16",
    "I32": "torch.int32",
    "F16": "torch.float16",
    "BF16": "torch.bfloat16",
    "F32": "torch.float32",
}


def patch_loader(source: bytes) -> str:
    if hashlib.sha256(source).hexdigest() != LOADER_SHA256:
        raise ValueError("The Windows image has an unsupported vLLM GLM MTP loader")
    text = source.decode()
    import_anchor = "from vllm.model_executor.layers.layernorm import RMSNorm\n"
    linear = "        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)\n"
    replacement = """        quant_config = vllm_config.quant_config
        if quant_config is not None and quant_config.get_name() == "exl3":
            self.eh_proj = ReplicatedLinear(
                config.hidden_size * 2,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.eh_proj",
                return_bias=False,
            )
        else:
""" + "    " + linear
    return text.replace(
        import_anchor, import_anchor + "from vllm.model_executor.layers.linear import ReplicatedLinear\n"
    ).replace(linear, replacement)


def read_shard_header(path: Path) -> dict:
    with path.open("rb") as shard:
        size, = struct.unpack("<Q", shard.read(8))
        if size > 100_000_000:
            raise ValueError(f"Safetensors header is too large in {path.name}")
        return json.loads(shard.read(size))


def mtp_manifest(model: Path) -> dict:
    config = json.loads((model / "config.json").read_text())
    text_config = config.get("text_config", config)
    prefix = f"model.language_model.layers.{text_config['num_hidden_layers']}."
    manifest = json.loads((model / "quantization_config.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted(
        key.removesuffix(".trellis")
        for key in index if key.startswith(prefix) and key.endswith(".trellis")
    )
    if (
        text_config["num_nextn_predict_layers"] != 1
        or manifest["quant_method"] != "exl3"
        or prefix + "eh_proj" not in names
    ):
        raise ValueError("Expected Lala's single embedded EXL3 MTP layer")

    headers = {}
    for name in names:
        markers = [kind for kind in ("mul1", "mcg") if f"{name}.{kind}" in index]
        if len(markers) != 1:
            raise ValueError(f"{name}: expected one EXL3 codebook marker")
        tensors = {}
        for suffix in ("trellis", "suh", "svh", *markers):
            key = f"{name}.{suffix}"
            shard = index[key]
            if shard not in headers:
                headers[shard] = read_shard_header(model / shard)
            tensor = headers[shard][key]
            start, end = tensor["data_offsets"]
            tensors[key] = {
                "shape": tensor["shape"], "dtype": DTYPES[tensor["dtype"]], "n_bytes": end - start
            }
        in_width, = tensors[f"{name}.suh"]["shape"]
        out_width, = tensors[f"{name}.svh"]["shape"]
        bits = 8 * tensors[f"{name}.trellis"]["n_bytes"] / (in_width * out_width)
        if not 1 <= bits <= 16 or not (2 * bits).is_integer():
            raise ValueError(f"{name}: invalid EXL3 bitrate {bits}")
        projection = {"quant_format": "exl3", "bits_per_weight": bits, "stored_tensors": tensors}
        ModuleSpec.from_dict(name, projection)
        manifest["tensor_storage"][name] = projection
    return manifest


def main() -> None:
    model, loader, output = map(Path, sys.argv[1:])
    patched = patch_loader(loader.read_bytes())
    compile(patched, str(loader), "exec")
    manifest = mtp_manifest(model)
    (output / "mtp.py").write_text(patched)
    (output / "quantization_config.json").write_text(json.dumps(manifest, separators=(",", ":")))


if __name__ == "__main__":
    main()
