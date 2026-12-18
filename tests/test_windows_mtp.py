"""Check the Windows MTP setup using a small safetensors header fixture."""

import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

WINDOWS_RUNTIME = Path(__file__).resolve().parents[1] / "runtime/windows"
spec = importlib.util.spec_from_file_location("prepare_mtp", WINDOWS_RUNTIME / "prepare-mtp.py")
prepare_mtp = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(WINDOWS_RUNTIME), *sys.path]):
    spec.loader.exec_module(prepare_mtp)


class WindowsMTPTests(unittest.TestCase):
    def test_builds_overlay_without_editing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "config.json").write_text(json.dumps({
                "text_config": {"num_hidden_layers": 45, "num_nextn_predict_layers": 1}
            }))
            target = "model.language_model.layers.0.example"
            original = {"quant_method": "exl3", "tensor_storage": {target: {"bits_per_weight": 2}}}
            manifest = model / "quantization_config.json"
            manifest.write_text(json.dumps(original))
            draft = "model.language_model.layers.45.eh_proj"
            tensors = {
                f"{draft}.trellis": {"shape": [1, 1, 16], "dtype": "I16", "data_offsets": [0, 32]},
                f"{draft}.suh": {"shape": [8], "dtype": "F16", "data_offsets": [32, 48]},
                f"{draft}.svh": {"shape": [8], "dtype": "F16", "data_offsets": [48, 64]},
                f"{draft}.mul1": {"shape": [1], "dtype": "I32", "data_offsets": [64, 68]},
            }
            index = model / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "draft.safetensors")}))
            encoded = json.dumps(tensors).encode()
            (model / "draft.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded)

            overlay = prepare_mtp.mtp_manifest(model)["tensor_storage"]
            self.assertEqual(overlay[draft]["bits_per_weight"], 4)
            self.assertEqual(overlay[target], original["tensor_storage"][target])
            self.assertEqual(json.loads(manifest.read_text()), original)

            tensors.pop(f"{draft}.mul1")
            index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "draft.safetensors")}))
            with self.assertRaisesRegex(ValueError, "expected one EXL3 codebook"):
                prepare_mtp.mtp_manifest(model)

    def test_refuses_to_patch_unrecognized_loader(self):
        with self.assertRaisesRegex(ValueError, "unsupported vLLM GLM MTP loader"):
            prepare_mtp.patch_loader(b"unexpected loader")
