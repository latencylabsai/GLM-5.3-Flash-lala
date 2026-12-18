"""Check the WSL CUDA device and available memory before downloading weights."""

import torch

# Load PyTorch shared libraries before the source-built CUDA extension.
import exllamav3_ext

assert exllamav3_ext.lala_consistent_decode_version == 1
assert torch.__version__ == "2.13.0+cu130"
assert torch.cuda.get_device_capability(0) == (12, 1), "Expected NVIDIA RTX Spark"
free, total = torch.cuda.mem_get_info()
print(f"CUDA: {free / 2**30:.2f} GiB free of {total / 2**30:.2f} GiB")
required = max(100 * 2**30, int(total * 0.90))
if free < required:
    raise SystemExit(f"Need {required / 2**30:.2f} GiB of CUDA memory free for this profile.")
data = torch.tensor([2.0, 3.0], device="cuda")
assert data.square().sum().item() == 13.0
