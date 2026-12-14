"""Select the native BF16 input boundary from cached host metadata."""

import collections.abc
import dataclasses
import os

import torch

_CAPABILITIES: dict[torch.device, tuple[int, int]] = {}


@dataclasses.dataclass(frozen=True)
class NativeInputPolicy:
    """Retain the initialized capability and native path contract."""

    capability: tuple[int, int]
    reconstruct_threshold: int
    supported: collections.abc.Callable[[torch.Tensor, torch.Tensor, int], bool]


def configure(linear):
    """Cache the B200 capability before any decode graph capture."""
    if os.environ.get("EXL3_NATIVE_BF16_INPUT") != "1":
        return
    from exllamav3.ext import (  # pylint: disable=import-outside-toplevel
        exllamav3_ext as extension,
    )
    from exllamav3.modules.quant import (  # pylint: disable=import-outside-toplevel
        exl3,
    )

    device = linear.trellis.device
    if device.type != "cuda":
        return
    if device not in _CAPABILITIES:
        _CAPABILITIES[device] = torch.cuda.get_device_capability(device)
    linear.exl3_native_input_policy = NativeInputPolicy(
        _CAPABILITIES[device],
        exl3.AUTO_RECONSTRUCT_THRESHOLD,
        extension.exl3_bf16_input_supported,
    )


def _supported(linear, inputs):
    """Require the unchanged native forward path and FP16 internals."""
    policy = getattr(linear, "exl3_native_input_policy", None)
    if (
        policy is None
        or policy.capability != (10, 0)
        or linear.default_out_dtype != torch.float16
    ):
        return False
    for scale in (linear.suh, linear.svh):
        if (
            not isinstance(scale, torch.Tensor)
            or scale.dtype != torch.float16
            or scale.device != inputs.device
            or not scale.is_contiguous()
        ):
            return False
    rows = inputs.numel() // inputs.shape[-1]
    if (
        rows > policy.reconstruct_threshold
        and not linear.config.infer_params.no_reconstruct
    ):
        return False
    return policy.supported(inputs, linear.trellis, -1)


def prepare(inputs, linears):
    """Retain the original FP16 cast unless every projection supports BF16."""
    if (
        os.environ.get("EXL3_NATIVE_BF16_INPUT") == "1"
        and os.environ.get("EXL3_PRIVATE_LINEAR_SCRATCH") == "1"
        and inputs.is_cuda
        and inputs.dtype == torch.bfloat16
        and inputs.is_contiguous()
        and inputs.ndim >= 1
        and inputs.numel() > 0
        and linears
        and all(_supported(linear, inputs) for linear in linears)
    ):
        return inputs
    return inputs.to(torch.float16).contiguous()
