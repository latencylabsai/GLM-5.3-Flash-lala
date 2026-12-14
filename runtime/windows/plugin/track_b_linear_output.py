"""Select an explicit native BF16 output request from host metadata."""

import collections
import collections.abc
import dataclasses
import os

import torch

_CAPABILITIES: dict[torch.device, tuple[int, int]] = {}
_COUNTERS = collections.Counter()


@dataclasses.dataclass(frozen=True)
class NativeOutputPolicy:
    """Retain the B200 capability and the native support query."""

    capability: tuple[int, int]
    reconstruct_threshold: int
    supported: collections.abc.Callable[[torch.Tensor, int], object]
    int8_enabled: bool
    cooperative_enabled: bool


def configure(linear):
    """Cache the explicit B200 policy before graph capture."""
    if (
        os.environ.get("EXL3_NATIVE_BF16_OUTPUT") != "1"
        or os.environ.get("EXL3_PRIVATE_LINEAR_SCRATCH") != "1"
    ):
        return
    from exllamav3.modules.quant import (  # pylint: disable=import-outside-toplevel
        exl3,
    )

    supported = getattr(linear.bc, "bf16_output_supported", None)
    device = linear.trellis.device
    if device.type != "cuda" or not callable(supported):
        return
    if device not in _CAPABILITIES:
        _CAPABILITIES[device] = torch.cuda.get_device_capability(device)
    linear.exl3_native_output_policy = NativeOutputPolicy(
        _CAPABILITIES[device],
        exl3.AUTO_RECONSTRUCT_THRESHOLD,
        supported,
        os.environ.get("EXL3_INT8_GEMV", "2") != "0",
        os.environ.get("EXL3_NATIVE_BF16_OUTPUT_COOPERATIVE") == "1",
    )


def _supported(linear, inputs, params):
    """Require the complete native path before an output override."""
    policy = getattr(linear, "exl3_native_output_policy", None)
    if policy is None or policy.capability != (10, 0):
        return "policy"
    if linear.default_out_dtype != torch.float16:
        return "native_default"
    if linear.bias is not None:
        return "native_bias"
    if "ovr" in params:
        return "override"
    if params.get("reconstruct"):
        return "reconstruction"
    if inputs.shape[-1] != linear.in_features:
        return "input_width"
    rows = inputs.numel() // inputs.shape[-1]
    if rows == 1 and policy.int8_enabled and not policy.cooperative_enabled:
        return "cooperative_disabled"
    if (
        rows > policy.reconstruct_threshold
        and not linear.config.infer_params.no_reconstruct
    ):
        return "reconstruction"
    trellis = linear.trellis
    if (
        not isinstance(trellis, torch.Tensor)
        or trellis.device != inputs.device
        or trellis.dtype != torch.int16
        or trellis.ndim != 3
        or not trellis.is_contiguous()
        or trellis.shape[0] * 16 != linear.in_features
        or trellis.shape[1] * 16 != linear.out_features
    ):
        return "trellis_metadata"
    for scale, width in (
        (linear.suh, linear.in_features),
        (linear.svh, linear.out_features),
    ):
        if (
            not isinstance(scale, torch.Tensor)
            or scale.dtype != torch.float16
            or scale.device != inputs.device
            or scale.ndim != 1
            or scale.numel() != width
            or not scale.is_contiguous()
        ):
            return "scale_metadata"
    return (
        "eligible"
        if policy.supported(inputs, linear.out_features)
        else "native_path"
    )


def prepare(model_inputs, native_inputs, linears, params=None):
    """Select one output mode for every projection without an input change."""
    reason = "disabled"
    if os.environ.get("EXL3_NATIVE_BF16_OUTPUT") == "1":
        reason = "input_metadata"
        if (
            os.environ.get("EXL3_PRIVATE_LINEAR_SCRATCH") == "1"
            and isinstance(model_inputs, torch.Tensor)
            and isinstance(native_inputs, torch.Tensor)
            and model_inputs.is_cuda
            and model_inputs.dtype == torch.bfloat16
            and native_inputs.dtype in (torch.float16, torch.bfloat16)
            and model_inputs.device == native_inputs.device
            and model_inputs.shape == native_inputs.shape
            and native_inputs.is_contiguous()
            and native_inputs.ndim >= 1
            and native_inputs.shape[-1] > 0
            and native_inputs.numel() > 0
            and linears
        ):
            reasons = [
                _supported(linear, native_inputs, params or {})
                for linear in linears
            ]
            reason = next(
                (value for value in reasons if value != "eligible"),
                "eligible",
            )
    _COUNTERS[reason] += 1
    return {"out_dtype": torch.bfloat16} if reason == "eligible" else {}


def counters():
    """Return host policy counters without a tensor or device read."""
    return dict(_COUNTERS)


def receipt():
    """Return host policy evidence without replay or profile attribution."""
    return {
        "enabled": os.environ.get("EXL3_NATIVE_BF16_OUTPUT") == "1",
        "cooperative_enabled": (
            os.environ.get("EXL3_NATIVE_BF16_OUTPUT_COOPERATIVE") == "1"
        ),
        "counters": counters(),
        "scope": (
            "Host policy submissions only; excludes graph replay and "
            "profile-window attribution"
        ),
    }
