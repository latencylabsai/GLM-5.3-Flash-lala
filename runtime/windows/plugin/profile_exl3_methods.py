"""Opt-in CUDA-event timing for EXL3 projection and expert methods."""

import json
import os
import time
from collections import defaultdict
from functools import wraps

import torch

_ENABLE_FILE = "/tmp/exl3-profile-enabled"
_FLUSH_FILE = "/tmp/exl3-profile-flush"
_BATCH_SIZE = 250
_SAMPLES: list[tuple[str, float, torch.cuda.Event, torch.cuda.Event]] = []
_TOTALS: dict[str, dict[str, float]] = defaultdict(
    lambda: {"calls": 0, "cpu_ms": 0.0, "gpu_ms": 0.0}
)


def flush() -> None:
    """Synchronize pending samples and print cumulative method timings."""
    if not _SAMPLES:
        return
    torch.cuda.synchronize()
    for category, cpu_ms, start, end in _SAMPLES:
        total = _TOTALS[category]
        total["calls"] += 1
        total["cpu_ms"] += cpu_ms
        total["gpu_ms"] += start.elapsed_time(end)
    _SAMPLES.clear()
    report = {
        name: {
            "calls": int(values["calls"]),
            "cpu_ms": round(values["cpu_ms"], 3),
            "gpu_ms": round(values["gpu_ms"], 3),
        }
        for name, values in sorted(_TOTALS.items())
    }
    print(f"EXL3_METHOD_PROFILE {json.dumps(report)}", flush=True)


def _wrap(method, label: str):
    """Measure one method without changing its returned value."""

    @wraps(method)
    def timed(self, layer, x, *args, **kwargs):
        if os.path.exists(_FLUSH_FILE):
            os.unlink(_FLUSH_FILE)
            flush()
        if not os.path.exists(_ENABLE_FILE) or not x.is_cuda:
            return method(self, layer, x, *args, **kwargs)
        rows = x.numel() // x.shape[-1]
        phase = "prefill" if rows > 1 else "decode"
        category = f"{label}_{phase}"
        if label == "linear":
            prefix = getattr(layer, "prefix", "")
            if ".self_attn." in prefix:
                category = f"attention_{category}"
            elif ".mlp." in prefix:
                category = f"mlp_{category}"
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        cpu_start = time.perf_counter()
        start.record()
        result = method(self, layer, x, *args, **kwargs)
        end.record()
        cpu_ms = (time.perf_counter() - cpu_start) * 1000
        _SAMPLES.append((category, cpu_ms, start, end))
        if len(_SAMPLES) >= _BATCH_SIZE:
            flush()
        return result

    setattr(timed, "exl3_profiled", True)
    return timed


def install(linear_class, moe_class) -> None:
    """Instrument classes once in the current vLLM process."""
    for cls, label in ((linear_class, "linear"), (moe_class, "moe")):
        if not getattr(cls.apply, "exl3_profiled", False):
            cls.apply = _wrap(cls.apply, label)
