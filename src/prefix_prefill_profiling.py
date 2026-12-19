"""Collect sampled ATen operator timings during request prefix prefill."""

from __future__ import annotations

import torch
from torch.autograd import DeviceType
from torch.autograd.profiler_util import FunctionEvent
from torch.profiler import ProfilerActivity, profile


OPERATIONS = ("concat", "attention", "matmul", "other")
MATMUL_OPERATORS = {"aten::mm", "aten::bmm", "aten::addmm", "aten::baddbmm", "aten::matmul"}


def profile_prefill(device: torch.device) -> profile:
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    return profile(activities=activities)


def operator_group(event: FunctionEvent) -> str:
    group = "other"
    while event is not None:
        if event.name == "aten::cat":
            return "concat"
        if "scaled_dot_product" in event.name or event.name == "aten::_native_multi_head_attention":
            return "attention"
        if event.name in MATMUL_OPERATORS:
            group = "matmul"
        event = event.cpu_parent
    return group


def summarize_prefill(profiler: profile, device: torch.device) -> dict:
    """Group exclusive operator time by its enclosing operation."""
    cpu_ms = dict.fromkeys(OPERATIONS, 0.0)
    operator_ms = {"cpu": cpu_ms}
    cuda_ms = None
    if device.type == "cuda":
        cuda_ms = dict.fromkeys(OPERATIONS, 0.0)
        operator_ms["cuda"] = cuda_ms
    concat_calls = 0
    for event in profiler.events():
        # CUDA kernel time is already attributed to its CPU operator by Kineto.
        if event.device_type != DeviceType.CPU or not event.name.startswith("aten::"):
            continue
        group = operator_group(event)
        cpu_ms[group] += event.self_cpu_time_total / 1_000
        if cuda_ms is not None:
            cuda_ms[group] += event.self_device_time_total / 1_000
        if event.name == "aten::cat":
            concat_calls += 1
    return {"operator_ms": operator_ms, "concat_calls": concat_calls}
