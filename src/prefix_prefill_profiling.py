"""Collect sampled ATen operator timings during request prefix prefill."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.autograd.profiler_util import FunctionEvent
from torch.profiler import ProfilerActivity, profile


OPERATIONS = ("concat", "attention", "matmul", "other")
MATMUL_OPERATORS = {"aten::mm", "aten::bmm", "aten::addmm", "aten::baddbmm", "aten::matmul"}


def profile_prefill(device: torch.device, *, detailed: bool = False) -> profile:
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    return profile(
        activities=activities, record_shapes=detailed, with_stack=detailed, profile_memory=detailed,
    )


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


def summarize_prefill(profiler: profile, device: torch.device, trace_path: Path | None = None) -> dict:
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
    summary = {"operator_ms": operator_ms, "concat_calls": concat_calls}
    if trace_path is not None:
        summary["detail"] = summarize_trace(profiler, trace_path)
    return summary


def summarize_trace(profiler: profile, trace_path: Path) -> dict:
    """Save the full timeline and aggregate its host and device events."""
    profiler.export_chrome_trace(str(trace_path))
    operators: dict[tuple[str, str], dict] = {}
    for event in profiler.events():
        if event.device_type != DeviceType.CPU or not event.name.startswith("aten::"):
            continue
        key = (event.name, json.dumps(event.input_shapes))
        entry = operators.setdefault(key, {
            "name": event.name, "input_shapes": event.input_shapes,
            "calls": 0, "cpu_ms": 0.0, "cuda_ms": 0.0,
        })
        entry["calls"] += 1
        entry["cpu_ms"] += event.self_cpu_time_total / 1_000
        entry["cuda_ms"] += event.self_device_time_total / 1_000

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    kernels: dict[str, dict] = {}
    runtime: dict[str, dict] = {}
    gpu_intervals = []
    for event in trace["traceEvents"]:
        if event.get("ph") != "X":
            continue
        category = event.get("cat")
        if category in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu_intervals.append((event["ts"], event["ts"] + event["dur"]))
            table = kernels
        elif category in ("cuda_runtime", "cuda_driver"):
            table = runtime
        else:
            continue
        entry = table.setdefault(event["name"], {"name": event["name"], "calls": 0, "duration_ms": 0.0})
        entry["calls"] += 1
        entry["duration_ms"] += event["dur"] / 1_000

    # Merge overlapping GPU work across streams before calculating internal gaps.
    gpu_intervals.sort()
    span_ms = active_ms = idle_ms = None
    if gpu_intervals:
        start, end = gpu_intervals[0]
        active_us = end - start
        for left, right in gpu_intervals[1:]:
            active_us += max(0, right - max(left, end))
            end = max(end, right)
        span_ms = (end - start) / 1_000
        active_ms = active_us / 1_000
        idle_ms = max(0.0, span_ms - active_ms)

    return {
        "trace_file": trace_path.name,
        "gpu_span_ms": span_ms,
        "gpu_active_ms": active_ms,
        "gpu_idle_ms": idle_ms,
        "operators": sorted(operators.values(), key=lambda row: row["cpu_ms"], reverse=True),
        "gpu_operations": sorted(kernels.values(), key=lambda row: row["duration_ms"], reverse=True),
        "cuda_api_calls": sorted(runtime.values(), key=lambda row: row["duration_ms"], reverse=True),
    }
