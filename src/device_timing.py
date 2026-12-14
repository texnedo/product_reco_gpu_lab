"""Accumulate timings for named stages of device work."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager

import torch


class DeviceStageTimings:
    """Use CUDA events for GPU stages and wall time for CPU stages."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._cpu_ms: dict[str, float] = defaultdict(float)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        if self._device.type == "cuda":
            stream = torch.cuda.current_stream(self._device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            yield
            end.record(stream)
            self._events.append((stage, start, end))
        else:
            started = time.perf_counter()
            yield
            self._cpu_ms[stage] += (time.perf_counter() - started) * 1_000

    def totals_ms(self) -> dict[str, float]:
        """Return accumulated stage times after the caller's CUDA synchronization."""
        totals = defaultdict(float, self._cpu_ms)
        for stage, start, end in self._events:
            totals[stage] += start.elapsed_time(end)
        return dict(totals)
