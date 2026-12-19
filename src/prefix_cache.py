"""Manage fixed and request-local Qwen KV prefixes."""

from __future__ import annotations

import time
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from device_timing import DeviceStageTimings
from prefix_prefill_profiling import profile_prefill, summarize_prefill


PREFIX_CACHE_MODES = ("off", "dynamic", "two-level")


@dataclass(frozen=True)
class RequestPrefix:
    length: int
    global_tokens: int
    _cache: Any
    prefill_profile: dict | None = None

    def fork(self, batch_size: int) -> Any:
        """Give each candidate row private KV state for its continuation."""
        cache = deepcopy(self._cache)
        if batch_size > 1:
            cache.batch_repeat_interleave(batch_size)
        return cache


class PrefixCache:
    """Own an optional fixed prefix and extend it for each request."""

    def __init__(
        self, model: Any, device: torch.device, global_ids: tuple[int, ...] = (),
    ) -> None:
        self._model = model.get_base_model() if hasattr(model, "get_base_model") else model
        self._device = device
        self._global_ids = list(global_ids)
        self._global_cache = None
        self.startup_prefill_ms: float | None = None
        if self._global_ids:
            started = time.perf_counter()
            with torch.inference_mode():
                self._global_cache = self._prefill(self._global_ids)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            self.startup_prefill_ms = (time.perf_counter() - started) * 1_000

    @property
    def global_tokens(self) -> int:
        return len(self._global_ids)

    def _prefill(self, tokens: list[int], cache: Any = None) -> Any:
        expected_length = len(tokens) + (cache.get_seq_length() if cache is not None else 0)
        input_ids = torch.tensor([tokens], dtype=torch.long, device=self._device)
        output = self._model.model(
            input_ids=input_ids, past_key_values=cache, use_cache=True, return_dict=True,
        )
        cache = output.past_key_values
        if cache is None or cache.get_seq_length() != expected_length:
            raise RuntimeError("Model did not return a complete prefix KV cache")
        return cache

    def prepare_request(
        self, encoded: list[list[int]], shared_length: int, timings: DeviceStageTimings,
        *, profile_request: bool = False,
    ) -> RequestPrefix | None:
        global_tokens = self.global_tokens
        if global_tokens and any(
            len(prompt) <= global_tokens or prompt[:global_tokens] != self._global_ids
            for prompt in encoded
        ):
            raise ValueError("Encoded candidate does not match the fixed KV prefix")

        # Leave the final token available for scoring even for duplicate prompts.
        length = min(max(shared_length, global_tokens), min(map(len, encoded)) - 1)
        if length <= 0:
            return None
        if length == global_tokens:
            return RequestPrefix(length, global_tokens, self._global_cache)

        cache = None
        if self._global_cache is not None:
            with timings.measure("request_copy"):
                cache = deepcopy(self._global_cache)
        with profile_prefill(self._device) if profile_request else nullcontext() as profiler:
            with timings.measure("prefill"):
                cache = self._prefill(encoded[0][global_tokens:length], cache)
        prefill_profile = summarize_prefill(profiler, self._device) if profiler is not None else None
        return RequestPrefix(length, global_tokens, cache, prefill_profile)
