"""Manage fixed and request-local Qwen KV prefixes."""

from __future__ import annotations

import time
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from device_timing import DeviceStageTimings
from preallocated_prefix_cache import PreallocatedPrefixCache
from prefix_prefill_profiling import profile_prefill, summarize_prefill
from reranker_runtime import PromptEncoding


PREFIX_CACHE_MODES = (
    "off", "dynamic", "two-level", "two-level-preallocated", "two-level-preallocated-batch",
)


class PrefixCacheStrategy:
    """Default dynamic KV storage and copy behavior."""

    capacity: int | None = None
    batch_capacity: int | None = None

    def startup_cache(self, model: Any) -> Any:
        return None

    def prepare_request(
        self, global_cache: Any, global_tokens: int, length: int, timings: DeviceStageTimings,
    ) -> Any:
        if global_cache is None or length == global_tokens:
            return global_cache
        with timings.measure("request_copy"):
            return deepcopy(global_cache)

    def fork(self, cache: Any, batch_size: int) -> Any:
        working_cache = deepcopy(cache)
        if batch_size > 1:
            working_cache.batch_repeat_interleave(batch_size)
        return working_cache


class PreallocatedPrefixCacheStrategy(PrefixCacheStrategy):
    """Reuse a fixed prefix buffer and materialize valid tokens for each batch."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity

    def startup_cache(self, model: Any) -> PreallocatedPrefixCache:
        return PreallocatedPrefixCache(model.config.num_hidden_layers, self.capacity)

    def prepare_request(
        self, global_cache: PreallocatedPrefixCache, global_tokens: int, length: int,
        timings: DeviceStageTimings,
    ) -> PreallocatedPrefixCache:
        with timings.measure("request_reset"):
            global_cache.rewind(global_tokens)
        return global_cache

    def fork(self, cache: PreallocatedPrefixCache, batch_size: int) -> Any:
        return cache.fork(batch_size)


class ReusableBatchPrefixCacheStrategy(PreallocatedPrefixCacheStrategy):
    """Retain shared tokens in private batch rows and overwrite continuations."""

    def __init__(self, capacity: int, batch_capacity: int) -> None:
        super().__init__(capacity)
        if batch_capacity <= 0:
            raise ValueError("Batch KV capacity must be positive")
        self.batch_capacity = batch_capacity
        self._batch_cache: PreallocatedPrefixCache | None = None
        self._global_tokens = 0
        self._prefix_pending = True

    def prepare_request(
        self, global_cache: PreallocatedPrefixCache, global_tokens: int, length: int,
        timings: DeviceStageTimings,
    ) -> PreallocatedPrefixCache:
        self._global_tokens = global_tokens
        self._prefix_pending = True
        return super().prepare_request(global_cache, global_tokens, length, timings)

    def fork(self, cache: PreallocatedPrefixCache, batch_size: int) -> PreallocatedPrefixCache:
        length = cache.get_seq_length()
        # Allocate on first use. Later requests update only the query extension.
        if self._batch_cache is None:
            batch_cache = PreallocatedPrefixCache(len(cache.layers), self.capacity, self.batch_capacity)
            batch_cache.copy_prefix(cache)
            self._batch_cache = batch_cache
        elif self._prefix_pending and length > self._global_tokens:
            self._batch_cache.copy_prefix(cache, self._global_tokens)
        self._prefix_pending = False
        self._batch_cache.rewind(length, batch_size)
        return self._batch_cache


@dataclass(frozen=True)
class RequestPrefix:
    length: int
    global_tokens: int
    _cache: Any
    _strategy: PrefixCacheStrategy
    prefill_profile: dict | None = None

    def fork(self, batch_size: int) -> Any:
        """Give each candidate row private KV state for its continuation."""
        return self._strategy.fork(self._cache, batch_size)


class PrefixCache:
    """Own an optional fixed prefix and extend it for each request."""

    def __init__(
        self, model: Any, device: torch.device, global_ids: tuple[int, ...] = (),
        *, strategy: PrefixCacheStrategy | None = None,
    ) -> None:
        self._model = model.get_base_model() if hasattr(model, "get_base_model") else model
        self._device = device
        self._global_ids = list(global_ids)
        self._global_cache = None
        self._strategy = strategy if strategy is not None else PrefixCacheStrategy()
        self.capacity = self._strategy.capacity
        self.batch_capacity = self._strategy.batch_capacity
        self.startup_prefill_ms: float | None = None
        if self.capacity is not None and not 0 < len(global_ids) < self.capacity:
            raise ValueError("Preallocated KV storage requires a fixed prefix and room for new tokens")
        if self._global_ids:
            started = time.perf_counter()
            with torch.inference_mode():
                self._global_cache = self._prefill(self._global_ids, self._strategy.startup_cache(self._model))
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
        *, profile_request: bool = False, trace_path: Path | None = None,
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
        cache = self._strategy.prepare_request(self._global_cache, global_tokens, length, timings)
        if length == global_tokens:
            return RequestPrefix(length, global_tokens, cache, self._strategy)

        with profile_prefill(self._device, detailed=trace_path is not None) if profile_request else nullcontext() as profiler:
            with timings.measure("prefill"):
                cache = self._prefill(encoded[0][global_tokens:length], cache)
        prefill_profile = summarize_prefill(profiler, self._device, trace_path) if profiler is not None else None
        return RequestPrefix(length, global_tokens, cache, self._strategy, prefill_profile)


def create_prefix_cache(
    mode: str, model: Any, device: torch.device | None, prompt_encoding: PromptEncoding | None,
    *, batch_size: int = 1,
) -> PrefixCache | None:
    """Resolve serving configuration into a cache strategy at startup."""
    if mode not in PREFIX_CACHE_MODES:
        raise ValueError(f"prefix-cache must be one of {', '.join(PREFIX_CACHE_MODES)}")
    if mode == "off":
        return None
    if model is None or device is None or prompt_encoding is None:
        raise ValueError(f"--prefix-cache {mode} requires a model")
    if mode == "dynamic":
        return PrefixCache(model, device)
    global_ids = prompt_encoding.prefix_ids + prompt_encoding.instruction_ids
    if mode == "two-level":
        return PrefixCache(model, device, global_ids)
    capacity = len(global_ids) + prompt_encoding.max_variable_tokens + len(prompt_encoding.suffix_ids)
    if mode == "two-level-preallocated":
        strategy = PreallocatedPrefixCacheStrategy(capacity)
    else:
        strategy = ReusableBatchPrefixCacheStrategy(capacity, batch_size)
    return PrefixCache(model, device, global_ids, strategy=strategy)
