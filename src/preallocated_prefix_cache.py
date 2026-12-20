"""Reusable KV storage with the same visible context length as a dynamic cache."""

from __future__ import annotations

import torch
from transformers.cache_utils import Cache, DynamicLayer


class PreallocatedLayer(DynamicLayer):
    """Append into fixed storage and expose only initialized token positions."""

    def __init__(self, capacity: int, batch_capacity: int = 1) -> None:
        super().__init__()
        self.capacity = capacity
        self.batch_capacity = batch_capacity
        self.key_buffer: torch.Tensor | None = None
        self.value_buffer: torch.Tensor | None = None

    def _allocate(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.key_buffer = key_states.new_empty(
            (self.batch_capacity, *key_states.shape[1:-2], self.capacity, key_states.shape[-1])
        )
        self.value_buffer = value_states.new_empty(
            (self.batch_capacity, *value_states.shape[1:-2], self.capacity, value_states.shape[-1])
        )
        self.is_initialized = True

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.get_seq_length()
        end = start + key_states.shape[-2]
        batch_size = key_states.shape[0]
        if end > self.capacity or batch_size > self.batch_capacity:
            raise ValueError("Input exceeds the preallocated KV capacity")
        if not self.is_initialized:
            self._allocate(key_states, value_states)
        keys, values = self._active_buffers(batch_size)
        keys[..., start:end, :].copy_(key_states)
        values[..., start:end, :].copy_(value_states)
        self.keys = keys[..., :end, :]
        self.values = values[..., :end, :]
        return self.keys, self.values

    def _active_buffers(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size == self.batch_capacity:
            return self.key_buffer, self.value_buffer
        return self.key_buffer[:batch_size], self.value_buffer[:batch_size]

    def rewind(self, length: int, batch_size: int = 1) -> None:
        keys, values = self._active_buffers(batch_size)
        self.keys = keys[..., :length, :]
        self.values = values[..., :length, :]

    def copy_prefix(self, source: PreallocatedLayer, start: int, end: int) -> None:
        """Broadcast one shared prefix into all reserved candidate rows."""
        if not self.is_initialized:
            self._allocate(source.keys, source.values)
        if start < end:
            self.key_buffer[..., start:end, :].copy_(source.keys[..., start:end, :])
            self.value_buffer[..., start:end, :].copy_(source.values[..., start:end, :])

    def fork(self, batch_size: int) -> DynamicLayer:
        """Materialize only the valid tokens in private batch storage."""
        layer = DynamicLayer()
        layer.keys = self.keys.repeat_interleave(batch_size, dim=0)
        layer.values = self.values.repeat_interleave(batch_size, dim=0)
        layer.dtype, layer.device = self.dtype, self.device
        layer.is_initialized = True
        return layer


class PreallocatedPrefixCache(Cache):
    """Fixed storage with a request-specific visible token and row count."""

    def __init__(self, layer_count: int, capacity: int, batch_capacity: int = 1) -> None:
        self.capacity = capacity
        self.batch_capacity = batch_capacity
        super().__init__(layers=[PreallocatedLayer(capacity, batch_capacity) for _ in range(layer_count)])

    def rewind(self, length: int, batch_size: int = 1) -> None:
        if not 0 <= length <= self.capacity or not 1 <= batch_size <= self.batch_capacity:
            raise ValueError("Visible KV shape exceeds preallocated capacity")
        # Rewind all layers even if an earlier forward failed partway through.
        for layer in self.layers:
            layer.rewind(length, batch_size)

    def copy_prefix(self, source: PreallocatedPrefixCache, start: int = 0) -> None:
        end = source.get_seq_length()
        if source.batch_capacity != 1 or not 0 <= start <= end <= self.capacity:
            raise ValueError("Invalid shared prefix for preallocated batch storage")
        for layer, source_layer in zip(self.layers, source.layers, strict=True):
            layer.copy_prefix(source_layer, start, end)

    def fork(self, batch_size: int) -> Cache:
        return Cache(layers=[layer.fork(batch_size) for layer in self.layers])
