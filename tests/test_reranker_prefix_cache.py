from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(
    all(importlib.util.find_spec(package) for package in ("torch", "transformers")),
    "requires the serving environment",
)
class PrefixCacheTests(unittest.TestCase):
    def test_cached_qwen_scores_match_full_prompt_and_leave_prefix_intact(self) -> None:
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from device_timing import DeviceStageTimings
        from preallocated_prefix_cache import PreallocatedPrefixCache
        from prefix_cache import create_prefix_cache
        from reranker_runtime import PromptEncoding, forward_yes_no
        from torch.nn.utils.rnn import pad_sequence

        def padded(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
            tensors = [torch.tensor(row) for row in rows]
            return (
                pad_sequence(tensors, batch_first=True),
                pad_sequence([torch.ones_like(row) for row in tensors], batch_first=True),
            )

        with (
            torch.random.fork_rng(devices=[]),
            torch.inference_mode(),
            patch.object(
                PreallocatedPrefixCache, "copy_prefix", autospec=True,
                side_effect=PreallocatedPrefixCache.copy_prefix,
            ) as copy_prefix,
        ):
            torch.manual_seed(17)
            model = Qwen3ForCausalLM(Qwen3Config(
                vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            )).eval()
            device = torch.device("cpu")
            encoding = PromptEncoding(
                prefix_ids=(2,), instruction_ids=(3,), suffix_ids=(),
                document_separator="", max_variable_tokens=10,
            )
            self.assertIsNone(create_prefix_cache("off", None, None, None))
            dynamic = create_prefix_cache("dynamic", model, device, encoding)
            two_level = create_prefix_cache("two-level", model, device, encoding)
            preallocated = create_prefix_cache("two-level-preallocated", model, device, encoding)
            reusable = create_prefix_cache(
                "two-level-preallocated-batch", model, device, encoding, batch_size=2,
            )
            self.assertIsNone(dynamic.capacity)
            self.assertIsNone(two_level.capacity)
            self.assertEqual(preallocated.capacity, 12)
            self.assertEqual(reusable.batch_capacity, 2)
            answers = torch.tensor([6, 7])
            singleton = [[2, 3, 15, 16]]
            singleton_prefix = two_level.prepare_request(singleton, 0, DeviceStageTimings(device))
            self.assertIsNotNone(singleton_prefix)
            fixed_before = singleton_prefix.fork(1)
            buffers = [(layer.key_buffer, layer.value_buffer) for layer in preallocated._global_cache.layers]
            original_fixed = preallocated.prepare_request(singleton, 0, DeviceStageTimings(device)).fork(1)
            batch_workspace = None
            batch_buffers = None
            batch_fixed = None
            for prompts, shared_length, dynamic_length, two_level_length in (
                ([[2, 3, 4, 5, 9, 10, 11], [2, 3, 4, 5, 13]], 4, 4, 4),
                ([[2, 3, 8, 9, 10], [2, 3, 8, 9, 10]], 5, 4, 4),
                ([[2, 3, 8, 9, 10, 11], [2, 3, 8, 9, 10, 12]], 5, 5, 5),
                (singleton, 0, 0, 2),
                ([[2, 3, 15], [2, 3, 19, 20]], 2, 2, 2),
            ):
                full_input, full_mask = padded(prompts)
                expected = forward_yes_no(model, full_input, full_mask, answers)
                for cache, length in (
                    (dynamic, dynamic_length), (two_level, two_level_length),
                    (preallocated, two_level_length), (reusable, two_level_length),
                ):
                    with self.subTest(prompts=prompts, global_tokens=cache.global_tokens):
                        timings = DeviceStageTimings(device)
                        profile_request = shared_length == 4
                        prefix = cache.prepare_request(
                            prompts, shared_length, timings, profile_request=profile_request,
                        )
                        if length == 0:
                            self.assertIsNone(prefix)
                            continue
                        self.assertEqual(prefix.length, length)
                        self.assertEqual(prefix.global_tokens, cache.global_tokens)
                        if profile_request:
                            profile_cpu = prefix.prefill_profile["operator_ms"]["cpu"]
                            self.assertGreater(profile_cpu["matmul"], 0)
                            self.assertGreater(prefix.prefill_profile["concat_calls"], 0)
                        else:
                            self.assertIsNone(prefix.prefill_profile)
                        stage_ms = timings.totals_ms()
                        self.assertEqual("prefill" in stage_ms, length > cache.global_tokens)
                        self.assertEqual("request_copy" in stage_ms, cache is two_level and cache.global_tokens < length)
                        self.assertEqual("request_reset" in stage_ms, cache in (preallocated, reusable))
                        for batch in (prompts, prompts[:1], prompts):
                            suffix, mask = padded([prompt[length:] for prompt in batch])
                            working_cache = prefix.fork(len(batch))
                            if cache is reusable:
                                if batch_workspace is None:
                                    batch_workspace = working_cache
                                    batch_buffers = [
                                        (layer.key_buffer, layer.value_buffer) for layer in working_cache.layers
                                    ]
                                    batch_fixed = [
                                        (keys[..., :2, :].clone(), values[..., :2, :].clone())
                                        for keys, values in batch_buffers
                                    ]
                                self.assertIs(working_cache, batch_workspace)
                                for layer, origin in zip(working_cache.layers, cache._global_cache.layers, strict=True):
                                    self.assertEqual(layer.keys.shape[0], len(batch))
                                    torch.testing.assert_close(
                                        layer.keys, origin.keys.expand_as(layer.keys), atol=0, rtol=0,
                                    )
                                    torch.testing.assert_close(
                                        layer.values, origin.values.expand_as(layer.values), atol=0, rtol=0,
                                    )
                            cached = forward_yes_no(model, suffix, mask, answers, prefix_cache=working_cache)
                            for before, after in zip(expected, cached, strict=True):
                                torch.testing.assert_close(before[:len(batch)], after, atol=2e-6, rtol=2e-5)
                            self.assertEqual(working_cache.get_seq_length(), length + suffix.shape[1])
                            self.assertEqual(prefix.fork(1).get_seq_length(), length)

            # One initial copy and one extension copy for each of the next
            # two multi-token request prefixes, regardless of batch count.
            self.assertEqual(copy_prefix.call_count, 3)
            for layer, (keys, values), (fixed_keys, fixed_values) in zip(
                batch_workspace.layers, batch_buffers, batch_fixed, strict=True,
            ):
                self.assertIs(layer.key_buffer, keys)
                self.assertIs(layer.value_buffer, values)
                torch.testing.assert_close(keys[..., :2, :], fixed_keys, atol=0, rtol=0)
                torch.testing.assert_close(values[..., :2, :], fixed_values, atol=0, rtol=0)

            fixed_after = singleton_prefix.fork(1)
            self.assertEqual(fixed_after.get_seq_length(), 2)
            for before, after in zip(fixed_before.layers, fixed_after.layers, strict=True):
                torch.testing.assert_close(before.keys, after.keys, atol=0, rtol=0)
                torch.testing.assert_close(before.values, after.values, atol=0, rtol=0)
            fixed_preallocated = preallocated.prepare_request(singleton, 0, DeviceStageTimings(device)).fork(1)
            for layer, before, after, (key_buffer, value_buffer) in zip(
                preallocated._global_cache.layers, fixed_before.layers, fixed_preallocated.layers, buffers, strict=True,
            ):
                self.assertIs(layer.key_buffer, key_buffer)
                self.assertIs(layer.value_buffer, value_buffer)
                torch.testing.assert_close(before.keys, after.keys, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(before.values, after.values, atol=2e-6, rtol=2e-5)
            for before, after in zip(original_fixed.layers, fixed_preallocated.layers, strict=True):
                torch.testing.assert_close(before.keys, after.keys, atol=0, rtol=0)
                torch.testing.assert_close(before.values, after.values, atol=0, rtol=0)
            with tempfile.TemporaryDirectory() as directory:
                trace_path = Path(directory) / "prefill.json"
                profiled = preallocated.prepare_request(
                    [[2, 3, 4, 5], [2, 3, 4, 6]], 3, DeviceStageTimings(device),
                    profile_request=True, trace_path=trace_path,
                )
                detail = profiled.prefill_profile["detail"]
                self.assertTrue(trace_path.is_file())
                self.assertEqual(detail["trace_file"], trace_path.name)
                self.assertIsNone(detail["gpu_idle_ms"])
                self.assertTrue(any(row["name"] == "aten::copy_" for row in detail["operators"]))
            with self.assertRaisesRegex(ValueError, "does not match"):
                two_level.prepare_request([[2, 18, 19]], 0, DeviceStageTimings(device))
