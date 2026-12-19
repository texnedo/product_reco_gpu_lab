from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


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
        from prefix_cache import PrefixCache
        from reranker_runtime import forward_yes_no
        from torch.nn.utils.rnn import pad_sequence

        def padded(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
            tensors = [torch.tensor(row) for row in rows]
            return (
                pad_sequence(tensors, batch_first=True),
                pad_sequence([torch.ones_like(row) for row in tensors], batch_first=True),
            )

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(17)
            model = Qwen3ForCausalLM(Qwen3Config(
                vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            )).eval()
            device = torch.device("cpu")
            dynamic = PrefixCache(model, device)
            two_level = PrefixCache(model, device, (2, 3))
            answers = torch.tensor([6, 7])
            singleton = [[2, 3, 15, 16]]
            singleton_prefix = two_level.prepare_request(singleton, 0, DeviceStageTimings(device))
            self.assertIsNotNone(singleton_prefix)
            fixed_before = singleton_prefix.fork(1)
            for prompts, shared_length, dynamic_length, two_level_length in (
                ([[2, 3, 4, 5, 9, 10, 11], [2, 3, 4, 5, 13]], 4, 4, 4),
                ([[2, 3, 8, 9, 10], [2, 3, 8, 9, 10]], 5, 4, 4),
                (singleton, 0, 0, 2),
                ([[2, 3, 15], [2, 3, 19, 20]], 2, 2, 2),
            ):
                full_input, full_mask = padded(prompts)
                expected = forward_yes_no(model, full_input, full_mask, answers)
                for cache, length in ((dynamic, dynamic_length), (two_level, two_level_length)):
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
                        self.assertEqual("request_copy" in stage_ms, 0 < cache.global_tokens < length)
                        for batch in (prompts, prompts[:1]):
                            suffix, mask = padded([prompt[length:] for prompt in batch])
                            working_cache = prefix.fork(len(batch))
                            cached = forward_yes_no(model, suffix, mask, answers, prefix_cache=working_cache)
                            for before, after in zip(expected, cached, strict=True):
                                torch.testing.assert_close(before[:len(batch)], after, atol=2e-6, rtol=2e-5)
                            self.assertEqual(working_cache.get_seq_length(), length + suffix.shape[1])
                            self.assertEqual(prefix.fork(1).get_seq_length(), length)

            fixed_after = singleton_prefix.fork(1)
            self.assertEqual(fixed_after.get_seq_length(), 2)
            for before, after in zip(fixed_before.layers, fixed_after.layers, strict=True):
                torch.testing.assert_close(before.keys, after.keys, atol=0, rtol=0)
                torch.testing.assert_close(before.values, after.values, atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "does not match"):
                two_level.prepare_request([[2, 18, 19]], 0, DeviceStageTimings(device))
