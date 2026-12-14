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

        from reranker_runtime import fork_prefix_cache, forward_yes_no, prefill_prefix_cache

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(17)
            model = Qwen3ForCausalLM(Qwen3Config(
                vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            )).eval()
            prefix = torch.tensor([[2, 3, 4, 5]])
            answers = torch.tensor([6, 7])
            base_cache = prefill_prefix_cache(model, prefix)
            for tokens, row_mask in (
                ([[9, 10, 11], [13, 0, 0]], [[1, 1, 1], [1, 0, 0]]),
                ([[9, 10]], [[1, 1]]),
            ):
                suffix = torch.tensor(tokens)
                mask = torch.tensor(row_mask)
                full_input = torch.cat((prefix.expand(len(tokens), -1), suffix), dim=1)
                full_mask = torch.cat((torch.ones_like(full_input[:, :prefix.shape[1]]), mask), dim=1)
                expected = forward_yes_no(model, full_input, full_mask, answers)
                working_cache = fork_prefix_cache(base_cache, len(tokens))
                cached = forward_yes_no(model, suffix, mask, answers, prefix_cache=working_cache)
                for before, after in zip(expected, cached, strict=True):
                    torch.testing.assert_close(before, after, atol=2e-6, rtol=2e-5)
                self.assertEqual(base_cache.get_seq_length(), prefix.shape[1])
                self.assertEqual(working_cache.get_seq_length(), full_input.shape[1])
