"""Numerical regression tests. Small seeded models are mathematical fixtures."""
import math
import os
import unittest
from types import SimpleNamespace

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from batching.static_batcher import StaticBatcher
from continuous_batching.engine import ContinuousBatchingEngine
from continuous_batching.request_queue import InferenceRequest
from kv_cache.cache_manager import KVCacheManager, estimate_kv_cache_size, tensor_payload_bytes
from prefix_caching.cache_engine import PrefixCacheEngine
from prefix_caching.trie_cache import PrefixTrieCache
from quantization.quality_check import corpus_perplexity
from speculative_decoding.decoder import SpeculativeDecoder
from speculative_decoding.draft_model import DraftModel
from speculative_decoding.verifier import TargetVerifier
from tokenforge.schedulers import get_scheduler


class IdTokenizer:
    """Integer-token fixture. Production tokenization is exercised in the opt-in test."""
    pad_token_id = 0

    def encode(self, text, return_tensors=None):
        ids = list(map(int, text.split()))
        return torch.tensor([ids]) if return_tensors else ids

    def decode(self, ids, **kwargs):
        return " ".join(str(int(i)) for i in ids)

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text, return_tensors="pt")}


def tiny_model(seed):
    torch.manual_seed(seed)
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=19, n_layer=1, n_head=2, n_embd=16, n_positions=64,
        eos_token_id=None, pad_token_id=0,
    )).eval()


def greedy(model, ids, n):
    seq = torch.tensor([ids])
    with torch.inference_mode():
        for _ in range(n):
            nxt = model(seq, use_cache=False).logits[0, -1].argmax().view(1, 1)
            seq = torch.cat([seq, nxt], dim=1)
    return seq[0, len(ids):].tolist()


def build_prefix(model, tokenizer):
    engine = PrefixCacheEngine.__new__(PrefixCacheEngine)
    engine.model, engine.tokenizer, engine.device = model, tokenizer, model.device
    engine.cache = PrefixTrieCache(4)
    return engine


def build_decoder(draft, target, tokenizer):
    decoder = SpeculativeDecoder.__new__(SpeculativeDecoder)
    decoder.num_speculative = 3
    decoder.draft = DraftModel.__new__(DraftModel)
    decoder.target = TargetVerifier.__new__(TargetVerifier)
    for wrapper, model in [(decoder.draft, draft), (decoder.target, target)]:
        wrapper.model, wrapper.device, wrapper.tokenizer = model, model.device, tokenizer
    decoder.tokenizer = tokenizer
    decoder._total_draft_tokens = decoder._total_accepted = 0
    return decoder


class AlgorithmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model, cls.tokenizer = tiny_model(23), IdTokenizer()

    def test_trie_eviction_capacity_replacement_and_pruning(self):
        c = PrefixTrieCache(2)
        for i in (1, 2, 3):
            c.insert([i], i, size_bytes=10)
        self.assertIsNone(c.longest_prefix_match([1]))
        self.assertEqual(set(c.root.children), {2, 3})
        self.assertEqual(c.longest_prefix_match([2, 8]).kv_cache, 2)
        c.insert([2], 9, size_bytes=15)
        self.assertEqual(c._total_bytes, 25)
        self.assertEqual(c.longest_prefix_match([2]).kv_cache, 9)
        self.assertIsNone(c.insert([5], 1, size_bytes=2**31))
        disabled = PrefixTrieCache(0)
        self.assertIsNone(disabled.insert([1], 2))
        self.assertEqual(disabled.num_entries, 0)

    def test_prefix_hit_miss_extension_match_full_recomputation(self):
        cache = build_prefix(self.model, self.tokenizer)
        for prompt, expected_hit in [("1 2 3", False), ("1 2 3", True),
                                     ("1 2 3 4", True), ("1 2 3 8", True)]:
            text, stats = cache.generate(prompt, 4)
            self.assertEqual(text, self.tokenizer.decode(greedy(self.model, self.tokenizer.encode(prompt), 4)))
            self.assertEqual(stats["cache_hit"], expected_hit)
        self.assertGreater(cache.cache.memory_used_mb, 0)

    def test_continuous_gathers_each_last_real_position(self):
        engine = ContinuousBatchingEngine.__new__(ContinuousBatchingEngine)
        engine.model, engine.tokenizer = self.model, self.tokenizer
        engine.device = self.model.device
        engine._sequences = {}
        engine.scheduler = get_scheduler("fifo", max_batch_size=2)
        requests = [InferenceRequest("1 3", 3), InferenceRequest("1 4 7 2", 1), InferenceRequest("8 5", 2)]
        calls = []
        hook = self.model.register_forward_pre_hook(lambda m, args: calls.append(args[0].shape[0]))
        try:
            engine.submit(requests)
            engine.run_to_completion()
        finally:
            hook.remove()
        self.assertEqual(calls, [2, 2, 2])
        for r in requests:
            ids = self.tokenizer.encode(r.prompt)
            self.assertEqual(r.output_text, self.tokenizer.decode(ids + greedy(self.model, ids, r.max_new_tokens)))
            self.assertIsNotNone(r.ttft)

    def test_static_counts_first_eos_and_excludes_trailing_pad(self):
        batcher = StaticBatcher.__new__(StaticBatcher)
        batcher.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[0, 8]))
        self.assertEqual(batcher._output_count(torch.tensor([[0, 0, 0], [3, 8, 0], [2, 2, 3]])), 6)

    def test_dense_kv_bytes_and_invalid_update_is_atomic(self):
        with KVCacheManager(2, 2, 3, max_seq_len=7, max_batch_size=2, device="cpu") as cache:
            pairs = [(torch.ones(2, 2, 4, 3, dtype=torch.float16),) * 2 for _ in range(2)]
            cache.update(pairs)
            stats = cache.get_stats()
            self.assertEqual(stats.total_bytes, 2 * 2 * 2 * 2 * 7 * 3 * 2)
            self.assertEqual(stats.used_bytes, tensor_payload_bytes(cache.get_cache()))
            invalid = [tuple(t + 1 for t in pairs[0]), tuple(t[:, :1] for t in pairs[1])]
            with self.assertRaises(ValueError):
                cache.update(invalid)
            self.assertTrue(torch.equal(cache.get_cache()[0][0], pairs[0][0]))
        cfg = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2, num_attention_heads=4, hidden_size=40, head_dim=3)
        self.assertEqual(estimate_kv_cache_size(cfg, max_seq_len=7, batch_size=2)["total_mb"] * 1024**2, stats.total_bytes)

    def test_speculative_greedy_budget_and_rejection(self):
        decoder = build_decoder(tiny_model(11), self.model, self.tokenizer)
        for budget in [0, 1, 2, 5, 7]:
            text, stats = decoder.generate("1 3 2", budget, temperature=0)
            self.assertEqual(text, self.tokenizer.decode(greedy(self.model, [1, 3, 2], budget)))
            self.assertEqual(stats["tokens_generated"], budget)
        prompt = torch.tensor([[1, 3, 2]])
        correct = greedy(self.model, prompt[0].tolist(), 2)
        bad = torch.tensor([[correct[0], (correct[1] + 1) % 19]])
        out, n = decoder.target.verify(prompt, bad, torch.ones(2, 19)/19, temperature=0)
        self.assertEqual((out[0].tolist(), n), (correct, 1))

    def test_stochastic_proposal_and_bonus_follow_distribution(self):
        # Controlled constant logits isolate the categorical sampling law.
        class ConstantLogits(torch.nn.Module):
            def __init__(self, probs):
                super().__init__()
                self.logp = torch.tensor(probs).log()
            def forward(self, ids):
                return SimpleNamespace(logits=self.logp.expand(1, ids.shape[1], -1))
        draft = DraftModel.__new__(DraftModel)
        draft.model = ConstantLogits([0.8, 0.2])
        verifier = TargetVerifier.__new__(TargetVerifier)
        verifier.model = ConstantLogits([0.3, 0.7])
        torch.manual_seed(741)
        count = [0, 0, 0, 0]
        ids = torch.tensor([[0]])
        for _ in range(2000):
            candidate, probs = draft.generate_candidates(ids, 1)
            out, accepted = verifier.verify(ids, candidate, probs)
            count[0] += candidate.item() == 1
            count[1] += out[0, 0].item() == 1
            if accepted:
                count[2] += 1
                count[3] += out[0, 1].item() == 1
            else:
                self.assertEqual(out.shape[1], 1)
        for observed, expected in zip([count[0]/2000, count[1]/2000, count[2]/2000, count[3]/count[2]],
                                      [0.2, 0.7, 0.5, 0.7]):
            self.assertAlmostEqual(observed, expected, delta=0.055)

    def test_corpus_perplexity_against_explicit_cross_entropy(self):
        texts = ["1 2", "1 3 4 8 9 1"]
        losses = []
        with torch.no_grad():
            for text in texts:
                ids = self.tokenizer.encode(text, return_tensors="pt")
                logits = self.model(ids).logits[0, :-1]
                losses.append(torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="none"))
        expected = math.exp(torch.cat(losses).mean().item())
        self.assertAlmostEqual(corpus_perplexity(self.model, self.tokenizer, texts), expected, places=4)
        with self.assertRaises(ValueError):
            corpus_perplexity(self.model, self.tokenizer, ["1"])

    @unittest.skipUnless(os.environ.get("TOKENFORGE_TEST_MODEL"), "set TOKENFORGE_TEST_MODEL to a local pretrained checkpoint")
    def test_real_pretrained_cached_generation(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = os.environ["TOKENFORGE_TEST_MODEL"]
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        prompt = "Water freezes at"
        ids = tokenizer.encode(prompt)
        inputs = torch.tensor([ids])

        # A fresh library KV cache isolates trie reuse from low-precision
        # differences between incremental and full-sequence attention.
        reference = model.generate(
            inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=3,
            do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id,
        )
        native = tokenizer.decode(reference[0, len(ids):], skip_special_tokens=True)

        def check_cache(expected):
            cache = build_prefix(model, tokenizer)
            for hit in (False, True):
                text, stats = cache.generate(prompt, 3)
                self.assertEqual((text, stats["cache_hit"]), (expected, hit))

        check_cache(native)
        # Keep the independent full-recomputation check with FP32 accumulation.
        model.float()
        full = tokenizer.decode(greedy(model, ids, 3), skip_special_tokens=True)
        check_cache(full)
        print(f"Prefix miss and hit verified for {prompt!r}: native={native!r}, FP32={full!r}")


if __name__ == "__main__":
    unittest.main()
