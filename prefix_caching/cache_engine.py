# TokenForge GPU-Accelerated LLM Inference Platform
"""
Prefix-aware inference engine.

Wraps a transformer model with the prefix trie cache, automatically
detecting and reusing shared prefixes across requests.
"""

import copy
import time
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rich.console import Console

from core.config import get_config
from kv_cache.cache_manager import tensor_payload_bytes
from prefix_caching.trie_cache import PrefixTrieCache

console = Console()


class PrefixCacheEngine:
    """
    Inference engine with prefix KV cache reuse.

    When a new request arrives, the engine:
    1. Tokenizes the prompt
    2. Searches the trie for the longest matching cached prefix
    3. If found, reuses the cached KV states and only computes
       the remaining tokens (partial prefill)
    4. If not found, runs full prefill and caches the result
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        max_cache_entries: int = 50,
        dtype: torch.dtype = torch.float16,
    ):
        cfg = get_config()
        model_name = model_name or cfg.models.small_model

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map="cuda",
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

        self.cache = PrefixTrieCache(max_entries=max_cache_entries)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _store(self, ids, outputs):
        # The snapshot owns the prefill result. Transformers DynamicCache mutates
        # on forward, so readers get private copies before extending it.
        kv = outputs.past_key_values
        nbytes = tensor_payload_bytes(kv)
        first = outputs.logits[0, -1].argmax().item()
        return self.cache.insert(ids, (kv, first), size_bytes=nbytes)

    @torch.no_grad()
    def prime(self, ids: list[int]):
        """Compute a known shared token prefix once and retain its state."""
        if not ids:
            raise ValueError("A cached prefix must contain a token")
        inputs = torch.tensor([ids], device=self.device)
        return self._store(ids, self.model(inputs, use_cache=True))

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 64) -> tuple[str, dict]:
        ids = self.tokenizer.encode(prompt)
        if not ids or max_new_tokens < 0:
            raise ValueError("Require a nonempty token sequence and a nonnegative output limit")
        self._sync()
        start_time = time.perf_counter()
        match = self.cache.longest_prefix_match(ids)
        prefix_len = match.prefix_length if match else 0
        past = None
        if match:
            cached, first = match.kv_cache
            past = copy.deepcopy(cached)

        if prefix_len < len(ids):
            suffix = torch.tensor([ids[prefix_len:]], device=self.device)
            outputs = self.model(suffix, past_key_values=past, use_cache=True)
            past = outputs.past_key_values
            first = outputs.logits[0, -1].argmax().item()
            if self.cache.max_entries and self._store(ids, outputs) is not None and max_new_tokens > 1:
                past = copy.deepcopy(past)
        self._sync()
        prefill_time = time.perf_counter() - start_time

        generated = []
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        for i in range(max_new_tokens):
            if i == 0:
                token = first
            else:
                last = torch.tensor([[generated[-1]]], device=self.device)
                outputs = self.model(last, past_key_values=past, use_cache=True)
                past = outputs.past_key_values
                token = outputs.logits[0, -1].argmax().item()
            generated.append(token)
            if token in eos_ids:
                break

        total_time = time.perf_counter() - start_time
        return self.tokenizer.decode(generated, skip_special_tokens=True), {
            "cache_hit": match is not None,
            "prefix_reused_tokens": prefix_len,
            "prefill_time_s": prefill_time,
            "total_time_s": total_time,
            "tokens_generated": len(generated),
            "tokens_per_sec": len(generated) / total_time,
        }

    def get_cache_stats(self) -> dict:
        return self.cache.get_stats()

    def cleanup(self):
        self.cache.clear()
        del self.model, self.tokenizer
        torch.cuda.empty_cache()
