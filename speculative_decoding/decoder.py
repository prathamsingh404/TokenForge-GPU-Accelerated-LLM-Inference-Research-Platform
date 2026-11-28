# TokenForge GPU-Accelerated LLM Inference Platform
"""
Speculative decoding loop.

Orchestrates the draft-verify cycle:
1. Draft model generates K candidate tokens (fast)
2. Target model verifies all K in a single pass
3. Accept matching tokens, reject at first mismatch
4. Repeat until max_new_tokens reached

The speedup comes from replacing K autoregressive steps of the
target model with 1 draft generation + 1 verification pass.
"""

import math
import time
from typing import Optional

import torch
from rich.console import Console

from speculative_decoding.draft_model import DraftModel
from speculative_decoding.verifier import TargetVerifier

console = Console()


class SpeculativeDecoder:
    """
    Combines draft and target models for speculative decoding.
    """

    def __init__(
        self,
        draft_model_name: Optional[str] = None,
        target_model_name: Optional[str] = None,
        num_speculative_tokens: int = 5,
    ):
        if num_speculative_tokens < 1:
            raise ValueError("num_speculative_tokens must be positive")

        self.num_speculative = num_speculative_tokens
        self.draft = DraftModel(model_name=draft_model_name)
        self.target = TargetVerifier(model_name=target_model_name)

        if (self.draft.tokenizer.get_vocab() != self.target.tokenizer.get_vocab()
                or self.draft.model.config.vocab_size != self.target.model.config.vocab_size):
            raise ValueError("Speculative decoding requires identical draft and target token IDs and vocabulary sizes")
        self.tokenizer = self.target.tokenizer

        self._total_draft_tokens = 0
        self._total_accepted = 0

    @property
    def acceptance_rate(self) -> float:
        if self._total_draft_tokens == 0:
            return 0.0
        return self._total_accepted / self._total_draft_tokens

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
    ) -> tuple[str, dict]:
        """
        Generate text using speculative decoding.

        Returns:
            output_text: The generated text
            stats: Dictionary with performance statistics
        """
        if max_new_tokens < 0 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Provide a nonnegative token limit and finite nonnegative temperature")
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        input_ids = input_ids.to(self.draft.device)
        prompt_len = input_ids.shape[1]

        if prompt_len == 0:
            raise ValueError("The prompt must encode at least one token")
        eos = self.target.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        current_ids = input_ids.clone()
        proposed = accepted = 0
        generated = 0
        draft_calls = 0
        verify_calls = 0

        start_time = time.perf_counter()
        first_token_time = None

        while generated < max_new_tokens:
            # How many tokens to speculate
            remaining = max_new_tokens - generated
            K = min(self.num_speculative, remaining)

            # Draft
            candidate_tokens, draft_probs = self.draft.generate_candidates(
                current_ids, num_candidates=K, temperature=temperature
            )
            draft_calls += 1

            # Verify
            accepted_tokens, num_accepted = self.target.verify(
                current_ids, candidate_tokens, draft_probs,
                temperature=temperature,
            )
            verify_calls += 1

            proposed += K
            accepted_tokens = accepted_tokens[:, :remaining]
            stop = False
            for i, token in enumerate(accepted_tokens[0].tolist()):
                if token in eos_ids:
                    accepted_tokens = accepted_tokens[:, :i + 1]
                    stop = True
                    break
            accepted += min(num_accepted, accepted_tokens.shape[1])

            # Append accepted tokens
            current_ids = torch.cat([current_ids, accepted_tokens], dim=1)
            generated += accepted_tokens.shape[1]

            if first_token_time is None:
                first_token_time = time.perf_counter()

            if stop:
                break

        self._total_draft_tokens += proposed
        self._total_accepted += accepted
        total_time = time.perf_counter() - start_time

        output_text = self.tokenizer.decode(
            current_ids[0][prompt_len:], skip_special_tokens=True
        )

        stats = {
            "total_time_s": total_time,
            "tokens_generated": generated,
            "tokens_per_sec": generated / max(total_time, 1e-9),
            "draft_calls": draft_calls,
            "verify_calls": verify_calls,
            "acceptance_rate": accepted / proposed if proposed else 0.0,
            "ttft_s": (first_token_time - start_time) if first_token_time else None,
            "speculative_tokens": self.num_speculative,
        }

        return output_text, stats

    def cleanup(self):
        self.draft.cleanup()
        self.target.cleanup()
