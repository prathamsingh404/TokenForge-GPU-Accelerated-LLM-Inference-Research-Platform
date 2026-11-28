# TokenForge GPU-Accelerated LLM Inference Platform
"""
Target model verifier for speculative decoding.

The verifier runs the target (large) model on the draft tokens
in a single forward pass, then uses rejection sampling to decide
which draft tokens to accept. Accepted tokens are kept; the first
rejected token is replaced with the target model's choice.
"""

import math

import torch
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.config import get_config


class TargetVerifier:
    """
    Loads the target model and verifies draft tokens.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        dtype: torch.dtype = torch.float16,
    ):
        cfg = get_config()
        self.model_name = model_name or cfg.models.target_model

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            device_map="cuda",
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

    @torch.no_grad()
    def verify(
        self,
        input_ids: torch.Tensor,
        candidate_tokens: torch.Tensor,
        draft_probs: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, int]:
        """
        Verify draft tokens using rejection sampling.

        The key insight: we can evaluate ALL candidate positions in
        a single forward pass of the target model, then decide
        acceptance token by token.

        Args:
            input_ids: Original prompt tokens (1, prompt_len)
            candidate_tokens: Draft tokens to verify (1, K)
            draft_probs: Draft model's distributions (K, vocab_size)
            temperature: Sampling temperature

        Returns:
            accepted_tokens: Tokens that pass verification
            num_accepted: How many draft tokens were accepted
        """
        K = candidate_tokens.shape[1]

        # Concatenate prompt + draft tokens for single forward pass
        full_sequence = torch.cat([input_ids, candidate_tokens], dim=1)

        outputs = self.model(full_sequence)
        target_logits = outputs.logits

        # Extract logits at draft positions
        # Position i in the prompt predicts position i+1
        prompt_len = input_ids.shape[1]
        relevant_logits = target_logits[:, prompt_len - 1 : prompt_len + K - 1, :]

        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        logits = relevant_logits.squeeze(0).float()
        if draft_probs.shape != logits.shape:
            raise ValueError("Draft and target must share their token distribution dimensions")
        emitted = []
        if temperature == 0:
            predictions = logits.argmax(dim=-1)
            for i in range(K):
                emitted.append(predictions[i])
                if candidate_tokens[0, i] != predictions[i]:
                    return torch.stack(emitted).unsqueeze(0), i
            bonus = target_logits[0, -1].argmax()
        else:
            target_probs = torch.softmax(logits / temperature, dim=-1)
            for i in range(K):
                token = candidate_tokens[0, i]
                # The proposal was drawn from q, hence q(token) > 0.
                q = draft_probs[i, token]
                p = target_probs[i, token]
                if torch.rand((), device=p.device) * q >= p:
                    residual = (target_probs[i] - draft_probs[i]).clamp_min(0)
                    emitted.append(torch.multinomial(residual, 1)[0])
                    return torch.stack(emitted).unsqueeze(0), i
                emitted.append(token)
            bonus_probs = torch.softmax(target_logits[0, -1].float() / temperature, dim=-1)
            bonus = torch.multinomial(bonus_probs, 1)[0]
        emitted.append(bonus)
        return torch.stack(emitted).unsqueeze(0), K

    def cleanup(self):
        del self.model, self.tokenizer
        torch.cuda.empty_cache()
