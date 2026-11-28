"""Opt-in real-checkpoint GPU checks. No hardware or hub download is required by default."""
import os
import unittest

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from continuous_batching.engine import ContinuousBatchingEngine
from continuous_batching.request_queue import InferenceRequest
from quantization.quality_check import corpus_perplexity
from speculative_decoding.decoder import SpeculativeDecoder


@unittest.skipUnless(os.environ.get("TOKENFORGE_GPU_TEST_MODEL"), "set TOKENFORGE_GPU_TEST_MODEL to a local checkpoint")
class GpuInferenceTests(unittest.TestCase):
    path = os.environ.get("TOKENFORGE_GPU_TEST_MODEL")
    prompts = ["Water freezes at", "A compiler translates source code into"]

    def test_continuous_pretrained_ragged_batch(self):
        engine = ContinuousBatchingEngine(self.path, max_batch_size=2)
        requests = [InferenceRequest(p, 3) for p in self.prompts]
        engine.submit(requests)
        done = engine.run_to_completion()
        self.assertEqual(len(done), 2)
        for req in requests:
            ids = engine.tokenizer(req.prompt, return_tensors="pt").to("cuda")
            ref = engine.model.generate(**ids, max_new_tokens=3, do_sample=False, pad_token_id=engine.tokenizer.pad_token_id)
            expected = engine.tokenizer.decode(ref[0], skip_special_tokens=True)
            self.assertEqual(req.output_text, expected)
            print("CUDA batch decoded", repr(req.output_text))
        engine.cleanup()

    def test_speculative_pretrained_matches_target(self):
        engine = SpeculativeDecoder(self.path, self.path, num_speculative_tokens=2)
        ids = engine.tokenizer(self.prompts[0], return_tensors="pt").to("cuda")
        ref = engine.target.model.generate(**ids, max_new_tokens=5, do_sample=False, pad_token_id=engine.tokenizer.pad_token_id)
        expected = engine.tokenizer.decode(ref[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
        text, stats = engine.generate(self.prompts[0], max_new_tokens=5, temperature=0)
        self.assertEqual(text, expected)
        print("CUDA speculative self-draft control", repr(text), stats)
        engine.cleanup()

    def test_llama_cache_mutation(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from test_inference_algorithms import IdTokenizer, build_prefix
        torch.manual_seed(32)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                                             num_hidden_layers=2, num_attention_heads=4,
                                             num_key_value_heads=2, eos_token_id=None)).to("cuda").eval()
        engine = build_prefix(model, IdTokenizer())
        for text in ["1 2 3", "1 2 3 7", "1 2 3 9", "1 2 3"]:
            ids = engine.tokenizer.encode(text, return_tensors="pt").to("cuda")
            ref = model.generate(ids, max_new_tokens=4, do_sample=False, pad_token_id=0)
            result, _ = engine.generate(text, 4)
            self.assertEqual(result, engine.tokenizer.decode(ref[0, ids.shape[1]:]))

    def test_quantized_pretrained_loss(self):
        tokenizer = AutoTokenizer.from_pretrained(self.path)
        for name, quant in [('fp16', None), ('int8', BitsAndBytesConfig(load_in_8bit=True)),
                            ('nf4', BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                     bnb_4bit_compute_dtype=torch.float16))]:
            with self.subTest(precision=name):
                model = AutoModelForCausalLM.from_pretrained(self.path, device_map="cuda",
                                                             dtype=torch.float16, quantization_config=quant).eval()
                loss = corpus_perplexity(model, tokenizer, self.prompts)
                self.assertTrue(0 < loss < float("inf"))
                print(f"CUDA {name} two-prompt corpus perplexity {loss:.6f}")
                del model
                torch.cuda.empty_cache()
