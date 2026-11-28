"""Dashboard HTTP contract and optional pretrained, offline inference parity."""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from dashboard.app import app, engine


def test_dashboard_routes_and_unsupported_controls():
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200 and "Generation throughput" in page.text
        assert "baselineMetrics" not in page.text
        assert "baseline" not in client.get("/api/stats").json()["env"]
        assert client.get("/api/benchmark/run?suite=unknown").status_code == 422
        assert client.post("/api/optimization/toggle", json={"optimization":"speculative", "enabled":True}).status_code == 422
        assert client.post("/api/generate", json={"prompt":"test", "max_new_tokens":0}).status_code == 422
        if engine.loaded is None:
            assert "Load a model" in client.post("/api/generate", json={"prompt":"test"}).text


@pytest.mark.parametrize("template, mode, expected", [
    ("chat", "auto", [21, 22]), (None, "auto", [11]), ("chat", "completion", [11]),
])
def test_generation_formats_prompt_before_decoding(monkeypatch, template, mode, expected):
    tokenizer = Mock(chat_template=template)
    tokenizer.encode.return_value = torch.tensor([[11]])
    tokenizer.apply_chat_template.return_value = {"input_ids": torch.tensor([[21, 22]])}
    tokenizer.decode.return_value = "Paris"
    model = Mock(generation_config=SimpleNamespace(eos_token_id=1))
    model.return_value = SimpleNamespace(logits=torch.tensor([[[0.0, 1.0]]]), past_key_values=None)
    monkeypatch.setattr(engine, "loaded", SimpleNamespace(tokenizer=tokenizer, model=model, device="cpu"))
    with TestClient(app) as client:
        response = client.post("/api/generate", json={"prompt": "Capital of France?", "prompt_format": mode})
    assert json.loads(response.text.removeprefix("data: "))["text"] == "Paris"
    assert model.call_args.args[0].tolist() == [expected]
    if template and mode == "auto":
        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "Capital of France?"}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )


@pytest.mark.skipif(not os.getenv("TOKENFORGE_INSTRUCT_MODEL"), reason="requires a local instruction checkpoint")
def test_instruction_stream_matches_checkpoint_generation(monkeypatch):
    from tokenforge.model import TokenForgeModel
    loaded = TokenForgeModel.load(os.environ["TOKENFORGE_INSTRUCT_MODEL"], quantization="fp16", device="cuda")
    monkeypatch.setattr(engine, "loaded", loaded)
    monkeypatch.setattr(engine, "use_kv_cache", True)
    question = "Give a one-sentence definition of a compiler."
    try:
        inputs = loaded.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=True,
            return_tensors="pt", return_dict=True,
        ).to(loaded.device)
        with torch.inference_mode():
            ref = loaded.model.generate(**inputs, max_new_tokens=16, do_sample=False)
        expected = ref[0, inputs.input_ids.shape[1]:].tolist()
        with TestClient(app) as client:
            for enabled in (True, False):
                client.post("/api/optimization/toggle", json={"optimization":"kv_cache", "enabled":enabled}).raise_for_status()
                response = client.post("/api/generate", json={"prompt":question, "prompt_format":"auto", "max_new_tokens":16})
                events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
                assert [event["token_id"] for event in events] == expected
    finally:
        loaded.cleanup()


@pytest.mark.skipif(not os.environ.get("TOKENFORGE_DASHBOARD_MODEL"), reason="set TOKENFORGE_DASHBOARD_MODEL to a local pretrained checkpoint")
def test_pretrained_cache_and_full_context_parity():
    path = os.environ["TOKENFORGE_DASHBOARD_MODEL"]
    with TestClient(app) as client:
        try:
            response = client.post("/api/model/load", json={"model_id":path, "quantization":"fp32"})
            assert response.status_code == 200, response.text
            prompt = "The capital of France is"
            inputs = engine.loaded.tokenizer(prompt, return_tensors="pt").to(engine.loaded.device)
            with torch.inference_mode():
                output = engine.loaded.model.generate(**inputs, max_new_tokens=4, do_sample=False)
            reference = output[0, inputs.input_ids.shape[-1]:].tolist()
            for enabled in (True, False):
                client.post("/api/optimization/toggle", json={"optimization":"kv_cache", "enabled":enabled}).raise_for_status()
                response = client.post("/api/generate", json={"prompt":prompt, "max_new_tokens":4})
                events = [json.loads(s.removeprefix("data: ")) for s in response.text.splitlines() if s]
                assert [e["token_id"] for e in events] == reference
                assert events[-1]["text"] == engine.loaded.tokenizer.decode(reference, skip_special_tokens=True)
                assert [e["step"] for e in events] == list(range(1, len(reference)+1))
                assert all(e["active_throughput"] > 0 and e["elapsed_ms"] > 0 for e in events)
            print("Pretrained greedy CPU comparison", path, reference, repr(events[-1]["text"]))
        finally:
            if engine.loaded:
                engine.loaded.cleanup()
                engine.loaded = None
            engine.use_kv_cache = True
