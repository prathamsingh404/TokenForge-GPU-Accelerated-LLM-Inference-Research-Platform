"""Dashboard HTTP contract and optional pretrained, offline inference parity."""

import json
import os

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
