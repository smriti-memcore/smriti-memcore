"""Tests for MemoryBench SMRITI HTTP bridge and BEAM MemScore evaluation utilities."""

import threading
import requests
from http.server import ThreadingHTTPServer

from benchmarks.memorybench_smriti.smriti_bridge import SmritiContainerManager, make_handler
from benchmarks.beam_eval import (
    EvalLLMClient,
    calculate_latency_stats,
    count_tokens,
    extract_reference_answer,
    parse_judge_json,
    parse_ground_truth_ids,
)


def test_memorybench_bridge_lifecycle(tmp_path):
    mgr = SmritiContainerManager(base_dir=str(tmp_path))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mgr))
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    session = requests.Session()
    session.trust_env = False
    base = f"http://127.0.0.1:{port}"

    try:
        health = session.get(f"{base}/health", timeout=5)
        assert health.status_code == 200
        assert health.json()["provider"] == "smriti"

        ing = session.post(
            f"{base}/ingest",
            json={
                "containerTag": "bench_user_1",
                "sessions": [
                    {
                        "sessionId": "s1",
                        "metadata": {"formattedDate": "2026-04-01"},
                        "messages": [
                            {"role": "user", "content": "Always output answers as bullet points."},
                            {"role": "user", "content": "I moved to Seattle in April 2026."},
                        ],
                    }
                ],
            },
            timeout=30,
        )
        assert ing.status_code == 200
        ing_data = ing.json()
        assert ing_data["documentIds"] == ["s1"]
        assert ing_data["turnsIngested"] == 2

        sr = session.post(
            f"{base}/search",
            json={"containerTag": "bench_user_1", "query": "Where did I move?", "limit": 5},
            timeout=15,
        )
        assert sr.status_code == 200
        sr_data = sr.json()
        assert len(sr_data["results"]) >= 1
        assert any("Seattle" in r["content"] for r in sr_data["results"])
        assert sr_data["searchDurationMs"] >= 0

        cl = session.post(f"{base}/clear", json={"containerTag": "bench_user_1"}, timeout=10)
        assert cl.status_code == 200
        assert cl.json()["cleared"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_beam_memscore_helpers():
    stats = calculate_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["min"] == 10.0
    assert stats["max"] == 50.0
    assert stats["mean"] == 30.0
    assert stats["median"] == 30.0
    assert stats["count"] == 5

    toks, name = count_tokens("Hello world, this is a test string for token counting.")
    assert toks > 0
    assert isinstance(name, str)

    assert parse_ground_truth_ids({"a": [1, 2], "b": [[3]]}) == {1, 2, 3}
    assert extract_reference_answer({"ideal_answer": "contradiction detected"}) == "contradiction detected"
    assert extract_reference_answer({"rubric": ["must mention X"]}) == "must mention X"

    parsed = parse_judge_json('```json\n{"score": 1, "label": "correct", "explanation": "ok"}\n```')
    assert parsed["score"] == 1
    assert parsed["label"] == "correct"


def test_eval_llm_free_tier_provider_routing():
    assert EvalLLMClient("groq/llama-3.3-70b-versatile")._resolve_openai_compat() == (
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "llama-3.3-70b-versatile",
    )
    assert EvalLLMClient("openrouter/meta-llama/llama-3.3-70b-instruct:free")._resolve_openai_compat() == (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "meta-llama/llama-3.3-70b-instruct:free",
    )
    assert EvalLLMClient("cerebras/llama-3.3-70b")._resolve_openai_compat() == (
        "https://api.cerebras.ai/v1",
        "CEREBRAS_API_KEY",
        "llama-3.3-70b",
    )
    assert EvalLLMClient("github/gpt-4o-mini")._resolve_openai_compat() == (
        "https://models.inference.ai.azure.com",
        "GITHUB_TOKEN",
        "gpt-4o-mini",
    )
    assert EvalLLMClient("mistral:latest")._resolve_openai_compat() is None
    assert EvalLLMClient("custom-model", api_base="https://example.com/v1", api_key_env="MY_KEY")._resolve_openai_compat() == (
        "https://example.com/v1",
        "MY_KEY",
        "custom-model",
    )
