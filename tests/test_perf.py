"""Tests for the per-response speed figures (logger.extract_perf, TTFT, _perf/_gpu in log entries)."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from prompt_interceptor import gpu_telemetry
from prompt_interceptor.config import Config
from prompt_interceptor.logger import TrafficLogger, extract_perf
from prompt_interceptor.proxy import _parse_openai_sse_response, _parse_sse_response


@pytest.fixture
def tl(tmp_path):
    return TrafficLogger(Config(log_dir=str(tmp_path / "logs")))


def _entry(tmp_path, rid):
    return json.loads(next(Path(tmp_path / "logs").rglob(f"req_{rid}.json")).read_text())


# --------------------------------------------------------------------------- extract_perf

def test_ollama_native_body():
    body = {"eval_count": 100, "eval_duration": 2_000_000_000, "prompt_eval_count": 3000,
            "prompt_eval_duration": 1_500_000_000, "load_duration": 3_100_000_000}
    perf = extract_perf(body, duration_ms=6700)
    assert perf["gen_tok_s"] == 50.0
    assert perf["prefill_tok_s"] == 2000.0
    assert perf["load_ms"] == 3100
    assert perf["cold"] is True
    assert perf["ttft_ms"] == 4600                       # load + prompt eval, not measured
    assert "estimated" not in perf


def test_measured_ttft_wins_and_warm_load():
    body = {"eval_count": 10, "eval_duration": 1_000_000_000, "load_duration": 20_000_000}
    perf = extract_perf(body, duration_ms=2000, ttft_ms=350)
    assert perf["ttft_ms"] == 350
    assert perf["cold"] is False


def test_strata_timings_and_cache():
    body = {"usage": {"prompt_tokens": 15000, "completion_tokens": 200},
            "timings": {"predicted_per_second": 38.24, "prompt_per_second": 1450.6, "cache_n": 12000}}
    perf = extract_perf(body, duration_ms=9000, ttft_ms=800)
    assert perf["gen_tok_s"] == 38.2
    assert perf["prefill_tok_s"] == 1450.6
    assert perf["cached_tokens"] == 12000
    assert "estimated" not in perf


def test_anthropic_cache_and_estimate_from_duration():
    body = {"usage": {"input_tokens": 500, "output_tokens": 90, "cache_read_input_tokens": 400}}
    perf = extract_perf(body, duration_ms=3500, ttft_ms=500)
    assert perf["cached_tokens"] == 400
    assert perf["gen_tok_s"] == 30.0                      # 90 tokens / 3.0 s
    assert perf["estimated"] is True


def test_openai_cached_tokens():
    body = {"usage": {"prompt_tokens": 10, "completion_tokens": 2,
                      "prompt_tokens_details": {"cached_tokens": 6}}}
    assert extract_perf(body)["cached_tokens"] == 6


def test_nothing_to_report():
    assert extract_perf({}) == {}
    assert extract_perf(None, duration_ms=100) == {}
    # too few tokens for a meaningful estimate
    assert "gen_tok_s" not in extract_perf({"usage": {"output_tokens": 2}}, duration_ms=1000)


# --------------------------------------------------------------------------- TrafficLogger

def test_log_response_writes_perf_and_ttft(tl, tmp_path):
    rid = tl.log_request("POST", "/api/chat", {}, {"model": "m"})
    with patch("prompt_interceptor.logger.time.monotonic", side_effect=[10.0, 10.25, 12.25]):
        tl.start_timer(rid)
        tl.mark_first_token(rid)
        tl.mark_first_token(rid)                          # later chunks do not move it
        tl.log_response(rid, 200, {}, {"usage": {"completion_tokens": 100}})
    perf = _entry(tmp_path, rid)["_perf"]
    assert perf["ttft_ms"] == 250
    assert perf["gen_tok_s"] == 50.0                      # 100 tokens over 2 s after the first token
    assert perf["estimated"] is True


def test_no_perf_for_errors(tl, tmp_path):
    rid = tl.log_request("POST", "/api/chat", {}, {})
    tl.start_timer(rid)
    tl.log_response(rid, 500, {}, {"error": "boom", "eval_count": 5, "eval_duration": 10})
    assert "_perf" not in _entry(tmp_path, rid)


def test_mark_first_token_needs_start(tl):
    tl.mark_first_token("unknown")
    tl.mark_first_token(None)
    assert tl._first_token == {}


def test_gpu_snapshot_recorded(tl, tmp_path):
    snap = {"gpus": [{"index": 0, "name": "RTX", "util": 98.0, "temp": 71.0, "power": 280.0,
                      "mem_used": 1, "mem_total": 2}]}
    rid = tl.log_request("POST", "/api/chat", {}, {})
    tl.start_timer(rid)
    with patch.object(gpu_telemetry, "latest_snapshot", return_value=snap):
        tl.log_response(rid, 200, {}, {"done": True})
    assert _entry(tmp_path, rid)["_gpu"] == snap


# --------------------------------------------------------------------------- SSE parsers keep usage/timings

def _sse(*events):
    return [("".join(f"data: {json.dumps(e)}\n\n" for e in events)).encode()]


def test_anthropic_sse_keeps_output_tokens_and_timings():
    parsed = _parse_sse_response(_sse(
        {"type": "message_start", "message": {"id": "x", "usage": {"input_tokens": 50, "output_tokens": 1}}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "message_delta", "usage": {"output_tokens": 42}, "timings": {"predicted_per_second": 30.0}},
    ))
    assert parsed["usage"] == {"input_tokens": 50, "output_tokens": 42}
    assert parsed["timings"] == {"predicted_per_second": 30.0}


def test_openai_sse_keeps_usage_from_any_chunk():
    parsed = _parse_openai_sse_response(_sse(
        {"choices": [{"delta": {"content": "a"}}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7},
         "timings": {"predicted_per_second": 12.5}},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ))
    assert parsed["usage"] == {"prompt_tokens": 5, "completion_tokens": 7}
    assert parsed["timings"]["predicted_per_second"] == 12.5
    assert parsed["choices"][0]["message"]["content"] == "a"
