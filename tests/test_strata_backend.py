"""
Tests for the Strata backend (config.backend == "strata").

Strata serves an OpenAI/Anthropic-compatible API; its context is fixed when the model starts and is
reported by GET /v1/models, so the proxy must not inject num_ctx and must read the context from there.
"""

import io
import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from prompt_interceptor.config import Config, save_config, effective_context_size, is_strata, backend_label

_STRATA_MODELS = {
    "object": "list",
    "data": [
        {"id": "qwen3.8-flash-next-q2_0", "object": "model", "owned_by": "strata",
         "context_length": 131072, "limit": {"context": 131072, "output": 16384},
         "aliases": ["qwen"], "architecture": {"output_modalities": ["text"]}},
        {"id": "qwen-image", "object": "model", "owned_by": "strata",
         "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]}},
    ],
}


def _use_config(**kw) -> Config:
    cfg = Config(**kw)
    save_config(cfg)          # conftest points CONFIG_PATH at a temp file
    return cfg


def _mock_httpx_client(monkeypatch, module, handler):
    """Make `module.httpx.Client(...)` answer through `handler` (an httpx.MockTransport handler)."""
    real = httpx.Client

    def factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(module.httpx, "Client", factory)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def test_backend_defaults_to_ollama():
    assert Config().backend == "ollama"
    assert not is_strata(Config())
    assert backend_label(Config()) == "Ollama"


def test_backend_is_normalised_and_unknown_falls_back():
    assert Config(backend="Strata").backend == "strata"
    assert Config(backend=" STRATA ").backend == "strata"
    assert Config(backend="llama.cpp").backend == "ollama"
    assert Config(backend=None).backend == "ollama"
    assert backend_label(Config(backend="strata")) == "Strata"


def test_effective_context_size_is_none_for_strata():
    cfg = Config(backend="strata", inject_context_size=True, context_size=131072)
    assert effective_context_size(cfg) is None
    cfg_ollama = Config(inject_context_size=True, context_size=131072)
    assert effective_context_size(cfg_ollama) == 131072


# ---------------------------------------------------------------------------
# proxy
# ---------------------------------------------------------------------------

def test_no_num_ctx_injected_for_strata():
    from prompt_interceptor.proxy import _inject_num_ctx
    _use_config(backend="strata", inject_context_size=True, context_size=65536)
    body = {"model": "qwen", "messages": []}
    assert _inject_num_ctx(body) == body


def test_num_ctx_still_injected_for_ollama():
    from prompt_interceptor.proxy import _inject_num_ctx
    _use_config(inject_context_size=True, context_size=65536)
    assert _inject_num_ctx({"model": "x"})["options"]["num_ctx"] == 65536


def test_cannot_connect_message_names_backend():
    from prompt_interceptor.proxy import _cannot_connect_msg
    _use_config(backend="strata", target="http://127.0.0.1:8081")
    assert _cannot_connect_msg() == "Cannot connect to Strata at http://127.0.0.1:8081"
    _use_config(target="http://localhost:11434")
    assert _cannot_connect_msg() == "Cannot connect to Ollama at http://localhost:11434"


@pytest.mark.asyncio
async def test_resolve_context_size_reads_strata_models(monkeypatch):
    import prompt_interceptor.proxy as proxy_mod
    _use_config(backend="strata", target="http://127.0.0.1:8081")
    calls = []

    def fake_info(model, target):
        calls.append((model, target))
        return {"context_size": 131072}

    monkeypatch.setattr(proxy_mod, "_get_strata_model_info", fake_info)
    monkeypatch.setattr(proxy_mod, "_get_ollama_ps_info",
                        lambda m, t: pytest.fail("/api/ps must not be queried for Strata"))
    result = await proxy_mod._resolve_context_size("qwen", "http://127.0.0.1:8081", None)
    assert result == 131072
    assert calls == [("qwen", "http://127.0.0.1:8081")]


@pytest.mark.asyncio
async def test_explain_ollama_error_skipped_for_strata():
    from prompt_interceptor.proxy import _explain_ollama_error
    _use_config(backend="strata")
    assert await _explain_ollama_error(500, {"error": "No user query found"}, "qwen") is None


# ---------------------------------------------------------------------------
# logger: /v1/models lookup
# ---------------------------------------------------------------------------

def test_get_strata_model_info_matches_id_and_alias(monkeypatch):
    import prompt_interceptor.logger as logger_mod
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json=_STRATA_MODELS)

    _mock_httpx_client(monkeypatch, logger_mod, handler)
    assert logger_mod._get_strata_model_info("qwen3.8-flash-next-q2_0", "http://x") == {"context_size": 131072}
    assert logger_mod._get_strata_model_info("qwen", "http://x") == {"context_size": 131072}
    # A name Strata does not list (clients send anything) falls back to the served text model.
    assert logger_mod._get_strata_model_info("whatever", "http://x") == {"context_size": 131072}
    assert logger_mod._get_strata_model_info(None, "http://x") == {"context_size": 131072}
    assert set(seen) == {"/v1/models"}


def test_get_strata_model_info_unreachable_or_bad(monkeypatch):
    import prompt_interceptor.logger as logger_mod
    _mock_httpx_client(monkeypatch, logger_mod, lambda r: httpx.Response(401, json={"error": "key"}))
    assert logger_mod._get_strata_model_info("qwen", "http://x") == {}

    def boom(request):
        raise httpx.ConnectError("down")

    _mock_httpx_client(monkeypatch, logger_mod, boom)
    assert logger_mod._get_strata_model_info("qwen", "http://x") == {}


def test_get_target_model_info_dispatch(monkeypatch):
    import prompt_interceptor.logger as logger_mod
    monkeypatch.setattr(logger_mod, "_get_strata_model_info", lambda m, t: {"context_size": 1})
    monkeypatch.setattr(logger_mod, "_get_ollama_ps_info", lambda m, t: {"context_size": 2})
    assert logger_mod.get_target_model_info("m", "t", strata=True) == {"context_size": 1}
    assert logger_mod.get_target_model_info("m", "t", strata=False) == {"context_size": 2}
    assert logger_mod.get_target_model_info(None, "t", strata=False) == {}


# ---------------------------------------------------------------------------
# health / dashboard models
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_health_uses_strata_endpoints(monkeypatch):
    import prompt_interceptor.health as health_mod
    _use_config(backend="strata", target="http://127.0.0.1:8081")
    seen = []
    real = httpx.AsyncClient

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=_STRATA_MODELS)
        return httpx.Response(200, json={"status": "ok"})

    def factory(*args, **kwargs):
        return real(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(health_mod.httpx, "AsyncClient", factory)
    target = await health_mod.check_target_health()
    assert target.status_code == 200
    models = json.loads((await health_mod.get_models()).body)["models"]
    assert [m["name"] for m in models] == ["qwen3.8-flash-next-q2_0", "qwen-image"]
    assert seen == ["/health", "/v1/models"]


# ---------------------------------------------------------------------------
# launcher
# ---------------------------------------------------------------------------

def _urlopen_returning(payload):
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode()
    resp.__enter__ = lambda s: s
    resp.__exit__ = lambda s, *a: False
    return lambda url, timeout=3: resp


def test_fetch_strata_models_keeps_text_models_with_context():
    from prompt_interceptor import launcher
    with patch.object(launcher.urllib.request, "urlopen", _urlopen_returning(_STRATA_MODELS)):
        assert launcher._fetch_strata_models("http://127.0.0.1:8081") == {"qwen3.8-flash-next-q2_0": 131072}


def test_fetch_strata_models_unreachable():
    from prompt_interceptor import launcher

    def fail(url, timeout=3):
        raise launcher.urllib.error.URLError("refused")

    with patch.object(launcher.urllib.request, "urlopen", fail):
        assert launcher._fetch_strata_models("http://127.0.0.1:8081") == {}


def test_strata_opencode_limits_follow_strata_harness():
    from prompt_interceptor.launcher import _strata_opencode_limits
    assert _strata_opencode_limits(131072) == {"context": 131072, "input": 126976, "output": 16384}
    assert _strata_opencode_limits(32768) == {"context": 32768, "input": 28672, "output": 4096}
    assert _strata_opencode_limits(0) == {}


def test_apply_opencode_provider_strata_keeps_ollama_entry():
    from prompt_interceptor.launcher import _apply_opencode_provider
    existing = {"provider": {"ollama": {"npm": "@ai-sdk/openai-compatible", "name": "Ollama",
                                        "options": {"baseURL": "http://localhost:8080/v1"}}}}
    out = _apply_opencode_provider(existing, "qwen3.8-flash-next-q2_0", "http://localhost:8080",
                                   backend="strata", context=131072)
    strata = out["provider"]["strata"]
    assert strata["npm"] == "@ai-sdk/openai-compatible"
    assert strata["options"]["baseURL"] == "http://localhost:8080/v1"
    model = strata["models"]["qwen3.8-flash-next-q2_0"]
    assert model["tool_call"] is True
    assert model["limit"] == {"context": 131072, "input": 126976, "output": 16384}
    assert "ollama" in out["provider"]          # the user's Ollama setup is left alone


def test_write_opencode_config_strata(tmp_path):
    from prompt_interceptor.launcher import _write_opencode_config
    _write_opencode_config("qwen", "http://localhost:8080", work_dir=str(tmp_path),
                           backend="strata", context=65536)
    data = json.loads((tmp_path / ".opencode" / "opencode.json").read_text(encoding="utf-8"))
    assert data["provider"]["strata"]["models"]["qwen"]["limit"]["context"] == 65536
    assert "ollama" not in data["provider"]


def test_client_picks_model_never_for_strata(monkeypatch):
    from prompt_interceptor import launcher
    monkeypatch.setitem(launcher._CLIENT_VERSIONS, "opencode", "2.0.29")
    assert launcher.LauncherWindow._client_picks_model("opencode") is True
    assert launcher.LauncherWindow._client_picks_model("opencode", True) is False
