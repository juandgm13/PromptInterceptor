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


# ---------------------------------------------------------------------------
# launcher UI: engine-neutral texts and clients per engine
# ---------------------------------------------------------------------------

_CLIENTS = [("Only Proxy", "__only_proxy__"), ("Open Code (CLI)", "opencode"),
            ("Python App (Ollama)", "__python_app__")]


def _headless_win(cfg):
    from tests.test_launcher import _make_headless_win
    return _make_headless_win(cfg, clients=list(_CLIENTS))


def test_visible_clients_hide_python_app_only_with_strata(tmp_path):
    win, _ = _headless_win(Config(log_dir=str(tmp_path / "logs")))
    assert [c for _, c in win._visible_clients()] == ["__only_proxy__", "opencode", "__python_app__"]
    win.backend_var.set("Strata")
    assert [c for _, c in win._visible_clients()] == ["__only_proxy__", "opencode"]


def test_switching_to_strata_drops_a_selected_python_app(tmp_path):
    win, _ = _headless_win(Config(log_dir=str(tmp_path / "logs")))
    win.client_var.set("Python App (Ollama)")
    win.backend_var.set("Strata")
    win._on_backend_change()
    assert win.client_var.get() == "Only Proxy"
    win.backend_var.set("Ollama")
    win._on_backend_change()
    assert "Python App (Ollama)" in [n for n, _ in win._visible_clients()]


def test_saved_strata_backend_starts_without_python_app(tmp_path):
    cfg = Config(log_dir=str(tmp_path / "logs"), backend="strata")
    win, _ = _headless_win(cfg)
    assert win.backend_var.get() == "Strata"
    assert "__python_app__" not in [c for _, c in win._visible_clients()]


def test_python_app_refused_with_strata(tmp_path, monkeypatch):
    cfg = Config(log_dir=str(tmp_path / "logs"), backend="strata")
    win, _ = _headless_win(cfg)
    monkeypatch.setattr(win, "_persist_ui_config", lambda: cfg)
    win.client_var.set("Python App (Ollama)")
    with patch("prompt_interceptor.launcher.subprocess.Popen") as popen, \
         patch("prompt_interceptor.launcher.threading.Thread") as thread:
        win._on_launch_client()
    popen.assert_not_called()
    thread.assert_not_called()
    assert "Python App needs Ollama" in win.status_var.get()


def test_launcher_generic_texts_do_not_name_ollama():
    import inspect
    from prompt_interceptor import launcher
    src = inspect.getsource(launcher.LauncherWindow._build_ui)
    assert '"Inference Engine Traffic Interceptor for AI Clients"' in src
    assert 'text="Engine:"' in src
    assert "Ollama Traffic Interceptor" not in src


# ---------------------------------------------------------------------------
# Strata API key
# ---------------------------------------------------------------------------

def test_strata_auth_headers_only_for_strata_with_key():
    from prompt_interceptor.config import strata_auth_headers
    assert strata_auth_headers(Config(backend="strata", strata_api_key=" secret ")) == {"Authorization": "Bearer secret"}
    assert strata_auth_headers(Config(backend="strata")) == {}
    assert strata_auth_headers(Config(backend="ollama", strata_api_key="secret")) == {}


def test_get_strata_model_info_sends_configured_key(monkeypatch):
    import prompt_interceptor.logger as logger_mod
    _use_config(backend="strata", strata_api_key="secret")
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        if request.headers.get("authorization") != "Bearer secret":
            return httpx.Response(401, json={"error": "key"})
        return httpx.Response(200, json=_STRATA_MODELS)

    _mock_httpx_client(monkeypatch, logger_mod, handler)
    assert logger_mod._get_strata_model_info("qwen", "http://x") == {"context_size": 131072}
    assert seen == ["Bearer secret"]


def test_fetch_strata_models_sends_key_and_reports_refusal():
    from prompt_interceptor import launcher
    seen = []

    def opener(request, timeout=3):
        seen.append(request.get_header("Authorization"))
        if request.get_header("Authorization") != "Bearer secret":
            raise launcher.urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)
        return _urlopen_returning(_STRATA_MODELS)(request, timeout)

    with patch.object(launcher.urllib.request, "urlopen", opener):
        assert launcher._fetch_strata_models("http://127.0.0.1:8081") is None
        assert launcher._fetch_strata_models("http://127.0.0.1:8081", "secret") == {"qwen3.8-flash-next-q2_0": 131072}
    assert seen == [None, "Bearer secret"]


def test_apply_opencode_provider_writes_and_clears_api_key():
    from prompt_interceptor.launcher import _apply_opencode_provider
    cfg = _apply_opencode_provider({}, "qwen", "http://localhost:8080", backend="strata", context=0, api_key="secret")
    assert cfg["provider"]["strata"]["options"]["apiKey"] == "secret"
    cfg = _apply_opencode_provider(cfg, "qwen", "http://localhost:8080", backend="strata", context=0, api_key="")
    assert "apiKey" not in cfg["provider"]["strata"]["options"]
    ollama = _apply_opencode_provider({}, "llama3", "http://localhost:8080", backend="ollama")
    assert "apiKey" not in ollama["provider"]["ollama"]["options"]


def test_api_key_row_only_with_strata(tmp_path):
    win, _ = _headless_win(Config(log_dir=str(tmp_path / "logs")))
    win._row_api_key = MagicMock()
    win._row_check = MagicMock()
    win._refresh_api_key_row()
    win._row_api_key.pack_forget.assert_called_once()
    win._row_api_key.pack.assert_not_called()
    win.backend_var.set("Strata")
    win._on_backend_change()
    win._row_api_key.pack.assert_called_once()
    assert win._row_api_key.pack.call_args.kwargs.get("before") is win._row_check


def test_api_key_ignored_with_ollama(tmp_path):
    win, _ = _headless_win(Config(log_dir=str(tmp_path / "logs")))
    win.api_key_var.set("secret")
    assert win._api_key() == ""
    win.backend_var.set("Strata")
    assert win._api_key() == "secret"


def test_check_strata_reports_missing_key(tmp_path):
    from prompt_interceptor import launcher
    win, mock_root = _headless_win(Config(log_dir=str(tmp_path / "logs"), backend="strata"))
    mock_root.after.side_effect = lambda delay, fn, *args: fn(*args)
    win.status_var = MagicMock()
    win._launch_ollama_btn = MagicMock()
    win.ollama_host_var.set("127.0.0.1")
    with patch.object(launcher, "_fetch_strata_models", return_value=None):
        win._check_or_launch_ollama()
    assert "needs an API key" in win.status_var.set.call_args.args[0]


def test_persist_saves_key_only_with_strata(tmp_path, monkeypatch):
    from prompt_interceptor import launcher
    cfg = Config(log_dir=str(tmp_path / "logs"))
    win, _ = _headless_win(cfg)
    monkeypatch.setattr(launcher, "get_config", lambda: cfg)
    monkeypatch.setattr(launcher, "save_config", lambda c: None)
    win.api_key_var.set("secret")
    assert win._persist_ui_config().strata_api_key == ""
    win.backend_var.set("Strata")
    assert win._persist_ui_config().strata_api_key == "secret"


# ---------------------------------------------------------------------------
# OpenCode 2.x config shape (providers / settings)
# ---------------------------------------------------------------------------

_USER_V2 = {
    "providers": {
        "ollama": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Ollama",
            "settings": {"baseURL": "http://localhost:8080/v1", "timeout": False,
                         "headerTimeout": False, "chunkTimeout": False},
            "models": {"qwen3.8-27b_XS": {"name": "qwen3.8-27b_XS_128k", "limit": {"context": 131000}}},
        }
    }
}


def test_v2_file_gets_strata_in_providers_with_settings(tmp_path):
    import copy
    from prompt_interceptor.launcher import _write_opencode_config
    (tmp_path / ".opencode").mkdir()
    (tmp_path / ".opencode" / "opencode.json").write_text(json.dumps(_USER_V2), encoding="utf-8")
    _write_opencode_config("q2_0", "http://localhost:8080", work_dir=str(tmp_path),
                           backend="strata", context=131072, api_key="secret")
    data = json.loads((tmp_path / ".opencode" / "opencode.json").read_text(encoding="utf-8"))
    assert "provider" not in data
    assert data["providers"]["ollama"] == copy.deepcopy(_USER_V2["providers"]["ollama"])
    strata = data["providers"]["strata"]
    assert strata["npm"] == "@ai-sdk/openai-compatible"
    assert strata["settings"] == {"baseURL": "http://localhost:8080/v1", "timeout": False,
                                  "headerTimeout": False, "chunkTimeout": False, "apiKey": "secret"}
    assert "options" not in strata
    assert strata["models"]["q2_0"]["limit"] == {"context": 131072, "input": 126976, "output": 16384}


def test_v2_by_version_when_file_is_empty(monkeypatch):
    from prompt_interceptor.launcher import _apply_opencode_provider
    out = _apply_opencode_provider({}, "q2_0", "http://localhost:8080", backend="strata", context=0, version="2.0.29")
    assert out["providers"]["strata"]["settings"]["baseURL"] == "http://localhost:8080/v1"
    assert "provider" not in out


def test_v1_shape_for_old_or_unknown_version():
    from prompt_interceptor.launcher import _apply_opencode_provider
    for version in ("1.17.4", None):
        out = _apply_opencode_provider({}, "q2_0", "http://localhost:8080", backend="strata", version=version)
        assert out["provider"]["strata"]["options"]["baseURL"] == "http://localhost:8080/v1"
        assert "providers" not in out


def test_existing_v1_file_stays_v1_even_with_v2_version():
    from prompt_interceptor.launcher import _apply_opencode_provider
    existing = {"provider": {"ollama": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": "x"}}}}
    out = _apply_opencode_provider(existing, "q2_0", "http://localhost:8080", backend="strata", version="2.1.0")
    assert "providers" not in out and "strata" in out["provider"]


def test_v2_api_key_removed_from_settings_when_cleared():
    import copy
    from prompt_interceptor.launcher import _apply_opencode_provider
    cfg = _apply_opencode_provider(copy.deepcopy(_USER_V2), "q2_0", "http://localhost:8080", backend="strata", api_key="k")
    assert cfg["providers"]["strata"]["settings"]["apiKey"] == "k"
    cfg = _apply_opencode_provider(cfg, "q2_0", "http://localhost:8080", backend="strata", api_key="")
    assert "apiKey" not in cfg["providers"]["strata"]["settings"]


def test_package_key_follows_siblings_and_user_names_are_kept():
    from prompt_interceptor.launcher import _apply_opencode_provider
    existing = {"providers": {
        "other": {"package": "@opencode/ai/providers/openai-compatible", "settings": {}},
        "ollama": {"package": "@opencode/ai/providers/openai-compatible", "settings": {"baseURL": "old"},
                   "models": {"llama3": {"name": "My Llama"}}}}}
    out = _apply_opencode_provider(existing, "q2_0", "http://localhost:8080", backend="strata")
    assert out["providers"]["strata"]["package"] == "@opencode/ai/providers/openai-compatible"
    assert "npm" not in out["providers"]["strata"]
    out = _apply_opencode_provider(out, "llama3", "http://localhost:8080", backend="ollama")
    assert out["providers"]["ollama"]["models"]["llama3"]["name"] == "My Llama"
    assert out["providers"]["ollama"]["settings"]["baseURL"] == "http://localhost:8080/v1"


# ---------------------------------------------------------------------------
# Ollama model discovery (/api/tags, /api/show, /api/version) emulated for Strata
# ---------------------------------------------------------------------------

def _strata_proxy_client(monkeypatch, tmp_path, handler, client_host="127.0.0.1", **cfg_kw):
    """An ASGI client for the proxy app with backend=strata; Strata's answers come from `handler`."""
    import prompt_interceptor.main as main_mod
    import prompt_interceptor.proxy as proxy_mod
    import prompt_interceptor.rules_engine as re_mod
    import prompt_interceptor.logger as logger_mod
    import prompt_interceptor.health as health_mod
    import prompt_interceptor.cors_middleware as cors_mod
    cfg = Config(backend=cfg_kw.pop("backend", "strata"), target="http://strata:8081",
                 log_dir=str(tmp_path / "logs"), **cfg_kw)
    for mod in (main_mod, proxy_mod, re_mod, logger_mod, cors_mod, health_mod):
        monkeypatch.setattr(mod, "get_config", lambda: cfg)
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(proxy_mod.httpx, "AsyncClient", factory)
    app = main_mod.create_app()
    return real(transport=httpx.ASGITransport(app=app, client=(client_host, 50000)), base_url="http://proxy")


def _models_handler(seen=None, key=None):
    def handler(request):
        if seen is not None:
            seen.append((request.url.path, request.headers.get("authorization")))
        if key and request.headers.get("authorization") != f"Bearer {key}":
            return httpx.Response(401, json={"error": {"message": "missing or wrong API key"}})
        if request.url.path == "/v1/models":
            data = json.loads(json.dumps(_STRATA_MODELS))
            data["data"][0]["architecture"]["input_modalities"] = ["text", "image"]
            data["data"][0]["created"] = 1795000000
            return httpx.Response(200, json=data)
        return httpx.Response(404, json={"error": "not found"})
    return handler


@pytest.mark.asyncio
async def test_api_tags_lists_strata_text_models(monkeypatch, tmp_path):
    seen = []
    async with _strata_proxy_client(monkeypatch, tmp_path, _models_handler(seen)) as client:
        r = await client.get("/api/tags")
    assert r.status_code == 200
    models = r.json()["models"]
    assert [m["name"] for m in models] == ["qwen3.8-flash-next-q2_0"]
    assert models[0]["model"] == "qwen3.8-flash-next-q2_0"
    assert models[0]["details"]["family"] == "strata"
    assert models[0]["modified_at"].startswith("2026-")
    assert seen == [("/v1/models", None)]


@pytest.mark.asyncio
async def test_api_show_reports_context_and_capabilities(monkeypatch, tmp_path):
    async with _strata_proxy_client(monkeypatch, tmp_path, _models_handler()) as client:
        r = await client.post("/api/show", json={"model": "qwen3.8-flash-next-q2_0"})
        by_alias = await client.post("/api/show", json={"name": "qwen:latest"})
        missing = await client.post("/api/show", json={"model": "nope"})
    assert r.status_code == 200
    body = r.json()
    assert body["model_info"]["strata.context_length"] == 131072
    assert body["model_info"]["general.architecture"] == "strata"
    assert body["capabilities"] == ["completion", "tools", "vision"]
    assert by_alias.status_code == 200
    assert by_alias.json()["model_info"]["strata.context_length"] == 131072
    assert missing.status_code == 404
    assert "nope" in missing.json()["error"]


@pytest.mark.asyncio
async def test_api_version_with_strata(monkeypatch, tmp_path):
    async with _strata_proxy_client(monkeypatch, tmp_path, _models_handler()) as client:
        r = await client.get("/api/version")
    assert r.status_code == 200 and r.json()["version"].endswith("strata")


@pytest.mark.asyncio
async def test_discovery_uses_client_key_then_configured_key(monkeypatch, tmp_path):
    seen = []
    async with _strata_proxy_client(monkeypatch, tmp_path, _models_handler(seen, key="secret"),
                                    strata_api_key="secret") as client:
        ok = await client.get("/api/tags")
        wrong = await client.get("/api/tags", headers={"Authorization": "Bearer other"})
    assert ok.status_code == 200
    assert wrong.status_code == 401
    assert [h for _, h in seen] == ["Bearer secret", "Bearer other"]


@pytest.mark.asyncio
async def test_discovery_strata_down_gives_502(monkeypatch, tmp_path):
    def down(request):
        raise httpx.ConnectError("refused")
    async with _strata_proxy_client(monkeypatch, tmp_path, down) as client:
        r = await client.get("/api/tags")
    assert r.status_code == 502
    assert "Strata" in r.json()["error"]


@pytest.mark.asyncio
async def test_discovery_passes_through_with_ollama(monkeypatch, tmp_path):
    import prompt_interceptor.proxy as proxy_mod
    called = []

    async def fake_passthrough(request, logger=None):
        called.append(request.url.path)
        from fastapi.responses import JSONResponse
        return JSONResponse({"models": [{"name": "llama3"}]})

    monkeypatch.setattr(proxy_mod, "handle_passthrough", fake_passthrough)
    async with _strata_proxy_client(monkeypatch, tmp_path, _models_handler(), backend="ollama") as client:
        r = await client.get("/api/tags")
    assert r.json() == {"models": [{"name": "llama3"}]}
    assert called == ["/api/tags"]


# ---------------------------------------------------------------------------
# Strata API key added by the proxy for clients on this PC
# ---------------------------------------------------------------------------

def _keyed_proxy(monkeypatch, tmp_path, handler, client_host="127.0.0.1", **cfg_kw):
    return _strata_proxy_client(monkeypatch, tmp_path, handler, client_host=client_host, **cfg_kw)


def _chat_handler(seen, key="secret"):
    def handler(request):
        seen.append(request.headers.get("authorization"))
        if request.headers.get("authorization") != f"Bearer {key}":
            return httpx.Response(401, json={"error": {"message": "missing or wrong API key"}})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=_STRATA_MODELS)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"},
                                                      "finish_reason": "stop", "index": 0}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 1}})
    return handler


_CHAT = {"model": "qwen3.8-27b_XS", "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "::ffff:127.0.0.1"])
async def test_local_client_without_key_gets_strata_key(monkeypatch, tmp_path, host):
    seen = []
    async with _keyed_proxy(monkeypatch, tmp_path, _chat_handler(seen), client_host=host,
                            strata_api_key="secret", mode="passthrough") as client:
        r = await client.post("/v1/chat/completions", json=_CHAT)
    assert r.status_code == 200
    assert seen == ["Bearer secret"]


@pytest.mark.asyncio
async def test_local_client_own_key_is_kept(monkeypatch, tmp_path):
    seen = []
    async with _keyed_proxy(monkeypatch, tmp_path, _chat_handler(seen), strata_api_key="secret",
                            mode="passthrough") as client:
        r = await client.post("/v1/chat/completions", json=_CHAT, headers={"Authorization": "Bearer mine"})
    assert r.status_code == 401
    assert seen == ["Bearer mine"]


@pytest.mark.asyncio
async def test_remote_client_without_key_is_refused(monkeypatch, tmp_path):
    seen = []
    async with _keyed_proxy(monkeypatch, tmp_path, _chat_handler(seen), client_host="192.168.1.50",
                            strata_api_key="secret", mode="passthrough") as client:
        r = await client.post("/v1/chat/completions", json=_CHAT)
        tags = await client.get("/api/tags")
    assert r.status_code == 401
    assert tags.status_code == 401
    assert seen == [None, None]


@pytest.mark.asyncio
async def test_no_key_added_with_ollama_or_empty_key(monkeypatch, tmp_path):
    seen = []
    async with _keyed_proxy(monkeypatch, tmp_path, _chat_handler(seen), backend="ollama",
                            strata_api_key="secret", mode="passthrough") as client:
        await client.post("/v1/chat/completions", json=_CHAT)
    async with _keyed_proxy(monkeypatch, tmp_path, _chat_handler(seen), strata_api_key="",
                            mode="passthrough") as client:
        await client.post("/v1/chat/completions", json=_CHAT)
    assert seen == [None, None]


@pytest.mark.asyncio
async def test_injected_key_is_not_logged(monkeypatch, tmp_path):
    seen = []
    async with _keyed_proxy(monkeypatch, tmp_path, _chat_handler(seen), strata_api_key="topsecret-key",
                            mode="passthrough") as client:
        await client.post("/v1/chat/completions", json=_CHAT)
    stored = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "logs").rglob("*.json"))
    assert stored and "topsecret-key" not in stored


@pytest.mark.asyncio
async def test_discovery_prints_console_line(monkeypatch, tmp_path, capsys):
    async with _strata_proxy_client(monkeypatch, tmp_path, _models_handler()) as client:
        await client.get("/api/tags")
        await client.post("/api/show", json={"model": "nope"})
    out = capsys.readouterr().out
    assert "[PromptInterceptor] STRATA GET /api/tags -> 200 (1 model(s))" in out
    assert "STRATA POST /api/show -> 404" in out


def test_is_local_client_variants():
    from types import SimpleNamespace
    from prompt_interceptor.proxy import _is_local_client
    req = lambda host: SimpleNamespace(client=SimpleNamespace(host=host) if host else None)
    assert _is_local_client(req("127.0.0.1")) and _is_local_client(req("::1"))
    assert _is_local_client(req("::ffff:127.0.0.1")) and _is_local_client(req("localhost"))
    assert not _is_local_client(req("192.168.1.50")) and not _is_local_client(req(None))
    assert not _is_local_client(req("testclient"))
