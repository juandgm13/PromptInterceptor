# Configuration Reference

Configuration is stored in `prompt_interceptor/config.json`. All fields are optional — missing fields use their default values.

## Full Example

```json
{
  "debug": false,
  "debug_intercept": false,
  "proxy_port": 8080,
  "proxy_host": "0.0.0.0",
  "target": "http://localhost:11434",
  "target_port": 11434,
  "backend": "ollama",
  "mode": "passthrough",
  "timeout": 300,
  "log_dir": "logs",
  "log_size_limit": 1048576,
  "max_log_files": 10,
  "allow_origins": ["*"],
  "allow_methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
  "allow_headers": ["*"],
  "dashboard_enabled": true,
  "dashboard_port": 9090,
  "model_names": ["llama3", "mistral"],
  "context_size": 32768,
  "inject_context_size": false,
  "context_alert_enabled": true,
  "context_alert_threshold": 80,
  "default_model": "",
  "client_work_dir": "",
  "python_app_path": "",
  "python_app_command": "python main.py",
  "python_app_use_venv": false,
  "python_app_env_var": "OLLAMA_HOST",
  "rules": []
}
```

## Fields

### Server

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `proxy_port` | int | `8080` | Port the proxy listens on |
| `proxy_host` | string | `"0.0.0.0"` | Host to bind the proxy |
| `target` | string | `"http://localhost:11434"` | Ollama server URL |
| `target_port` | int | `11434` | Ollama port (informational) |
| `backend` | string | `"ollama"` | What runs at `target`: `"ollama"` or `"strata"` ([Strata](strata.md), OpenAI/Anthropic-compatible, usually `http://127.0.0.1:8081`). With `"strata"` no `num_ctx` is injected (Strata fixes the context when the model starts), the context size comes from `GET /v1/models`, the target health check uses `/health`, and the launcher writes a `strata` provider into `opencode.json`. Unknown values fall back to `"ollama"`. |
| `strata_api_key` | string | `""` | API key of a Strata server started with `--api-key` (`strata-launcher.bat -ApiKey`). Only used when `backend` is `"strata"`: by the launcher's Check, written into `opencode.json` (`apiKey` in the provider's `settings` for OpenCode 2.x, `options` for 1.x), and by the proxy's own `/v1/models` lookups. A request from this PC (loopback) without a key of its own gets it added on its way to Strata (never logged); a client on another PC must send its own key, and a client's own `Authorization` header is always forwarded unchanged. The launcher sets it from its **API Key** field (shown only with Strata). |
| `timeout` | int | `300` | Read timeout in seconds for requests forwarded to Ollama (`0` = no limit; connecting always times out after 10 s). On expiry the client gets `408 Request timeout` and the dashboard log entry is closed with that status |
| `health_timeout` | float | `5.0` | Timeout for health-check requests to Ollama |

### Mode

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `mode` | string | `"passthrough"` | `"passthrough"` (no rules) or `"intercept"` (rules applied, requests can be paused) |

### Debug

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `debug` | bool | `false` | Enable uvicorn debug/reload mode and FastAPI debug output |
| `debug_intercept` | bool | `false` | Enable detailed `INFO`-level traces for the intercept pipeline (mode checks, rule evaluation, pause/resolve events). Useful to verify that intercept mode is active and rules are being applied. |

### Context Size

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `context_size` | int | `32768` | Context window injected as `options.num_ctx` into every `/api/chat`, `/api/generate` and `/v1/chat/completions` request when `inject_context_size` is `true`. **It overrides the `num_ctx` sent by the client.** Set to `0` to leave requests untouched. Ignored when `backend` is `"strata"`. |
| `inject_context_size` | bool | `false` | Enables the `context_size` override. The launcher sets it to `true` only when launching **Python App (Ollama)**; with **Only Proxy**, **Open Code** or the headless proxy it is `false`, so requests use the context Ollama is configured with. |

Available options: `4096`, `8192`, `16384`, `32768`, `65536`, `131072`, `262144` (4k–256k).

When the override changes the client's value, the log entry records it in `_num_ctx_override` and the
dashboard shows a `⚠ ctx` badge. A larger context needs more VRAM for the KV cache. Vision models (e.g.
`qwen2.5vl:7b`) also load an image encoder, so a large `context_size` can make Ollama crash while loading
the model (`llama-server process has terminated … CUDA error`). For vision models start with `8192`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `context_alert_enabled` | bool | `true` | Show a dashboard alert when context usage crosses the threshold |
| `context_alert_threshold` | int | `80` | Context usage percentage (0-100) that triggers the alert |

### Logging

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `log_dir` | string | `"logs"` | Directory for log files |
| `log_size_limit` | int | `1048576` | Max log file size in bytes (1 MB) |
| `max_log_files` | int | `10` | Max number of log files to keep before rotating |

### CORS

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `allow_origins` | list | `["*"]` | Allowed CORS origins |
| `allow_methods` | list | `["GET","POST","PUT","DELETE","OPTIONS"]` | Allowed HTTP methods |
| `allow_headers` | list | `["*"]` | Allowed request headers |

### Dashboard

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `dashboard_enabled` | bool | `true` | Enable the web dashboard |
| `dashboard_port` | int | `9090` | Dashboard port |
| `dashboard_hidden_paths` | list[str] | `["/api/tags", "/api/show", "/api/version"]` | Paths hidden from the dashboard's Live Prompts table unless "Show model discovery" is ticked (OpenCode 2.0+ polls them constantly). They are still proxied and logged |

### Models

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `model_names` | list | `["llama3","mistral"]` | Fallback model list used in the launcher when Ollama is not reachable |
| `default_model` | string | `""` | Model pre-selected in the launcher. Saved automatically when you open the dashboard. |

### Launcher — Python App

These fields are saved by the desktop launcher when you configure a Python App client. You can also set them directly in `config.json`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `client_work_dir` | string | `""` | Working directory for the Open Code client terminal |
| `python_app_path` | string | `""` | Working directory for the Python app |
| `python_app_command` | string | `"python main.py"` | Command used to launch the Python app |
| `python_app_use_venv` | bool | `false` | If true, auto-detects `.venv` or `venv` in `python_app_path` and uses that interpreter |
| `python_app_env_var` | string | `"OLLAMA_HOST"` | Env var name the app uses for the Ollama host URL |

### Windows

Bash wrapping is applied automatically when the proxy runs on Windows — no configuration needed. Every `Bash` tool call emitted by the LLM is rewritten as `bash -c "<command>"` before forwarding to the client. Requires Git Bash ([https://gitforwindows.org/](https://gitforwindows.org/)) or WSL. A warning popup appears at startup if `bash` is not found in `PATH`.

### Rules

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `rules` | list | `[]` | List of modifier rules. See [rules.md](rules.md) |
