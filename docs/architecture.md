# Architecture

## Overview

PromptInterceptor sits between an AI client (Open Code, a custom Python app, or any Ollama-compatible tool) and an Ollama server, intercepting all HTTP traffic so that requests and responses can be inspected, modified, or paused for manual review.

The server can also be [Strata](strata.md) (`config.backend = "strata"`, usually on port 8081). Strata speaks the OpenAI- and Anthropic-compatible APIs, so the same routes forward to it unchanged; only the context handling, the health probe and the OpenCode config differ (see [Backends](#backends)).

```mermaid
graph LR
    A["AI Client<br/>(Open Code / Python App / any tool)"] -- "HTTP :8080" --> B["PromptInterceptor Proxy<br/>(FastAPI + uvicorn)"]
    B -- "HTTP :11434 / :8081" --> C["Ollama Server<br/>or Strata Server"]
    C -- response --> B
    B -- response --> A
    B --> D["Dashboard UI<br/>(FastAPI :9090)<br/>Browser / Web UI"]
```

## Request Flow

```mermaid
flowchart TD
    A["1. AI Client sends request to proxy"] --> B["2. main.py receives the request"]
    B --> C["3. RuleEngine.process_request()"]
    C --> D{"mode?"}
    D -- passthrough --> E["Skip rules / forward directly"]
    D -- intercept --> F["Apply matching rules (JSONPath)"]
    F --> G["4. Interceptor.intercept() — pause request"]
    G --> H{"Dashboard decision"}
    H -- forward --> I["5. proxy.py → Ollama / Strata (httpx async)"]
    H -- edit --> I
    H -- drop --> Z["Return 204 to client"]
    E --> I
    I --> J["6. Response returned to AI Client"]
    J --> K["7. TrafficLogger records to disk (JSON)"]
```

## Modules

| Module | Responsibility |
|--------|---------------|
| `main.py` | FastAPI app, routes, uvicorn entry point |
| `proxy.py` | HTTP forwarding, streaming support, error handling |
| `rules_engine.py` | JSONPath-based rule matching and value replacement |
| `config.py` | Pydantic config model, load/save config.json; `backend` field with `is_strata()` / `backend_label()` |
| `dashboard.py` | Web UI FastAPI app (port 9090), management API. Live Prompts table (rows awaiting a response tinted light blue, GPU column with GPU / GPU+CPU / CPU offload, tok/s column with a `cold` badge and a TTFT / prompt speed / cached tokens tooltip; stat cards for the average tok/s of the last 20 responses and the GPU's temperature, load, VRAM and power with sparklines) with a split-panel message detail modal (prompt left, thinking + response right). The prompt is split into collapsible sections — System, Skills (tools named `*skill*`), Tools, Messages (one per message, tool calls included) and Options — each with a token estimate (~4 chars/token, display only; the real `prompt_tokens` is shown next to the total when available). Raw toggle shows the complete JSON log entry. |
| `launcher.py` | tkinter desktop launcher: 3-step sequential UI (Engine → Client → Dashboard), model list from Ollama `/api/tags` or Strata `/v1/models` (`_fetch_strata_models`), work-dir or Python app configuration, OpenCode provider entry (`_apply_opencode_provider`) |
| `interceptor.py` | Async pause/resume of in-flight requests |
| `logger.py` | Traffic logging to JSON files, rotation, stats; the model's context size from Ollama `/api/ps` or Strata `/v1/models` (`get_target_model_info`, `_get_strata_model_info`); per-response speed (`extract_perf` → `_perf`, TTFT from `start_timer`/`mark_first_token`) and the GPU's state (`_gpu`) |
| `gpu_telemetry.py` | GPU sampler (daemon thread, every 2 s, a minute of history) started with the dashboard: `nvidia-smi --query-gpu` with Ollama on this PC (nothing, `remote: true`, when `target` is another computer), Strata's `GET /metrics` with Strata; feeds `/api/gpu` and each log entry's `_gpu`. Never raises |
| `health.py` | Health check and status endpoints |
| `cors_middleware.py` | CORS configuration |
| `models/request_model.py` | Pydantic models for Chat/Generate requests |
| `utils/json_utils.py` | JSONPath get/set, safe JSON parsing |
| `utils/streaming_utils.py` | Async streaming utilities (NDJSON) |

## Error explanations

Some Ollama errors hide their real cause. `_explain_ollama_error` (`proxy.py`) rewrites them
before they reach the client, keeping Ollama's status code, body shape and original text:

| Ollama error | Real cause | Logged hint |
|---|---|---|
| `No user query found in messages` (500) | The conversation outgrew `num_ctx`: Ollama trimmed the oldest messages (keeping system + latest, usually a tool result), so the chat template saw no user turn | `_error_hint: "context_overflow"` → **⚠ ctx overflow** badge |

These explanations apply to Ollama only; with Strata its errors are passed through unchanged.

## Backends

| | Ollama (`backend: "ollama"`, default) | Strata (`backend: "strata"`) |
|---|---|---|
| Default target port | 11434 | 8081 (Strata's own default, 8080, is the proxy's) |
| `num_ctx` injection | When `inject_context_size` is on (Python App) | Never: the context is fixed when Strata starts (`--context`) |
| Context size for the dashboard | `GET /api/ps` | `GET /v1/models` (`context_length`) |
| Target health (`/api/target-health`) | `GET /` | `GET /health` |
| Models (`/api/models`, launcher) | `GET /api/tags` | `GET /v1/models` |
| GPU / CPU offload column | From `/api/ps` | Empty |
| OpenCode config | `ollama` provider; OpenCode 2.0+ lists the models itself | `strata` provider with the model pinned and `limit.context` / `limit.input` / `limit.output` |
| Model discovery for OpenCode (`/api/tags`, `/api/show`, `/api/version`) | Forwarded to Ollama | Answered by the proxy from `GET /v1/models` (`handle_strata_ollama_discovery` in `proxy.py`) |
| Error explanations | Yes | No |

## Proxy Modes

### `passthrough` (default)
All requests are forwarded directly to the target (Ollama or Strata). **Rules are not applied.**
Traffic is logged. No manual intervention required.

### `intercept`
Rules are applied to each request before forwarding. The dashboard shows the pending
request and allows the user to:
- **Forward** — send unchanged
- **Edit & Forward** — modify the body JSON and send
- **Drop** — reject the request (returns 204 to the client)

Timeout: 30 seconds (auto-forward if no action taken).

## Launcher

The desktop launcher (`python -m prompt_interceptor`) uses a sequential 3-step workflow — each step unlocks the next.

### Step 1 — Check the inference engine

| Field / Button | Behaviour |
|----------------|-----------|
| **Engine** | The inference engine: **Ollama** or **Strata** (saved as `config.backend`). Changing it relabels Step 1 (title, host label, Check button), clears the model list, locks Step 2 until the next check and rebuilds the AI Client list (`_refresh_client_list`): **Python App (Ollama)** is hidden with Strata. |
| **Host** | IP or hostname of the server (default: `127.0.0.1`); `host:port` for a non-default port (defaults: 11434 Ollama, 8081 Strata). |
| **API Key** *(Strata only)* | Shown only when the engine is Strata (`_refresh_api_key_row`). Saved as `config.strata_api_key`; sent as `Authorization: Bearer` by the Check (`_fetch_strata_models`, which returns `None` on 401/403) and by the proxy's own `/v1/models` lookups (`strata_auth_headers`), and written into the `strata` provider of `opencode.json` as `apiKey` (in `settings` for OpenCode 2.x, `options` for 1.x). Added to a client's request only when it comes from this PC (loopback) and carries no key (`_upstream_headers` / `_strata_key_for` in `proxy.py`); the key is never logged. |
| **Check Ollama / Check Strata** | Connects to the server, fetches its models (Ollama `/api/tags`; Strata `/v1/models`, keeping each model's `context_length`), and unlocks Step 2. If the server is not running, start it manually (`ollama serve`, or Strata's `run-<model>.bat`) and click again. A Strata port equal to the proxy port is refused. |

### Step 2 — AI Client

| Field / Button | Behaviour |
|----------------|-----------|
| **AI Client** | Detected at startup. Available options: **Only Proxy** (always), **Open Code (CLI)** (if `opencode` is in PATH; supported versions **1.17.4–2.x**; from 2.0 the Model selector is hidden because OpenCode lists Ollama's models itself, defined in `prompt_interceptor/client_versions.py`; out-of-range versions appear with an `[unsupported: vX.Y.Z]` label but remain selectable), **Python App (Ollama)** (only when the engine is Ollama: it speaks Ollama's native API). |
| **Model** | Disabled until the server is ready. Populated from Ollama `GET /api/tags` (downloaded models only) or Strata `GET /v1/models`. Always shown with Strata, even for OpenCode 2.0+. |
| **Work Dir** *(Open Code CLI)* | Working directory where the client terminal opens. |
| **App Dir** *(Python App)* | Working directory for the Python app. |
| **Command** *(Python App)* | Command to run (default: `python main.py`). |
| **Use venv** *(Python App)* | Checkbox: auto-detects `.venv` or `venv` in App Dir and uses that interpreter. |
| **Ollama Env Var** *(Python App)* | Env var the app reads for the Ollama host (e.g. `OLLAMA_HOST`). Set to `http://localhost:<proxy_port>` at launch. |
| **Context Size** *(Python App)* | Injected as `options.num_ctx` into the Python App's requests (4k–256k, default 32k). Only Proxy / Open Code keep Ollama's default. Hidden with Strata. |
| **Launch Client** | Opens a terminal with the correct command and environment. **Open Code (CLI)**: writes `~/.config/opencode/opencode.json` with the proxy URL (merged into the file; OpenCode 2.x shape `providers` / `settings` when the file uses it or OpenCode is 2.0+, else 1.x `provider` / `options`, see `_opencode_uses_v2`), launches `opencode` in a terminal (with Strata: a `strata` provider and `opencode --model strata/<id>`). **Python App**: sets the configured env var to the proxy URL and runs the command. Unlocks Step 3. |

### Step 3 — Dashboard

| Button | Behaviour |
|--------|-----------|
| **Open Dashboard** | Saves config, starts the proxy + dashboard servers in background threads, opens the dashboard in the browser. Does **not** relaunch the server (Ollama / Strata) or the client. |

## Configuration

The proxy and dashboard servers run as separate uvicorn instances in different
threads. They share state through the `config.json` file on disk — both servers
call `get_config()` on each request, which reads the file fresh each time.
This allows the dashboard to change settings (e.g., mode) that take effect
immediately on the proxy without a restart.
