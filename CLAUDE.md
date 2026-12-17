# PromptInterceptor - Ollama Traffic Interceptor for AI Clients

This is a FastAPI-based proxy that intercepts traffic between AI applications and Ollama, enabling model switching, temperature tuning, and real-time prompt inspection.

## Architecture

```
AI Client (Claude Code / Open Code)
    ↓ (proxy_port: 8080)
PromptInterceptor [FastAPI]
    ↓ (redirects/forwards)
Ollama (target: 11434) or Strata (backend "strata", target: 8081)
```

## Core Modules

### `prompt_interceptor/launcher.py`
- tkinter desktop launcher
- Engine (Ollama / Strata) / client / context-size selection (model selector hidden for OpenCode 2.0+ with Ollama, which lists its models itself; Python App hidden with Strata)
- Starts Ollama with OLLAMA_NUM_CTX env var
- Launches AI client terminal
- Starts proxy + opens dashboard in browser

### `prompt_interceptor/__main__.py`
- Entry point for `python -m prompt_interceptor`
- Calls `launcher.launch()`

### `prompt_interceptor/main.py`
- Main entry point
- Creates FastAPI app
- Registers routes
- Starts proxy & dashboard servers

### `prompt_interceptor/proxy.py`
- Core proxy logic
- Request handling (chat, generate)
- Streaming support
- Response handling

### `prompt_interceptor/rules_engine.py`
- Rule management (add, enable, disable, delete)
- Request/response transformation
- Model switching logic
- Temperature tuning

### `prompt_interceptor/config.py`
- Configuration management
- Loads config.json
- Provides config getter/setter
- Fields include: proxy_port, target, backend (`ollama` | `strata`), strata_api_key, mode, context_size, inject_context_size, rules, dashboard_*

### `prompt_interceptor/health.py`
- Health check endpoints
- Target health checks
- Status API

### `prompt_interceptor/cors_middleware.py`
- CORS configuration
- Origin/headers/metrics

### `prompt_interceptor/dashboard.py`
- Web dashboard UI (port 9090)
- Modifier management (create/enable/disable/delete)
- Mode switching (passthrough/intercept)
- Live prompt viewer (image badge + thumbnails/lightbox for vision requests)
- Modal shows the prompt sent to Ollama as collapsible sections (System / Skills / Tools / Messages / Options) with a display-only token estimate (~4 chars/token)
- Rows still waiting for a response are tinted light blue; GPU column shows GPU / GPU+CPU / CPU offload (as in the modal)
- tok/s column (answer speed; `~` = estimated from the duration, `❄ cold` = model loaded for that request; tooltip with TTFT, prompt tok/s, cached tokens); the modal's Performance row adds the GPU's state when the response finished
- Stat cards: Avg tok/s (last 20 responses, sparkline) and GPU (temperature, load, VRAM, power, load sparkline of the last minute; hidden when no GPU can be read)
- Intercept queue (forward/edit/drop)
- Statistics display

### `prompt_interceptor/gpu_telemetry.py`
- GPU sampler started with the dashboard (every 2 s, one minute of history)
- Ollama: `nvidia-smi --query-gpu`; Strata: the server's `GET /metrics` (`hardware`)
- Ollama on another computer (`target` not this PC): nothing is read (nvidia-smi would show this PC's GPU); `/api/gpu` returns `remote: true` and the GPU card says "Remote GPU: no telemetry"
- Feeds `/api/gpu` and each log entry's `_gpu`

### `prompt_interceptor/logger.py`
- Request/response logging
- Per-response speed `_perf` (`extract_perf`: tok/s, prompt tok/s, TTFT, model load, cached tokens) and GPU snapshot `_gpu`
- Log file management
- Statistics collection

## Key Files

- `prompt_interceptor/config.json` - Configuration
- `prompt_interceptor/main.py` - Proxy entry point
- `prompt_interceptor/launcher.py` - Desktop launcher
- `prompt_interceptor/requirements.txt` - Dependencies
- `pyproject.toml` - Project metadata
- `docs/` - Technical documentation

## Running

```bash
pip install -r prompt_interceptor/requirements.txt

# Desktop launcher (recommended)
python -m prompt_interceptor

# Proxy server only (headless)
python prompt_interceptor/main.py   # or: python -m prompt_interceptor.main
```

## Configuration

Edit `prompt_interceptor/config.json`:
- `proxy_port`: Port for proxy server (default: 8080)
- `target`: Ollama target URL (default: http://localhost:11434)
- `backend`: `"ollama"` (default) or `"strata"` (Strata on `http://127.0.0.1:8081`: no num_ctx injection, context read from `/v1/models`, OpenCode gets a `strata` provider; see `docs/strata.md`)
- `strata_api_key`: Key of a Strata server started with `--api-key` (launcher "API Key" field, shown only with Strata); used for the launcher check, `opencode.json`, the proxy's own lookups, and added to requests from this PC (loopback) that carry no key (never logged; remote clients must send their own)
- `mode`: `"passthrough"` or `"intercept"`
- `context_size`: Context window injected as `options.num_ctx` into requests (overrides the client value; 0 = off)
- `inject_context_size`: Enables the `context_size` override; the launcher sets it only for Python App (Only Proxy / Open Code / headless keep Ollama's default)
- `rules`: List of matching/replacement modifiers
- `dashboard_enabled`: Enable web dashboard
- `dashboard_port`: Dashboard port (default: 9090)
- `dashboard_hidden_paths`: Paths hidden from Live Prompts unless "Show model discovery" is ticked (default: `/api/tags`, `/api/show`, `/api/version`)

## API Endpoints

### Proxy (port 8080)
- `/api/chat` - Chat completion
- `/api/generate` - Text generation
- `/api/chat/stream` - Stream chat
- `/api/generate/stream` - Stream generate
- `/v1/messages` - Anthropic-compatible messages
- `/v1/chat/completions` - OpenAI-compatible chat completions
- `/api/tags`, `/api/show`, `/api/version` - Ollama model discovery (OpenCode 2.x); forwarded with Ollama, answered from Strata's `/v1/models` with Strata
- `/health` - Health check
- `/status` - Get status
- `/dashboard` - Redirect to dashboard

### Dashboard (port 9090)
- `/` - Web UI
- `/api/status` - Full status JSON
- `/api/health` - Proxy health
- `/api/target-health` - Target health (Ollama `GET /`, Strata `GET /health`)
- `/api/mode` - Change proxy mode (POST)
- `/api/rules` - List/create modifiers
- `/api/rules/{index}` - Delete modifier (DELETE)
- `/api/enable-rule/{index}` - Enable modifier
- `/api/disable-rule/{index}` - Disable modifier
- `/api/logs` - Recent traffic logs (base64 images replaced by placeholders; model discovery hidden unless `include_discovery=true`)
- `/api/logs/{id}` - One full log entry (images included)
- `/api/gpu` - GPU readings with a minute of history (nvidia-smi with Ollama, Strata `/metrics` with Strata)
- `/api/logs/{id}/images` - Images sent in a request (data URIs / URLs)
- `/api/raw-logs` - All logs (no limit)
- `/api/reset` - Clear logs and reset session (POST)
- `/api/intercept/pending` - Pending intercepts
- `/api/intercept/{id}/forward|edit|drop` - Resolve intercept

## Modifier Example

```json
{
  "match": {"path": "/api/chat", "jsonpath": "$.model", "value": ["llama3"]},
  "replace": {"jsonpath": "$.model", "value": "deepseek-coder"}
}
```

## Versioning

The version lives only in `prompt_interceptor/_version.py` (`__version__`; `pyproject.toml` reads it from there). Every change to the tool itself (code in `prompt_interceptor/`, its `config.example.json` or `requirements.txt`) bumps the patch number in the same commit. Changes that only touch `docs/`, `tools/`, `tests/` or `CLAUDE.md` do not bump it.

## Documentation

- `docs/architecture.md` - System architecture and request flow
- `docs/api.md` - Full API reference with examples
- `docs/configuration.md` - All configuration fields
- `docs/rules.md` - Modifier/rule creation guide
- `docs/strata.md` - Using Strata (from source, Windows, also offline) as the backend
- `tools/strata/strata-check.bat` - Windows check: requirements, suggested Strata model for the detected RAM/GPU, START-HERE.bat command
- `tools/strata/strata-launcher.bat` - Starts an installed Strata model again (local or LAN with `--host 0.0.0.0`), creating the firewall rule
- `tools/strata/strata-pack-python.bat` - Offline install (recommended): bundles the Python Strata uses into `terminal\python` (START-HERE.bat's bundled runtime), so the offline PC needs no Python
- `tools/strata/strata-fix-venv.bat` - Offline install: points a copied Strata `terminal\.venv` (`pyvenv.cfg`) at this PC's Python 3.12 (another Windows user name)
