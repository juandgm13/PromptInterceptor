<p align="center">
  <img src="res/PromptInterceptor_Logo.png" alt="PromptInterceptor" width="420">
</p>

<p align="center">Traffic interceptor for AI clients and local LLM servers (Ollama, Strata)</p>

[Architecture](docs/architecture.md) · [API Reference](docs/api.md) · [Configuration](docs/configuration.md) · [Modifiers / Rules](docs/rules.md) · [Strata](docs/strata.md)

## Why use it

Local LLMs don't always behave perfectly. A model may ignore tool definitions, emit `tool_calls` in the wrong format, skip chain-of-thought entirely, or hallucinate the wrong model name. Your AI client expects clean, well-formed messages — and Ollama just passes whatever the model produces.

PromptInterceptor sits between your client and Ollama and can rewrite any field of any request or response in real time. Fix a malformed `tool_calls` array, inject a `thinking` block, force a specific model, cap the temperature — all without touching the client or restarting Ollama. The client and the model never know the proxy is there.

It works the same in front of [Ollama](https://ollama.com) or [Strata](https://github.com/Niko1221/Strata), which runs large mixture-of-experts models with their experts in system RAM ([guide](docs/strata.md)).

## Features

- **Tool call repair** — use modifier rules to fix or inject `tool_calls` fields when the model doesn't emit them correctly
- **Thinking / chain-of-thought injection** — add or rewrite `thinking` blocks in responses before they reach the client
- **Model switching** — silently reroute requests from one model to another using JSONPath rules
- **Temperature tuning** — override temperature or any other option on every request
- **Live prompt viewer** — see every request and response as it flows through the proxy
- **Intercept mode** — pause any request, edit the JSON body by hand, then forward or drop it
- **Modifier management** — create, enable, disable and delete rules from the dashboard without restarting
- **Windows bash mode** — automatically detects Windows and wraps LLM-generated Bash commands as `bash -c "..."`, so they run via Git Bash or WSL without any configuration
- **Only Proxy mode** — launch just the proxy and point any client at it manually
- **Open Code support** — auto-configures `~/.config/opencode/opencode.json` to point at the proxy
- **Strata backend** — pick the inference engine, **Ollama** or **Strata**, in the launcher. With Strata the context size is read from its `/v1/models`, no `num_ctx` is injected, and OpenCode gets a `strata` provider with the model's context limits. `tools\strata\strata-check.bat` checks a Windows PC, suggests a Strata model for its RAM and GPU and prints the setup command ([docs/strata.md](docs/strata.md))
- **Python app support** — connect any Python app that uses Ollama by setting its host env var
- **Full traffic logging** — all requests and responses saved as JSON files with rotation
- **Desktop launcher** — guided tkinter window (Check engine → Client → Dashboard)
- **Streaming support** — transparent proxying of NDJSON streaming responses

## Installation

```bash
git clone https://github.com/juandgm13/PromptInterceptor.git
cd PromptInterceptor
pip install -r prompt_interceptor/requirements.txt
```

Requirements: Python 3.9+, and Ollama **or** [Strata](docs/strata.md) installed and running.

## Usage

### Launch the desktop window

```bash
python -m prompt_interceptor
```

The launcher guides you through three steps. Each step unlocks the next.

---

### Step 1 — Check the inference engine

| Field / Button | Description |
|---|---|
| **Engine** | The inference engine: **Ollama** _(default)_ or **Strata**. The default port follows it: 11434 for Ollama, 8081 for Strata. The Step 1 title, the host label and the Check button name the selected engine. |
| **Host** | IP or hostname of the server (default: `127.0.0.1`), or `host:port` for another port. |
| **API Key** _(Strata only)_ | Optional. The key of a Strata server started with `--api-key`. Used by **Check Strata** and written into OpenCode's config. Hidden with Ollama, which has no API key. |
| **Check Ollama / Check Strata** | Connects to the server, fetches its models (Ollama: `/api/tags`; Strata: `/v1/models`, with each model's context size), and unlocks Step 2. The server must already be running (`ollama serve`, or Strata's `run-<model>.bat`). With Strata the check refuses a port equal to the proxy port: Strata's own default is 8080, so start it with `--port 8081`. |

If the check fails, start the server manually and click **Check** again.

---

### Step 2 — AI Client

| Option | Description |
|---|---|
| **Only Proxy** _(default)_ | Starts the proxy without launching any client. Point your own tool at `http://localhost:8080`. |
| **Open Code (CLI)** | Auto-configures opencode to use the proxy and opens a terminal. Supported versions: **1.17.4–2.x** (defined in `prompt_interceptor/client_versions.py`). From 2.0 on OpenCode lists Ollama's models itself, so the launcher hides the Model selector and launches it without `--model`. With Strata the model is always pinned: the launcher writes a `strata` provider (with `limit.context`, `limit.input` and `limit.output` from Strata's `/v1/models`) and opens `opencode --model strata/<id>`. The provider is merged into your `opencode.json` in the shape your OpenCode uses (2.x `providers` / `settings`, 1.x `provider` / `options`). If an incompatible version is detected the entry shows `[unsupported: vX.Y.Z]` but can still be selected. |
| **Python App (Ollama)** | Launches a Python app with the Ollama host env var set to the proxy URL. It speaks Ollama's native API, so it is hidden when **Engine** is Strata. |

| Field | Description |
|---|---|
| **Work Dir** _(Open Code)_ | Directory where the client terminal opens. |
| **App Dir** _(Python App)_ | Working directory for the Python app. |
| **Command** _(Python App)_ | Command to run the app (default: `python main.py`). |
| **Use venv** _(Python App)_ | Checkbox: auto-detects a `.venv` or `venv` folder in the App Dir and runs the command with that interpreter instead of the system Python. |
| **Ollama Env Var** _(Python App)_ | Env var the app uses for the Ollama host (e.g. `OLLAMA_HOST`). Set automatically to the proxy URL. |
| **Context Size** _(Python App)_ | Context window injected as `options.num_ctx` into the Python App's requests. Options: 4k, 8k, 16k, 32k _(default)_, 64k, 128k, 256k. Only applies to the Python App: with Only Proxy and Open Code requests keep Ollama's default context. Hidden with Strata, whose context is fixed when the model starts (`--context`). |

---

### Step 3 — Dashboard

Click **Open Dashboard** to launch the proxy server and open the dashboard at `http://localhost:9090`.

---

## Use cases

### Just the proxy — point your own client at it

1. Start Ollama: `ollama serve`
2. Run `python -m prompt_interceptor`
3. Step 1: click **Check Ollama**
4. Step 2: select **Only Proxy** → click **Launch Proxy**
5. Step 3: click **Open Dashboard**
6. Point your client at `http://localhost:8080` and open `http://localhost:9090` to monitor traffic

### Fix tool calls or thinking with a modifier

When a model sends `tool_calls: []` instead of the expected call, or skips the `thinking` block entirely, add a modifier rule in the dashboard to patch the response before it reaches the client.

Example — force a specific model on every request:

```json
{
  "match": {"path": "/api/chat"},
  "replace": {"jsonpath": "$.model", "value": "qwen2.5-coder:7b"}
}
```

Example — override temperature to reduce randomness:

```json
{
  "match": {"path": "/api/chat"},
  "replace": {"jsonpath": "$.options.temperature", "value": 0.1}
}
```

See [docs/rules.md](docs/rules.md) for the full modifier reference.

### Ollama + Open Code on Windows

Running Open Code on Windows with a local model? **No configuration needed** — the proxy detects Windows automatically and wraps every Bash tool call as `bash -c "..."` before it reaches Open Code.

1. Install [Git Bash](https://gitforwindows.org/) or enable WSL so that `bash` is available in `PATH`.
2. Start the proxy normally.
3. The proxy wraps commands like `ls -la` → `bash -c "ls -la"` transparently, without any changes to Open Code or the model. If `bash` is not found in `PATH`, a warning popup appears at startup.

### Ollama + Open Code

1. Start Ollama: `ollama serve`
2. Run `python -m prompt_interceptor`
3. Step 1: click **Check Ollama** — pick a model from the dropdown (OpenCode 1.x only; 2.0+ lists Ollama's models itself)
4. Step 2: select **Open Code (CLI)**, choose a work directory → click **Launch Client**
5. Step 3: click **Open Dashboard**
6. Open Code starts with the proxy as its Ollama backend. All traffic is visible in the dashboard.

> **`500 No user query found in messages` after a few tool calls?** The conversation no longer
> fits in Ollama's context window. Ollama drops the oldest messages — your request included —
> keeping only the system prompt and the latest tool result, and the model's chat template then
> fails. The dashboard still shows `[user]` because it logs the request before Ollama trims it.
> Open Code talks to Ollama's OpenAI-compatible endpoint, which ignores a per-request `num_ctx`,
> so raise the context in Ollama itself: `OLLAMA_CONTEXT_LENGTH=32768 ollama serve` (or
> *Settings → Context length* in the Ollama app). The proxy rewrites this error into a clear
> "Context exhausted" message and tags the row with a **⚠ ctx overflow** badge.

### Strata + Open Code

Strata runs mixture-of-experts models: large ones with their experts in system RAM (Qwen3.8-Flash-Next), and smaller ones built for the size of your graphics card (Qwen4-35B-A3B Compact / Balanced / Ultra for 12 / 24 / 32 GB).
See [docs/strata.md](docs/strata.md) for which model fits your PC, the measured speeds, and installing on a PC without internet.

1. On Windows, run `tools\strata\strata-check.bat C:\Strata`: it checks the PC, suggests a model for its RAM and GPU, and prints the command
2. Start Strata on port 8081, for example: `START-HERE.bat --family qwen --model Q2_0 --context 131072 --port 8081`. Later, `tools\strata\strata-launcher.bat` starts it again, also for other PCs on your network (it opens the firewall port)
3. Run `python -m prompt_interceptor`
4. Step 1: choose **Engine: Strata**, host `127.0.0.1` → click **Check Strata**
5. Step 2: select **Open Code (CLI)**, pick the model and a work directory → click **Launch Client**
6. Step 3: click **Open Dashboard**. The context % in the dashboard uses the context Strata reports; the GPU column stays empty (Strata has no `/api/ps`).

### Ollama + custom Python app

1. Start Ollama: `ollama serve`
2. Run `python -m prompt_interceptor`
3. Step 1: click **Check Ollama**
4. Step 2: select **Python App (Ollama)**, fill in:
   - **App Dir** — root folder of your app
   - **Command** — entry point (e.g. `python main.py`)
   - **Use venv** — check this if your app has a `.venv` or `venv` folder; the launcher will use that interpreter automatically
   - **Ollama Env Var** — the env var your app reads for the Ollama host (e.g. `OLLAMA_HOST`)
   - **Context Size** — how large a context window to give Ollama (default 32k; increase for long conversations)
5. Click **Launch Client**, then **Open Dashboard**
6. The app sends all Ollama traffic through `http://localhost:8080`

---

## Configuration

`config.json` is optional — the proxy starts with sensible defaults if the file is missing. To customize settings, copy the example and edit it:

```bash
cp prompt_interceptor/config.example.json prompt_interceptor/config.json
```

Edit `prompt_interceptor/config.json` with your settings:

```json
{
  "proxy_port": 8080,
  "target": "http://localhost:11434",
  "backend": "ollama",
  "mode": "passthrough",
  "context_size": 32768,
  "inject_context_size": false,
  "default_model": "",
  "dashboard_enabled": true,
  "dashboard_port": 9090,
  "rules": []
}
```

For Strata, set `"backend": "strata"` and `"target": "http://127.0.0.1:8081"` (see [docs/strata.md](docs/strata.md)).

See [docs/configuration.md](docs/configuration.md) for all available fields.

## API Endpoints

### Proxy (port 8080)

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/status` | System status |
| POST | `/api/chat` | Chat completion |
| POST | `/api/generate` | Text generation |
| POST | `/api/chat/stream` | Streaming chat |
| POST | `/api/generate/stream` | Streaming generate |
| POST | `/v1/messages` | Anthropic-compatible messages |
| POST | `/v1/chat/completions` | OpenAI-compatible chat completions |
| ANY | `/{path}` | Pass-through: any unmatched path is forwarded to the target (Ollama or Strata) and logged |

### Dashboard (port 9090)

| Method | Path | Description |
|---|---|---|
| GET | `/` | Dashboard UI |
| GET | `/api/status` | Full system status |
| GET | `/api/health` | Proxy health |
| GET | `/api/target-health` | Target health (Ollama: `GET /`; Strata: `GET /health`) |
| POST | `/api/mode` | Change proxy mode |
| GET | `/api/rules` | List modifiers |
| POST | `/api/rules` | Create modifier |
| DELETE | `/api/rules/{index}` | Delete modifier |
| GET | `/api/logs` | Recent traffic logs |
| GET | `/api/raw-logs` | All logs (no limit) |
| POST | `/api/reset` | Clear logs and reset session |
| POST | `/api/intercept/{id}/forward` | Forward paused request |
| POST | `/api/intercept/{id}/edit` | Edit and forward |
| POST | `/api/intercept/{id}/drop` | Drop request |

See [docs/api.md](docs/api.md) for full details and examples.

---

PromptInterceptor — MIT License
