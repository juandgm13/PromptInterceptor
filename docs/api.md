# API Reference

## Proxy API (port 8080)

These endpoints replicate the Ollama API and the OpenAI / Anthropic-compatible APIs. Point your AI client to `http://localhost:8080` instead of the server (`http://localhost:11434` for Ollama, `http://127.0.0.1:8081` for [Strata](strata.md)). Requests are forwarded to `config.target`, whichever `config.backend` is.

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Proxy health check |
| `GET` | `/status` | Full system status (proxy + target + rules) |
| `GET` | `/dashboard` | Redirect to dashboard UI |
| `GET` | `/api/models` | List available models from the target (Ollama `/api/tags`; Strata `/v1/models`, each entry with `name` set to its `id`) |
| `POST` | `/api/chat` | Chat completion (non-streaming) — rules applied in intercept mode |
| `POST` | `/api/generate` | Text generation (non-streaming) — rules applied in intercept mode |
| `POST` | `/api/chat/stream` | Chat completion with streaming — rules applied in intercept mode |
| `POST` | `/api/generate/stream` | Text generation with streaming — rules applied in intercept mode |
| `POST` | `/v1/messages` | Anthropic-compatible messages endpoint — forwarded to the target |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions — forwarded to the target. With Ollama, `options.num_ctx` may be injected (`inject_context_size`); with Strata never |
| `ANY` | `/{path}` | Pass-through: any other path (e.g. `/api/tags`, `/api/ps`, Strata's `/v1/models`) is forwarded to the target as-is and logged to disk |

### Model discovery with Strata

OpenCode 2.x lists an Ollama provider's models through `/api/tags` and `/api/show`. With Ollama these calls are forwarded as-is.
With `backend: "strata"` (Strata has no Ollama endpoints) the proxy answers them from Strata's `GET /v1/models`:

| Method | Path | Answer with Strata |
|--------|------|--------------------|
| `GET` | `/api/tags` | `{"models": [{"name": id, "model": id, "modified_at", "size": 0, "digest": "", "details": {"family": "strata", ...}}]}`, text models only |
| `POST` | `/api/show` | Body `{"model": id}` (or `"name"`; a trailing `:latest` and Strata aliases are accepted). `{"model_info": {"general.architecture": "strata", "strata.context_length": N}, "capabilities": ["completion", "tools", "vision"?], ...}`; unknown id → 404 |
| `GET` | `/api/version` | `{"version": "0.0.0-strata"}` |

The client's `Authorization` header is used for the `/v1/models` call, or `strata_api_key` when the client sends none. Strata unreachable → 502; a refused key → Strata's 401.

### Example: Chat Request

```http
POST http://localhost:8080/api/chat
Content-Type: application/json

{
  "model": "llama3",
  "messages": [
    {"role": "user", "content": "Hello!"}
  ],
  "options": {
    "temperature": 0.7
  }
}
```

### Example: Generate Request

```http
POST http://localhost:8080/api/generate
Content-Type: application/json

{
  "model": "mistral",
  "prompt": "Explain recursion in one sentence.",
  "stream": false
}
```

---

## Dashboard API (port 9090)

The dashboard web UI uses these endpoints internally. You can also call them directly.

### Status & Health

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/status` | Full status JSON |
| `GET` | `/api/health` | Proxy health |
| `GET` | `/api/target-health` | Target health (Ollama: `GET /`; Strata: `GET /health`) |
| `GET` | `/api/stats` | Alias for `/api/status` |

`/api/status` includes `proxy.backend` (`"ollama"` or `"strata"`) next to `proxy.target` and `proxy.mode`; the dashboard uses it for its subtitle.

### Mode

| Method | Path | Body | Description |
|--------|------|------|-------------|
| `POST` | `/api/mode` | `{"mode": "passthrough"}` | Change proxy mode |

Mode values: `"passthrough"` or `"intercept"`.

### Modifiers (Rules)

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/rules` | List all modifiers |
| `POST` | `/api/rules` | Create a new modifier |
| `DELETE` | `/api/rules/{index}` | Delete a modifier by index |
| `GET` | `/api/enable-rule/{index}` | Enable a modifier |
| `GET` | `/api/disable-rule/{index}` | Disable a modifier |

#### Create modifier example

```http
POST http://localhost:9090/api/rules
Content-Type: application/json

{
  "match": {
    "path": "/api/chat",
    "jsonpath": "$.model",
    "value": ["llama3", "mistral"]
  },
  "replace": {
    "jsonpath": "$.model",
    "value": "deepseek-coder"
  }
}
```

### Logs

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/logs?limit=20` | Recent traffic logs (default limit: 20). Paths in `dashboard_hidden_paths` (model discovery: `/api/tags`, `/api/show`, `/api/version`) are skipped before the limit unless `include_discovery=true`; the response also carries `hidden_paths`. Base64 images in request bodies are replaced by placeholders such as `"<image #1, 356 KB>"` and the entry gets `_image_count` |
| `GET` | `/api/logs/{request_id}` | One full log entry, images included |
| `GET` | `/api/gpu` | GPU readings: `{available, source, interval_s, gpus: [{index, name, util, temp, power, mem_used, mem_total, history: {util: [], temp: []}}]}` (memory in bytes, a minute of history). Source: `nvidia-smi` with Ollama on this PC (`available: false` without it), the Strata server's `GET /metrics` with Strata (also remote). With Ollama on another computer nothing is read: `{available: false, remote: true, source: "remote", target_host}` |
| `GET` | `/api/logs/{request_id}/images` | Images sent in that request, ready for `<img src>` |
| `DELETE` | `/api/logs/{request_id}` | Delete one log entry |
| `GET` | `/api/raw-logs` | All available logs (no limit), images included |
| `POST` | `/api/reset` | Clear all logs and reset session statistics |

#### Images (vision models)

Images are detected in the three request formats the proxy handles:

| Format | Location |
|--------|----------|
| Ollama native (`/api/chat`, `/api/generate`) | `messages[].images[]` / `images[]` (bare base64; the MIME type is sniffed) |
| OpenAI-compatible (`/v1/chat/completions`) | `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` |
| Anthropic-compatible (`/v1/messages`) | `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}` |

```json
GET /api/logs/69f41bc4992e/images

{"images": [{"mime": "image/png", "src": "data:image/png;base64,iVBOR...", "location": "messages[1]"}]}
```

Image URLs (`http(s)://`) are returned as-is in `src`, with `mime: null`.

#### Log entry fields

| Field | Description |
|-------|-------------|
| `status_code` | Response status. Missing while the request is still in flight. Proxy-side failures also set it: `408` (Ollama read timeout), `502` (cannot connect), `500` (other error), `499` (client disconnected mid-stream), with `response_body: {"error": "..."}` |
| `_perf` | Speed of the response (2xx only; each key only when it can be worked out): `gen_tok_s` (answer tok/s: Ollama `eval_count/eval_duration`, Strata `timings.predicted_per_second`, else completion tokens / (duration − TTFT) with `estimated: true`), `prefill_tok_s` (prompt tok/s), `ttft_ms` (first byte from the backend on streams; Ollama non-stream: load + prompt eval), `load_ms` and `cold` (model load over 500 ms, Ollama), `cached_tokens` (Strata `cache_n`, Anthropic `cache_read_input_tokens`, OpenAI `prompt_tokens_details.cached_tokens`) |
| `_gpu` | `{"gpus": [{index, name, util, temp, power, mem_used, mem_total}]}`: the GPU when the response was logged (only while the dashboard's GPU sampler has a reading) |
| `_image_count` | Number of images in the request (only in `/api/logs`, when the request has images) |
| `_num_ctx_override` | `{"client": 8192, "sent": 32768}` when the proxy replaced the client's `options.num_ctx` with `context_size` (`client` is `null` if the client sent none). `body` then shows the body actually forwarded |

### Intercept

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/intercept/pending` | List requests waiting for decision |
| `POST` | `/api/intercept/{id}/forward` | Forward unchanged |
| `POST` | `/api/intercept/{id}/edit` | Forward with modified body |
| `POST` | `/api/intercept/{id}/drop` | Drop the request |

#### Edit example

```http
POST http://localhost:9090/api/intercept/abc123/edit
Content-Type: application/json

{
  "model": "deepseek-coder",
  "messages": [{"role": "user", "content": "Modified content"}]
}
```
