"""
Core proxy module for PyProxy.

Handles HTTP proxying, async request forwarding, and response handling.
"""

import asyncio
import ipaddress
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any, AsyncIterator, List

import httpx
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from .bash_wrapper import patch_anthropic_body, patch_openai_body, is_windows_bash_mode
from .config import get_config, effective_context_size, is_strata, backend_label, strata_auth_headers
from .interceptor import interceptor
from .logger import TrafficLogger, _get_ollama_ps_info, _get_strata_model_info
from .response_normalizer import (
    normalize_ollama_chat,
    normalize_openai_chat,
    normalize_anthropic_messages,
    emit_anthropic_sse,
    emit_openai_sse,
)
from .rules_engine import RuleEngine

# Headers that must not be forwarded verbatim (managed by the HTTP layer)
_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
    "content-encoding",  # httpx decompresses for us
    "content-length",    # will be recalculated
    # The client addressed the proxy, not Ollama. Forwarding these verbatim sends
    # Ollama a Host naming this machine (breaking any vhost/reverse proxy in front
    # of it) and an Origin it may reject with 403. Dropping "host" lets httpx
    # recompute it from the target URL.
    "host",
    "origin",
    "referer",
})


def _forward_headers(headers: Dict[str, str]) -> Dict[str, str]:
    """Strip hop-by-hop headers before forwarding."""
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP}


def _is_local_client(request: Request) -> bool:
    """True when the request comes from this PC (a loopback address: 127.x, ::1, ::ffff:127.x)."""
    host = getattr(getattr(request, "client", None), "host", None)
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    mapped = getattr(addr, "ipv4_mapped", None)
    return bool(addr.is_loopback or (mapped is not None and mapped.is_loopback))


def _strata_key_for(request: Request) -> Dict[str, str]:
    """Strata's API key for a request from this PC that carries no key of its own ({} otherwise).

    OpenCode's Ollama provider sends no key, so a key-protected Strata would refuse it. Clients on
    other PCs that reach the proxy port must still send the key themselves.
    """
    config = get_config()
    if request.headers.get("authorization") or request.headers.get("x-api-key"):
        return {}
    if not _is_local_client(request):
        return {}
    return strata_auth_headers(config)


def _upstream_headers(request: Request) -> Dict[str, str]:
    """Headers forwarded to the target: the client's (hop-by-hop removed), plus Strata's key for a local client without one.

    Only the outbound request gets the key; the logged request keeps the client's own headers.
    """
    headers = _forward_headers(dict(request.headers))
    headers.update(_strata_key_for(request))
    return headers


def _cannot_connect_msg() -> str:
    """502 text naming the target, so a misconfigured host is obvious from the error."""
    config = get_config()
    return f"Cannot connect to {backend_label(config)} at {config.target}"


def _httpx_timeout(timeout: float) -> httpx.Timeout:
    """Upstream timeout: connect fails fast; ``timeout`` <= 0 means no read/write/pool limit."""
    limit = timeout if timeout and timeout > 0 else None
    return httpx.Timeout(limit, connect=10.0)


def _inject_num_ctx(body_json: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Inject num_ctx into request options based on configured context_size."""
    if not body_json:
        return body_json
    ctx = effective_context_size(get_config())
    if not ctx:
        return body_json
    options = dict(body_json.get("options") or {})
    options["num_ctx"] = ctx
    return {**body_json, "options": options}


def _num_ctx_override_info(
    original: Optional[Dict[str, Any]],
    injected: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Describe a num_ctx override, or None when the forwarded value is unchanged."""
    if not original or not injected:
        return None
    client = (original.get("options") or {}).get("num_ctx")
    sent = (injected.get("options") or {}).get("num_ctx")
    if sent is None or sent == client:
        return None
    return {"client": client, "sent": sent}


def _inject_num_ctx_logged(
    body_json: Optional[Dict[str, Any]],
    logger: TrafficLogger,
    request_id: str,
) -> Optional[Dict[str, Any]]:
    """Inject num_ctx and, if it changed the request, log the body actually sent.

    The request was logged before injection, so without this the dashboard would
    show the client's num_ctx instead of the (often much larger) one Ollama got.
    """
    injected = _inject_num_ctx(body_json)
    override = _num_ctx_override_info(body_json, injected)
    if override:
        logger.update_request_body(request_id, injected, num_ctx_override=override)
    return injected

def _parse_sse_response(chunks: list) -> Optional[Dict[str, Any]]:
    """Parse Anthropic SSE streaming chunks (/v1/messages) into a loggable response body."""
    full_content = ""
    full_thinking = ""
    final_message: Dict[str, Any] = {}
    usage: Dict[str, Any] = {}
    timings: Optional[Dict[str, Any]] = None

    for chunk in chunks:
        text = chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else chunk
        for line in text.split("\n"):
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                obj = json.loads(data_str)
                obj_type = obj.get("type", "")
                if obj_type == "content_block_delta":
                    delta = obj.get("delta", {})
                    if delta.get("type") == "text_delta":
                        full_content += delta.get("text", "")
                    elif delta.get("type") == "thinking_delta":
                        full_thinking += delta.get("thinking", "")
                elif obj_type == "message_start":
                    final_message = dict(obj.get("message", {}))
                    if isinstance(final_message.get("usage"), dict):
                        usage.update(final_message["usage"])
                elif obj_type == "message_delta" and isinstance(obj.get("usage"), dict):
                    # output_tokens arrive here, after the last content block
                    usage.update({k: v for k, v in obj["usage"].items() if v is not None})
                if isinstance(obj.get("timings"), dict):          # Strata: llama.cpp-style speeds
                    timings = obj["timings"]
            except (json.JSONDecodeError, AttributeError):
                pass

    if not full_content and not full_thinking and not final_message:
        return None
    result = dict(final_message)
    if usage:
        result["usage"] = usage
    if timings:
        result["timings"] = timings
    content_blocks = []
    if full_thinking:
        content_blocks.append({"type": "thinking", "thinking": full_thinking})
    if full_content:
        content_blocks.append({"type": "text", "text": full_content})
    if content_blocks:
        result["content"] = content_blocks
    return result


def _parse_openai_sse_response(chunks: list) -> Optional[Dict[str, Any]]:
    """Parse OpenAI-compatible SSE streaming chunks (/v1/chat/completions) into a loggable response body."""
    full_content = ""
    full_thinking = ""
    tool_calls_by_index: Dict[int, Dict] = {}
    final_obj: Dict[str, Any] = {}
    usage: Optional[Dict[str, Any]] = None
    timings: Optional[Dict[str, Any]] = None
    for chunk in chunks:
        text = chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else chunk
        for line in text.split("\n"):
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                obj = json.loads(data_str)
                choices = obj.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    full_content += delta.get("content", "") or ""
                    # Ollama: 'reasoning' (Open Code / qwen3), 'thinking' (0.7+), 'reasoning_content' (DeepSeek)
                    full_thinking += delta.get("reasoning", "") or delta.get("thinking", "") or delta.get("reasoning_content", "") or ""
                    # Accumulate tool_calls deltas (OpenAI streaming format)
                    for tc in delta.get("tool_calls", []) or []:
                        idx = tc.get("index", 0)
                        if idx not in tool_calls_by_index:
                            tool_calls_by_index[idx] = {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                        entry = tool_calls_by_index[idx]
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        if tc.get("type"):
                            entry["type"] = tc["type"]
                        fn = tc.get("function", {})
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                if isinstance(obj.get("timings"), dict):          # Strata: llama.cpp-style speeds
                    timings = obj["timings"]
                final_obj = obj
            except (json.JSONDecodeError, AttributeError):
                pass

    full_tool_calls = [tool_calls_by_index[i] for i in sorted(tool_calls_by_index)] if tool_calls_by_index else []
    if not full_content and not full_thinking and not full_tool_calls and not final_obj:
        return None
    result = dict(final_obj)
    if usage:
        result["usage"] = usage
    if timings:
        result["timings"] = timings
    if full_content or full_thinking or full_tool_calls:
        base_choice = result["choices"][0] if result.get("choices") else {}
        msg: Dict[str, Any] = {"role": "assistant", "content": full_content}
        if full_thinking:
            msg["thinking"] = full_thinking
        if full_tool_calls:
            msg["tool_calls"] = full_tool_calls
        result["choices"] = [{**base_choice, "message": msg}]
    return result


def _parse_stream_response(chunks: list) -> Optional[Dict[str, Any]]:
    """Assemble accumulated NDJSON streaming chunks into a loggable response body."""
    full_content = ""
    full_thinking = ""
    full_tool_calls: list = []
    final_obj: Dict[str, Any] = {}
    for chunk in chunks:
        for line in chunk.split(b"\n"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                # /api/chat streaming: each chunk carries message.content and optionally message.thinking
                if "message" in obj:
                    msg_chunk = obj.get("message", {})
                    full_content += msg_chunk.get("content", "")
                    # Ollama 0.7+: thinking field; also check reasoning_content as fallback
                    full_thinking += msg_chunk.get("thinking", "") or msg_chunk.get("reasoning_content", "") or ""
                    # Ollama tool_calls: present in final chunk
                    if msg_chunk.get("tool_calls"):
                        full_tool_calls = msg_chunk["tool_calls"]
                # /api/generate streaming: each chunk carries response
                elif "response" in obj:
                    full_content += obj.get("response", "")
                elif "error" in obj:
                    # Ollama error chunk (e.g. context too long, model not found)
                    final_obj = obj
                if obj.get("done"):
                    final_obj = obj
            except (json.JSONDecodeError, AttributeError):
                pass
    if not full_content and not full_thinking and not full_tool_calls and not final_obj:
        return None
    result = dict(final_obj)
    if full_content or full_thinking or full_tool_calls:
        if "message" in final_obj:
            msg = {**final_obj.get("message", {}), "content": full_content}
            if full_thinking:
                msg["thinking"] = full_thinking
            if full_tool_calls:
                msg["tool_calls"] = full_tool_calls
            result["message"] = msg
        else:
            result["response"] = full_content
    return result


async def _fetch_from_ollama(
    target: str,
    method: str,
    path: str,
    headers: Dict[str, str],
    body: Optional[bytes] = None,
    timeout: int = 120,
) -> tuple:
    """
    Fetch data from Ollama backend (non-streaming).

    Returns:
        (status_code, headers, body_bytes)
    """
    async with httpx.AsyncClient(
        timeout=_httpx_timeout(timeout),
        follow_redirects=True,
    ) as client:
        response = await client.request(
            method,
            target + path,
            headers=_forward_headers(headers),
            content=body,
        )
        return (
            response.status_code,
            dict(response.headers),
            await response.aread(),
        )


async def _stream_from_ollama(
    target: str,
    method: str,
    path: str,
    headers: Dict[str, str],
    body: Optional[bytes] = None,
    timeout: int = 120,
) -> AsyncIterator[bytes]:
    """
    Stream raw bytes from Ollama backend.

    Yields raw byte chunks as received.
    """
    async with httpx.AsyncClient(
        timeout=_httpx_timeout(timeout),
        follow_redirects=True,
    ) as client:
        async with client.stream(
            method,
            target + path,
            headers=_forward_headers(headers),
            content=body,
        ) as response:
            async for chunk in response.aiter_bytes():
                if chunk:
                    yield chunk


async def _start_streaming_request(
    method: str,
    url: str,
    headers: Dict[str, str],
    body: bytes,
    timeout: int,
) -> tuple:
    """
    Initiate a streaming HTTP request and return (http_client, response).

    The response headers (including status_code) are available immediately.
    The caller is responsible for closing http_client and reading the body.
    Raises httpx exceptions on connection failure.
    """
    http_client = httpx.AsyncClient(timeout=_httpx_timeout(timeout), follow_redirects=True)
    try:
        req = http_client.build_request(method, url, headers=headers, content=body)
        resp = await http_client.send(req, stream=True)
        return http_client, resp
    except Exception:
        await http_client.aclose()
        raise


# Raised by the chat template of several models (Qwen family and others) when the
# message list has no user turn. Behind the proxy that happens when the conversation
# outgrows num_ctx: Ollama drops the oldest messages but keeps the system prompt and
# the latest message (a tool result in an agent loop), so the user's request is gone.
_NO_USER_QUERY_MARKER = "No user query found"


def _ollama_error_text(error_json: Any) -> str:
    """Error message from an Ollama error body: native {"error": str} or OpenAI {"error": {"message"}}."""
    if not isinstance(error_json, dict):
        return ""
    err = error_json.get("error")
    if isinstance(err, dict):
        err = err.get("message")
    return err if isinstance(err, str) else ""


async def _explain_ollama_error(
    status_code: int,
    error_json: Any,
    model: Optional[str],
) -> Optional[Dict[str, Any]]:
    """
    Return error_json with a clearer message when Ollama's error is a known
    context overflow in disguise, or None when the error is something else.

    The body keeps Ollama's shape (string or OpenAI-style object) so clients parse it
    as before; the original text is kept at the end of the message.
    """
    if status_code < 400:
        return None
    if is_strata(get_config()):   # the hint below is about Ollama's num_ctx truncation
        return None
    original = _ollama_error_text(error_json)
    if _NO_USER_QUERY_MARKER not in original:
        return None
    config = get_config()
    ctx = await _resolve_context_size(model, config.target, effective_context_size(config))
    message = (
        "Context exhausted: the conversation no longer fits in the model's context "
        f"(num_ctx={ctx or 'Ollama default'}). Ollama dropped the oldest messages, including "
        "your request, so the chat template found no user message. Increase Ollama's context "
        "length (OLLAMA_CONTEXT_LENGTH=32768 ollama serve, or Settings > Context length in the "
        "Ollama app) or compact / start a new session. "
        f"Ollama said: {original}"
    )
    err = error_json.get("error")
    if isinstance(err, dict):
        return {**error_json, "error": {**err, "message": message}}
    return {**error_json, "error": message}


async def _explained_error_response(
    status_code: int,
    response_body: bytes,
    model: Optional[str],
    logger: Optional[TrafficLogger],
    request_id: Optional[str],
) -> Optional[JSONResponse]:
    """Non-streaming counterpart of the check in _handle_error_stream; None if not applicable."""
    if status_code < 400:
        return None
    try:
        error_json = json.loads(response_body)
    except (json.JSONDecodeError, ValueError):
        return None
    explained = await _explain_ollama_error(status_code, error_json, model)
    if explained is None:
        return None
    if logger and request_id:
        logger.log_response(request_id, status_code, {}, explained, error_hint=_CONTEXT_OVERFLOW_HINT)
    return JSONResponse(status_code=status_code, content=explained)


_CONTEXT_OVERFLOW_HINT = "context_overflow"


async def _handle_error_stream(
    resp: httpx.Response,
    http_client: httpx.AsyncClient,
    status_code: int,
    logger: Optional[TrafficLogger],
    request_id: Optional[str],
    model: Optional[str] = None,
) -> JSONResponse:
    """Read the full error body from a non-2xx stream, log it, and return a JSONResponse."""
    try:
        body = await resp.aread()
    except Exception:
        body = b""
    finally:
        await resp.aclose()
        await http_client.aclose()
    try:
        error_json = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        raw = body.decode("utf-8", errors="replace").strip()
        error_json = {"error": raw or f"HTTP {status_code}"}
    explained = await _explain_ollama_error(status_code, error_json, model)
    if explained is not None:
        error_json = explained
    if logger and request_id:
        logger.log_response(request_id, status_code, {}, error_json,
                            error_hint=_CONTEXT_OVERFLOW_HINT if explained is not None else None)
    return JSONResponse(status_code=status_code, content=error_json)


# Ollama's model-discovery endpoints (/api/tags, /api/show, /api/version) are answered by the proxy
# when the target is Strata, which has only /v1/models. OpenCode 2.x lists an Ollama provider's models through them.


def _strata_details() -> Dict[str, Any]:
    return {"format": "strata", "family": "strata", "families": ["strata"],
            "parameter_size": "", "quantization_level": ""}


def _strata_text_models(data: Any) -> List[Dict[str, Any]]:
    """Text models of a Strata /v1/models answer (the image-generation entry is left out)."""
    out = []
    for m in (data or {}).get("data") or []:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        outputs = (m.get("architecture") or {}).get("output_modalities") or ["text"]
        if "text" in outputs:
            out.append(m)
    return out


def _strata_context(m: Dict[str, Any]) -> int:
    for value in (m.get("context_length"), (m.get("limit") or {}).get("context"), m.get("max_model_len")):
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return 0


def _ollama_tags_from_strata(models: List[Dict[str, Any]]) -> Dict[str, Any]:
    tags = []
    for m in models:
        created = m.get("created")
        modified = (datetime.fromtimestamp(created, tz=timezone.utc).isoformat()
                    if isinstance(created, (int, float)) and created > 0 else datetime.now(timezone.utc).isoformat())
        tags.append({"name": m["id"], "model": m["id"], "modified_at": modified, "size": 0, "digest": "",
                     "details": _strata_details()})
    return {"models": tags}


def _ollama_show_from_strata(m: Dict[str, Any]) -> Dict[str, Any]:
    capabilities = ["completion", "tools"]
    if "image" in ((m.get("architecture") or {}).get("input_modalities") or []):
        capabilities.append("vision")
    model_info: Dict[str, Any] = {"general.architecture": "strata"}
    ctx = _strata_context(m)
    if ctx:
        model_info["strata.context_length"] = ctx
    return {"modelfile": "", "parameters": "", "template": "", "details": _strata_details(),
            "model_info": model_info, "capabilities": capabilities}


async def handle_strata_ollama_discovery(request: Request, logger: Optional[TrafficLogger] = None) -> Response:
    """Answer Ollama's /api/tags, /api/show and /api/version from Strata's GET /v1/models.

    Strata has no Ollama endpoints, so OpenCode's Ollama provider would list no model. The client's own
    Authorization header is used when it sends one, otherwise the configured Strata API key.
    """
    config = get_config()
    path = str(request.url.path)
    body = await request.body()
    try:
        body_json = json.loads(body) if body else {}
    except (json.JSONDecodeError, ValueError):
        body_json = {}
    if not isinstance(body_json, dict):
        body_json = {}
    request_id = logger.log_request(request.method, path, dict(request.headers), body_json) if logger else None
    if logger:
        logger.start_timer(request_id)

    def _reply(status: int, content: Dict[str, Any]) -> Response:
        if logger:
            logger.log_response(request_id, status, {}, content)
        if path == "/api/tags" and status == 200:
            detail = f"{len(content.get('models') or [])} model(s)"
        elif path == "/api/show" and status == 200:
            detail = str(body_json.get("model") or body_json.get("name") or "")
        else:
            detail = str(content.get("error") or content.get("version") or "")
        print(f"[PromptInterceptor] STRATA {request.method} {path} -> {status} ({detail})")
        return JSONResponse(status_code=status, content=content)

    if path == "/api/version":
        return _reply(200, {"version": "0.0.0-strata"})

    # The client's own key, or Strata's key for a local client without one (same rule as chat requests).
    headers = {k: v for k, v in request.headers.items() if k.lower() in ("authorization", "x-api-key")}
    headers.update(_strata_key_for(request))
    try:
        async with httpx.AsyncClient(timeout=_httpx_timeout(config.health_timeout or 5)) as client:
            resp = await client.get(config.target + "/v1/models", headers=headers)
    except httpx.TimeoutException:
        return _reply(504, {"error": f"{backend_label(config)} did not answer /v1/models in time"})
    except Exception:
        return _reply(502, {"error": _cannot_connect_msg()})
    if resp.status_code != 200:
        try:
            err = resp.json()
        except Exception:
            err = {"error": resp.text[:500]}
        return _reply(resp.status_code, err if isinstance(err, dict) else {"error": str(err)})
    try:
        models = _strata_text_models(resp.json())
    except Exception:
        return _reply(502, {"error": "invalid JSON from Strata /v1/models"})

    if path == "/api/tags":
        return _reply(200, _ollama_tags_from_strata(models))

    # /api/show
    wanted = str(body_json.get("model") or body_json.get("name") or "").strip()
    # Ollama clients may add ":latest" to a name that has no tag.
    names = {wanted, wanted[: -len(":latest")]} if wanted.endswith(":latest") else {wanted}
    match = next((m for m in models if m["id"] in names or names & set(m.get("aliases") or [])), None)
    if match is None:
        return _reply(404, {"error": f"model '{wanted}' not found"})
    return _reply(200, _ollama_show_from_strata(match))


async def handle_discovery(request: Request, logger: Optional[TrafficLogger] = None) -> Response:
    """Ollama's discovery endpoints: answered from /v1/models with Strata, forwarded as-is with Ollama."""
    if is_strata(get_config()):
        return await handle_strata_ollama_discovery(request, logger)
    return await handle_passthrough(request, logger)


async def handle_passthrough(request: Request, logger: Optional[TrafficLogger] = None) -> Response:
    """Log and forward any unhandled request to Ollama as-is."""
    config = get_config()
    body = await request.body()
    method = request.method
    path = str(request.url.path)
    query = str(request.query_params)

    try:
        body_preview = json.loads(body) if body else {}
    except (json.JSONDecodeError, ValueError):
        body_preview = body.decode("utf-8", errors="replace")[:500]

    print(
        f"[PromptInterceptor] PASSTHROUGH {method} {path}"
        + (f"?{query}" if query else "")
        + f"\n  body: {json.dumps(body_preview, ensure_ascii=False)[:300]}"
    )

    body_json = body_preview if isinstance(body_preview, dict) else None
    request_id = logger.log_request(method, path, dict(request.headers), body_json) if logger else None

    forward_headers = _upstream_headers(request)
    url = config.target + path
    if query:
        url += f"?{query}"

    is_stream = body_json.get("stream", False) if body_json else False

    if logger:
        logger.start_timer(request_id)

    if is_stream:
        media = "text/event-stream" if path.startswith("/v1/") else "application/x-ndjson"
        try:
            http_client, resp = await _start_streaming_request(
                method, url, forward_headers, body, config.timeout
            )
        except httpx.TimeoutException:
            return _log_and_error(logger, request_id, 408, "Request timeout")
        except httpx.ConnectError:
            return _log_and_error(logger, request_id, 502, _cannot_connect_msg())
        except Exception as exc:
            return _log_and_error(logger, request_id, 500, str(exc))

        if resp.status_code >= 400:
            return await _handle_error_stream(
                resp, http_client, resp.status_code, logger, request_id,
                model=(body_json or {}).get("model"),
            )

        def _parse_passthrough(accumulated: list) -> Optional[Dict[str, Any]]:
            if path.startswith("/v1/"):
                return _parse_openai_sse_response(accumulated) if path == "/v1/chat/completions" else _parse_sse_response(accumulated)
            return _parse_stream_response(accumulated)

        async def _stream_gen():
            accumulated = []
            try:
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        if logger:
                            logger.mark_first_token(request_id)
                        accumulated.append(chunk)
                        yield chunk
            except Exception as exc:
                yield json.dumps({"error": str(exc)}).encode()
            finally:
                await resp.aclose()
                await http_client.aclose()
                if logger and request_id:
                    parsed = _parse_passthrough(accumulated)
                    if parsed is None and accumulated:
                        try:
                            parsed = json.loads(b"".join(accumulated))
                        except (json.JSONDecodeError, ValueError):
                            pass
                    logger.log_response(request_id, 200, {}, parsed)

        return StreamingResponse(_stream_gen(), media_type=media)

    try:
        async with httpx.AsyncClient(
            timeout=_httpx_timeout(config.timeout), follow_redirects=True
        ) as client:
            resp = await client.request(method, url, headers=forward_headers, content=body)
        print(f"[PromptInterceptor] PASSTHROUGH response {resp.status_code} from {path}")

        if logger and request_id:
            try:
                resp_json = resp.json()
                if not isinstance(resp_json, (dict, list)):
                    resp_json = None
            except Exception:
                resp_json = None
            logger.log_response(request_id, resp.status_code, dict(resp.headers), resp_json)

        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=_forward_headers(dict(resp.headers)),
            media_type=resp.headers.get("content-type"),
        )
    except httpx.TimeoutException:
        return _log_and_error(logger, request_id, 408, "Request timeout")
    except httpx.ConnectError:
        return _log_and_error(logger, request_id, 502, _cannot_connect_msg())
    except Exception as exc:
        return _log_and_error(logger, request_id, 500, str(exc))


async def handle_v1_messages(
    request: Request,
    rule_engine: RuleEngine,
    logger: TrafficLogger,
) -> Response:
    """Handle /v1/messages (Anthropic-compatible) request to Ollama."""
    config = get_config()
    try:
        body_json = await request.json()
    except Exception:
        return _error_response(400, "Invalid JSON in request body")

    _modified, body_json, request_id = await rule_engine.process_request(
        "POST", request.url.path, dict(request.headers), body_json
    )

    is_stream = bool(body_json.get("stream", False)) if body_json else False

    if config.mode == "intercept":
        drop, body_json, _was_edited = await _apply_intercept(
            request_id, "POST", request.url.path, dict(request.headers), body_json
        )
        if drop:
            logger.log_response(request_id, 204, {}, {"status": "dropped"})
            return Response(status_code=204)
        if _was_edited:
            logger.update_request_body(request_id, body_json, intercepted_modified=True)
        else:
            logger.update_request_body(request_id, body_json, intercepted_forwarded=True)

    body_bytes = json.dumps(body_json).encode("utf-8") if body_json else b""
    logger.start_timer(request_id)
    forward_headers = _upstream_headers(request)

    if is_stream:
        _v1msg_url = config.target + request.url.path
        try:
            http_client, resp = await _start_streaming_request(
                "POST", _v1msg_url, forward_headers, body_bytes, config.timeout
            )
        except httpx.TimeoutException:
            logger.log_response(request_id, 408, {}, {"error": "Request timeout"})
            return _error_response(408, "Request timeout")
        except httpx.ConnectError:
            logger.log_response(request_id, 502, {}, {"error": _cannot_connect_msg()})
            return _error_response(502, _cannot_connect_msg())
        except Exception as exc:
            logger.log_response(request_id, 500, {}, {"error": str(exc)})
            return _error_response(500, str(exc))

        if resp.status_code >= 400:
            return await _handle_error_stream(
                resp, http_client, resp.status_code, logger, request_id,
                model=(body_json or {}).get("model"),
            )

        async def generate() -> AsyncIterator[bytes]:
            accumulated = []
            error_str = None
            error_status = 500
            try:
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        if logger:
                            logger.mark_first_token(request_id)
                        accumulated.append(chunk)
            except httpx.TimeoutException:
                error_status, error_str = 408, "Request timeout"
            except Exception as exc:
                error_status, error_str = 500, str(exc)
            except (asyncio.CancelledError, GeneratorExit):
                logger.log_response(request_id, 499, {}, {"error": "Client disconnected"})
                raise
            finally:
                await resp.aclose()
                await http_client.aclose()

            if error_str:
                logger.log_response(request_id, error_status, {}, {"error": error_str})
                yield json.dumps({"error": error_str}).encode()
                return

            parsed = _parse_sse_response(accumulated)
            if parsed is None and accumulated:
                try:
                    parsed = json.loads(b"".join(accumulated))
                except (json.JSONDecodeError, ValueError):
                    pass

            corrected, was_corrected, fix_desc = (
                normalize_anthropic_messages(parsed, (body_json or {}).get("tools"))
                if isinstance(parsed, dict) else (parsed, False, '')
            )
            if is_windows_bash_mode() and isinstance(corrected, dict):
                corrected, bash_changed = patch_anthropic_body(corrected)
                if bash_changed:
                    was_corrected = True
                    fix_desc = (fix_desc + ', bash→bash -c') if fix_desc else 'bash→bash -c'
            if was_corrected:
                logger.log_response(request_id, 200, {}, corrected, correction_applied=fix_desc)
                yield emit_anthropic_sse(corrected)
            else:
                logger.log_response(request_id, 200, {}, parsed)
                for chunk in accumulated:
                    yield chunk

        return StreamingResponse(generate(), media_type="text/event-stream")

    try:
        status_code, response_headers, response_body = await _fetch_from_ollama(
            config.target, "POST", request.url.path,
            _upstream_headers(request), body_bytes, config.timeout,
        )
        explained = await _explained_error_response(
            status_code, response_body, (body_json or {}).get("model"), logger, request_id
        )
        if explained is not None:
            return explained
        try:
            response_json = json.loads(response_body)
        except json.JSONDecodeError:
            response_json = None
        if isinstance(response_json, dict):
            response_json, was_corrected, fix_desc = normalize_anthropic_messages(
                response_json, (body_json or {}).get("tools")
            )
            if is_windows_bash_mode():
                response_json, bash_changed = patch_anthropic_body(response_json)
                if bash_changed:
                    was_corrected = True
                    fix_desc = (fix_desc + ', bash→bash -c') if fix_desc else 'bash→bash -c'
            if was_corrected:
                response_body = json.dumps(response_json).encode("utf-8")
                logger.log_response(request_id, status_code, response_headers, response_json, correction_applied=fix_desc)
            else:
                logger.log_response(request_id, status_code, response_headers, response_json)
        else:
            logger.log_response(request_id, status_code, response_headers, response_json)
        return Response(
            content=response_body,
            status_code=status_code,
            headers=_forward_headers(response_headers),
            media_type=response_headers.get("content-type", "application/json"),
        )
    except httpx.TimeoutException:
        return _log_and_error(logger, request_id, 408, "Request timeout")
    except httpx.ConnectError:
        return _log_and_error(logger, request_id, 502, _cannot_connect_msg())
    except Exception as exc:
        return _log_and_error(logger, request_id, 500, str(exc))


async def handle_v1_chat_completions(
    request: Request,
    rule_engine: RuleEngine,
    logger: TrafficLogger,
) -> Response:
    """Handle /v1/chat/completions (OpenAI-compatible) request to Ollama."""
    config = get_config()
    try:
        body_json = await request.json()
    except Exception:
        return _error_response(400, "Invalid JSON in request body")

    _modified, body_json, request_id = await rule_engine.process_request(
        "POST", request.url.path, dict(request.headers), body_json
    )

    body_json = _inject_num_ctx_logged(body_json, logger, request_id)

    is_stream = bool(body_json.get("stream", False)) if body_json else False

    if config.mode == "intercept":
        drop, body_json, _was_edited = await _apply_intercept(
            request_id, "POST", request.url.path, dict(request.headers), body_json
        )
        if drop:
            logger.log_response(request_id, 204, {}, {"status": "dropped"})
            return Response(status_code=204)
        if _was_edited:
            logger.update_request_body(request_id, body_json, intercepted_modified=True)
        else:
            logger.update_request_body(request_id, body_json, intercepted_forwarded=True)

    body_bytes = json.dumps(body_json).encode("utf-8") if body_json else b""
    logger.start_timer(request_id)
    forward_headers = _upstream_headers(request)

    if is_stream:
        _v1cc_url = config.target + request.url.path
        try:
            http_client, resp = await _start_streaming_request(
                "POST", _v1cc_url, forward_headers, body_bytes, config.timeout
            )
        except httpx.TimeoutException:
            logger.log_response(request_id, 408, {}, {"error": "Request timeout"})
            return _error_response(408, "Request timeout")
        except httpx.ConnectError:
            logger.log_response(request_id, 502, {}, {"error": _cannot_connect_msg()})
            return _error_response(502, _cannot_connect_msg())
        except Exception as exc:
            logger.log_response(request_id, 500, {}, {"error": str(exc)})
            return _error_response(500, str(exc))

        if resp.status_code >= 400:
            return await _handle_error_stream(
                resp, http_client, resp.status_code, logger, request_id,
                model=(body_json or {}).get("model"),
            )

        model_name = (body_json or {}).get("model")
        resolved_ctx = await _resolve_context_size(model_name, config.target, effective_context_size(config))

        async def generate() -> AsyncIterator[bytes]:
            accumulated = []
            error_str = None
            error_status = 500
            try:
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        if logger:
                            logger.mark_first_token(request_id)
                        accumulated.append(chunk)
            except httpx.TimeoutException:
                error_status, error_str = 408, "Request timeout"
            except Exception as exc:
                error_status, error_str = 500, str(exc)
            except (asyncio.CancelledError, GeneratorExit):
                logger.log_response(request_id, 499, {}, {"error": "Client disconnected"})
                raise
            finally:
                await resp.aclose()
                await http_client.aclose()

            if error_str:
                logger.log_response(request_id, error_status, {}, {"error": error_str})
                yield json.dumps({"error": error_str}).encode()
                return

            parsed = _parse_openai_sse_response(accumulated)
            if parsed is None and accumulated:
                try:
                    parsed = json.loads(b"".join(accumulated))
                except (json.JSONDecodeError, ValueError):
                    pass

            if _detect_context_overflow(parsed, resolved_ctx):
                logger.log_response(request_id, 413, {}, {"error": _CONTEXT_OVERFLOW_MSG}, token_source_body=parsed)
                yield json.dumps({"error": _CONTEXT_OVERFLOW_MSG}).encode()
                return

            corrected, was_corrected, fix_desc = (
                normalize_openai_chat(parsed, (body_json or {}).get("tools"))
                if isinstance(parsed, dict) else (parsed, False, '')
            )
            if is_windows_bash_mode() and isinstance(corrected, dict):
                corrected, bash_changed = patch_openai_body(corrected)
                if bash_changed:
                    was_corrected = True
                    fix_desc = (fix_desc + ', bash→bash -c') if fix_desc else 'bash→bash -c'
            if was_corrected:
                logger.log_response(request_id, 200, {}, corrected, correction_applied=fix_desc)
                yield emit_openai_sse(corrected)
            else:
                logger.log_response(request_id, 200, {}, parsed)
                for chunk in accumulated:
                    yield chunk

        return StreamingResponse(generate(), media_type="text/event-stream")

    try:
        status_code, response_headers, response_body = await _fetch_from_ollama(
            config.target, "POST", request.url.path,
            _upstream_headers(request), body_bytes, config.timeout,
        )
        explained = await _explained_error_response(
            status_code, response_body, (body_json or {}).get("model"), logger, request_id
        )
        if explained is not None:
            return explained
        try:
            response_json = json.loads(response_body)
        except json.JSONDecodeError:
            response_json = None
        if isinstance(response_json, dict):
            ctx = await _resolve_context_size(
                response_json.get("model") or (body_json or {}).get("model"),
                config.target, effective_context_size(config),
            )
            if _detect_context_overflow(response_json, ctx):
                logger.log_response(request_id, 413, {}, {"error": _CONTEXT_OVERFLOW_MSG}, token_source_body=response_json)
                return _error_response(413, _CONTEXT_OVERFLOW_MSG)
            response_json, was_corrected, fix_desc = normalize_openai_chat(
                response_json, (body_json or {}).get("tools")
            )
            if is_windows_bash_mode():
                response_json, bash_changed = patch_openai_body(response_json)
                if bash_changed:
                    was_corrected = True
                    fix_desc = (fix_desc + ', bash→bash -c') if fix_desc else 'bash→bash -c'
            if was_corrected:
                response_body = json.dumps(response_json).encode("utf-8")
                logger.log_response(request_id, status_code, response_headers, response_json, correction_applied=fix_desc)
            else:
                logger.log_response(request_id, status_code, response_headers, response_json)
        else:
            logger.log_response(request_id, status_code, response_headers, response_json)
        return Response(
            content=response_body,
            status_code=status_code,
            headers=_forward_headers(response_headers),
            media_type=response_headers.get("content-type", "application/json"),
        )
    except httpx.TimeoutException:
        return _log_and_error(logger, request_id, 408, "Request timeout")
    except httpx.ConnectError:
        return _log_and_error(logger, request_id, 502, _cannot_connect_msg())
    except Exception as exc:
        return _log_and_error(logger, request_id, 500, str(exc))


def _error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": message},
    )


def _log_and_error(
    logger: Optional[TrafficLogger],
    request_id: Optional[str],
    status_code: int,
    message: str,
) -> JSONResponse:
    """Close the request's log entry with the error so the dashboard stops showing it as pending."""
    if logger and request_id:
        logger.log_response(request_id, status_code, {}, {"error": message})
    return _error_response(status_code, message)


_CONTEXT_OVERFLOW_MSG = (
    "Context exhausted: the model truncated its response at the context limit. "
    "Shorten the conversation or increase the context size."
)


async def _resolve_context_size(
    model: Optional[str],
    target: str,
    config_ctx: Optional[int],
) -> Optional[int]:
    """The model's actual context size (Ollama: /api/ps, Strata: /v1/models); falls back to config."""
    strata = is_strata(get_config())
    if model or strata:
        try:
            if strata:
                info = await asyncio.to_thread(_get_strata_model_info, model, target)
            else:
                info = await asyncio.to_thread(_get_ollama_ps_info, model, target)
            if info.get("context_size"):
                return info["context_size"]
        except Exception:
            pass
    return config_ctx


def _detect_context_overflow(
    parsed: Optional[Dict[str, Any]],
    context_size: Optional[int] = None,
) -> bool:
    """Return True if Ollama indicates the response was cut off due to context limit.

    Ollama uses done_reason/finish_reason == "length" for BOTH context exhaustion and
    num_predict (generation length cap), so that signal alone is ambiguous.  The
    definitive check is prompt_tokens >= context_size (>= 100% utilisation).
    The done_reason signal is only used as a fallback when token counts are unavailable.
    """
    if not isinstance(parsed, dict):
        return False

    # Extract prompt token count (native and OpenAI-compat formats)
    prompt_tokens = parsed.get("prompt_eval_count")
    if prompt_tokens is None and isinstance(parsed.get("usage"), dict):
        u = parsed["usage"]
        prompt_tokens = u.get("prompt_tokens") or u.get("input_tokens")

    # Definitive check: prompt fills >= 100% of the context window
    if context_size and prompt_tokens is not None:
        return prompt_tokens >= context_size

    # Fallback when token counts are absent: trust done_reason/finish_reason
    if parsed.get("done_reason") == "length":
        return True
    choices = parsed.get("choices") or []
    if choices and isinstance(choices[0], dict) and choices[0].get("finish_reason") == "length":
        return True

    return False


async def _apply_intercept(
    request_id: str,
    method: str,
    path: str,
    headers: Dict[str, str],
    body_json: Optional[Dict[str, Any]],
) -> tuple:
    """
    In intercept mode, pause the request until the dashboard resolves it.

    Returns:
        (should_drop: bool, body_json: dict|None, was_edited: bool)
    """
    if get_config().debug_intercept:
        print(f"[PromptInterceptor][INTERCEPT] → pausing  {method} {path}  id={request_id}")
    action, resolved_body = await interceptor.intercept(
        request_id, method, path, headers, body_json
    )
    if get_config().debug_intercept:
        print(f"[PromptInterceptor][INTERCEPT] ← {action}  id={request_id}")
    if action == "drop":
        return (True, None, False)
    return (False, resolved_body, action == "edit")


async def handle_chat_request(
    request: Request,
    rule_engine: RuleEngine,
    logger: TrafficLogger,
) -> Response:
    """Handle /api/chat request to Ollama (non-streaming)."""
    config = get_config()
    try:
        body_json = await request.json()
    except Exception:
        return _error_response(400, "Invalid JSON in request body")

    modified, body, request_id = await rule_engine.process_request(
        "POST", request.url.path, dict(request.headers), body_json
    )
    if modified:
        body_json = body

    body_json = _inject_num_ctx_logged(body_json, logger, request_id)

    if config.mode == "intercept":
        drop, body_json, _was_edited = await _apply_intercept(
            request_id, "POST", request.url.path, dict(request.headers), body_json
        )
        if drop:
            logger.log_response(request_id, 204, {}, {"status": "dropped"})
            return Response(status_code=204)
        if _was_edited:
            logger.update_request_body(request_id, body_json, intercepted_modified=True)
        else:
            logger.update_request_body(request_id, body_json, intercepted_forwarded=True)

    body_bytes = json.dumps(body_json).encode("utf-8") if body_json else b""
    logger.start_timer(request_id)

    try:
        response_code, response_headers, response_body = await _fetch_from_ollama(
            config.target, "POST", request.url.path,
            _upstream_headers(request), body_bytes, config.timeout,
        )
        explained = await _explained_error_response(
            response_code, response_body, (body_json or {}).get("model"), logger, request_id
        )
        if explained is not None:
            return explained

        try:
            response_json = json.loads(response_body)
        except json.JSONDecodeError:
            response_json = None

        if isinstance(response_json, dict):
            ctx = await _resolve_context_size(
                response_json.get("model") or (body_json or {}).get("model"),
                config.target, effective_context_size(config),
            )
            if _detect_context_overflow(response_json, ctx):
                logger.log_response(request_id, 413, {}, {"error": _CONTEXT_OVERFLOW_MSG}, token_source_body=response_json)
                return _error_response(413, _CONTEXT_OVERFLOW_MSG)
            response_json, was_corrected, fix_desc = normalize_ollama_chat(response_json)
            if was_corrected:
                response_body = json.dumps(response_json).encode("utf-8")
                logger.log_response(request_id, response_code, response_headers, response_json, correction_applied=fix_desc)
            else:
                logger.log_response(request_id, response_code, response_headers, response_json)
        else:
            logger.log_response(request_id, response_code, response_headers, response_json)

        return Response(
            content=response_body,
            status_code=response_code,
            headers=_forward_headers(response_headers),
            media_type=response_headers.get("content-type", "application/json"),
        )

    except httpx.TimeoutException:
        return _log_and_error(logger, request_id, 408, "Request timeout")
    except httpx.ConnectError:
        return _log_and_error(logger, request_id, 502, _cannot_connect_msg())
    except httpx.HTTPStatusError as e:
        return _log_and_error(logger, request_id, e.response.status_code, str(e))
    except Exception as e:
        return _log_and_error(logger, request_id, 500, str(e))


async def handle_generate_request(
    request: Request,
    rule_engine: RuleEngine,
    logger: TrafficLogger,
) -> Response:
    """Handle /api/generate request to Ollama (non-streaming)."""
    config = get_config()
    try:
        body_json = await request.json()
    except Exception:
        return _error_response(400, "Invalid JSON in request body")

    modified, body, request_id = await rule_engine.process_request(
        "POST", request.url.path, dict(request.headers), body_json
    )
    if modified:
        body_json = body

    body_json = _inject_num_ctx_logged(body_json, logger, request_id)

    if config.mode == "intercept":
        drop, body_json, _was_edited = await _apply_intercept(
            request_id, "POST", request.url.path, dict(request.headers), body_json
        )
        if drop:
            logger.log_response(request_id, 204, {}, {"status": "dropped"})
            return Response(status_code=204)
        if _was_edited:
            logger.update_request_body(request_id, body_json, intercepted_modified=True)
        else:
            logger.update_request_body(request_id, body_json, intercepted_forwarded=True)

    body_bytes = json.dumps(body_json).encode("utf-8") if body_json else b""
    logger.start_timer(request_id)

    try:
        response_code, response_headers, response_body = await _fetch_from_ollama(
            config.target, "POST", request.url.path,
            _upstream_headers(request), body_bytes, config.timeout,
        )
        explained = await _explained_error_response(
            response_code, response_body, (body_json or {}).get("model"), logger, request_id
        )
        if explained is not None:
            return explained

        try:
            response_json = json.loads(response_body)
        except json.JSONDecodeError:
            response_json = None

        if isinstance(response_json, dict):
            ctx = await _resolve_context_size(
                response_json.get("model") or (body_json or {}).get("model"),
                config.target, effective_context_size(config),
            )
            if _detect_context_overflow(response_json, ctx):
                logger.log_response(request_id, 413, {}, {"error": _CONTEXT_OVERFLOW_MSG}, token_source_body=response_json)
                return _error_response(413, _CONTEXT_OVERFLOW_MSG)
            response_json, was_corrected, fix_desc = normalize_ollama_chat(response_json)
            if was_corrected:
                response_body = json.dumps(response_json).encode("utf-8")
                logger.log_response(request_id, response_code, response_headers, response_json, correction_applied=fix_desc)
            else:
                logger.log_response(request_id, response_code, response_headers, response_json)
        else:
            logger.log_response(request_id, response_code, response_headers, response_json)

        return Response(
            content=response_body,
            status_code=response_code,
            headers=_forward_headers(response_headers),
            media_type=response_headers.get("content-type", "application/json"),
        )

    except httpx.TimeoutException:
        return _log_and_error(logger, request_id, 408, "Request timeout")
    except httpx.ConnectError:
        return _log_and_error(logger, request_id, 502, _cannot_connect_msg())
    except httpx.HTTPStatusError as e:
        return _log_and_error(logger, request_id, e.response.status_code, str(e))
    except Exception as e:
        return _log_and_error(logger, request_id, 500, str(e))


async def handle_stream_chat(
    request: Request,
    rule_engine: RuleEngine,
    logger: TrafficLogger,
) -> Response:
    """Handle /api/chat streaming request."""
    config = get_config()
    try:
        body_json = await request.json()
    except Exception:
        return _error_response(400, "Invalid JSON in request body")

    modified, body, request_id = await rule_engine.process_request(
        "POST", request.url.path, dict(request.headers), body_json
    )
    if modified:
        body_json = body

    body_json = _inject_num_ctx_logged(body_json, logger, request_id)

    if config.mode == "intercept":
        drop, body_json, _was_edited = await _apply_intercept(
            request_id, "POST", request.url.path, dict(request.headers), body_json
        )
        if drop:
            logger.log_response(request_id, 204, {}, {"status": "dropped"})
            return Response(status_code=204)
        if _was_edited:
            logger.update_request_body(request_id, body_json, intercepted_modified=True)
        else:
            logger.update_request_body(request_id, body_json, intercepted_forwarded=True)

    body_bytes = json.dumps(body_json).encode("utf-8") if body_json else b""
    logger.start_timer(request_id)
    forward_headers = _upstream_headers(request)

    try:
        http_client, resp = await _start_streaming_request(
            "POST", config.target + request.url.path,
            forward_headers, body_bytes, config.timeout,
        )
    except httpx.TimeoutException:
        logger.log_response(request_id, 408, {}, {"error": "Request timeout"})
        return _error_response(408, "Request timeout")
    except httpx.ConnectError:
        logger.log_response(request_id, 502, {}, {"error": _cannot_connect_msg()})
        return _error_response(502, _cannot_connect_msg())
    except Exception as exc:
        logger.log_response(request_id, 500, {}, {"error": str(exc)})
        return _error_response(500, str(exc))

    if resp.status_code >= 400:
        return await _handle_error_stream(
            resp, http_client, resp.status_code, logger, request_id,
            model=(body_json or {}).get("model"),
        )

    model_name = (body_json or {}).get("model")
    resolved_ctx = await _resolve_context_size(model_name, config.target, effective_context_size(config))

    async def generate() -> AsyncIterator[bytes]:
        accumulated = []
        error_str = None
        error_status = 500
        try:
            async for chunk in resp.aiter_bytes():
                if chunk:
                    if logger:
                        logger.mark_first_token(request_id)
                    accumulated.append(chunk)
                    yield chunk  # stream to client immediately; accumulate for post-processing
        except httpx.TimeoutException:
            error_status, error_str = 408, "Request timeout"
        except Exception as exc:
            error_status, error_str = 500, str(exc)
        except (asyncio.CancelledError, GeneratorExit):
            logger.log_response(request_id, 499, {}, {"error": "Client disconnected"})
            raise
        finally:
            await resp.aclose()
            await http_client.aclose()

        if error_str:
            logger.log_response(request_id, error_status, {}, {"error": error_str})
            yield json.dumps({"error": error_str}).encode()
            return

        parsed = _parse_stream_response(accumulated)
        if parsed is None and accumulated:
            try:
                parsed = json.loads(b"".join(accumulated))
            except (json.JSONDecodeError, ValueError):
                pass

        if _detect_context_overflow(parsed, resolved_ctx):
            logger.log_response(request_id, 413, {}, {"error": _CONTEXT_OVERFLOW_MSG}, token_source_body=parsed)
            yield json.dumps({"error": _CONTEXT_OVERFLOW_MSG}).encode() + b"\n"
            return

        corrected, was_corrected, fix_desc = (
            normalize_ollama_chat(parsed) if isinstance(parsed, dict) else (parsed, False, '')
        )
        if was_corrected:
            logger.log_response(request_id, 200, {}, corrected, correction_applied=fix_desc)
        else:
            logger.log_response(request_id, 200, {}, parsed)

    return StreamingResponse(generate(), media_type="application/x-ndjson")


async def handle_stream_generate(
    request: Request,
    rule_engine: RuleEngine,
    logger: TrafficLogger,
) -> Response:
    """Handle /api/generate streaming request."""
    config = get_config()
    try:
        body_json = await request.json()
    except Exception:
        return _error_response(400, "Invalid JSON in request body")

    modified, body, request_id = await rule_engine.process_request(
        "POST", request.url.path, dict(request.headers), body_json
    )
    if modified:
        body_json = body

    body_json = _inject_num_ctx_logged(body_json, logger, request_id)

    if config.mode == "intercept":
        drop, body_json, _was_edited = await _apply_intercept(
            request_id, "POST", request.url.path, dict(request.headers), body_json
        )
        if drop:
            logger.log_response(request_id, 204, {}, {"status": "dropped"})
            return Response(status_code=204)
        if _was_edited:
            logger.update_request_body(request_id, body_json, intercepted_modified=True)
        else:
            logger.update_request_body(request_id, body_json, intercepted_forwarded=True)

    body_bytes = json.dumps(body_json).encode("utf-8") if body_json else b""
    logger.start_timer(request_id)
    forward_headers = _upstream_headers(request)

    try:
        http_client, resp = await _start_streaming_request(
            "POST", config.target + request.url.path,
            forward_headers, body_bytes, config.timeout,
        )
    except httpx.TimeoutException:
        logger.log_response(request_id, 408, {}, {"error": "Request timeout"})
        return _error_response(408, "Request timeout")
    except httpx.ConnectError:
        logger.log_response(request_id, 502, {}, {"error": _cannot_connect_msg()})
        return _error_response(502, _cannot_connect_msg())
    except Exception as exc:
        logger.log_response(request_id, 500, {}, {"error": str(exc)})
        return _error_response(500, str(exc))

    if resp.status_code >= 400:
        return await _handle_error_stream(
            resp, http_client, resp.status_code, logger, request_id,
            model=(body_json or {}).get("model"),
        )

    model_name = (body_json or {}).get("model")
    resolved_ctx = await _resolve_context_size(model_name, config.target, effective_context_size(config))

    async def generate() -> AsyncIterator[bytes]:
        accumulated = []
        error_str = None
        error_status = 500
        try:
            async for chunk in resp.aiter_bytes():
                if chunk:
                    if logger:
                        logger.mark_first_token(request_id)
                    accumulated.append(chunk)
                    yield chunk  # stream to client immediately; accumulate for post-processing
        except httpx.TimeoutException:
            error_status, error_str = 408, "Request timeout"
        except Exception as exc:
            error_status, error_str = 500, str(exc)
        except (asyncio.CancelledError, GeneratorExit):
            logger.log_response(request_id, 499, {}, {"error": "Client disconnected"})
            raise
        finally:
            await resp.aclose()
            await http_client.aclose()

        if error_str:
            logger.log_response(request_id, error_status, {}, {"error": error_str})
            yield json.dumps({"error": error_str}).encode()
            return

        parsed = _parse_stream_response(accumulated)
        if parsed is None and accumulated:
            try:
                parsed = json.loads(b"".join(accumulated))
            except (json.JSONDecodeError, ValueError):
                pass

        if _detect_context_overflow(parsed, resolved_ctx):
            logger.log_response(request_id, 413, {}, {"error": _CONTEXT_OVERFLOW_MSG}, token_source_body=parsed)
            yield json.dumps({"error": _CONTEXT_OVERFLOW_MSG}).encode() + b"\n"
            return

        corrected, was_corrected, fix_desc = (
            normalize_ollama_chat(parsed) if isinstance(parsed, dict) else (parsed, False, '')
        )
        if was_corrected:
            logger.log_response(request_id, 200, {}, corrected, correction_applied=fix_desc)
        else:
            logger.log_response(request_id, 200, {}, parsed)

    return StreamingResponse(generate(), media_type="application/x-ndjson")
