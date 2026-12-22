"""OpenAI-compatible streaming HTTP server (`mlx-paged-moe serve`) with zero extra dependencies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import threading
import time
import traceback
import uuid
from typing import Any

import mlx.core as mx

from .paged_experts import PagedMXFP4Experts, aggregate_cache_stats
from .sampling import SamplingConfig
from .session import ConversationSession, StreamDelta


class _ServerShuttingDownError(RuntimeError):
    """Raised when an inference submission races with server shutdown."""


def _make_handler(
    session: ConversationSession,
    paged: list[PagedMXFP4Experts],
    *,
    model_name: str,
    default_sampling: SamplingConfig,
    default_max_tokens: int,
    default_thinking: bool,
    cors_origin: str | None = None,
    max_body_bytes: int = 8 * 1024 * 1024,
    max_queued_requests: int = 8,
    max_context_tokens: int = 65536,
):
    created_ts = int(time.time())
    # Single dedicated GPU worker thread so MLX streams & cached GDP/KV arrays stay thread-affine
    gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-gpu")
    admission = threading.BoundedSemaphore(max(1, int(max_queued_requests)))
    shutdown_event = threading.Event()

    def _run_on_gpu_stream(
        prompt_ids: list[int],
        *,
        max_tokens: int,
        sampling: SamplingConfig,
        stop: list[str],
        cancel_event: threading.Event,
    ):
        q: queue.Queue[StreamDelta | Exception | None] = queue.Queue()

        def _worker() -> None:
            try:
                if shutdown_event.is_set() or cancel_event.is_set():
                    return
                for delta in session.stream_from_token_ids(
                    prompt_ids,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    stop=stop,
                    reuse_kv_cache=True,
                    cancel_event=cancel_event,
                ):
                    q.put(delta)
                    if shutdown_event.is_set() or cancel_event.is_set():
                        break
            except Exception as exc:
                traceback.print_exc()
                q.put(exc)
            finally:
                q.put(None)

        try:
            fut = gpu_pool.submit(_worker)
        except RuntimeError as exc:
            if shutdown_event.is_set() or "shutdown" in str(exc).lower():
                raise _ServerShuttingDownError("Server is shutting down") from exc
            raise
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            cancel_event.set()
            fut.result()

    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[serve] {self.address_string()} - {fmt % args}", flush=True)

        def _cors_headers(self) -> None:
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, code: int, message: str, err_type: str = "invalid_request_error") -> None:
            self._send_json(code, {"error": {"message": message, "type": err_type, "code": code}})

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": model_name,
                        "slots_per_layer": paged[0].cache.capacity if paged else 0,
                        "cached_context_tokens": session.cached_context_tokens,
                        "active_metal_gib": round(mx.get_active_memory() / (1 << 30), 3),
                        "peak_metal_gib": round(mx.get_peak_memory() / (1 << 30), 3),
                        "cache_stats": aggregate_cache_stats(paged),
                    },
                )
                return
            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "created": created_ts,
                                "owned_by": "mlx-paged-moe",
                            }
                        ],
                    },
                )
                return
            self._send_error_json(404, f"Unknown endpoint {path}", "not_found_error")

        def _read_body_json(self) -> dict[str, Any] | None:
            try:
                raw_len = self.headers.get("Content-Length", "0")
                length = int(raw_len)
            except ValueError:
                self._send_error_json(400, f"Invalid Content-Length header: {self.headers.get('Content-Length')!r}")
                return None
            if length < 0:
                self._send_error_json(400, f"Negative Content-Length: {length}")
                return None
            if length > max_body_bytes:
                self.close_connection = True
                body = json.dumps(
                    {
                        "error": {
                            "message": f"Request body too large ({length} bytes > {max_body_bytes} limit)",
                            "type": "request_too_large",
                            "code": 413,
                        }
                    }
                ).encode("utf-8")
                self.send_response(413)
                self._cors_headers()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return None
            try:
                raw = self.rfile.read(length) if length > 0 else b"{}"
                parsed = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_error_json(400, f"Malformed JSON body: {exc}")
                return None
            if not isinstance(parsed, dict):
                self._send_error_json(400, "Request body must be a JSON object")
                return None
            return parsed

        def _parse_sampling(self, req: dict[str, Any]) -> SamplingConfig:
            temp = float(req.get("temperature", default_sampling.temp))
            top_p = float(req.get("top_p", default_sampling.top_p))
            top_k = int(req.get("top_k", default_sampling.top_k))
            min_p = float(req.get("min_p", default_sampling.min_p))
            rep_pen = float(req.get("repetition_penalty", default_sampling.repetition_penalty))
            seed = req.get("seed", default_sampling.seed)
            if temp < 0.0:
                raise ValueError("`temperature` must be >= 0")
            if not (0.0 < top_p <= 1.0):
                raise ValueError("`top_p` must be in (0, 1]")
            if top_k < 0:
                raise ValueError("`top_k` must be >= 0")
            if not (0.0 <= min_p <= 1.0):
                raise ValueError("`min_p` must be in [0, 1]")
            if rep_pen <= 0.0:
                raise ValueError("`repetition_penalty` must be > 0")
            return SamplingConfig(
                temp=temp,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=rep_pen,
                seed=int(seed) if seed is not None else None,
            )

        def _parse_stop(self, req: dict[str, Any]) -> list[str]:
            st = req.get("stop")
            if st is None:
                return []
            if isinstance(st, str):
                return [st] if st else []
            if isinstance(st, list):
                return [str(x) for x in st if x]
            raise ValueError("`stop` must be a string or list of strings")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_error_json(404, f"Unknown endpoint {path}", "not_found_error")
                return

            req = self._read_body_json()
            if req is None:
                return

            is_chat = path == "/v1/chat/completions"
            try:
                req_model = str(req.get("model") or model_name)
                raw_max = req.get("max_completion_tokens")
                if raw_max is None:
                    raw_max = req.get("max_tokens", default_max_tokens)
                max_tokens = int(raw_max)
                if max_tokens <= 0 or max_tokens > max_context_tokens:
                    raise ValueError(f"`max_tokens` must be in [1, {max_context_tokens}], got {max_tokens}")
                stream = bool(req.get("stream", False))
                stream_opts = req.get("stream_options") or {}
                if not isinstance(stream_opts, dict):
                    raise ValueError("`stream_options` must be an object")
                include_usage = bool(stream_opts.get("include_usage", False))
                sampling = self._parse_sampling(req)
                stop = self._parse_stop(req)

                ct_kwargs = req.get("chat_template_kwargs") or {}
                if not isinstance(ct_kwargs, dict):
                    raise ValueError("`chat_template_kwargs` must be an object")
                if "enable_thinking" in req:
                    enable_thinking = bool(req["enable_thinking"])
                elif "enable_thinking" in ct_kwargs:
                    enable_thinking = bool(ct_kwargs["enable_thinking"])
                else:
                    enable_thinking = default_thinking

                if is_chat:
                    messages = req.get("messages")
                    if not isinstance(messages, list) or not messages:
                        raise ValueError("`messages` must be a non-empty list")
                    for idx_m, m in enumerate(messages):
                        if not isinstance(m, dict):
                            raise ValueError(f"`messages[{idx_m}]` must be a JSON object")
                        role = m.get("role")
                        if not isinstance(role, str) or not role:
                            raise ValueError(f"`messages[{idx_m}].role` must be a non-empty string")
                    prompt_ids = session.tok.encode_messages(messages, enable_thinking=enable_thinking)
                else:
                    prompt = req.get("prompt")
                    if not isinstance(prompt, str):
                        raise ValueError("`prompt` must be a string")
                    prompt_ids = session.tok.encode(prompt, add_bos=True)

                if not prompt_ids:
                    raise ValueError("Encoded prompt is empty")
                if len(prompt_ids) + max_tokens > max_context_tokens:
                    raise ValueError(
                        f"Prompt ({len(prompt_ids)}t) + max_tokens ({max_tokens}t) exceeds "
                        f"max_context_tokens ({max_context_tokens}t)"
                    )
            except (TypeError, ValueError) as exc:
                self._send_error_json(400, str(exc))
                return

            if shutdown_event.is_set():
                self._send_error_json(503, "Server is shutting down", "server_error")
                return
            if not admission.acquire(blocking=False):
                self._send_error_json(429, "Server queue full; retry shortly", "rate_limit_error")
                return

            comp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}" if is_chat else f"cmpl-{uuid.uuid4().hex[:16]}"
            now_ts = int(time.time())
            cancel_event = threading.Event()

            try:
                gen = _run_on_gpu_stream(
                    prompt_ids,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    stop=stop,
                    cancel_event=cancel_event,
                )
                if stream:
                    self._stream_sse(
                        gen,
                        comp_id,
                        now_ts,
                        req_model,
                        is_chat=is_chat,
                        include_usage=include_usage,
                        cancel_event=cancel_event,
                    )
                else:
                    final_stats: dict[str, Any] | None = None
                    for delta in gen:
                        if delta.stats is not None:
                            final_stats = delta.stats
                    if final_stats is None or final_stats.get("finish_reason") == "cancelled":
                        self._send_error_json(
                            503,
                            "Generation interrupted by server shutdown or cancellation",
                            "server_error",
                        )
                        return
                    usage = {
                        "prompt_tokens": final_stats.get("prompt_tokens", len(prompt_ids)),
                        "completion_tokens": final_stats.get("gen_tokens", 0),
                        "total_tokens": final_stats.get("prompt_tokens", len(prompt_ids))
                        + final_stats.get("gen_tokens", 0),
                    }
                    if is_chat:
                        msg_obj: dict[str, Any] = {
                            "role": "assistant",
                            "content": final_stats.get("content", ""),
                        }
                        if final_stats.get("reasoning_content"):
                            msg_obj["reasoning_content"] = final_stats["reasoning_content"]
                        choice = {
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": final_stats.get("finish_reason", "stop"),
                        }
                        obj_name = "chat.completion"
                    else:
                        choice = {
                            "index": 0,
                            "text": final_stats.get("content", ""),
                            "finish_reason": final_stats.get("finish_reason", "stop"),
                        }
                        obj_name = "text_completion"
                    self._send_json(
                        200,
                        {
                            "id": comp_id,
                            "object": obj_name,
                            "created": now_ts,
                            "model": req_model,
                            "choices": [choice],
                            "usage": usage,
                            "mlx_paged_moe": {
                                "prefix_reused_tokens": final_stats.get("prefix_reused_tokens", 0),
                                "prefill_tok_s": final_stats.get("prefill_tok_s", 0.0),
                                "decode_tok_s": final_stats.get("decode_tok_s", 0.0),
                                "decode_steps": final_stats.get("decode_steps", 0),
                                "ttft_s": final_stats.get("ttft_s", 0.0),
                                "peak_metal_gib": final_stats.get("peak_metal_gib", 0.0),
                                "l1_hit_rate": (final_stats.get("cache_stats") or {}).get("hit_rate", 0.0),
                            },
                        },
                    )
            except (BrokenPipeError, ConnectionResetError):
                cancel_event.set()
            except _ServerShuttingDownError as exc:
                cancel_event.set()
                if not stream:
                    self._send_error_json(503, str(exc), "server_error")
            except Exception as exc:
                cancel_event.set()
                if not stream:
                    self._send_error_json(500, f"Generation failed: {exc}", "server_error")
            finally:
                cancel_event.set()
                admission.release()

        def _write_sse(self, obj: dict[str, Any] | str) -> None:
            line = f"data: {obj}\n\n" if isinstance(obj, str) else f"data: {json.dumps(obj)}\n\n"
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        def _stream_sse(
            self,
            gen: Any,
            comp_id: str,
            now_ts: int,
            req_model: str,
            *,
            is_chat: bool,
            include_usage: bool,
            cancel_event: threading.Event,
        ) -> None:
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            obj_name = "chat.completion.chunk" if is_chat else "text_completion"
            try:
                if is_chat:
                    self._write_sse(
                        {
                            "id": comp_id,
                            "object": obj_name,
                            "created": now_ts,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        }
                    )

                final_stats: dict[str, Any] | None = None
                for delta in gen:
                    if delta.stats is not None:
                        final_stats = delta.stats
                        break
                    if not delta.content and not delta.reasoning:
                        continue
                    if is_chat:
                        d_obj: dict[str, Any] = {}
                        if delta.reasoning:
                            d_obj["reasoning_content"] = delta.reasoning
                        if delta.content:
                            d_obj["content"] = delta.content
                        choice = {"index": 0, "delta": d_obj, "finish_reason": None}
                    else:
                        choice = {"index": 0, "text": delta.content, "finish_reason": None}
                    self._write_sse(
                        {
                            "id": comp_id,
                            "object": obj_name,
                            "created": now_ts,
                            "model": req_model,
                            "choices": [choice],
                        }
                    )

                if final_stats is None or final_stats.get("finish_reason") == "cancelled":
                    self._write_sse(
                        {
                            "error": {
                                "message": "Generation interrupted by server shutdown or cancellation",
                                "type": "server_error",
                                "code": 503,
                            }
                        }
                    )
                    self._write_sse("[DONE]")
                    return

                fin_reason = final_stats.get("finish_reason", "stop")
                final_choice = (
                    {"index": 0, "delta": {}, "finish_reason": fin_reason}
                    if is_chat
                    else {"index": 0, "text": "", "finish_reason": fin_reason}
                )
                self._write_sse(
                    {
                        "id": comp_id,
                        "object": obj_name,
                        "created": now_ts,
                        "model": req_model,
                        "choices": [final_choice],
                    }
                )
                if include_usage and final_stats is not None:
                    pt = int(final_stats.get("prompt_tokens", 0))
                    ct = int(final_stats.get("gen_tokens", 0))
                    self._write_sse(
                        {
                            "id": comp_id,
                            "object": obj_name,
                            "created": now_ts,
                            "model": req_model,
                            "choices": [],
                            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                        }
                    )
                self._write_sse("[DONE]")
            except (BrokenPipeError, ConnectionResetError):
                cancel_event.set()
            except _ServerShuttingDownError as exc:
                cancel_event.set()
                try:
                    self._write_sse({"error": {"message": str(exc), "type": "server_error", "code": 503}})
                    self._write_sse("[DONE]")
                except OSError:
                    pass
            except Exception as exc:
                cancel_event.set()
                try:
                    self._write_sse({"error": {"message": str(exc), "type": "server_error", "code": 500}})
                    self._write_sse("[DONE]")
                except OSError:
                    pass

    return OpenAIHandler, gpu_pool, shutdown_event


def create_openai_server(
    session: ConversationSession,
    paged: list[PagedMXFP4Experts],
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_name: str = "nemochonk-nano-95b",
    default_temp: float = 0.0,
    default_top_p: float = 0.95,
    default_sampling: SamplingConfig | None = None,
    default_max_tokens: int = 1024,
    default_thinking: bool = False,
    cors_origin: str | None = None,
    max_body_bytes: int = 8 * 1024 * 1024,
    max_queued_requests: int = 8,
    max_context_tokens: int = 65536,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving OpenAI-compatible streaming & non-streaming APIs."""
    eff_sampling = default_sampling or SamplingConfig(temp=default_temp, top_p=default_top_p)
    handler_cls, gpu_pool, shutdown_event = _make_handler(
        session,
        paged,
        model_name=model_name,
        default_sampling=eff_sampling,
        default_max_tokens=default_max_tokens,
        default_thinking=default_thinking,
        cors_origin=cors_origin,
        max_body_bytes=max_body_bytes,
        max_queued_requests=max_queued_requests,
        max_context_tokens=max_context_tokens,
    )
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.daemon_threads = True
    orig_close = server.server_close

    def _close_with_pool() -> None:
        shutdown_event.set()
        try:
            orig_close()
        finally:
            # Wait for active GPU work to exit cleanly before caller closes SlabStore!
            gpu_pool.shutdown(wait=True)

    server.server_close = _close_with_pool  # type: ignore[method-assign]
    return server
