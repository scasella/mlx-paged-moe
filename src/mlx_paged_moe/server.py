"""OpenAI-compatible streaming HTTP server (`mlx-paged-moe serve`) with zero extra dependencies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import time
import traceback
import uuid
from typing import Any

import mlx.core as mx

from .paged_experts import PagedMXFP4Experts, aggregate_cache_stats
from .sampling import SamplingConfig
from .session import ConversationSession, StreamDelta


def _make_handler(
    session: ConversationSession,
    paged: list[PagedMXFP4Experts],
    *,
    model_name: str,
    default_temp: float,
    default_top_p: float,
    default_max_tokens: int,
    default_thinking: bool,
):
    created_ts = int(time.time())
    # Single dedicated GPU worker thread so MLX streams & cached GDP/KV arrays stay thread-affine
    gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-gpu")

    def _run_on_gpu_stream(
        prompt_ids: list[int],
        *,
        max_tokens: int,
        sampling: SamplingConfig,
        stop: list[str],
    ):
        q: queue.Queue[StreamDelta | Exception | None] = queue.Queue()

        def _worker() -> None:
            try:
                for delta in session.stream_from_token_ids(
                    prompt_ids,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    stop=stop,
                    reuse_kv_cache=True,
                ):
                    q.put(delta)
            except Exception as exc:
                traceback.print_exc()
                q.put(exc)
            finally:
                q.put(None)

        gpu_pool.submit(_worker)
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item

    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[serve] {self.address_string()} - {fmt % args}", flush=True)

        def _cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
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
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                return json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_error_json(400, f"Malformed JSON body: {exc}")
                return None

        def _parse_sampling(self, req: dict[str, Any]) -> SamplingConfig:
            temp = float(req.get("temperature", default_temp))
            top_p = float(req.get("top_p", default_top_p))
            top_k = int(req.get("top_k", 0) or 0)
            min_p = float(req.get("min_p", 0.0) or 0.0)
            rep_pen = float(req.get("repetition_penalty", 1.0) or 1.0)
            seed = req.get("seed")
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
            if isinstance(st, str):
                return [st]
            if isinstance(st, list):
                return [str(x) for x in st if x]
            return []

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_error_json(404, f"Unknown endpoint {path}", "not_found_error")
                return

            req = self._read_body_json()
            if req is None:
                return

            is_chat = path == "/v1/chat/completions"
            req_model = str(req.get("model") or model_name)
            max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or default_max_tokens)
            stream = bool(req.get("stream", False))
            include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
            sampling = self._parse_sampling(req)
            stop = self._parse_stop(req)

            ct_kwargs = req.get("chat_template_kwargs") or {}
            if "enable_thinking" in req:
                enable_thinking = bool(req["enable_thinking"])
            elif "enable_thinking" in ct_kwargs:
                enable_thinking = bool(ct_kwargs["enable_thinking"])
            else:
                enable_thinking = default_thinking

            if is_chat:
                messages = req.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._send_error_json(400, "`messages` must be a non-empty list")
                    return
                prompt_ids = session.tok.encode_messages(messages, enable_thinking=enable_thinking)
            else:
                prompt = req.get("prompt")
                if not isinstance(prompt, str):
                    self._send_error_json(400, "`prompt` must be a string")
                    return
                prompt_ids = session.tok.encode(prompt, add_bos=True)

            comp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}" if is_chat else f"cmpl-{uuid.uuid4().hex[:16]}"
            now_ts = int(time.time())

            try:
                gen = _run_on_gpu_stream(
                    prompt_ids,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    stop=stop,
                )
                if stream:
                    self._stream_sse(gen, comp_id, now_ts, req_model, is_chat=is_chat, include_usage=include_usage)
                else:
                    final_stats: dict[str, Any] = {}
                    for delta in gen:
                        if delta.stats is not None:
                            final_stats = delta.stats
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
                                "peak_metal_gib": final_stats.get("peak_metal_gib", 0.0),
                                "l1_hit_rate": (final_stats.get("cache_stats") or {}).get("hit_rate", 0.0),
                            },
                        },
                    )
            except BrokenPipeError:
                pass
            except Exception as exc:
                if not stream:
                    self._send_error_json(500, f"Generation failed: {exc}", "server_error")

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
        ) -> None:
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            obj_name = "chat.completion.chunk" if is_chat else "text_completion"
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

            fin_reason = (final_stats or {}).get("finish_reason", "stop")
            self._write_sse(
                {
                    "id": comp_id,
                    "object": obj_name,
                    "created": now_ts,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {} if is_chat else None, "finish_reason": fin_reason}],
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

    return OpenAIHandler, gpu_pool


def create_openai_server(
    session: ConversationSession,
    paged: list[PagedMXFP4Experts],
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_name: str = "nemochonk-nano-95b",
    default_temp: float = 0.0,
    default_top_p: float = 0.95,
    default_max_tokens: int = 1024,
    default_thinking: bool = False,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving OpenAI-compatible streaming & non-streaming APIs."""
    handler_cls, gpu_pool = _make_handler(
        session,
        paged,
        model_name=model_name,
        default_temp=default_temp,
        default_top_p=default_top_p,
        default_max_tokens=default_max_tokens,
        default_thinking=default_thinking,
    )
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.daemon_threads = True
    orig_close = server.server_close

    def _close_with_pool() -> None:
        try:
            orig_close()
        finally:
            gpu_pool.shutdown(wait=False)

    server.server_close = _close_with_pool  # type: ignore[method-assign]
    return server
