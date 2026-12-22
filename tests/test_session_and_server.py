"""Tests for sampling, multi-turn incremental KV/GDP cache reuse, [THINK] splitting, and OpenAI server."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import mlx.core as mx
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_paged_mistral5_parity import _build_synthetic_mistral5_checkpoint

from mlx_paged_moe.paged_experts import load_paged_mistral5
from mlx_paged_moe.repack import repack_mistral5_mxfp4
from mlx_paged_moe.sampling import SamplingConfig, sample_next_token
from mlx_paged_moe.server import create_openai_server
from mlx_paged_moe.session import ConversationSession, _IncrementalChannelDecoder


class _TinyDummyTokenizer:
    """Minimal deterministic tokenizer for synthetic Mistral 5 tests."""

    def __init__(self):
        self.bos_id = 1
        self.eos_id = 2
        self.inst_id = 3
        self.einst_id = 4
        self.sys_start_id = 17
        self.sys_end_id = 18
        self.think_start_id = 34
        self.think_end_id = 35
        self.special_map = {
            "<s>": 1,
            "</s>": 2,
            "[INST]": 3,
            "[/INST]": 4,
            "[SYSTEM_PROMPT]": 17,
            "[/SYSTEM_PROMPT]": 18,
            "[THINK]": 34,
            "[/THINK]": 35,
        }

    def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
        ids = []
        for c in text:
            oc = ord(c)
            if 0xE000 <= oc < 0xE200:
                ids.append(oc - 0xE000)
            else:
                ids.append(64 + ((oc - 32) % 440))
        return ([self.bos_id] + ids) if add_bos else ids

    def encode_messages(self, messages, *, enable_thinking: bool = False) -> list[int]:
        ids = [self.bos_id]
        for m in messages:
            role = m.get("role", "user")
            txt = str(m.get("content", ""))
            if role == "system":
                ids.extend([self.sys_start_id] + self.encode(txt) + [self.sys_end_id])
            elif role == "user":
                ids.extend([self.inst_id] + self.encode(txt) + [self.einst_id])
            elif role == "assistant":
                if not enable_thinking:
                    ids.extend([self.think_start_id, self.think_end_id])
                ids.extend(self.encode(txt) + [self.eos_id])
        if not enable_thinking:
            ids.extend([self.think_start_id, self.think_end_id])
        return ids

    def decode(self, ids) -> str:
        skip = {self.bos_id, self.eos_id, self.inst_id, self.einst_id, self.sys_start_id, self.sys_end_id, self.think_start_id, self.think_end_id}
        return "".join(chr(0xE000 + int(i)) for i in ids if int(i) not in skip)


def test_sampling_greedy_top_p_top_k_min_p_and_seed():
    logits = mx.array([[-10.0, 2.0, 5.0, 1.5, -5.0, 4.9]], dtype=mx.float32)
    # Greedy must always pick index 2
    assert sample_next_token(logits, SamplingConfig(temp=0.0)) == 2
    # Repetition penalty on token 2 should lower 2 below 5
    assert sample_next_token(logits, SamplingConfig(temp=0.0, repetition_penalty=1.5), generated_ids=[2]) == 5
    # top_k=2 must only ever sample from {2, 5}
    mx.random.seed(123)
    picks = {sample_next_token(logits, SamplingConfig(temp=0.8, top_k=2, top_p=1.0)) for _ in range(30)}
    assert picks.issubset({2, 5})
    # top_p=0.55 on sharp distribution must only sample from {2, 5}
    picks_p = {sample_next_token(logits, SamplingConfig(temp=0.5, top_p=0.55)) for _ in range(30)}
    assert picks_p.issubset({2, 5})
    # min_p=0.5 should exclude low-prob tokens
    picks_m = {sample_next_token(logits, SamplingConfig(temp=0.7, top_p=1.0, min_p=0.5)) for _ in range(30)}
    assert picks_m.issubset({2, 5})


def test_think_channel_decoder_splits_reasoning_and_content():
    tok = _TinyDummyTokenizer()
    dec = _IncrementalChannelDecoder(tok)
    c_parts, r_parts = [], []
    seq = [34, 65, 66, 35, 67, 68]
    for tid in seq:
        c, r = dec.push(tid)
        if c:
            c_parts.append(c)
        if r:
            r_parts.append(r)
    assert "".join(r_parts) == tok.decode([65, 66])
    assert "".join(c_parts) == tok.decode([67, 68])


def test_multiturn_incremental_kv_gdp_reuse_matches_full_prefill_bit_exact(tmp_path: Path):
    """Verify multi-turn incremental GDP + DSA KV reuse produces bit-exact tokens vs fresh full prefill."""
    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=2026)
    repack_mistral5_mxfp4(out_dir=packed_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    lm, store, paged = load_paged_mistral5(packed_dir, slots_per_layer=8, policy="slru")
    tok = _TinyDummyTokenizer()
    try:
        sess = ConversationSession(lm, tok, paged, prefill_chunk_size=16)

        # Turn 1
        p1 = [1, 3, 70, 80, 90, 4, 34, 35]
        s1 = None
        for d in sess.stream_from_token_ids(p1, max_tokens=6, sampling=SamplingConfig(temp=0.0)):
            if d.stats is not None:
                s1 = d.stats
        assert s1 is not None
        assert s1["prefix_reused_tokens"] == 0
        g1 = s1["generated_ids"]

        # Turn 2 extends Turn 1 -> MUST reuse cached GDP + DSA state!
        p2 = p1 + g1 + [2, 3, 100, 110, 120, 4, 34, 35]
        s2_inc = None
        for d in sess.stream_from_token_ids(p2, max_tokens=8, sampling=SamplingConfig(temp=0.0), reuse_kv_cache=True):
            if d.stats is not None:
                s2_inc = d.stats
        assert s2_inc is not None
        assert s2_inc["prefix_reused_tokens"] >= len(p1) + len(g1) - 1
        assert s2_inc["prefill_delta_tokens"] <= 10

        # Fresh full-history prefill from scratch on p2 -> MUST match incremental tokens identically!
        sess.reset()
        s2_full = None
        for d in sess.stream_from_token_ids(p2, max_tokens=8, sampling=SamplingConfig(temp=0.0), reuse_kv_cache=False):
            if d.stats is not None:
                s2_full = d.stats
        assert s2_full is not None
        assert s2_inc["generated_ids"] == s2_full["generated_ids"]
    finally:
        store.close()


def test_openai_server_health_models_nonstream_and_sse_streaming(tmp_path: Path):
    """End-to-end HTTP test of /health, /v1/models, non-streaming JSON, and SSE streaming chat completions."""
    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=4242)
    repack_mistral5_mxfp4(out_dir=packed_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    lm, store, paged = load_paged_mistral5(packed_dir, slots_per_layer=8, policy="slru")
    tok = _TinyDummyTokenizer()
    sess = ConversationSession(lm, tok, paged, prefill_chunk_size=16)
    server = create_openai_server(sess, paged, host="127.0.0.1", port=0, model_name="nemochonk-test")
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. /health & /v1/models
        h = requests.get(f"{base}/health", timeout=10)
        assert h.status_code == 200 and h.json()["status"] == "ok"
        m = requests.get(f"{base}/v1/models", timeout=10)
        assert m.status_code == 200 and m.json()["data"][0]["id"] == "nemochonk-test"

        # 2. Non-streaming chat completion
        r1 = requests.post(
            f"{base}/v1/chat/completions",
            json={
                "model": "nemochonk-test",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=30,
        )
        assert r1.status_code == 200
        j1 = r1.json()
        assert j1["object"] == "chat.completion"
        assert j1["usage"]["completion_tokens"] > 0
        nonstream_text = j1["choices"][0]["message"]["content"]

        # 3. Streaming SSE chat completion (same prompt -> identical greedy output + valid SSE framing)
        r2 = requests.post(
            f"{base}/v1/chat/completions",
            json={
                "model": "nemochonk-test",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            stream=True,
            timeout=30,
        )
        assert r2.status_code == 200
        assert "text/event-stream" in r2.headers["Content-Type"]
        chunks = []
        saw_done = False
        saw_usage = False
        for raw_ln in r2.iter_lines(decode_unicode=True):
            if not raw_ln or not raw_ln.startswith("data: "):
                continue
            payload = raw_ln[6:]
            if payload == "[DONE]":
                saw_done = True
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                saw_usage = True
            for ch in obj.get("choices", []):
                c = (ch.get("delta") or {}).get("content")
                if c:
                    chunks.append(c)
        assert saw_done
        assert saw_usage
        assert "".join(chunks) == nonstream_text

        # 4. Multi-turn follow-up over HTTP -> MUST reuse prefix KV/GDP cache across HTTP threads!
        r3 = requests.post(
            f"{base}/v1/chat/completions",
            json={
                "model": "nemochonk-test",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": nonstream_text},
                    {"role": "user", "content": "Follow up"},
                ],
                "max_tokens": 5,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=30,
        )
        assert r3.status_code == 200, r3.text
        j3 = r3.json()
        assert j3["mlx_paged_moe"]["prefix_reused_tokens"] > 0
    finally:
        server.shutdown()
        server.server_close()
        store.close()


def test_session_invalidates_kv_cache_on_exception(tmp_path: Path, monkeypatch):
    """P0 #12 regression: failed prefill/decode MUST invalidate mutated KV/GDP state."""
    import pytest

    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=5151)
    repack_mistral5_mxfp4(out_dir=packed_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    lm, store, paged = load_paged_mistral5(packed_dir, slots_per_layer=8, policy="slru")
    tok = _TinyDummyTokenizer()
    try:
        sess = ConversationSession(lm, tok, paged, prefill_chunk_size=16)
        p1 = [1, 3, 70, 80, 90, 4, 34, 35]
        s1 = None
        for d in sess.stream_from_token_ids(p1, max_tokens=4, sampling=SamplingConfig(temp=0.0)):
            if d.stats is not None:
                s1 = d.stats
        assert s1 is not None
        assert sess.cached_context_tokens > 0

        # Inject an exception right after incremental prefill mutates the KV cache in-place!
        orig_prefill = sess._prefill_chunks

        def _failing_prefill(delta_ids, cache):
            orig_prefill(delta_ids, cache)
            raise RuntimeError("injected GPU failure after KV mutation")

        monkeypatch.setattr(sess, "_prefill_chunks", _failing_prefill)
        p2 = p1 + s1["generated_ids"] + [2, 3, 100, 110, 4, 34, 35]
        with pytest.raises(RuntimeError, match="injected GPU failure"):
            list(sess.stream_from_token_ids(p2, max_tokens=4, sampling=SamplingConfig(temp=0.0)))

        # Cache MUST be invalidated so next request does NOT reuse drifted KV state!
        assert sess.cached_context_tokens == 0
        monkeypatch.setattr(sess, "_prefill_chunks", orig_prefill)

        s_after = None
        for d in sess.stream_from_token_ids(p2, max_tokens=6, sampling=SamplingConfig(temp=0.0)):
            if d.stats is not None:
                s_after = d.stats
        assert s_after is not None
        assert s_after["prefix_reused_tokens"] == 0

        # Compare bit-exact against a clean reset session
        sess.reset()
        s_clean = None
        for d in sess.stream_from_token_ids(p2, max_tokens=6, sampling=SamplingConfig(temp=0.0)):
            if d.stats is not None:
                s_clean = d.stats
        assert s_clean is not None
        assert s_after["generated_ids"] == s_clean["generated_ids"]
    finally:
        store.close()


def test_stop_strings_earliest_match_and_server_hardening(tmp_path: Path, monkeypatch):
    """P1 #6/#7 regression: earliest stop-string resolution, /v1/completions SSE 'text' field,
    default sampling flags, 400/413 validation, no wildcard CORS by default, and orderly shutdown."""
    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=6161)
    repack_mistral5_mxfp4(out_dir=packed_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    lm, store, paged = load_paged_mistral5(packed_dir, slots_per_layer=8, policy="slru")

    class _WordTok(_TinyDummyTokenizer):
        def decode(self, ids) -> str:
            return "".join("hello" if int(i) == 77 else "x" for i in ids if int(i) not in (1, 2, 3, 4, 34, 35))

    tok = _WordTok()
    sess = ConversationSession(lm, tok, paged, prefill_chunk_size=16)

    # 1. Earliest stop-string match: token 77 -> "hello", stop=["lo", "el"] MUST emit "h", NOT "hel"!
    monkeypatch.setattr("mlx_paged_moe.session.sample_next_token", lambda logits, cfg, gen=None: 77)
    deltas = list(
        sess.stream_from_token_ids([1, 3, 65, 4, 34, 35], max_tokens=4, stop=["lo", "el"], reuse_kv_cache=False)
    )
    final_s = deltas[-1].stats
    assert final_s is not None
    assert final_s["content"] == "h"
    assert final_s["finish_reason"] == "stop"

    # 2. Server hardening: /v1/completions SSE uses "text" (not "delta"), 400/413 checks, no wildcard CORS
    server = create_openai_server(
        sess,
        paged,
        host="127.0.0.1",
        port=0,
        model_name="nemochonk-hardened",
        default_sampling=SamplingConfig(temp=0.0, top_k=5, min_p=0.1, repetition_penalty=1.05, seed=7),
        max_body_bytes=1024,
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # No wildcard CORS header by default
        h = requests.get(f"{base}/health", timeout=10)
        assert h.status_code == 200
        assert "Access-Control-Allow-Origin" not in h.headers

        # Oversized body -> 413
        big = requests.post(
            f"{base}/v1/completions",
            data=("{" + " " * 1500 + "}").encode("utf-8"),
            headers={"Content-Type": "application/json"},
            timeout=10,
        )
        assert big.status_code == 413

        # Invalid max_tokens -> 400 JSON error (not 500 or raw traceback)
        bad = requests.post(
            f"{base}/v1/completions",
            json={"prompt": "hi", "max_tokens": -5},
            timeout=10,
        )
        assert bad.status_code == 400

        # Invalid chat messages=[null] -> clean 400 JSON error (never uncaught AttributeError!)
        bad_msg = requests.post(
            f"{base}/v1/chat/completions",
            json={"messages": [None], "max_tokens": 4},
            timeout=10,
        )
        assert bad_msg.status_code == 400
        assert "messages[0]" in bad_msg.json()["error"]["message"]

        # Interrupted / cancelled non-streaming turn MUST return 503 (never empty HTTP 200!)
        orig_stream = sess.stream_from_token_ids

        def _cancelled_stream(*args, **kwargs):
            from mlx_paged_moe.session import StreamDelta
            yield StreamDelta(finish_reason="cancelled", stats={"finish_reason": "cancelled", "content": ""})

        monkeypatch.setattr(sess, "stream_from_token_ids", _cancelled_stream)
        r_cancel = requests.post(
            f"{base}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": False},
            timeout=10,
        )
        assert r_cancel.status_code == 503
        monkeypatch.setattr(sess, "stream_from_token_ids", orig_stream)

        # Executor shutdown race -> MUST return HTTP 503 (non-stream) and SSE error code 503 (stream), never 500!
        from concurrent.futures import ThreadPoolExecutor

        def _shutting_down_submit(self, *args, **kwargs):
            raise RuntimeError("cannot schedule new futures after shutdown")

        with monkeypatch.context() as mp:
            mp.setattr(ThreadPoolExecutor, "submit", _shutting_down_submit)
            r_race = requests.post(
                f"{base}/v1/completions",
                json={"prompt": "hi", "max_tokens": 2, "stream": False},
                timeout=10,
            )
            assert r_race.status_code == 503

            r_race_sse = requests.post(
                f"{base}/v1/completions",
                json={"prompt": "hi", "max_tokens": 2, "stream": True},
                stream=True,
                timeout=10,
            )
            assert r_race_sse.status_code == 200
            race_events = [
                json.loads(ln[6:])
                for ln in r_race_sse.iter_lines(decode_unicode=True)
                if ln and ln.startswith("data: ") and ln[6:] != "[DONE]"
            ]
            assert any((ev.get("error") or {}).get("code") == 503 for ev in race_events)

        # Streaming /v1/completions final chunk MUST use "text": "" (never "delta")
        r_sse = requests.post(
            f"{base}/v1/completions",
            json={"prompt": "hi", "max_tokens": 2, "stream": True},
            stream=True,
            timeout=30,
        )
        assert r_sse.status_code == 200
        events = []
        for raw_ln in r_sse.iter_lines(decode_unicode=True):
            if raw_ln and raw_ln.startswith("data: "):
                p = raw_ln[6:]
                if p == "[DONE]":
                    break
                events.append(json.loads(p))
        assert len(events) >= 2
        final_choice = events[-1]["choices"][0]
        assert "text" in final_choice and "delta" not in final_choice
        assert final_choice["finish_reason"] in ("stop", "length")
    finally:
        server.shutdown()
        server.server_close()
        store.close()
