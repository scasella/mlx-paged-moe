"""Multi-turn KV/GDP + SLRU prefix-cached session engine and streaming Tekken detokenizer."""

from __future__ import annotations

from dataclasses import dataclass
import base64
import json
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import mlx.core as mx

from .paged_experts import PagedMXFP4Experts, aggregate_cache_stats, prefill_layer_streaming, reset_cache_stats
from .sampling import SamplingConfig, sample_next_token


def _require_strict_int_val(val: Any, label: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f"Expected integer for {label}, got {val!r} ({type(val).__name__})")
    return val


def validate_tekken_dict(
    raw: Any,
    *,
    model_vocab_size: int | None = None,
    source: str = "tekken.json",
) -> tuple[dict[str, Any], int, int, dict[str, int], int]:
    """Strictly validate a decoded tekken.json dict against optional model vocab_size.

    Shared by both `repack.py` (preflight before `--force`) and `TekkenChatTokenizer` (runtime load).
    Returns `(config, default_vocab_size, default_num_special_tokens, special_map, required_vocab_size)`.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: tekken.json must decode to a JSON object")
    cfg = raw.get("config")
    if not isinstance(cfg, dict):
        raise ValueError(f"{source}: 'config' must be a JSON object")

    if model_vocab_size is not None:
        model_vocab_size = _require_strict_int_val(model_vocab_size, f"{source}: model_vocab_size")
        if model_vocab_size <= 0:
            raise ValueError(f"{source}: model_vocab_size must be > 0, got {model_vocab_size}")

    vocab_size = _require_strict_int_val(cfg.get("default_vocab_size"), f"{source}: config.default_vocab_size")
    if vocab_size <= 0:
        raise ValueError(f"{source}: config.default_vocab_size must be > 0, got {vocab_size}")
    if model_vocab_size is not None and vocab_size > model_vocab_size:
        raise ValueError(
            f"{source}: config.default_vocab_size ({vocab_size}) exceeds model vocab_size ({model_vocab_size})"
        )
    required_vocab_size = vocab_size

    if "num_vocab_tokens" in cfg:
        num_vocab_tokens = _require_strict_int_val(cfg.get("num_vocab_tokens"), f"{source}: config.num_vocab_tokens")
        if num_vocab_tokens <= 0:
            raise ValueError(f"{source}: config.num_vocab_tokens must be > 0, got {num_vocab_tokens}")
        if model_vocab_size is not None and num_vocab_tokens > model_vocab_size:
            raise ValueError(
                f"{source}: config.num_vocab_tokens ({num_vocab_tokens}) exceeds model vocab_size ({model_vocab_size})"
            )
        required_vocab_size = max(required_vocab_size, num_vocab_tokens)

    n_special = _require_strict_int_val(
        cfg.get("default_num_special_tokens", 1000), f"{source}: config.default_num_special_tokens"
    )
    if n_special < 0 or n_special > vocab_size:
        raise ValueError(
            f"{source}: config.default_num_special_tokens ({n_special}) out of range [0, {vocab_size}]"
        )

    pattern = cfg.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"{source}: config.pattern must be a non-empty string")

    special_map: dict[str, int] = {}
    if "special_tokens" in raw:
        special_tokens = raw["special_tokens"]
        if not isinstance(special_tokens, list):
            raise ValueError(f"{source}: 'special_tokens' must be a list, got {type(special_tokens).__name__}")
        seen_st_ranks: set[int] = set()
        for idx_st, st in enumerate(special_tokens):
            if not isinstance(st, dict) or not isinstance(st.get("token_str"), str):
                raise ValueError(f"{source}: special_tokens[{idx_st}] must be an object with str 'token_str'")
            rank = _require_strict_int_val(st.get("rank"), f"{source}: special_tokens[{idx_st}].rank")
            if rank < 0 or rank >= n_special:
                raise ValueError(
                    f"{source}: special_tokens[{idx_st}].rank ({rank}) out of range [0, {n_special})"
                )
            if model_vocab_size is not None and rank >= model_vocab_size:
                raise ValueError(
                    f"{source}: special_tokens[{idx_st}].rank ({rank}) >= model vocab_size ({model_vocab_size})"
                )
            if rank in seen_st_ranks:
                raise ValueError(f"{source}: duplicate special_tokens rank {rank}")
            seen_st_ranks.add(rank)
            special_map[st["token_str"]] = rank
            required_vocab_size = max(required_vocab_size, rank + 1)

    vocab = raw.get("vocab")
    if not isinstance(vocab, list):
        raise ValueError(f"{source}: 'vocab' must be a list")
    vocab_n = vocab_size - n_special
    if vocab_n > 0 and len(vocab) < vocab_n:
        raise ValueError(f"{source}: vocab length ({len(vocab)}) < required ({vocab_n})")
    max_total_rank = (model_vocab_size - n_special) if model_vocab_size is not None else vocab_n
    seen_v_ranks: set[int] = set()
    for idx_v, entry in enumerate(vocab):
        if not isinstance(entry, dict) or not isinstance(entry.get("token_bytes"), str):
            raise ValueError(f"{source}: vocab[{idx_v}] must be an object with str 'token_bytes'")
        rank = _require_strict_int_val(entry.get("rank"), f"{source}: vocab[{idx_v}].rank")
        if idx_v < vocab_n:
            if rank < 0 or rank >= vocab_n:
                raise ValueError(
                    f"{source}: vocab[{idx_v}].rank ({rank}) out of range [0, {vocab_n}) "
                    f"(token ID {n_special + rank} >= default_vocab_size {vocab_size})"
                )
            if rank in seen_v_ranks:
                raise ValueError(f"{source}: duplicate active vocab rank {rank}")
            seen_v_ranks.add(rank)
        elif rank < 0 or rank >= max_total_rank:
            raise ValueError(
                f"{source}: vocab[{idx_v}].rank ({rank}) out of range [0, {max_total_rank})"
            )
        required_vocab_size = max(required_vocab_size, n_special + rank + 1)
        try:
            base64.b64decode(entry["token_bytes"], validate=True)
        except Exception as exc:
            raise ValueError(f"{source}: vocab[{idx_v}].token_bytes is invalid base64: {exc}") from exc

    return cfg, vocab_size, n_special, special_map, required_vocab_size


class TekkenChatTokenizer:
    """Zero-friction Tekken tokenizer wrapper supporting mistral-common + tiktoken fallback."""

    def __init__(self, tekken_path: Path, *, model_vocab_size: int | None = None):
        tekken_path = Path(tekken_path)
        self.eos_id = 2
        self.bos_id = 1
        raw = json.loads(tekken_path.read_text())

        # Auto-discover sibling params.json vocab_size when not supplied explicitly so runtime
        # tokenizer initialization always enforces embedding-table token ID bounds!
        if model_vocab_size is None:
            params_path = tekken_path.parent / "params.json"
            if params_path.is_file():
                params_obj = json.loads(params_path.read_text())
                if isinstance(params_obj, dict) and "vocab_size" in params_obj:
                    model_vocab_size = _require_strict_int_val(
                        params_obj["vocab_size"], f"{params_path}: vocab_size"
                    )

        cfg, vocab_size, n_special, self.special_map, required_vocab_size = validate_tekken_dict(
            raw, model_vocab_size=model_vocab_size, source=str(tekken_path)
        )
        self.vocab_size = vocab_size
        self.model_vocab_size = model_vocab_size
        self.required_vocab_size = required_vocab_size
        self.think_start_id = self.special_map.get("[THINK]")
        self.think_end_id = self.special_map.get("[/THINK]")
        self.inst_id = self.special_map.get("[INST]")
        self.einst_id = self.special_map.get("[/INST]")
        self.sys_start_id = self.special_map.get("[SYSTEM_PROMPT]")
        self.sys_end_id = self.special_map.get("[/SYSTEM_PROMPT]")

        vocab = raw["vocab"]
        vocab_n = vocab_size - n_special

        try:
            from mistral_common.tokens.tokenizers.tekken import Tekkenizer

            self._impl = Tekkenizer.from_file(str(tekken_path))
            self._mode = "mistral_common"
            self.eos_id = int(self._impl.eos_id)
            self.bos_id = int(self._impl.bos_id)
            self.n_words = int(getattr(self._impl, "n_words", vocab_size))
        except Exception:
            import tiktoken

            ranks: dict[bytes, int] = {
                base64.b64decode(entry["token_bytes"]): entry["rank"] for entry in vocab[:vocab_n]
            }
            self._n_special = n_special
            self._impl = tiktoken.Encoding(
                name="tekken_fallback",
                pat_str=cfg["pattern"],
                mergeable_ranks=ranks,
                special_tokens={},
            )
            self._mode = "tiktoken"
            self.n_words = vocab_size

        limit = model_vocab_size if model_vocab_size is not None else vocab_size
        if self.bos_id < 0 or self.bos_id >= limit:
            raise ValueError(f"{tekken_path}: tokenizer bos_id ({self.bos_id}) out of range [0, {limit})")
        if self.eos_id < 0 or self.eos_id >= limit:
            raise ValueError(f"{tekken_path}: tokenizer eos_id ({self.eos_id}) out of range [0, {limit})")
        if self.n_words > limit:
            raise ValueError(f"{tekken_path}: tokenizer n_words ({self.n_words}) exceeds vocab limit ({limit})")
        self.required_vocab_size = max(
            self.required_vocab_size, self.n_words, self.bos_id + 1, self.eos_id + 1
        )

    def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
        if not text:
            return [self.bos_id] if add_bos else []
        if self._mode == "mistral_common":
            return list(self._impl.encode(text, bos=add_bos, eos=False))
        ids = [t + self._n_special for t in self._impl.encode(text, disallowed_special=())]
        return ([self.bos_id] + ids) if add_bos else ids

    def encode_chat(self, user_text: str, *, skip_think: bool = True) -> list[int]:
        return self.encode_messages([{"role": "user", "content": user_text}], enable_thinking=not skip_think)

    def encode_messages(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        enable_thinking: bool = False,
    ) -> list[int]:
        """Encode OpenAI-style chat messages using Mistral Tekken special tokens.

        Produces strict prefix-extending token IDs across turns whenever prior assistant
        replies (and optional `reasoning_content`) are preserved, enabling O(delta)
        multi-turn GDP + DSA KV cache reuse with zero re-prefill.
        """
        for idx_m, m in enumerate(messages):
            if not isinstance(m, dict):
                raise ValueError(f"messages[{idx_m}] must be a dict, got {type(m).__name__}")
        if self.inst_id is None or self.einst_id is None:
            joined = "\n".join(f"{m.get('role', 'user')}: {self._flatten_content(m.get('content', ''))}" for m in messages)
            return self.encode(joined, add_bos=True)

        ids: list[int] = [self.bos_id]
        # Gather leading system prompt(s)
        sys_parts: list[str] = []
        idx = 0
        while idx < len(messages) and messages[idx].get("role") == "system":
            txt = self._flatten_content(messages[idx].get("content", ""))
            if txt:
                sys_parts.append(txt)
            idx += 1

        if sys_parts:
            sys_text = "\n\n".join(sys_parts)
            if self.sys_start_id is not None and self.sys_end_id is not None:
                ids.extend([self.sys_start_id] + self.encode(sys_text, add_bos=False) + [self.sys_end_id])
            else:
                # Fallback if tokenizer has no explicit system tags
                ids.extend(self.encode(sys_text + "\n\n", add_bos=False))

        for msg in messages[idx:]:
            role = msg.get("role", "user")
            content = self._flatten_content(msg.get("content", ""))
            if role == "user":
                ids.extend([self.inst_id] + self.encode(content, add_bos=False) + [self.einst_id])
            elif role == "assistant":
                reasoning = msg.get("reasoning_content")
                if self.think_start_id is not None and self.think_end_id is not None:
                    if reasoning:
                        ids.extend(
                            [self.think_start_id]
                            + self.encode(str(reasoning), add_bos=False)
                            + [self.think_end_id]
                        )
                    elif not enable_thinking:
                        ids.extend([self.think_start_id, self.think_end_id])
                ids.extend(self.encode(content, add_bos=False))
                ids.append(self.eos_id)
            elif role == "system":
                if self.sys_start_id is not None and self.sys_end_id is not None:
                    ids.extend([self.sys_start_id] + self.encode(content, add_bos=False) + [self.sys_end_id])
                else:
                    ids.extend([self.inst_id] + self.encode(content, add_bos=False) + [self.einst_id])

        # Close prompt for generation
        if self.think_start_id is not None and self.think_end_id is not None:
            if not enable_thinking:
                ids.extend([self.think_start_id, self.think_end_id])
        return ids

    @staticmethod
    def _flatten_content(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return str(content)

    def decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        if self._mode == "mistral_common":
            return self._impl.decode(list(ids))
        return self._impl.decode([int(i) - self._n_special for i in ids if int(i) >= self._n_special])


@dataclass
class StreamDelta:
    content: str = ""
    reasoning: str = ""
    token_id: int | None = None
    finish_reason: str | None = None
    stats: dict[str, Any] | None = None


class _IncrementalChannelDecoder:
    """UTF-8-safe incremental detokenizer splitting `[THINK] ... [/THINK]` vs content."""

    def __init__(self, tok: TekkenChatTokenizer, *, start_in_think: bool = False):
        self.tok = tok
        self.in_think = start_in_think
        self._buf_ids: list[int] = []
        self._emitted_text = ""

    def push(self, token_id: int) -> tuple[str, str]:
        """Return `(content_delta, reasoning_delta)` for a single generated token ID."""
        if self.tok.think_start_id is not None and token_id == self.tok.think_start_id:
            self.in_think = True
            self._buf_ids.clear()
            self._emitted_text = ""
            return "", ""
        if self.tok.think_end_id is not None and token_id == self.tok.think_end_id:
            self.in_think = False
            self._buf_ids.clear()
            self._emitted_text = ""
            return "", ""

        self._buf_ids.append(token_id)
        decoded = self.tok.decode(self._buf_ids)
        # Hold back incomplete trailing UTF-8 replacement char `\ufffd` until completing byte arrives
        if decoded.endswith("\ufffd"):
            return "", ""
        if decoded.startswith(self._emitted_text):
            delta = decoded[len(self._emitted_text) :]
            self._emitted_text = decoded
        else:
            delta = decoded
            self._emitted_text = decoded
        if not delta:
            return "", ""
        return ("", delta) if self.in_think else (delta, "")


class ConversationSession:
    """Thread-safe multi-turn Mistral 5 inference engine with prefix-matched KV/GDP + SLRU reuse."""

    def __init__(
        self,
        lm: Any,
        tok: TekkenChatTokenizer,
        paged: list[PagedMXFP4Experts],
        *,
        prefill_chunk_size: int = 1024,
    ):
        self.lm = lm
        self.tok = tok
        self.paged = paged
        self.prefill_chunk_size = max(1, int(prefill_chunk_size))
        self._model_vocab_size: int | None = None
        lm_args = getattr(lm, "args", None)
        raw_mvs = getattr(lm_args, "vocab_size", None)
        if isinstance(raw_mvs, int) and not isinstance(raw_mvs, bool) and raw_mvs > 0:
            self._model_vocab_size = raw_mvs
        else:
            embed = getattr(getattr(lm, "model", None), "embed_tokens", None)
            embed_w = getattr(embed, "weight", None)
            if embed_w is not None and len(getattr(embed_w, "shape", ())) >= 1:
                self._model_vocab_size = int(embed_w.shape[0])
        if self._model_vocab_size is not None:
            for attr in ("vocab_size", "n_words", "required_vocab_size"):
                tok_vs = getattr(tok, attr, None)
                if isinstance(tok_vs, int) and not isinstance(tok_vs, bool) and tok_vs > self._model_vocab_size:
                    raise ValueError(
                        f"Tokenizer {attr} ({tok_vs}) exceeds model vocab_size ({self._model_vocab_size})"
                    )
            for label, tid in (("bos_id", getattr(tok, "bos_id", None)), ("eos_id", getattr(tok, "eos_id", None))):
                if isinstance(tid, int) and (tid < 0 or tid >= self._model_vocab_size):
                    raise ValueError(f"Tokenizer {label} ({tid}) out of range [0, {self._model_vocab_size})")
            for st_name, st_id in (getattr(tok, "special_map", None) or {}).items():
                if isinstance(st_id, int) and (st_id < 0 or st_id >= self._model_vocab_size):
                    raise ValueError(
                        f"Tokenizer special token {st_name!r} ID ({st_id}) out of range [0, {self._model_vocab_size})"
                    )
        self._lock = threading.Lock()
        self._cache: list[Any] | None = None
        self._cached_token_ids: list[int] = []
        self._pending_next_logits: mx.array | None = None

    def reset(self) -> None:
        """Clear KV + GDP recurrent state (preserves warmed 28-layer L1 SLRU expert cache!)."""
        with self._lock:
            self._cache = None
            self._cached_token_ids = []
            self._pending_next_logits = None

    @property
    def cached_context_tokens(self) -> int:
        return len(self._cached_token_ids)

    def _prefill_chunks(self, token_ids: list[int], cache: list[Any]) -> mx.array:
        """Single-pass layer-streaming prefill (1x slab pass + F_NOCACHE isolation + logits_to_keep=1)."""
        return prefill_layer_streaming(
            self.lm, token_ids, cache, attn_chunk_size=self.prefill_chunk_size
        )

    def stream_from_token_ids(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 512,
        sampling: SamplingConfig | None = None,
        stop: Sequence[str] | None = None,
        reuse_kv_cache: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[StreamDelta]:
        """Stream generated deltas from exact `prompt_ids`, reusing GDP/KV cache on prefix match."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if self._model_vocab_size is not None:
            for idx_t, tid in enumerate(prompt_ids):
                if tid < 0 or tid >= self._model_vocab_size:
                    raise ValueError(
                        f"prompt_ids[{idx_t}]={tid} out of range [0, {self._model_vocab_size})"
                    )
        cfg = sampling or SamplingConfig()
        stop_seqs = [s for s in (stop or ()) if s]
        max_stop_len = max((len(s) for s in stop_seqs), default=0)

        with self._lock:
            if cfg.seed is not None:
                mx.random.seed(int(cfg.seed))

            reset_cache_stats(self.paged)
            t0 = time.perf_counter()

            # Check strict prefix match against cached GDP + DSA state
            prefix_reused = 0
            if (
                reuse_kv_cache
                and self._cache is not None
                and len(self._cached_token_ids) > 0
                and len(prompt_ids) > len(self._cached_token_ids)
                and prompt_ids[: len(self._cached_token_ids)] == self._cached_token_ids
            ):
                cache = self._cache
                prefix_reused = len(self._cached_token_ids)
                delta_ids = prompt_ids[prefix_reused:]
            else:
                cache = self.lm.make_cache()
                self._cache = cache
                self._cached_token_ids = []
                delta_ids = list(prompt_ids)

            try:
                logits = self._prefill_chunks(delta_ids, cache)
                self._cached_token_ids = list(prompt_ids)
                pf_stats = aggregate_cache_stats(self.paged)

                reset_cache_stats(self.paged)
                decoder = _IncrementalChannelDecoder(self.tok, start_in_think=False)
                generated_ids: list[int] = []
                pending_content = ""
                full_content = ""
                full_reasoning = ""
                finish_reason = "length"
                decode_steps = 0

                nxt = sample_next_token(logits, cfg, generated_ids)
                t_prefill = time.perf_counter() - t0
                t_dec0 = time.perf_counter()

                for step in range(max_tokens):
                    if cancel_event is not None and cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
                    if nxt == self.tok.eos_id:
                        finish_reason = "stop"
                        break

                    generated_ids.append(nxt)
                    c_delta, r_delta = decoder.push(nxt)
                    if r_delta:
                        full_reasoning += r_delta

                    hit_stop = False
                    if c_delta:
                        if stop_seqs:
                            pending_content += c_delta
                            # Resolve earliest match across ALL stop sequences (not caller order!)
                            best_pos = -1
                            for s in stop_seqs:
                                pos = pending_content.find(s)
                                if pos != -1 and (best_pos == -1 or pos < best_pos):
                                    best_pos = pos
                            if best_pos != -1:
                                emit_now = pending_content[:best_pos]
                                pending_content = ""
                                if emit_now:
                                    full_content += emit_now
                                    yield StreamDelta(content=emit_now, reasoning=r_delta, token_id=nxt)
                                    r_delta = ""
                                elif r_delta:
                                    yield StreamDelta(content="", reasoning=r_delta, token_id=nxt)
                                    r_delta = ""
                                hit_stop = True
                                finish_reason = "stop"
                            if not hit_stop and len(pending_content) > max_stop_len:
                                safe_n = len(pending_content) - max_stop_len
                                emit_now = pending_content[:safe_n]
                                pending_content = pending_content[safe_n:]
                                full_content += emit_now
                                yield StreamDelta(content=emit_now, reasoning=r_delta, token_id=nxt)
                            elif not hit_stop and r_delta:
                                yield StreamDelta(content="", reasoning=r_delta, token_id=nxt)
                        else:
                            full_content += c_delta
                            yield StreamDelta(content=c_delta, reasoning=r_delta, token_id=nxt)
                    elif r_delta:
                        yield StreamDelta(content="", reasoning=r_delta, token_id=nxt)

                    if hit_stop:
                        break

                    # Advance GDP + DSA cache with `nxt` (always record in `_cached_token_ids`!)
                    if step + 1 < max_tokens:
                        if cancel_event is not None and cancel_event.is_set():
                            finish_reason = "cancelled"
                            break
                        out = self.lm(
                            mx.array([[nxt]], dtype=mx.int32),
                            cache=cache,
                            logits_to_keep=1,
                        )
                        decode_steps += 1
                        self._cached_token_ids.append(nxt)
                        nxt = sample_next_token(out.logits[:, -1, :], cfg, generated_ids)
            except BaseException:
                # Invalidate in-place mutated GDP/KV state so a failed turn can NEVER corrupt prefix reuse!
                self._cache = None
                self._cached_token_ids = []
                raise

            # Flush any remaining buffered content that did not match a stop string
            if pending_content:
                full_content += pending_content
                yield StreamDelta(content=pending_content)
                pending_content = ""

            t_dec = time.perf_counter() - t_dec0
            dec_stats = aggregate_cache_stats(self.paged)
            dec_tps = round(decode_steps / t_dec, 2) if (decode_steps > 0 and t_dec > 0.0) else 0.0
            stats = {
                "prompt_tokens": len(prompt_ids),
                "prefix_reused_tokens": prefix_reused,
                "prefill_delta_tokens": len(delta_ids),
                "gen_tokens": len(generated_ids),
                "decode_steps": decode_steps,
                "ttft_s": round(t_prefill, 3),
                "prefill_s": round(t_prefill, 3),
                "prefill_tok_s": round(len(delta_ids) / max(t_prefill, 1e-4), 2),
                "decode_s": round(t_dec, 3),
                "decode_tok_s": dec_tps,
                "peak_metal_gib": round(mx.get_peak_memory() / (1 << 30), 3),
                "active_metal_gib": round(mx.get_active_memory() / (1 << 30), 3),
                "prefill_cache_stats": pf_stats,
                "cache_stats": dec_stats,
                "finish_reason": finish_reason,
                "content": full_content,
                "reasoning_content": full_reasoning,
                "generated_ids": generated_ids,
            }
            yield StreamDelta(finish_reason=finish_reason, stats=stats)

    def stream_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int = 512,
        sampling: SamplingConfig | None = None,
        enable_thinking: bool = False,
        stop: Sequence[str] | None = None,
        reuse_kv_cache: bool = True,
    ) -> Iterator[StreamDelta]:
        prompt_ids = self.tok.encode_messages(messages, enable_thinking=enable_thinking)
        yield from self.stream_from_token_ids(
            prompt_ids,
            max_tokens=max_tokens,
            sampling=sampling,
            stop=stop,
            reuse_kv_cache=reuse_kv_cache,
        )
