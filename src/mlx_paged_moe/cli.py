"""CLI for mlx-paged-moe: pack, generate, chat, serve, and bench on Apple Silicon."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

from .paged_experts import aggregate_cache_stats, load_paged_mistral5, prefill_layer_streaming, reset_cache_stats
from .repack import repack_mistral5_mxfp4
from .sampling import SamplingConfig
from .server import create_openai_server
from .session import ConversationSession, TekkenChatTokenizer


def greedy_generate(
    lm: Any,
    tok: TekkenChatTokenizer,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    stream_stdout: bool = False,
    sampling: SamplingConfig | None = None,
    prefill_chunk_size: int = 1024,
) -> dict[str, Any]:
    """Run chunked prefill + decode on a paged Mistral 5 LanguageModel with exact timing.

    Uses `logits_to_keep=1` and `skip_logits=True` on non-final chunks so 4k-32k prefill
    never allocates multi-GiB throwaway `(1, T, 262144)` FP32 logits.
    """
    from .sampling import sample_next_token

    cfg = sampling or SamplingConfig()
    if cfg.seed is not None:
        mx.random.seed(int(cfg.seed))

    cache = lm.make_cache()
    t0 = time.perf_counter()
    logits = prefill_layer_streaming(lm, prompt_ids, cache, attn_chunk_size=prefill_chunk_size)
    nxt = sample_next_token(logits, cfg)
    t_prefill = time.perf_counter() - t0

    generated: list[int] = []
    emitted_text = ""
    decode_steps = 0
    finish_reason = "length"
    t_dec0 = time.perf_counter()
    for step in range(max_tokens):
        if nxt == tok.eos_id:
            finish_reason = "stop"
            break
        generated.append(nxt)
        if stream_stdout:
            decoded = tok.decode(generated)
            if not decoded.endswith("\ufffd") and decoded.startswith(emitted_text):
                delta = decoded[len(emitted_text) :]
                emitted_text = decoded
                if delta:
                    print(delta, end="", flush=True)
        if step + 1 < max_tokens:
            out = lm(mx.array([[nxt]], dtype=mx.int32), cache=cache, logits_to_keep=1)
            decode_steps += 1
            nxt = sample_next_token(out.logits[:, -1, :], cfg, generated)
    t_dec = time.perf_counter() - t_dec0
    if stream_stdout:
        print("", flush=True)

    dec_tps = round(decode_steps / t_dec, 2) if (decode_steps > 0 and t_dec > 0.0) else 0.0
    return {
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": len(generated),
        "decode_steps": decode_steps,
        "finish_reason": finish_reason,
        "ttft_s": round(t_prefill, 3),
        "prefill_s": round(t_prefill, 3),
        "prefill_tok_s": round(len(prompt_ids) / max(t_prefill, 1e-4), 2),
        "decode_s": round(t_dec, 3),
        "decode_tok_s": dec_tps,
        "peak_metal_gib": round(mx.get_peak_memory() / (1 << 30), 3),
        "active_metal_gib": round(mx.get_active_memory() / (1 << 30), 3),
        "text": tok.decode(generated),
    }


def _add_model_and_sampling_args(sp: argparse.ArgumentParser, *, default_max_tokens: int = 512) -> None:
    sp.add_argument("--model-dir", required=True, help="Packed mlx-paged-moe model directory")
    sp.add_argument("--max-tokens", type=int, default=default_max_tokens)
    sp.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    sp.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top-p (active when --temp > 0)")
    sp.add_argument("--top-k", type=int, default=0, help="Top-k sampling (0 = disabled)")
    sp.add_argument("--min-p", type=float, default=0.0, help="Min-p probability threshold (0 = disabled)")
    sp.add_argument("--repetition-penalty", type=float, default=1.0)
    sp.add_argument("--seed", type=int, default=None)
    sp.add_argument("--slots", type=int, default=None, help="Per-layer L1 SLRU expert cache slots (auto if omitted)")
    sp.add_argument("--max-vram-gib", type=float, default=None)
    sp.add_argument("--policy", choices=("slru", "lru"), default="slru")
    sp.add_argument("--no-prefetch", action="store_true")
    sp.add_argument("--no-lookahead", action="store_true", help="Disable cross-layer speculative router prefetch")
    sp.add_argument("--no-pressure-governor", action="store_true", help="Disable live macOS memory-pressure SLRU throttling")
    sp.add_argument("--nocache", action="store_true", help="Set macOS F_NOCACHE on slab reads (disables L2 UBC)")
    sp.add_argument("--think", action="store_true", help="Enable [THINK] reasoning chains")
    sp.add_argument("--prefill-chunk-size", type=int, default=1024)


def _run_interactive_chat(
    session: ConversationSession,
    paged: list[Any],
    *,
    system_prompt: str | None,
    sampling: SamplingConfig,
    max_tokens: int,
    enable_thinking: bool,
) -> None:
    tok = session.tok
    use_color = sys.stdout.isatty()
    DIM = "\033[2;3m" if use_color else ""
    CYAN = "\033[36m" if use_color else ""
    GRAY = "\033[90m" if use_color else ""
    RESET = "\033[0m" if use_color else ""

    # Track exact raw token history so multi-turn KV/GDP cache reuse hits 100% every turn!
    history_ids: list[int] = [tok.bos_id]
    if system_prompt:
        if tok.sys_start_id is not None and tok.sys_end_id is not None:
            history_ids.extend([tok.sys_start_id] + tok.encode(system_prompt, add_bos=False) + [tok.sys_end_id])
        else:
            history_ids.extend(tok.encode(system_prompt + "\n\n", add_bos=False))

    print(
        f"{CYAN}mlx-paged-moe interactive chat{RESET} "
        f"(slots/layer={paged[0].cache.capacity}, temp={sampling.temp}, top_p={sampling.top_p}, "
        f"think={'on' if enable_thinking else 'off'})",
        flush=True,
    )
    print(f"{GRAY}Commands: /reset  /stats  /think on|off  /temp <v>  /top-p <v>  /quit{RESET}\n", flush=True)

    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break
        if not user_text:
            continue
        if user_text in ("/quit", "/exit", "exit", "quit"):
            break
        if user_text == "/reset":
            session.reset()
            history_ids = [tok.bos_id]
            if system_prompt:
                if tok.sys_start_id is not None and tok.sys_end_id is not None:
                    history_ids.extend([tok.sys_start_id] + tok.encode(system_prompt, add_bos=False) + [tok.sys_end_id])
                else:
                    history_ids.extend(tok.encode(system_prompt + "\n\n", add_bos=False))
            print(f"{GRAY}[session reset — KV/GDP cleared, L1 SLRU expert cache kept warm]{RESET}\n")
            continue
        if user_text == "/stats":
            st = aggregate_cache_stats(paged)
            print(
                f"{GRAY}[ctx={session.cached_context_tokens} tok | active={mx.get_active_memory()/(1<<30):.2f}G | "
                f"peak={mx.get_peak_memory()/(1<<30):.2f}G | L1_cached={st['cached_experts']}/{st['capacity_total']}]{RESET}\n"
            )
            continue
        if user_text.startswith("/think"):
            parts = user_text.split()
            if len(parts) == 2 and parts[1].lower() in ("on", "off", "true", "false"):
                enable_thinking = parts[1].lower() in ("on", "true")
            else:
                enable_thinking = not enable_thinking
            print(f"{GRAY}[think={'on' if enable_thinking else 'off'}]{RESET}\n")
            continue
        if user_text.startswith("/temp "):
            try:
                sampling.temp = float(user_text.split()[1])
                print(f"{GRAY}[temp={sampling.temp}]{RESET}\n")
            except ValueError:
                print(f"{GRAY}[usage: /temp 0.6]{RESET}\n")
            continue
        if user_text.startswith("/top-p "):
            try:
                sampling.top_p = float(user_text.split()[1])
                print(f"{GRAY}[top_p={sampling.top_p}]{RESET}\n")
            except ValueError:
                print(f"{GRAY}[usage: /top-p 0.95]{RESET}\n")
            continue

        # Append user turn directly onto exact token history (100% prefix match -> zero re-prefill!)
        if tok.inst_id is not None and tok.einst_id is not None:
            turn_prefix = [tok.inst_id] + tok.encode(user_text, add_bos=False) + [tok.einst_id]
            if not enable_thinking and tok.think_start_id is not None and tok.think_end_id is not None:
                turn_prefix.extend([tok.think_start_id, tok.think_end_id])
        else:
            turn_prefix = tok.encode(f"\nUser: {user_text}\nAssistant: ", add_bos=False)

        prompt_ids = history_ids + turn_prefix
        in_think_print = False
        final_stats: dict[str, Any] = {}
        print(f"{CYAN}assistant>{RESET} ", end="", flush=True)
        for delta in session.stream_from_token_ids(
            prompt_ids,
            max_tokens=max_tokens,
            sampling=sampling,
            reuse_kv_cache=True,
        ):
            if delta.reasoning:
                if not in_think_print:
                    print(f"{DIM}<think>", end="", flush=True)
                    in_think_print = True
                print(delta.reasoning, end="", flush=True)
            if delta.content:
                if in_think_print:
                    print(f"</think>{RESET}\n", end="", flush=True)
                    in_think_print = False
                print(delta.content, end="", flush=True)
            if delta.stats is not None:
                final_stats = delta.stats
        if in_think_print:
            print(f"</think>{RESET}", end="", flush=True)
        print("", flush=True)

        gen_ids = final_stats.get("generated_ids", [])
        history_ids = prompt_ids + gen_ids + [tok.eos_id]
        st = final_stats.get("cache_stats") or {}
        print(
            f"{GRAY}[ctx={len(history_ids)}t | reused={final_stats.get('prefix_reused_tokens', 0)}t "
            f"delta={final_stats.get('prefill_delta_tokens', 0)}t ({final_stats.get('prefill_s', 0):.2f}s) | "
            f"{final_stats.get('gen_tokens', 0)}t @ {final_stats.get('decode_tok_s', 0):.2f} tok/s | "
            f"L1_hit={100*st.get('hit_rate', 0):.1f}% | peak={final_stats.get('peak_metal_gib', 0):.2f} GiB]{RESET}\n",
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="mlx-paged-moe", description="Native-MXFP4 2-tier SLRU NVMe-paged MoE for MLX")
    sub = p.add_subparsers(dest="cmd", required=True)

    pk = sub.add_parser("pack", help="Repack Mistral 5 / NemoChonk MXFP4 checkpoint into aligned slabs + quantized trunk")
    pk.add_argument("--repo", default=None, help="HuggingFace repo ID (HTTP-Range streaming by default)")
    pk.add_argument("--revision", default=None, help="Optional HuggingFace branch/tag/commit SHA to pin")
    pk.add_argument("--src-dir", default=None, help="Already-downloaded local checkpoint directory")
    pk.add_argument("--base-url", default=None, help="Direct HTTP(S) base URL serving consolidated shards")
    pk.add_argument("--out-dir", required=True, help="Output directory for slabs/ and trunk.safetensors")
    pk.add_argument("--force", action="store_true", help="Overwrite an existing completed pack or mismatched resume state")
    pk.add_argument("--http-range", action=argparse.BooleanOptionalAction, default=True, help="Stream shards via HTTP Range requests (default: True)")
    pk.add_argument("--http-workers", type=int, default=4, help="Parallel HTTP Range workers (default: 4)")
    pk.add_argument("--trunk-bits", type=int, default=6, choices=(0, 4, 6, 8), help="Dense trunk affine bits (0=BF16)")
    pk.add_argument("--embed-bits", type=int, default=8, choices=(0, 4, 6, 8))
    pk.add_argument("--lm-head-bits", type=int, default=8, choices=(0, 4, 6, 8))
    pk.add_argument("--group-size", type=int, default=64)
    pk.add_argument("--keep-shards", action="store_true", help="Do not delete downloaded HF shards after packing (only with --no-http-range)")

    for name in ("generate", "bench"):
        sp = sub.add_parser(name, help="Run single-turn generation or benchmark on a packed model")
        _add_model_and_sampling_args(sp, default_max_tokens=160)
        sp.add_argument("--prompt", default="Explain why dynamic SLRU beats static Hot-K caching for MoE offloading in 4 concise bullets.")

    ch = sub.add_parser("chat", help="Interactive multi-turn chat REPL with KV/GDP + SLRU cache reuse")
    _add_model_and_sampling_args(ch, default_max_tokens=1024)
    ch.add_argument("--system", default=None, help="Optional system prompt")

    sv = sub.add_parser("serve", help="Run a local OpenAI-compatible streaming HTTP server")
    _add_model_and_sampling_args(sv, default_max_tokens=1024)
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--model-name", default=None, help="Model ID advertised by /v1/models (defaults to model dir name)")
    sv.add_argument("--cors-origin", default=None, help="Optional Access-Control-Allow-Origin header (disabled by default)")
    sv.add_argument("--max-queue", type=int, default=8, help="Max concurrent/queued inference requests (default: 8)")

    args = p.parse_args(argv)
    if args.cmd == "pack":
        repack_mistral5_mxfp4(
            out_dir=Path(args.out_dir),
            src_dir=Path(args.src_dir) if args.src_dir else None,
            hf_repo=args.repo,
            base_url=args.base_url,
            revision=args.revision,
            force=args.force,
            http_range=args.http_range,
            http_workers=args.http_workers,
            trunk_bits=args.trunk_bits,
            embed_bits=args.embed_bits,
            lm_head_bits=args.lm_head_bits,
            group_size=args.group_size,
            delete_shards_after_pack=not args.keep_shards,
        )
        return

    model_dir = Path(args.model_dir)
    t_ld = time.perf_counter()
    lm, store, paged = load_paged_mistral5(
        model_dir,
        slots_per_layer=args.slots,
        max_vram_gib=args.max_vram_gib,
        policy=args.policy,
        prefetch_enabled=not args.no_prefetch,
        cross_layer_lookahead=not args.no_lookahead,
        pressure_governor=not args.no_pressure_governor,
        nocache=args.nocache,
    )
    tok = TekkenChatTokenizer(model_dir / "tekken.json")
    sampling = SamplingConfig(
        temp=args.temp,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    session = ConversationSession(lm, tok, paged, prefill_chunk_size=args.prefill_chunk_size)

    try:
        if args.cmd in ("generate", "bench"):
            prompt_ids = tok.encode_chat(args.prompt, skip_think=not args.think)
            reset_cache_stats(paged)
            res = greedy_generate(
                lm,
                tok,
                prompt_ids,
                max_tokens=args.max_tokens,
                stream_stdout=(args.cmd == "generate"),
                sampling=sampling,
                prefill_chunk_size=args.prefill_chunk_size,
            )
            res["cache_stats"] = aggregate_cache_stats(paged)
            print(json.dumps({k: v for k, v in res.items() if k != "text"}, indent=2))
            return

        if args.cmd == "chat":
            _run_interactive_chat(
                session,
                paged,
                system_prompt=args.system,
                sampling=sampling,
                max_tokens=args.max_tokens,
                enable_thinking=args.think,
            )
            return

        if args.cmd == "serve":
            model_name = args.model_name or model_dir.name
            server = create_openai_server(
                session,
                paged,
                host=args.host,
                port=args.port,
                model_name=model_name,
                default_sampling=sampling,
                default_max_tokens=args.max_tokens,
                default_thinking=args.think,
                cors_origin=args.cors_origin,
                max_queued_requests=args.max_queue,
            )
            print(
                f"[serve] Loaded {model_name} in {time.perf_counter() - t_ld:.2f}s | "
                f"SLRU={paged[0].cache.capacity} slots/layer | active={mx.get_active_memory()/(1<<30):.2f} GiB\n"
                f"[serve] OpenAI-compatible API listening on http://{args.host}:{args.port}/v1\n"
                f"[serve] Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions",
                flush=True,
            )

            def _stop_handler(_signum: int, _frame: Any) -> None:
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, _stop_handler)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\n[serve] Shutting down cleanly...", flush=True)
            finally:
                server.server_close()
    finally:
        store.close()


if __name__ == "__main__":
    main()
