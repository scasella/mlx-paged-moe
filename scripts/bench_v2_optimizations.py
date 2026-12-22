"""Live 95B M4 Pro benchmark for Attack #1 (hybrid mincore+mmap / prealloc pread)
and Attack #2 (single-pass layer-streaming prefill with F_NOCACHE L2 UBC + L1 SLRU isolation
across 4k, 8k, and 16k contexts with --think enabled).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_test_95b import _build_realistic_long_context, _phys_mem, _swap_usage

from mlx_paged_moe.cli import greedy_generate
from mlx_paged_moe.paged_experts import (
    aggregate_cache_stats,
    load_paged_mistral5,
    prefill_layer_streaming,
    reset_cache_stats,
)
from mlx_paged_moe.session import TekkenChatTokenizer


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Benchmark v2 hybrid mincore+mmap I/O and single-pass F_NOCACHE prefill")
    ap.add_argument("--model-dir", type=Path, default=repo_root / "models/nemochonk-nano-paged")
    ap.add_argument("--out-json", type=Path, default=repo_root / "results/bench_v2_optimizations.json")
    args = ap.parse_args()
    model_dir = args.model_dir
    out_json = args.out_json
    tok = TekkenChatTokenizer(model_dir / "tekken.json")
    report: dict[str, Any] = {}

    # ----------------------------------------------------------------------
    # [1] True 0%-UBC Cold-NVMe Floor with preallocated libc.pread (`nocache=True`)
    # ----------------------------------------------------------------------
    print("=== [1] TRUE 0%-UBC COLD-NVME (prealloc libc.pread, F_NOCACHE=True) ===", flush=True)
    mx.reset_peak_memory()
    lm, store, paged = load_paged_mistral5(model_dir, policy="slru", prefetch_enabled=True, nocache=True)
    try:
        p_cold = tok.encode_chat(
            "Write a concise Rust function implementing binary search over a sorted slice of i64, "
            "handling empty slices and overflow-safe midpoint calculation, plus 2 sentences explaining complexity.",
            skip_think=True,
        )
        reset_cache_stats(paged)
        r1 = greedy_generate(lm, tok, p_cold, max_tokens=96)
        s1 = aggregate_cache_stats(paged)
        p_cold2 = tok.encode_chat(
            "Now write an iterative binary search in Python with type annotations and explain the loop invariant.",
            skip_think=True,
        )
        reset_cache_stats(paged)
        r2 = greedy_generate(lm, tok, p_cold2, max_tokens=96)
        s2 = aggregate_cache_stats(paged)
        report["cold_nocache_prealloc"] = {
            "t1": {**{k: v for k, v in r1.items() if k != "text"}, "cache_stats": s1},
            "t2": {**{k: v for k, v in r2.items() if k != "text"}, "cache_stats": s2},
        }
        print(
            f"  [F_NOCACHE prealloc T1] dec={r1['decode_tok_s']:.2f} tok/s ({r1['gen_tokens']}t) | "
            f"L1={100*s1['hit_rate']:.1f}% | io_wait={s1['io_wait_ms']:.0f}ms | peak={r1['peak_metal_gib']:.2f}G",
            flush=True,
        )
        print(
            f"  [F_NOCACHE prealloc T2] dec={r2['decode_tok_s']:.2f} tok/s ({r2['gen_tokens']}t) | "
            f"L1={100*s2['hit_rate']:.1f}% | io_wait={s2['io_wait_ms']:.0f}ms | peak={r2['peak_metal_gib']:.2f}G",
            flush=True,
        )
    finally:
        store.close()
        del lm, paged
        mx.clear_cache()

    # ----------------------------------------------------------------------
    # [2] Hybrid mincore+mmap / prealloc pread Decode + Single-Pass 4k/8k/16k Prefill Isolation
    # ----------------------------------------------------------------------
    print("\n=== [2] HYBRID MMAP+PREAD DECODE & SINGLE-PASS 4K/8K/16K F_NOCACHE PREFILL ===", flush=True)
    mx.reset_peak_memory()
    lm, store, paged = load_paged_mistral5(model_dir, policy="slru", prefetch_enabled=True, nocache=False)
    try:
        # Warm L1 SLRU + L2 UBC with 2 turns so we can measure EXACT before/after prefill isolation!
        warm_prompts = [
            "Explain why dynamic SLRU beats static Hot-K caching for MoE offloading in 3 concise bullets.",
            "Now explain in 3 concise bullets how router-ahead async prefetch hides NVMe SSD latency in MoE.",
        ]
        for idx_w, wp in enumerate(warm_prompts):
            pids = tok.encode_chat(wp, skip_think=True)
            reset_cache_stats(paged)
            rw = greedy_generate(lm, tok, pids, max_tokens=64)
            sw = aggregate_cache_stats(paged)
            print(
                f"  [Warm T{idx_w+1}] pf={rw['prefill_s']:.2f}s | dec={rw['decode_tok_s']:.2f} tok/s ({rw['gen_tokens']}t) | "
                f"L1={100*sw['hit_rate']:.1f}% L2_UBC={100*sw['l2_ubc_hit_rate']:.1f}% "
                f"(ubc={sw['ubc_hits']} nvme={sw['nvme_reads']}) | io={sw['io_wait_ms']:.0f}ms | peak={rw['peak_metal_gib']:.2f}G",
                flush=True,
            )
            if idx_w == 1:
                report["decode_before_long_prefill"] = {
                    **{k: v for k, v in rw.items() if k != "text"},
                    "cache_stats": sw,
                    "phys_mem": _phys_mem(),
                }

        # Run 4k, 8k, AND 16k single-pass layer-streaming prefill with --think enabled!
        long_results: dict[str, Any] = {}
        for name, target_t, needle, max_g in (
            ("ctx_4k_single_pass", 4096, "73942", 128),
            ("ctx_8k_single_pass", 8192, "84109", 128),
            ("ctx_16k_single_pass", 16384, "95217", 96),
        ):
            txt = _build_realistic_long_context(tok, target_t, needle)
            pids = tok.encode_chat(txt, skip_think=False)
            print(f"\n  [{name}] starting single-pass prefill of {len(pids)} tokens (--think, attn_chunk=2048)...", flush=True)
            cache = lm.make_cache()
            reset_cache_stats(paged)
            mx.reset_peak_memory()

            t_pf0 = time.perf_counter()
            logits = prefill_layer_streaming(lm, pids, cache, attn_chunk_size=2048)
            nxt = int(mx.argmax(logits, axis=-1).item())
            t_pf = time.perf_counter() - t_pf0
            st_pf = aggregate_cache_stats(paged)
            pf_peak_gib = mx.get_peak_memory() / (1 << 30)

            reset_cache_stats(paged)
            t_dec0 = time.perf_counter()
            gen: list[int] = []
            for step in range(max_g):
                if nxt == tok.eos_id:
                    break
                gen.append(nxt)
                if step + 1 < max_g:
                    out = lm(mx.array([[nxt]], dtype=mx.int32), cache=cache, logits_to_keep=1)
                    nxt = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
            t_dec = time.perf_counter() - t_dec0
            st_dec = aggregate_cache_stats(paged)
            text = tok.decode(gen)
            ok = needle in text
            pm = _phys_mem()
            sw_u = _swap_usage()

            long_results[name] = {
                "prompt_tokens": len(pids),
                "needle": needle,
                "needle_correct": ok,
                "prefill_s": round(t_pf, 3),
                "prefill_tok_s": round(len(pids) / max(t_pf, 1e-4), 2),
                "prefill_nocache_reads": st_pf["prefill_nocache_reads"],
                "prefill_l1_evictions": st_pf["evictions"],
                "prefill_peak_metal_gib": round(pf_peak_gib, 3),
                "gen_tokens": len(gen),
                "decode_s": round(t_dec, 3),
                "decode_tok_s": round(len(gen) / max(t_dec, 1e-4), 2),
                "decode_l1_hit_rate": st_dec["hit_rate"],
                "decode_l2_ubc_hit_rate": st_dec["l2_ubc_hit_rate"],
                "decode_ubc_hits": st_dec["ubc_hits"],
                "decode_nvme_reads": st_dec["nvme_reads"],
                "decode_io_wait_ms": st_dec["io_wait_ms"],
                "active_metal_gib": round(mx.get_active_memory() / (1 << 30), 3),
                "peak_metal_gib": round(mx.get_peak_memory() / (1 << 30), 3),
                "phys_mem": pm,
                "swap": sw_u,
                "text_preview": text[:300],
            }
            print(
                f"  [{name}] needle={'PASS' if ok else 'FAIL'} ({needle}) | "
                f"prefill={len(pids)/t_pf:.1f} tok/s ({t_pf:.2f}s, nocache_reads={st_pf['prefill_nocache_reads']}, L1_evict={st_pf['evictions']}) | "
                f"decode={len(gen)/t_dec:.2f} tok/s ({len(gen)}t, L1={100*st_dec['hit_rate']:.1f}%, L2_UBC={100*st_dec['l2_ubc_hit_rate']:.1f}%) | "
                f"peak={mx.get_peak_memory()/(1<<30):.2f}G (active={mx.get_active_memory()/(1<<30):.2f}G) | {pm}",
                flush=True,
            )
            del cache
            mx.clear_cache()

        report["single_pass_long_context"] = long_results

        # Immediately re-run a short decode turn AFTER 4k+8k+16k prefills to prove L1 SLRU + L2 UBC stayed warm!
        p_after = tok.encode_chat(
            "Give 3 concise bullets comparing native MXFP4 paging against 2-bit quantization on Apple Silicon.",
            skip_think=True,
        )
        reset_cache_stats(paged)
        mx.reset_peak_memory()
        ra = greedy_generate(lm, tok, p_after, max_tokens=64)
        sa = aggregate_cache_stats(paged)
        report["decode_after_4k_8k_16k_prefills"] = {
            **{k: v for k, v in ra.items() if k != "text"},
            "cache_stats": sa,
            "phys_mem": _phys_mem(),
        }
        print(
            f"\n  [Post-16k Isolation Check] pf={ra['prefill_s']:.2f}s | dec={ra['decode_tok_s']:.2f} tok/s ({ra['gen_tokens']}t) | "
            f"L1={100*sa['hit_rate']:.1f}% L2_UBC={100*sa['l2_ubc_hit_rate']:.1f}% "
            f"(ubc={sa['ubc_hits']} nvme={sa['nvme_reads']}) | peak={ra['peak_metal_gib']:.2f}G | {_phys_mem()}",
            flush=True,
        )

        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
        print(f"\nSaved {out_json}", flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
