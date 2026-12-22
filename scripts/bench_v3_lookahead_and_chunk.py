"""Benchmark v3 upgrades on live 95B NemoChonk-Nano:
1. Production cross_layer_lookahead ON vs OFF on BOTH F_NOCACHE=True (0%-UBC) and 2-tier UBC.
2. attn_chunk_size = 512 vs 1024 vs 2048 + post-prefill mx.clear_cache() + live MemoryPressureGovernor
   on 4k and 16k --think contexts to measure peak Metal, compressor, and post-prefill decode recovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_test_95b import _build_realistic_long_context, _phys_mem, _swap_usage

from mlx_paged_moe.cache import macos_memory_pressure_snapshot
from mlx_paged_moe.cli import greedy_generate
from mlx_paged_moe.paged_experts import (
    aggregate_cache_stats,
    load_paged_mistral5,
    prefill_layer_streaming,
    reset_cache_stats,
)
from mlx_paged_moe.session import TekkenChatTokenizer, _IncrementalChannelDecoder


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Benchmark v3 lookahead prefetch, attn_chunk_size sweep, and pressure governor")
    ap.add_argument("--model-dir", type=Path, default=repo_root / "models/nemochonk-nano-paged")
    ap.add_argument("--out-json", type=Path, default=repo_root / "results/bench_v3_lookahead_and_chunk.json")
    args = ap.parse_args()
    model_dir = args.model_dir
    out_json = args.out_json
    tok = TekkenChatTokenizer(model_dir / "tekken.json")
    report: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # [1] Live F_NOCACHE=True (0%-UBC) Cross-Layer Lookahead A/B
    # ------------------------------------------------------------------
    print("=== [1] TRUE 0%-UBC COLD-NVME (F_NOCACHE=True): LOOKAHEAD OFF vs ON ===", flush=True)
    p_warm = tok.encode_chat("Write a concise Rust binary search function and explain its complexity.", skip_think=True)
    p_eval = tok.encode_chat("Explain in 4 concise bullets how Apple Silicon unified memory helps Mixture-of-Experts offloading.", skip_think=True)
    la_nocache: dict[str, Any] = {}
    for la in (False, True):
        lm, store, paged = load_paged_mistral5(
            model_dir, policy="slru", prefetch_enabled=True, cross_layer_lookahead=la, pressure_governor=True, nocache=True
        )
        try:
            _ = greedy_generate(lm, tok, p_warm, max_tokens=32)
            reset_cache_stats(paged)
            mx.reset_peak_memory()
            res = greedy_generate(lm, tok, p_eval, max_tokens=64)
            st = aggregate_cache_stats(paged)
            k = "lookahead_on" if la else "lookahead_off"
            la_nocache[k] = {
                **{x: v for x, v in res.items() if x != "text"},
                "nocache_effective": all(store.reader(p.block_idx).nocache for p in paged),
                "cache_stats": st,
                "text_sha256": hashlib.sha256(res["text"].encode("utf-8")).hexdigest(),
            }
            print(
                f"  [F_NOCACHE {k:13s}] dec={res['decode_tok_s']:5.2f} tok/s | io={st['io_wait_ms']:6.0f}ms | "
                f"L1={100*st['hit_rate']:.1f}% | la_hits={st['lookahead_hits']}/{st['lookahead_submitted']} | peak={res['peak_metal_gib']:.2f}G",
                flush=True,
            )
        finally:
            store.close(); del lm, paged; mx.clear_cache()
    assert la_nocache["lookahead_off"]["text_sha256"] == la_nocache["lookahead_on"]["text_sha256"], "Bit-exact mismatch!"
    report["lookahead_nocache_ab"] = la_nocache

    # ------------------------------------------------------------------
    # [2] 4k & 16k --think Prefill Chunk Sweep (512 vs 1024 vs 2048) +
    #     Post-Prefill mx.clear_cache() + Live MemoryPressureGovernor + Lookahead ON
    # ------------------------------------------------------------------
    print("\n=== [2] 4K & 16K --THINK: ATTN_CHUNK 512 vs 1024 vs 2048 + CLEAR_CACHE + GOVERNOR + LOOKAHEAD ===", flush=True)
    lm, store, paged = load_paged_mistral5(
        model_dir, policy="slru", prefetch_enabled=True, cross_layer_lookahead=True, pressure_governor=True, nocache=False
    )
    gov = getattr(lm, "_pressure_governor", None)
    try:
        # Warm L1 SLRU + L2 UBC identically before testing
        _ = greedy_generate(lm, tok, p_warm, max_tokens=48)
        chunk_results: dict[str, Any] = {}
        txt_4k = _build_realistic_long_context(tok, 4096, "73942")
        pids_4k = tok.encode_chat(txt_4k, skip_think=False)
        txt_16k = _build_realistic_long_context(tok, 16384, "95217")
        pids_16k = tok.encode_chat(txt_16k, skip_think=False)

        tests = [
            ("4k_chunk2048", pids_4k, "73942", 2048, 128),
            ("4k_chunk1024", pids_4k, "73942", 1024, 128),
            ("4k_chunk512",  pids_4k, "73942",  512, 128),
            ("16k_chunk1024", pids_16k, "95217", 1024, 96),
            ("16k_chunk512",  pids_16k, "95217",  512, 96),
        ]
        for label, pids, needle, acs, max_g in tests:
            cache = lm.make_cache()
            reset_cache_stats(paged)
            mx.reset_peak_memory()
            snap_pre = macos_memory_pressure_snapshot()

            t0 = time.perf_counter()
            logits = prefill_layer_streaming(lm, pids, cache, attn_chunk_size=acs, clear_cache_after=True)
            nxt = int(mx.argmax(logits, axis=-1).item())
            t_pf = time.perf_counter() - t0
            st_pf = aggregate_cache_stats(paged)
            pf_peak = mx.get_peak_memory() / (1 << 30)
            snap_mid = macos_memory_pressure_snapshot()

            reset_cache_stats(paged)
            t1 = time.perf_counter()
            gen = []
            decoder = _IncrementalChannelDecoder(tok, start_in_think=False)
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            decode_steps = 0
            finish_reason = "length"
            for step in range(max_g):
                if nxt == tok.eos_id:
                    finish_reason = "stop"
                    break
                gen.append(nxt)
                c_d, r_d = decoder.push(nxt)
                if c_d:
                    content_parts.append(c_d)
                if r_d:
                    reasoning_parts.append(r_d)
                if step + 1 < max_g:
                    out = lm(mx.array([[nxt]], dtype=mx.int32), cache=cache, logits_to_keep=1)
                    decode_steps += 1
                    nxt = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
            t_dec = time.perf_counter() - t1
            st_dec = aggregate_cache_stats(paged)
            content_text = "".join(content_parts)
            reasoning_text = "".join(reasoning_parts)
            in_content = needle in content_text
            in_reasoning = needle in reasoning_text
            ok = in_content and (finish_reason == "stop")
            snap_post = macos_memory_pressure_snapshot()

            rec = {
                "prompt_tokens": len(pids),
                "attn_chunk_size": acs,
                "needle_correct": ok,
                "needle_in_content": in_content,
                "needle_in_reasoning": in_reasoning,
                "finish_reason": finish_reason,
                "prefill_s": round(t_pf, 2),
                "prefill_tok_s": round(len(pids) / max(t_pf, 1e-4), 1),
                "prefill_nocache_reads": st_pf["prefill_nocache_reads"],
                "prefill_l1_evictions": st_pf["evictions"],
                "prefill_peak_metal_gib": round(pf_peak, 2),
                "gen_tokens": len(gen),
                "decode_steps": decode_steps,
                "decode_s": round(t_dec, 3),
                "decode_tok_s": round(decode_steps / t_dec, 2) if (decode_steps > 0 and t_dec > 0.0) else 0.0,
                "decode_l1_hit": st_dec["hit_rate"],
                "decode_l2_ubc_hit": st_dec["l2_ubc_hit_rate"],
                "decode_la_hits": st_dec["lookahead_hits"],
                "decode_la_sub": st_dec["lookahead_submitted"],
                "decode_io_wait_ms": st_dec["io_wait_ms"],
                "active_metal_gib": round(mx.get_active_memory() / (1 << 30), 2),
                "governor": gov.to_dict() if gov else None,
                "pressure_mid": snap_mid,
                "pressure_post": snap_post,
                "content": content_text,
                "reasoning_content": reasoning_text,
            }
            chunk_results[label] = rec
            print(
                f"  [{label:13s}] needle={'PASS' if ok else 'FAIL'} | pf={rec['prefill_tok_s']:5.1f} tok/s ({rec['prefill_s']:5.2f}s, peak={pf_peak:5.2f}G) | "
                f"dec={rec['decode_tok_s']:5.2f} tok/s ({len(gen)}t, L1={100*st_dec['hit_rate']:.1f}%, L2={100*st_dec['l2_ubc_hit_rate']:.1f}%, "
                f"la={st_dec['lookahead_hits']}/{st_dec['lookahead_submitted']}) | "
                f"comp={snap_post['compressor_gib']:.2f}G slots={gov.current_slots if gov else '?'}",
                flush=True,
            )
            del cache
            mx.clear_cache()

        report["chunk_and_governor"] = chunk_results
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
        print(f"\nSaved {out_json}", flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
