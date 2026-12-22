"""Apples-to-apples v3 benchmark for mlx-paged-moe matching bench_llamacpp_gguf.py identically:
- Exact same 20 GSM8K problems (000..019, greedy, max_tokens=384, enable_thinking=False)
- Exact same 4k & 8k --think needle prompts (73942, 84109, greedy, max_tokens=160, enable_thinking=True)
- Exact same macOS compressor / wired / pressure_level / swap telemetry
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
from stress_test_95b import _build_realistic_long_context, _extract_gsm8k_num, _fetch_gsm8k_20, _numeric_equal, _swap_usage

from mlx_paged_moe import (
    ConversationSession,
    SamplingConfig,
    TekkenChatTokenizer,
    load_paged_mistral5,
)
from mlx_paged_moe.cache import macos_memory_pressure_snapshot


def _run_turn(
    session: ConversationSession,
    prompt: str,
    *,
    max_tokens: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    session.reset()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    final_stats: dict[str, Any] = {}
    for d in session.stream_chat(
        [{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        sampling=SamplingConfig(temp=0.0),
        enable_thinking=enable_thinking,
        reuse_kv_cache=False,
    ):
        if d.stats is not None:
            final_stats = d.stats
    wall_s = time.perf_counter() - t0
    content = final_stats.get("content", "")
    reasoning = final_stats.get("reasoning_content", "")
    return {
        "content": content,
        "reasoning": reasoning,
        "wall_s": round(wall_s, 3),
        "stats": final_stats,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Apples-to-apples mlx-paged-moe v3 GSM8K + 4k/8k --think benchmark")
    ap.add_argument("--model-dir", type=Path, default=repo_root / "models/nemochonk-nano-paged")
    ap.add_argument("--out-json", type=Path, default=repo_root / "results/mlx_paged_moe_v3_apples_to_apples.json")
    ap.add_argument("--gsm8k-json", type=Path, default=repo_root / "results/gsm8k_first20.json")
    ap.add_argument("--skip-gsm8k", action="store_true")
    args = ap.parse_args()

    model_dir = args.model_dir
    out_json = args.out_json
    gsm_rows = _fetch_gsm8k_20(args.gsm8k_json)

    t_load0 = time.perf_counter()
    lm, store, paged = load_paged_mistral5(model_dir)
    load_s = round(time.perf_counter() - t_load0, 3)
    tok = TekkenChatTokenizer(model_dir / "tekken.json")
    session = ConversationSession(lm, tok, paged, prefill_chunk_size=1024)
    gov = getattr(lm, "_pressure_governor", None)

    report: dict[str, Any] = {
        "schema_version": 2,
        "engine": "mlx-paged-moe-v3",
        "model_dir": model_dir.name,
        "load_s": load_s,
        "base_slots_per_layer": paged[0].cache.capacity,
        "prefill_chunk_size": 1024,
        "lookahead": True,
        "pressure_governor": gov is not None,
        "nocache_effective": all(store.reader(p.block_idx).nocache for p in paged),
        "prefill_nocache_effective": all(store.reader(p.block_idx).prefill_nocache for p in paged),
    }

    try:
        # 1. Full 20 GSM8K problems (000..019, greedy, max_tokens=384, enable_thinking=False)
        if not args.skip_gsm8k:
            items = []
            n_pass = 0
            n_pass_completed = 0
            tot_tok = 0
            tot_steps = 0
            tot_dec_s = 0.0
            max_comp = 0.0
            peak_metal_all = 0.0
            print("\n=== GSM8K 000..019 [mlx-paged-moe v3] ===", flush=True)
            for item in gsm_rows:
                prompt = (
                    "Solve the following math problem concisely step by step and finish with '#### <number>'.\n\n"
                    f"Question: {item['question']}"
                )
                res = _run_turn(session, prompt, max_tokens=384, enable_thinking=False)
                st = res["stats"]
                cs = st["cache_stats"]
                # Score FINAL content only (never credit unfinished reasoning!)
                pred = _extract_gsm8k_num(res["content"])
                passed = _numeric_equal(pred, item["answer"])
                finish_reason = st.get("finish_reason", "unknown")
                completed_pass = passed and (finish_reason == "stop")
                snap = macos_memory_pressure_snapshot()
                max_comp = max(max_comp, snap["compressor_gib"])
                peak_metal_all = max(peak_metal_all, st["peak_metal_gib"])
                n_pass += int(passed)
                n_pass_completed += int(completed_pass)
                tot_tok += st["gen_tokens"]
                tot_steps += int(st.get("decode_steps", max(0, st["gen_tokens"] - 1)))
                tot_dec_s += st["decode_s"]
                la_sub = cs.get("lookahead_submitted", 0)
                la_hit = cs.get("lookahead_hits", 0)
                items.append(
                    {
                        "item_id": item["item_id"],
                        "gold": item["answer"],
                        "pred": pred,
                        "passed": passed,
                        "completed_pass": completed_pass,
                        "finish_reason": finish_reason,
                        "gen_tokens": st["gen_tokens"],
                        "decode_steps": int(st.get("decode_steps", max(0, st["gen_tokens"] - 1))),
                        "prefill_s": st["prefill_s"],
                        "decode_s": st["decode_s"],
                        "wall_s": res["wall_s"],
                        "decode_tok_s": st["decode_tok_s"],
                        "prompt_tok_s": st["prefill_tok_s"],
                        "l1_hit_rate": cs["hit_rate"],
                        "l2_ubc_hit_rate": cs["l2_ubc_hit_rate"],
                        "la_hits": la_hit,
                        "la_sub": la_sub,
                        "slots": paged[0].cache.capacity,
                        "peak_metal_gib": st["peak_metal_gib"],
                        "compressor_gib": snap["compressor_gib"],
                        "wired_gib": snap["wired_gib"],
                        "pressure_level": snap["pressure_level"],
                        "content": res["content"],
                        "reasoning_content": res["reasoning"],
                    }
                )
                print(
                    f"  [{item['item_id']}] {'PASS' if passed else 'FAIL'} ({finish_reason}, pred={pred} gold={item['answer']}) | "
                    f"{st['decode_tok_s']:5.2f} tok/s ({st['gen_tokens']:3d}t in {st['decode_s']:.2f}s) | "
                    f"L1={cs['hit_rate']:.2f} L2={cs['l2_ubc_hit_rate']:.2f} slots={paged[0].cache.capacity} | "
                    f"comp={snap['compressor_gib']:.2f}G lvl={snap['pressure_level']}",
                    flush=True,
                )
            mean_tps = round(tot_steps / max(tot_dec_s, 1e-4), 2)
            report["gsm8k"] = {
                "n_passed": n_pass,
                "n_passed_completed": n_pass_completed,
                "n_items": len(items),
                "accuracy": round(n_pass / max(len(items), 1), 4),
                "completed_accuracy": round(n_pass_completed / max(len(items), 1), 4),
                "total_gen_tokens": tot_tok,
                "total_decode_steps": tot_steps,
                "total_decode_s": round(tot_dec_s, 3),
                "mean_decode_tok_s": mean_tps,
                "max_compressor_gib": round(max_comp, 2),
                "peak_metal_gib": round(peak_metal_all, 2),
                "swap_after": _swap_usage(),
                "governor": gov.to_dict() if gov is not None else None,
                "items": items,
            }
            print(
                f"  => GSM8K [mlx-paged-moe v3]: {n_pass}/20 ({n_pass_completed}/20 completed) | "
                f"mean={mean_tps:.2f} tok/s ({tot_steps} steps / {tot_dec_s:.1f}s) | max_comp={max_comp:.2f}G",
                flush=True,
            )

        # 2. 4k and 8k --think Needles (identical prompts to bench_llamacpp_gguf.py)
        long_out: dict[str, Any] = {}
        print("\n=== 4K & 8K --THINK NEEDLE [mlx-paged-moe v3, chunk=1024] ===", flush=True)
        for cname, target_t, needle in (("ctx_4k_think", 4096, "73942"), ("ctx_8k_think", 8192, "84109")):
            txt = _build_realistic_long_context(tok, target_t, needle)
            res = _run_turn(session, txt, max_tokens=160, enable_thinking=True)
            st = res["stats"]
            cs = st["cache_stats"]
            pf_cs = st["prefill_cache_stats"]
            finish_reason = st.get("finish_reason", "unknown")
            in_content = needle in res["content"]
            in_reasoning = needle in res["reasoning"]
            ok = in_content and (finish_reason == "stop")
            snap = macos_memory_pressure_snapshot()
            sw = _swap_usage()
            long_out[cname] = {
                "prompt_n": st["prompt_tokens"],
                "needle": needle,
                "needle_correct": ok,
                "needle_in_content": in_content,
                "needle_in_reasoning": in_reasoning,
                "finish_reason": finish_reason,
                "prompt_tok_s": st["prefill_tok_s"],
                "prompt_s": st["prefill_s"],
                "decode_s": st["decode_s"],
                "decode_steps": int(st.get("decode_steps", max(0, st["gen_tokens"] - 1))),
                "prefill_nocache_reads": pf_cs["prefill_nocache_reads"],
                "prefill_l1_evictions": pf_cs["evictions"],
                "decode_tok_s": st["decode_tok_s"],
                "predicted_n": st["gen_tokens"],
                "wall_s": res["wall_s"],
                "peak_metal_gib": st["peak_metal_gib"],
                "active_metal_gib": st["active_metal_gib"],
                "l1_hit_rate": cs["hit_rate"],
                "l2_ubc_hit_rate": cs["l2_ubc_hit_rate"],
                "la_hits": cs["lookahead_hits"],
                "la_sub": cs["lookahead_submitted"],
                "slots": paged[0].cache.capacity,
                "pressure": snap,
                "swap": sw,
                "content": res["content"],
                "reasoning_content": res["reasoning"],
            }
            print(
                f"  [{cname}] needle={'PASS' if ok else 'FAIL'} (content={in_content} reason={in_reasoning} fin={finish_reason}) | "
                f"pf={st['prefill_tok_s']:6.1f} tok/s ({st['prefill_s']:.2f}s for {st['prompt_tokens']}t) | "
                f"dec={st['decode_tok_s']:5.2f} tok/s ({st['gen_tokens']}t) | "
                f"peak={st['peak_metal_gib']:.2f}G L1={cs['hit_rate']:.2f} L2={cs['l2_ubc_hit_rate']:.2f} "
                f"slots={paged[0].cache.capacity} comp={snap['compressor_gib']:.2f}G lvl={snap['pressure_level']}",
                flush=True,
            )
        report["long_context_think"] = long_out
    finally:
        store.close()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
