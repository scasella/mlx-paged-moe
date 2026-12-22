"""Live 95B M4 Pro verification: trunk parity, prefetch ablation, cold/warm tok/s, and mini-GSM8K parity."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_paged_moe.cli import TekkenChatTokenizer, greedy_generate
from mlx_paged_moe.paged_experts import (
    aggregate_cache_stats,
    load_paged_mistral5,
    reset_cache_stats,
)


def _extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?\$?\s*[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace("$", "").replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _numeric_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return pred.strip() == gold.strip()


def _fetch_gsm8k_items(n: int, cache_path: Path) -> list[dict[str, str]]:
    if cache_path.exists():
        rows = json.loads(cache_path.read_text())
        if len(rows) >= n:
            return rows[:n]
    import requests

    url = f"https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset=0&length={n}"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    rows = []
    for i, entry in enumerate(r.json()["rows"]):
        row = entry["row"]
        rows.append(
            {
                "item_id": f"gsm8k_{i:03d}",
                "question": row["question"],
                "answer": _extract_gsm8k_num(row["answer"]) or "",
            }
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rows, indent=2))
    return rows


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Live 95B NemoChonk-Nano M4 Pro verification & GSM8K parity")
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=repo_root / "models/nemochonk-nano-paged",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=repo_root / "results/live_m4pro_nemochonk.json",
    )
    ap.add_argument("--slots", type=int, default=None, help="Override auto-sized SLRU slots/layer")
    ap.add_argument("--n-gsm8k", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--ablation-tokens", type=int, default=48)
    args = ap.parse_args()

    dev = mx.device_info()
    rec_ws_gib = int(dev.get("max_recommended_working_set_size", 0)) / (1 << 30)
    mem_gib = int(dev.get("memory_size", 0)) / (1 << 30)
    print(f"Device: {dev.get('architecture')} | RAM: {mem_gib:.2f} GiB | Metal RecWS: {rec_ws_gib:.2f} GiB", flush=True)

    # 1. Load live 95B model
    t_load0 = time.perf_counter()
    lm, store, paged = load_paged_mistral5(
        args.model_dir,
        slots_per_layer=args.slots,
        policy="slru",
        prefetch_enabled=True,
    )
    t_load = time.perf_counter() - t_load0
    trunk_active_gib = mx.get_active_memory() / (1 << 30)
    slots_used = paged[0].cache.capacity

    # Verify strict trunk completeness via safetensors header (zero extra RAM)
    import struct

    with open(args.model_dir / "trunk.safetensors", "rb") as _fh:
        _hlen = struct.unpack("<Q", _fh.read(8))[0]
        _hdr = json.loads(_fh.read(_hlen).decode("utf-8"))
    trunk_keys = {k for k in _hdr if k != "__metadata__"}
    model_keys = {k for k, _ in tree_flatten(lm.parameters())}
    missing_keys = sorted(model_keys - trunk_keys)
    extra_keys = sorted(trunk_keys - model_keys)
    print(
        f"Loaded 95B trunk in {t_load:.2f}s | active_metal={trunk_active_gib:.3f} GiB | "
        f"SLRU slots/layer={slots_used} ({slots_used * len(paged)} total) | "
        f"missing_keys={len(missing_keys)} extra_keys={len(extra_keys)}",
        flush=True,
    )
    assert not missing_keys, f"Missing trunk keys: {missing_keys[:10]}"
    assert not extra_keys, f"Extra trunk keys: {extra_keys[:10]}"

    tok = TekkenChatTokenizer(args.model_dir / "tekken.json")
    report: dict[str, Any] = {
        "device": {
            "architecture": dev.get("architecture"),
            "memory_gib": round(mem_gib, 3),
            "recommended_working_set_gib": round(rec_ws_gib, 3),
        },
        "load": {
            "load_s": round(t_load, 3),
            "trunk_active_metal_gib": round(trunk_active_gib, 3),
            "slots_per_layer": slots_used,
            "num_moe_layers": len(paged),
            "max_expert_cache_gib": round(slots_used * len(paged) * store.layout.record_stride_bytes / (1 << 30), 3),
            "trunk_keys_verified": len(model_keys),
        },
    }

    try:
        # 2. Controlled Prefetch Ablation (from identical empty SLRU cache)
        ablation_prompt = "Explain why dynamic SLRU beats static Hot-K caching for MoE offloading in 3 concise bullets."
        ablation_ids = tok.encode_chat(ablation_prompt, skip_think=True)
        ablation_results: dict[str, Any] = {}
        for pf in (False, True):
            for p in paged:
                p.cache.clear()
                p.prefetch_enabled = pf
            mx.reset_peak_memory()
            reset_cache_stats(paged)
            res = greedy_generate(lm, tok, ablation_ids, max_tokens=args.ablation_tokens, stream_stdout=False)
            st = aggregate_cache_stats(paged)
            key = "prefetch_on" if pf else "prefetch_off"
            ablation_results[key] = {**res, "cache_stats": st}
            print(
                f"[ablation {key}] prefill={res['prefill_tok_s']} tok/s ({res['prefill_s']}s) | "
                f"decode={res['decode_tok_s']} tok/s ({res['gen_tokens']} toks in {res['decode_s']}s) | "
                f"hit={100*st['hit_rate']:.1f}% | io_wait={st['io_wait_ms']:.0f}ms wrap={st['wrap_ms']:.0f}ms | "
                f"peak_metal={res['peak_metal_gib']:.3f} GiB",
                flush=True,
            )
        # Verify bit-exact text match between prefetch_off and prefetch_on!
        assert ablation_results["prefetch_off"]["text"] == ablation_results["prefetch_on"]["text"], (
            "Prefetch ON vs OFF produced different text!"
        )
        print("[ablation] Bit-exact text parity between prefetch_off and prefetch_on VERIFIED.", flush=True)
        print(f"\n--- Sample Output ---\n{ablation_results['prefetch_on']['text']}\n---------------------\n", flush=True)
        report["ablation"] = ablation_results

        # 3. Warmed Turn 2 on same domain (with prefetch ON, SLRU already populated)
        reset_cache_stats(paged)
        warm_prompt = "Now give 3 concise bullets on how router-ahead async prefetch hides NVMe latency in ShortcutMoE."
        warm_ids = tok.encode_chat(warm_prompt, skip_think=True)
        warm_res = greedy_generate(lm, tok, warm_ids, max_tokens=96, stream_stdout=False)
        warm_st = aggregate_cache_stats(paged)
        report["warm_turn2"] = {**warm_res, "cache_stats": warm_st}
        print(
            f"[warm turn 2] prefill={warm_res['prefill_tok_s']} tok/s | "
            f"decode={warm_res['decode_tok_s']} tok/s ({warm_res['gen_tokens']} toks in {warm_res['decode_s']}s) | "
            f"hit={100*warm_st['hit_rate']:.1f}% (prot={warm_st['protected_hits']}, prob={warm_st['probation_hits']}, miss={warm_st['misses']}) | "
            f"peak_metal={warm_res['peak_metal_gib']:.3f} GiB",
            flush=True,
        )

        # 4. Mini-GSM8K Parity Check (gsm8k_000..n-1, matching Colab native MXFP4 teacher!)
        gsm_rows = _fetch_gsm8k_items(args.n_gsm8k, args.out_json.parent / "gsm8k_first10.json")
        gsm_results = []
        n_pass = 0
        tot_toks = 0
        tot_dec_s = 0.0
        for item in gsm_rows:
            prompt = (
                "Solve the following math problem concisely step by step and finish with '#### <number>'.\n\n"
                f"Question: {item['question']}"
            )
            pids = tok.encode_chat(prompt, skip_think=True)
            reset_cache_stats(paged)
            res = greedy_generate(lm, tok, pids, max_tokens=args.max_tokens, stream_stdout=False)
            st = aggregate_cache_stats(paged)
            pred = _extract_gsm8k_num(res["text"])
            passed = _numeric_equal(pred, item["answer"])
            n_pass += int(passed)
            tot_toks += res["gen_tokens"]
            tot_dec_s += res["decode_s"]
            rec = {
                "item_id": item["item_id"],
                "gold": item["answer"],
                "pred": pred,
                "passed": passed,
                "gen_tokens": res["gen_tokens"],
                "prefill_s": res["prefill_s"],
                "decode_s": res["decode_s"],
                "decode_tok_s": res["decode_tok_s"],
                "peak_metal_gib": res["peak_metal_gib"],
                "active_metal_gib": res["active_metal_gib"],
                "hit_rate": st["hit_rate"],
                "misses": st["misses"],
                "io_wait_ms": st["io_wait_ms"],
                "wrap_ms": st["wrap_ms"],
                "raw_text": res["text"],
            }
            gsm_results.append(rec)
            print(
                f"  [{item['item_id']}] {'PASS' if passed else 'FAIL'} (pred={pred} gold={item['answer']}) | "
                f"{res['decode_tok_s']:.2f} tok/s ({res['gen_tokens']} toks) | "
                f"hit={100*st['hit_rate']:.1f}% | peak={res['peak_metal_gib']:.2f} GiB",
                flush=True,
            )

        report["gsm8k"] = {
            "n_items": len(gsm_results),
            "n_passed": n_pass,
            "accuracy": round(n_pass / max(1, len(gsm_results)), 4),
            "mean_decode_tok_s": round(tot_toks / max(tot_dec_s, 1e-4), 2),
            "peak_metal_gib": max((r["peak_metal_gib"] for r in gsm_results), default=0.0),
            "items": gsm_results,
        }
        print(
            f"\n=== MINI-GSM8K SUMMARY: {n_pass}/{len(gsm_results)} ({100*n_pass/max(1,len(gsm_results)):.1f}%) | "
            f"mean_decode={report['gsm8k']['mean_decode_tok_s']:.2f} tok/s | "
            f"peak_metal={report['gsm8k']['peak_metal_gib']:.3f} GiB ===",
            flush=True,
        )

        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2))
        print(f"Saved full live verification report to {args.out_json}", flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
