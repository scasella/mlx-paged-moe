"""Skeptical systems-reviewer stress test for live 95B NemoChonk-Nano on 24 GB M4 Pro:
1. True 0%-UBC cold-NVMe decode speed (`F_NOCACHE=True`, kernel-enforced bypass of macOS file cache)
   plus `sudo -n purge` check if available.
2. Sharp domain shift: Math -> Systems Python/Rust Code -> 4k context (--think) -> 8k context (--think),
   explicitly triggering DSA top-2048 sparse indexing (`seq_len > 2048`) and checking accuracy + RAM/swap.
3. Remaining GSM8K items `gsm8k_010..019` (max_tokens=384 matching Colab teacher) + `gsm8k_005` @ 384,
   reporting full 20/20 paired-flip parity vs. the 18/20 Colab native MXFP4 teacher.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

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


def _phys_mem() -> str:
    try:
        out = subprocess.check_output(["top", "-l", "1", "-n", "1"], text=True)
        for ln in out.splitlines():
            if ln.startswith("PhysMem:"):
                return ln.strip()
    except Exception:
        pass
    return ""


def _swap_usage() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    except Exception:
        return ""


def _fetch_gsm8k_20(cache_path: Path) -> list[dict[str, str]]:
    if cache_path.exists():
        rows = json.loads(cache_path.read_text())
        if len(rows) >= 20:
            return rows[:20]
    import requests

    url = "https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset=0&length=20"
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


def _build_realistic_long_context(tok: TekkenChatTokenizer, target_tokens: int, needle_code: str) -> str:
    """Build a varied technical + source-code document from real repo files so routing is realistic."""
    repo_root = Path(__file__).resolve().parent.parent
    src_files = [
        repo_root / "src/mlx_paged_moe/slab.py",
        repo_root / "src/mlx_paged_moe/cache.py",
        repo_root / "src/mlx_paged_moe/paged_experts.py",
        repo_root / "src/mlx_paged_moe/repack.py",
        repo_root / "src/mlx_paged_moe/cli.py",
        repo_root / "README.md",
        repo_root / "tests/test_paged_mistral5_parity.py",
    ]
    chunks = []
    for fp in src_files:
        if fp.exists():
            chunks.append(f"### FILE: {fp.name}\n{fp.read_text()}\n")
    corpus = "\n".join(chunks)
    # Build up to target_tokens - 160 tokens, inserting a concrete needle roughly 40% into the doc
    all_ids = tok.encode(corpus, add_bos=False)
    while len(all_ids) < target_tokens:
        all_ids = all_ids + tok.encode("\n# --- SUPPLEMENTAL AUDIT LOG ---\n", add_bos=False) + all_ids
    body_budget = target_tokens - 140
    mid = int(body_budget * 0.42)
    part_a = tok.decode(all_ids[:mid])
    part_b = tok.decode(all_ids[mid:body_budget])
    needle = (
        f"\n\n[AUDIT NOTE 47B: The emergency thermal shutdown threshold for cluster node Helios-9 "
        f"was updated on December 22 to exactly {needle_code} milliwatts per channel.]\n\n"
    )
    prompt = (
        "Read the following technical repository dump carefully and answer the question at the end.\n\n"
        + part_a
        + needle
        + part_b
        + "\n\nQuestion: According to AUDIT NOTE 47B in the text above, what is the exact emergency "
        "thermal shutdown threshold (in milliwatts per channel) for cluster node Helios-9? "
        "Reply concisely with the exact number."
    )
    return prompt


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Systems-reviewer stress test for live 95B mlx-paged-moe")
    ap.add_argument("--model-dir", type=Path, default=repo_root / "models/nemochonk-nano-paged")
    ap.add_argument("--out-json", type=Path, default=repo_root / "results/stress_test_95b.json")
    ap.add_argument("--teacher-json", type=Path, default=None, help="Optional reference teacher GSM8K JSON")
    ap.add_argument("--purge", action="store_true", help="Opt-in: run `sudo -n purge` before cold-NVMe test")
    args = ap.parse_args()
    model_dir = args.model_dir
    out_json = args.out_json
    tok = TekkenChatTokenizer(model_dir / "tekken.json")

    report: dict[str, Any] = {}

    # Never purge system-wide caches unless explicitly requested via --purge
    purge_ran = False
    if args.purge:
        try:
            rc = subprocess.run(["sudo", "-n", "purge"], capture_output=True, timeout=10)
            purge_ran = rc.returncode == 0
        except Exception:
            purge_ran = False
    report["sudo_purge_requested"] = bool(args.purge)
    report["sudo_purge_ran"] = purge_ran
    print(f"[env] sudo purge requested={args.purge} ran={purge_ran} | initial {_phys_mem()} | {_swap_usage()}", flush=True)

    # ----------------------------------------------------------------------
    # STRESS TEST 1: True 0%-UBC Cold-NVMe Decode (`nocache=True`, F_NOCACHE)
    # ----------------------------------------------------------------------
    print("\n=== [1] TRUE 0%-UBC COLD-NVME TEST (F_NOCACHE=True, empty SLRU) ===", flush=True)
    mx.reset_peak_memory()
    lm, store, paged = load_paged_mistral5(model_dir, policy="slru", prefetch_enabled=True, nocache=True)
    try:
        cold_prompt = tok.encode_chat(
            "Write a concise Rust function implementing binary search over a sorted slice of i64, "
            "handling empty slices and overflow-safe midpoint calculation, plus 2 sentences explaining complexity.",
            skip_think=True,
        )
        reset_cache_stats(paged)
        res_cold = greedy_generate(lm, tok, cold_prompt, max_tokens=96, stream_stdout=False)
        st_cold = aggregate_cache_stats(paged)
        # Turn 2 still with F_NOCACHE=True (measures warmed L1 SLRU + 100% physical NVMe on L1 misses!)
        cold_p2 = tok.encode_chat(
            "Now write an iterative binary search in Python with type annotations and explain the loop invariant.",
            skip_think=True,
        )
        reset_cache_stats(paged)
        res_cold2 = greedy_generate(lm, tok, cold_p2, max_tokens=96, stream_stdout=False)
        st_cold2 = aggregate_cache_stats(paged)
        report["cold_nocache_nvme"] = {
            "slots_per_layer": paged[0].cache.capacity,
            "turn1_cold_slru": {**{k: v for k, v in res_cold.items() if k != "text"}, "cache_stats": st_cold},
            "turn2_warm_slru_cold_ubc": {**{k: v for k, v in res_cold2.items() if k != "text"}, "cache_stats": st_cold2},
            "phys_mem": _phys_mem(),
        }
        print(
            f"  [F_NOCACHE T1 cold SLRU] prefill={res_cold['prefill_tok_s']} tok/s ({res_cold['prefill_s']}s) | "
            f"decode={res_cold['decode_tok_s']} tok/s ({res_cold['gen_tokens']} toks) | "
            f"L1_hit={100*st_cold['hit_rate']:.1f}% | io_wait={st_cold['io_wait_ms']:.0f}ms | peak={res_cold['peak_metal_gib']:.2f}G",
            flush=True,
        )
        print(
            f"  [F_NOCACHE T2 warm SLRU, 0% UBC] prefill={res_cold2['prefill_tok_s']} tok/s ({res_cold2['prefill_s']}s) | "
            f"decode={res_cold2['decode_tok_s']} tok/s ({res_cold2['gen_tokens']} toks) | "
            f"L1_hit={100*st_cold2['hit_rate']:.1f}% | io_wait={st_cold2['io_wait_ms']:.0f}ms | peak={res_cold2['peak_metal_gib']:.2f}G",
            flush=True,
        )
    finally:
        store.close()
        del lm, paged
        mx.clear_cache()

    # ----------------------------------------------------------------------
    # Load standard 2-tier L1+L2 UBC engine for Domain Shift, 4k/8k --think, and GSM8K 10-19
    # ----------------------------------------------------------------------
    mx.reset_peak_memory()
    lm, store, paged = load_paged_mistral5(model_dir, policy="slru", prefetch_enabled=True, nocache=False)
    try:
        # ------------------------------------------------------------------
        # STRESS TEST 2: GSM8K 010..019 (+ recheck 005) @ max_tokens=384
        # ------------------------------------------------------------------
        print("\n=== [2] FULL GSM8K 010..019 (+ 005 @ 384 toks) vs 18/20 COLAB NATIVE TEACHER ===", flush=True)
        gsm_rows = _fetch_gsm8k_20(out_json.parent / "gsm8k_first20.json")
        tmap: dict[str, Any] = {}
        if args.teacher_json is not None and args.teacher_json.exists():
            teacher_rows = json.loads(args.teacher_json.read_text())
            tmap = {x["item_id"]: x for x in teacher_rows}

        gsm_items_out = []
        n_pass_10_19 = 0
        tot_toks_10_19 = 0
        tot_dec_10_19 = 0.0
        for idx_g in [5] + list(range(10, 20)):
            item = gsm_rows[idx_g]
            prompt = (
                "Solve the following math problem concisely step by step and finish with '#### <number>'.\n\n"
                f"Question: {item['question']}"
            )
            pids = tok.encode_chat(prompt, skip_think=True)
            reset_cache_stats(paged)
            res = greedy_generate(lm, tok, pids, max_tokens=384, stream_stdout=False)
            st = aggregate_cache_stats(paged)
            pred = _extract_gsm8k_num(res["text"])
            passed = _numeric_equal(pred, item["answer"])
            t_ref = tmap.get(item["item_id"])
            rec = {
                "item_id": item["item_id"],
                "gold": item["answer"],
                "pred": pred,
                "passed": passed,
                "teacher_passed": t_ref["passed"] if t_ref else None,
                "teacher_pred": t_ref["pred"] if t_ref else None,
                "teacher_tokens": t_ref["gen_tokens"] if t_ref else None,
                "gen_tokens": res["gen_tokens"],
                "prefill_s": res["prefill_s"],
                "decode_s": res["decode_s"],
                "decode_tok_s": res["decode_tok_s"],
                "hit_rate": st["hit_rate"],
                "io_wait_ms": st["io_wait_ms"],
                "peak_metal_gib": res["peak_metal_gib"],
                "raw_text": res["text"],
            }
            gsm_items_out.append(rec)
            if idx_g >= 10:
                n_pass_10_19 += int(passed)
                tot_toks_10_19 += res["gen_tokens"]
                tot_dec_10_19 += res["decode_s"]
            t_msg = (
                f"teacher={'PASS' if t_ref['passed'] else 'FAIL'} {t_ref['pred']} in {t_ref['gen_tokens']}t"
                if t_ref
                else "teacher=n/a"
            )
            print(
                f"  [{item['item_id']}] {'PASS' if passed else 'FAIL'} (pred={pred} gold={item['answer']} | "
                f"{t_msg}) | "
                f"live={res['gen_tokens']}t @ {res['decode_tok_s']:.2f} tok/s | hit={100*st['hit_rate']:.1f}% | peak={res['peak_metal_gib']:.2f}G",
                flush=True,
            )

        report["gsm8k_10_19"] = {
            "n_passed_10_19": n_pass_10_19,
            "n_items_10_19": 10,
            "mean_decode_tok_s_10_19": round(tot_toks_10_19 / max(tot_dec_10_19, 1e-4), 2),
            "items": gsm_items_out,
        }
        print(
            f"  => GSM8K 010..019: {n_pass_10_19}/10 | "
            f"mean_decode={report['gsm8k_10_19']['mean_decode_tok_s_10_19']:.2f} tok/s",
            flush=True,
        )

        # ------------------------------------------------------------------
        # STRESS TEST 3: Sharp Domain Shift (Warm Math -> Python/Systems Code -> 4k --think -> 8k --think)
        # ------------------------------------------------------------------
        print("\n=== [3] SHARP DOMAIN SHIFT: MATH -> CODE -> 4K (--think) -> 8K (--think) ===", flush=True)
        code_prompt = tok.encode_chat(
            "Write a complete, thread-safe Python asyncio token-bucket rate limiter class with burst capacity, "
            "monotonic clock refill, wait/try_acquire methods, and a brief analysis of starvation edge cases.",
            skip_think=True,
        )
        reset_cache_stats(paged)
        res_code = greedy_generate(lm, tok, code_prompt, max_tokens=192, stream_stdout=False)
        st_code = aggregate_cache_stats(paged)
        print(
            f"  [Shift Math->Code] prefill={res_code['prefill_tok_s']} tok/s ({res_code['prefill_s']}s) | "
            f"decode={res_code['decode_tok_s']} tok/s ({res_code['gen_tokens']}t) | "
            f"L1_hit={100*st_code['hit_rate']:.1f}% | io_wait={st_code['io_wait_ms']:.0f}ms | "
            f"peak={res_code['peak_metal_gib']:.2f}G | {_phys_mem()}",
            flush=True,
        )
        report["domain_shift_math_to_code"] = {
            **{k: v for k, v in res_code.items() if k != "text"},
            "cache_stats": st_code,
            "phys_mem": _phys_mem(),
            "text_preview": res_code["text"][:300],
        }

        # 4k and 8k context with --think ENABLED (`skip_think=False`)!
        long_ctx_results = {}
        for ctx_name, target_toks, needle, max_gen in (
            ("ctx_4k_think", 4096, "73942", 192),
            ("ctx_8k_think", 8192, "84109", 128),
        ):
            txt = _build_realistic_long_context(tok, target_toks, needle)
            pids = tok.encode_chat(txt, skip_think=False)
            print(f"  [{ctx_name}] starting prefill of {len(pids)} tokens (--think enabled, DSA topk=2048 active)...", flush=True)
            reset_cache_stats(paged)
            mx.reset_peak_memory()
            res_l = greedy_generate(lm, tok, pids, max_tokens=max_gen, stream_stdout=False)
            st_l = aggregate_cache_stats(paged)
            needle_found = needle in res_l["text"]
            pm = _phys_mem()
            sw = _swap_usage()
            long_ctx_results[ctx_name] = {
                "prompt_tokens": len(pids),
                "needle": needle,
                "needle_correct": needle_found,
                **{k: v for k, v in res_l.items() if k != "text"},
                "cache_stats": st_l,
                "phys_mem": pm,
                "swap": sw,
                "text": res_l["text"],
            }
            print(
                f"  [{ctx_name}] needle={'PASS' if needle_found else 'FAIL'} ({needle}) | "
                f"prefill={res_l['prefill_tok_s']} tok/s ({res_l['prefill_s']}s for {len(pids)}t) | "
                f"decode={res_l['decode_tok_s']} tok/s ({res_l['gen_tokens']}t) | "
                f"L1_hit={100*st_l['hit_rate']:.1f}% | peak={res_l['peak_metal_gib']:.2f}G | {pm}",
                flush=True,
            )
        report["long_context_think"] = long_ctx_results

        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
        print(f"\nSaved stress-test report to {out_json}", flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
