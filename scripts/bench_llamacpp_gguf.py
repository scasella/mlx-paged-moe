"""Apples-to-apples llama.cpp GGUF mmap baseline on M4 Pro 24 GB:
Compares Unsloth UD-IQ2_XXS (24.9 GiB) and/or ggml-org MXFP4 (49.7 GiB) under llama.cpp mmap
on the EXACT same 20 GSM8K problems, 4k & 8k --think needle prompts, and macOS VM pressure metrics
as mlx-paged-moe.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_test_95b import _build_realistic_long_context, _extract_gsm8k_num, _fetch_gsm8k_20, _numeric_equal, _swap_usage

from mlx_paged_moe.cache import macos_memory_pressure_snapshot
from mlx_paged_moe.session import TekkenChatTokenizer


def _start_server(bin_path: Path, gguf: Path, port: int, extra_args: list[str], log_path: Path) -> subprocess.Popen:
    cmd = [
        str(bin_path),
        "-m", str(gguf),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "10240",
        "-np", "1",
        "-fa", "on",
        "--no-webui",
        *extra_args,
    ]
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 240:
        if proc.poll() is not None:
            lf.close()
            tail = log_path.read_text()[-1500:]
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
        try:
            r = requests.get(f"{base}/health", timeout=2)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise TimeoutError(f"llama-server failed to become ready in 240s; log={log_path}")


def _chat(base: str, user_text: str, *, max_tokens: int, enable_thinking: bool, timeout: float = 600.0) -> dict[str, Any]:
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": user_text}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    t0 = time.perf_counter()
    r = requests.post(f"{base}/v1/chat/completions", json=payload, timeout=timeout)
    wall_s = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    choice0 = data["choices"][0]
    msg = choice0["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish_reason = choice0.get("finish_reason") or "unknown"
    timings = data.get("timings") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "wall_s": round(wall_s, 3),
        "prompt_n": int(timings.get("prompt_n") or (data.get("usage") or {}).get("prompt_tokens", 0)),
        "predicted_n": int(timings.get("predicted_n") or (data.get("usage") or {}).get("completion_tokens", 0)),
        "prompt_tok_s": round(float(timings.get("prompt_per_second") or 0.0), 2),
        "decode_tok_s": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 1),
        "predicted_ms": round(float(timings.get("predicted_ms") or 0.0), 1),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_bin = shutil.which("llama-server") or "llama-server"
    ap = argparse.ArgumentParser(description="Apples-to-apples llama.cpp GGUF mmap baseline matching mlx-paged-moe")
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=Path(default_bin), help="Path to llama-server binary (must support nemochonk)")
    ap.add_argument("--model-dir", type=Path, default=repo_root / "models/nemochonk-nano-paged", help="Packed model dir for tekken.json")
    ap.add_argument("--gsm8k-json", type=Path, default=repo_root / "results/gsm8k_first20.json")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--skip-gsm8k", action="store_true")
    ap.add_argument("--timeout", type=float, default=900.0, help="Per-request HTTP timeout in seconds for long-context prompts")
    args = ap.parse_args()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    model_dir = args.model_dir
    tok = TekkenChatTokenizer(model_dir / "tekken.json")
    gsm_rows = _fetch_gsm8k_20(args.gsm8k_json)
    report: dict[str, Any] = {
        "schema_version": 2,
        "label": args.label,
        "gguf": args.gguf.name,
        "gguf_gib": round(args.gguf.stat().st_size / (1 << 30), 2),
    }

    # 1. Probe strongest llama.cpp offload modes on 24 GB Mac (with 90s cap so thrashing modes don't stall!)
    probe_prompt = "Explain in 4 concise bullets how Apple Silicon unified memory helps Mixture-of-Experts offloading."
    probe_results: dict[str, Any] = {}
    configs = [
        ("cpu_moe_mmap",  ["-fit", "off", "-ngl", "99", "--cpu-moe", "-lm", "mmap"]),
        ("fit_8g_margin", ["-fit", "on", "-ngl", "auto", "-fitt", "8192", "-lm", "mmap"]),
    ]
    best_cfg_name, best_cfg_args, best_tps = None, None, -1.0
    for cname, cargs in configs:
        log_p = args.out_json.parent / f"llama_{args.label}_{cname}.log"
        print(f"\n=== Probing llama.cpp [{args.label} / {cname}] ({cargs}) ===", flush=True)
        try:
            proc = _start_server(args.bin, args.gguf, args.port, [*cargs, "--reasoning", "off"], log_p)
        except Exception as exc:
            print(f"  [{cname}] failed to start: {exc}", flush=True)
            probe_results[cname] = {"error": str(exc)}
            continue
        try:
            base = f"http://127.0.0.1:{args.port}"
            _ = _chat(base, "Say hi in 3 words.", max_tokens=16, enable_thinking=False, timeout=90.0)
            res = _chat(base, probe_prompt, max_tokens=48, enable_thinking=False, timeout=120.0)
            snap = macos_memory_pressure_snapshot()
            sw = _swap_usage()
            probe_results[cname] = {**{k: v for k, v in res.items() if k not in ("content", "reasoning", "full_text")}, "pressure": snap, "swap": sw}
            print(
                f"  [{cname}] pf={res['prompt_tok_s']} tok/s | dec={res['decode_tok_s']} tok/s ({res['predicted_n']}t) | "
                f"comp={snap['compressor_gib']}G wired={snap['wired_gib']}G lvl={snap['pressure_level']} | {sw}",
                flush=True,
            )
            if res["decode_tok_s"] > best_tps:
                best_tps = res["decode_tok_s"]
                best_cfg_name = cname
                best_cfg_args = cargs
        except Exception as exc:
            snap = macos_memory_pressure_snapshot()
            print(f"  [{cname}] timed out / error ({exc}) | comp={snap['compressor_gib']}G wired={snap['wired_gib']}G", flush=True)
            probe_results[cname] = {"error": str(exc), "pressure": snap}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(2)

    report["mode_probe"] = probe_results
    assert best_cfg_args is not None, "Both llama.cpp configs failed to start!"
    report["selected_mode"] = best_cfg_name
    print(f"\n>>> Selected strongest llama.cpp mode for {args.label}: {best_cfg_name} ({best_tps:.2f} tok/s)", flush=True)

    # 2. Full 20 GSM8K problems (--reasoning off, greedy, max_tokens=384)
    if not args.skip_gsm8k:
        log_g = args.out_json.parent / f"llama_{args.label}_gsm8k.log"
        proc = _start_server(args.bin, args.gguf, args.port, [*best_cfg_args, "--reasoning", "off"], log_g)
        try:
            base = f"http://127.0.0.1:{args.port}"
            items = []
            n_pass = 0
            tot_tok = 0
            tot_ms = 0.0
            max_comp = 0.0
            print(f"\n=== GSM8K 000..019 [{args.label} / {best_cfg_name}] ===", flush=True)
            for item in gsm_rows:
                prompt = (
                    "Solve the following math problem concisely step by step and finish with '#### <number>'.\n\n"
                    f"Question: {item['question']}"
                )
                res = _chat(base, prompt, max_tokens=384, enable_thinking=False)
                # Score FINAL content only (never credit unfinished reasoning!)
                pred = _extract_gsm8k_num(res["content"])
                passed = _numeric_equal(pred, item["answer"])
                completed_pass = passed and (res["finish_reason"] == "stop")
                snap = macos_memory_pressure_snapshot()
                max_comp = max(max_comp, snap["compressor_gib"])
                n_pass += int(passed)
                tot_tok += res["predicted_n"]
                tot_ms += res["predicted_ms"]
                items.append(
                    {
                        "item_id": item["item_id"],
                        "gold": item["answer"],
                        "pred": pred,
                        "passed": passed,
                        "completed_pass": completed_pass,
                        "finish_reason": res["finish_reason"],
                        "gen_tokens": res["predicted_n"],
                        "prompt_ms": res["prompt_ms"],
                        "predicted_ms": res["predicted_ms"],
                        "wall_s": res["wall_s"],
                        "decode_tok_s": res["decode_tok_s"],
                        "prompt_tok_s": res["prompt_tok_s"],
                        "compressor_gib": snap["compressor_gib"],
                        "wired_gib": snap["wired_gib"],
                        "pressure_level": snap["pressure_level"],
                        "content": res["content"],
                        "reasoning": res["reasoning"],
                    }
                )
                print(
                    f"  [{item['item_id']}] {'PASS' if passed else 'FAIL'} ({res['finish_reason']}, pred={pred} gold={item['answer']}) | "
                    f"{res['decode_tok_s']:5.2f} tok/s ({res['predicted_n']:3d}t in {res['predicted_ms']/1000:.2f}s) | comp={snap['compressor_gib']:.2f}G lvl={snap['pressure_level']}",
                    flush=True,
                )
            mean_tps = round(tot_tok / max(tot_ms / 1000.0, 1e-4), 2)
            n_pass_completed = sum(1 for x in items if x["completed_pass"])
            report["gsm8k"] = {
                "n_passed": n_pass,
                "n_passed_completed": n_pass_completed,
                "n_items": len(items),
                "accuracy": round(n_pass / max(len(items), 1), 4),
                "completed_accuracy": round(n_pass_completed / max(len(items), 1), 4),
                "total_gen_tokens": tot_tok,
                "total_predicted_s": round(tot_ms / 1000.0, 3),
                "mean_decode_tok_s": mean_tps,
                "max_compressor_gib": round(max_comp, 2),
                "swap_after": _swap_usage(),
                "items": items,
            }
            print(f"  => GSM8K [{args.label}]: {n_pass}/20 ({100*n_pass/20:.1f}%) | mean={mean_tps:.2f} tok/s | max_comp={max_comp:.2f}G", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(2)

    # 3. 4k and 8k Needle Prompts with --reasoning on (--think enabled!)
    log_l = args.out_json.parent / f"llama_{args.label}_longctx.log"
    proc = _start_server(args.bin, args.gguf, args.port, [*best_cfg_args, "--reasoning", "on"], log_l)
    try:
        base = f"http://127.0.0.1:{args.port}"
        long_out: dict[str, Any] = {}
        print(f"\n=== 4K & 8K --THINK NEEDLE [{args.label} / {best_cfg_name}] ===", flush=True)
        for cname, target_t, needle in (("ctx_4k_think", 4096, "73942"), ("ctx_8k_think", 8192, "84109")):
            txt = _build_realistic_long_context(tok, target_t, needle)
            res = _chat(base, txt, max_tokens=160, enable_thinking=True, timeout=args.timeout)
            in_content = needle in res["content"]
            in_reasoning = needle in res["reasoning"]
            ok = in_content and (res["finish_reason"] == "stop")
            snap = macos_memory_pressure_snapshot()
            sw = _swap_usage()
            long_out[cname] = {
                "prompt_n": res["prompt_n"],
                "needle": needle,
                "needle_correct": ok,
                "needle_in_content": in_content,
                "needle_in_reasoning": in_reasoning,
                "finish_reason": res["finish_reason"],
                "prompt_tok_s": res["prompt_tok_s"],
                "prompt_s": round(res["prompt_ms"] / 1000.0, 2),
                "predicted_s": round(res["predicted_ms"] / 1000.0, 2),
                "decode_tok_s": res["decode_tok_s"],
                "predicted_n": res["predicted_n"],
                "wall_s": res["wall_s"],
                "pressure": snap,
                "swap": sw,
                "content": res["content"],
                "reasoning": res["reasoning"],
            }
            print(
                f"  [{cname}] needle={'PASS' if ok else 'FAIL'} ({needle}) | "
                f"pf={res['prompt_tok_s']:6.1f} tok/s ({res['prompt_ms']/1000:.2f}s for {res['prompt_n']}t) | "
                f"dec={res['decode_tok_s']:5.2f} tok/s ({res['predicted_n']}t) | "
                f"comp={snap['compressor_gib']:.2f}G wired={snap['wired_gib']:.2f}G lvl={snap['pressure_level']}",
                flush=True,
            )
        report["long_context_think"] = long_out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
