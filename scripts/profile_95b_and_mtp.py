"""Deep profiler for live 95B NemoChonk-Nano on M4 Pro:
1. Per-component breakdown of ~120 ms/tok decode latency (GDP, DSA, dense FFN, shared FFN,
   routed MXFP4 QMM, io_wait, lm_head, and exact cost of 28x mx.eval(indices) sync barriers).
2. Live K=1, 2, 3, 4 multi-token verification latency, unique-expert union counts, and
   MTP speculative decoding throughput projection (including exact rollback_speculative_cache cost).
3. Root-cause diagnosis of gsm8k_005 & gsm8k_006 token-length divergence (step-0 token IDs & top-5 logits).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_paged_moe.cli import TekkenChatTokenizer
from mlx_paged_moe.paged_experts import (
    PagedMXFP4Experts,
    aggregate_cache_stats,
    load_paged_mistral5,
    reset_cache_stats,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Deep decode latency & MTP speculative verifier profiler for mlx-paged-moe")
    ap.add_argument("--model-dir", type=Path, default=repo_root / "models/nemochonk-nano-paged")
    ap.add_argument("--out-json", type=Path, default=repo_root / "results/profile_95b_mtp.json")
    ap.add_argument("--gsm8k-json", type=Path, default=repo_root / "results/gsm8k_first10.json")
    args = ap.parse_args()
    model_dir = args.model_dir
    out_json = args.out_json

    lm, store, paged = load_paged_mistral5(model_dir, policy="slru", prefetch_enabled=True)
    tok = TekkenChatTokenizer(model_dir / "tekken.json")
    paged_by_bid = {p.block_idx: p for p in paged}
    print(f"Loaded 95B | slots/layer={paged[0].cache.capacity} | nocache={store.reader(3).nocache}", flush=True)

    report: dict[str, Any] = {"slots_per_layer": paged[0].cache.capacity}

    try:
        # ------------------------------------------------------------------
        # Warm cache with 2 realistic turns so steady-state L1+L2 is realistic
        # ------------------------------------------------------------------
        warm_prompts = [
            "Explain why dynamic SLRU beats static Hot-K caching for MoE offloading in 3 concise bullets.",
            "Now write a short Python function implementing a segmented LRU cache with a ghost ring.",
        ]
        last_toks: list[int] = []
        for wp in warm_prompts:
            c = lm.make_cache()
            pids = tok.encode_chat(wp, skip_think=True)
            out = lm(mx.array([pids], dtype=mx.int32), cache=c)
            nxt = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
            gen = [nxt]
            for _ in range(47):
                if nxt == tok.eos_id:
                    break
                out = lm(mx.array([[nxt]], dtype=mx.int32), cache=c)
                nxt = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
                gen.append(nxt)
            last_toks = gen
        print(f"Warmed cache ({len(last_toks)} toks generated on turn 2).", flush=True)

        # ------------------------------------------------------------------
        # 1. Exact Per-Component Decode Profile (layer-by-layer instrumented)
        #    AND Sync-Barrier Cost (28x mx.eval(indices) vs 0x on 100%-hit step!)
        # ------------------------------------------------------------------
        prof_prompt = tok.encode_chat("Describe how Gated DeltaProduct attention works in 4 concise sentences.", skip_think=True)
        cache = lm.make_cache()
        out = lm(mx.array([prof_prompt], dtype=mx.int32), cache=cache)
        nxt = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())

        # First measure 24 normal un-instrumented decode tokens (baseline wall time!)
        reset_cache_stats(paged)
        t0 = time.perf_counter()
        seq_toks: list[int] = []
        for _ in range(24):
            seq_toks.append(nxt)
            out = lm(mx.array([[nxt]], dtype=mx.int32), cache=cache)
            nxt = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
        t_norm = time.perf_counter() - t0
        st_norm = aggregate_cache_stats(paged)
        norm_ms = t_norm * 1000.0 / len(seq_toks)
        print(
            f"\n[1a] Uninstrumented steady decode ({len(seq_toks)} toks): {norm_ms:.2f} ms/tok "
            f"({1000/norm_ms:.2f} tok/s) | L1_hit={100*st_norm['hit_rate']:.1f}% | "
            f"io_wait={st_norm['io_wait_ms']/len(seq_toks):.2f} ms/tok",
            flush=True,
        )

        # Now measure component breakdown across 10 single-token steps using mx.synchronize()!
        comp_ms = {
            "embed": 0.0,
            "router_eval_sync": 0.0,
            "gdp_attention": 0.0,
            "dsa_attention": 0.0,
            "dense_ffn": 0.0,
            "shared_ffn_and_proj": 0.0,
            "paged_io_wait": 0.0,
            "routed_mxfp4_qmm": 0.0,
            "up_proj_and_write": 0.0,
            "final_norm_and_lm_head": 0.0,
        }
        n_prof = 10
        saved_route_indices: list[dict[int, list[int]]] = []
        for _ in range(n_prof):
            step_inds: dict[int, list[int]] = {}
            x_in = mx.array([[nxt]], dtype=mx.int32)
            mx.synchronize()
            ts = time.perf_counter()
            x = lm.model.embed_tokens(x_in)
            streams = mx.broadcast_to(x[..., None, :], (*x.shape[:2], lm.model.num_residuals, x.shape[-1]))
            mx.eval(streams)
            comp_ms["embed"] += (time.perf_counter() - ts) * 1000.0

            for bid, (layer, entry) in enumerate(zip(lm.layers, cache)):
                is_moe = bid in paged_by_bid
                prefetched_decoded = None
                inds_list = None
                if is_moe:
                    ts = time.perf_counter()
                    shortcut_in = layer.ffn.shortcut_moe_pre_norm(layer.shortcut_moe_reader(streams))
                    indices, weights = layer.ffn.route(shortcut_in)
                    mx.eval(indices, weights, shortcut_in)
                    inds_list = [int(e) for e in indices.reshape(-1).tolist()]
                    step_inds[bid] = inds_list
                    comp_ms["router_eval_sync"] += (time.perf_counter() - ts) * 1000.0

                    exp_mod = paged_by_bid[bid]
                    missing = exp_mod.cache.missing_from(inds_list)
                    if missing:
                        prefetched_decoded = exp_mod.store.prefetch_decoded(bid, missing, exp_mod._decode)

                ts = time.perf_counter()
                ax = layer.attention_norm(layer.attention_connection(streams))
                y = layer.attention_connection.write(streams, layer.attention(ax, entry))
                mx.eval(y)
                dt_attn = (time.perf_counter() - ts) * 1000.0
                if layer.is_linear:
                    comp_ms["gdp_attention"] += dt_attn
                else:
                    comp_ms["dsa_attention"] += dt_attn

                if layer.ffn is None:
                    streams = y
                    continue

                if not is_moe:
                    ts = time.perf_counter()
                    xf = layer.ffn_norm(layer.ffn_connection(y))
                    upd = layer.ffn(xf)
                    streams = layer.ffn_connection.write(y, upd)
                    mx.eval(streams)
                    comp_ms["dense_ffn"] += (time.perf_counter() - ts) * 1000.0
                else:
                    ts = time.perf_counter()
                    xf = layer.ffn_norm(layer.ffn_connection(y))
                    shared_out = layer.ffn.shared_experts(xf)
                    latent = layer.ffn.routed_expert_down_proj(shortcut_in)
                    mx.eval(shared_out, latent)
                    comp_ms["shared_ffn_and_proj"] += (time.perf_counter() - ts) * 1000.0

                    exp_mod = paged_by_bid[bid]
                    ts = time.perf_counter()
                    tups = [exp_mod.cache.get(e, prefetched_decoded=prefetched_decoded, admit=True) for e in inds_list]
                    comp_ms["paged_io_wait"] += (time.perf_counter() - ts) * 1000.0

                    ts = time.perf_counter()
                    x2 = latent.reshape(1, latent.shape[-1])
                    w_flat = weights.reshape(-1).astype(mx.float32)
                    acc = mx.zeros((1, latent.shape[-1]), dtype=mx.float32)
                    for k_i, tup in enumerate(tups):
                        acc = acc + exp_mod._run_one_expert(x2, tup).astype(mx.float32) * w_flat[k_i]
                    routed = acc.astype(latent.dtype).reshape(latent.shape)
                    mx.eval(routed)
                    comp_ms["routed_mxfp4_qmm"] += (time.perf_counter() - ts) * 1000.0

                    ts = time.perf_counter()
                    routed = layer.ffn.routed_expert_up_proj(layer.ffn.routed_expert_norm(routed))
                    streams = layer.ffn_connection.write(y, routed.astype(mx.float32) + shared_out)
                    mx.eval(streams)
                    comp_ms["up_proj_and_write"] += (time.perf_counter() - ts) * 1000.0

            ts = time.perf_counter()
            h = lm.model.norm(lm.model.wide_residual_readout(streams))
            logits = lm.speculative_logits_from_hidden(h[:, -1:])
            nxt = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            comp_ms["final_norm_and_lm_head"] += (time.perf_counter() - ts) * 1000.0
            saved_route_indices.append(step_inds)

        comp_avg = {k: round(v / n_prof, 2) for k, v in comp_ms.items()}
        print("\n[1b] Synchronized Per-Component Decode Breakdown (ms/tok):", flush=True)
        tot_sync = sum(comp_avg.values())
        for k, v in comp_avg.items():
            print(f"  {k:26s}: {v:6.2f} ms ({100*v/tot_sync:4.1f}%)", flush=True)
        print(f"  {'SUM (with extra syncs)':26s}: {tot_sync:6.2f} ms vs real uninstrumented {norm_ms:.2f} ms", flush=True)

        # ------------------------------------------------------------------
        # 1c. Exact Cost of the 28 Per-Layer mx.eval(indices) Sync Barriers!
        #     Pre-populate ALL 10 experts of a fixed step in L1 (0 misses),
        #     then compare: (i) normal 28x mx.eval(indices) vs (ii) 0x mid-graph sync (full 40-layer single Metal graph)!
        # ------------------------------------------------------------------
        fixed_inds = saved_route_indices[-1]
        for bid, eids in fixed_inds.items():
            for e in eids:
                paged_by_bid[bid].cache.get(e, admit=True)

        # Helper: run 1 step with 0 mid-graph mx.eval using cached fixed_inds (100% L1 hit, 1 single Metal commit!)
        def step_zero_sync(tok_id: int, kv_cache):
            x = lm.model.embed_tokens(mx.array([[tok_id]], dtype=mx.int32))
            streams = mx.broadcast_to(x[..., None, :], (*x.shape[:2], lm.model.num_residuals, x.shape[-1]))
            for bid, (layer, entry) in enumerate(zip(lm.layers, kv_cache)):
                ax = layer.attention_norm(layer.attention_connection(streams))
                y = layer.attention_connection.write(streams, layer.attention(ax, entry))
                if layer.ffn is None:
                    streams = y
                    continue
                xf = layer.ffn_norm(layer.ffn_connection(y))
                if bid in paged_by_bid:
                    shortcut_in = layer.ffn.shortcut_moe_pre_norm(layer.shortcut_moe_reader(streams))
                    indices, weights = layer.ffn.route(shortcut_in)
                    latent = layer.ffn.routed_expert_down_proj(shortcut_in)
                    exp_mod = paged_by_bid[bid]
                    # Use cached experts directly WITHOUT calling mx.eval(indices)!
                    x2 = latent.reshape(1, latent.shape[-1])
                    w_flat = weights.reshape(-1).astype(mx.float32)
                    acc = mx.zeros((1, latent.shape[-1]), dtype=mx.float32)
                    for k_i, e in enumerate(fixed_inds[bid]):
                        acc = acc + exp_mod._run_one_expert(x2, exp_mod.cache._protected.get(e) or exp_mod.cache._probation[e]).astype(mx.float32) * w_flat[k_i]
                    routed = layer.ffn.routed_expert_up_proj(layer.ffn.routed_expert_norm(acc.astype(latent.dtype).reshape(latent.shape)))
                    shared_out = layer.ffn.shared_experts(xf)
                    streams = layer.ffn_connection.write(y, routed.astype(mx.float32) + shared_out)
                else:
                    streams = layer.ffn_connection.write(y, layer.ffn(xf))
            h = lm.model.norm(lm.model.wide_residual_readout(streams))
            logits = lm.speculative_logits_from_hidden(h[:, -1:])
            return int(mx.argmax(logits[:, -1, :], axis=-1).item())

        # Helper: run 1 step WITH 28x mx.eval(indices) but ALSO 100% L1 hit (0 misses!)
        def step_28_sync_zero_miss(tok_id: int, kv_cache):
            x = lm.model.embed_tokens(mx.array([[tok_id]], dtype=mx.int32))
            streams = mx.broadcast_to(x[..., None, :], (*x.shape[:2], lm.model.num_residuals, x.shape[-1]))
            for bid, (layer, entry) in enumerate(zip(lm.layers, kv_cache)):
                if bid in paged_by_bid:
                    shortcut_in = layer.ffn.shortcut_moe_pre_norm(layer.shortcut_moe_reader(streams))
                    indices, weights = layer.ffn.route(shortcut_in)
                    mx.eval(indices)
                    _ = [int(e) for e in indices.reshape(-1).tolist()]
                ax = layer.attention_norm(layer.attention_connection(streams))
                y = layer.attention_connection.write(streams, layer.attention(ax, entry))
                if layer.ffn is None:
                    streams = y
                    continue
                xf = layer.ffn_norm(layer.ffn_connection(y))
                if bid in paged_by_bid:
                    latent = layer.ffn.routed_expert_down_proj(shortcut_in)
                    exp_mod = paged_by_bid[bid]
                    x2 = latent.reshape(1, latent.shape[-1])
                    w_flat = weights.reshape(-1).astype(mx.float32)
                    acc = mx.zeros((1, latent.shape[-1]), dtype=mx.float32)
                    for k_i, e in enumerate(fixed_inds[bid]):
                        acc = acc + exp_mod._run_one_expert(x2, exp_mod.cache._protected.get(e) or exp_mod.cache._probation[e]).astype(mx.float32) * w_flat[k_i]
                    routed = layer.ffn.routed_expert_up_proj(layer.ffn.routed_expert_norm(acc.astype(latent.dtype).reshape(latent.shape)))
                    shared_out = layer.ffn.shared_experts(xf)
                    streams = layer.ffn_connection.write(y, routed.astype(mx.float32) + shared_out)
                else:
                    streams = layer.ffn_connection.write(y, layer.ffn(xf))
            h = lm.model.norm(lm.model.wide_residual_readout(streams))
            logits = lm.speculative_logits_from_hidden(h[:, -1:])
            return int(mx.argmax(logits[:, -1, :], axis=-1).item())

        # Warm 2 runs then time 10 runs each!
        for _ in range(2):
            step_zero_sync(nxt, lm.make_cache())
            step_28_sync_zero_miss(nxt, lm.make_cache())
        t_a = time.perf_counter()
        for _ in range(10):
            step_zero_sync(nxt, lm.make_cache())
        zero_sync_ms = (time.perf_counter() - t_a) * 1000.0 / 10
        t_b = time.perf_counter()
        for _ in range(10):
            step_28_sync_zero_miss(nxt, lm.make_cache())
        sync28_ms = (time.perf_counter() - t_b) * 1000.0 / 10
        barrier_overhead_ms = sync28_ms - zero_sync_ms
        print(
            f"\n[1c] 100%-L1-Hit Pure Compute Ceiling: 0-barrier={zero_sync_ms:.2f} ms ({1000/zero_sync_ms:.2f} tok/s) | "
            f"28-barrier={sync28_ms:.2f} ms ({1000/sync28_ms:.2f} tok/s) | "
            f"28x mx.eval(indices) barrier cost = {barrier_overhead_ms:+.2f} ms/tok ({barrier_overhead_ms/28:.2f} ms/layer)",
            flush=True,
        )

        report["decode_profile"] = {
            "uninstrumented_ms": round(norm_ms, 2),
            "uninstrumented_tok_s": round(1000.0 / norm_ms, 2),
            "uninstrumented_l1_hit_rate": st_norm["hit_rate"],
            "uninstrumented_io_wait_ms_per_tok": round(st_norm["io_wait_ms"] / len(seq_toks), 2),
            "components_sync_ms": comp_avg,
            "zero_miss_0_barrier_ms": round(zero_sync_ms, 2),
            "zero_miss_0_barrier_tok_s": round(1000.0 / zero_sync_ms, 2),
            "zero_miss_28_barrier_ms": round(sync28_ms, 2),
            "zero_miss_28_barrier_tok_s": round(1000.0 / sync28_ms, 2),
            "barrier_28_cost_ms": round(barrier_overhead_ms, 2),
        }

        # ------------------------------------------------------------------
        # 2. Live K=1, 2, 3, 4 Speculative Verification & Expert Union Study!
        #    Uses REAL consecutive NemoChonk decode tokens (`seq_toks`, len=24)
        #    and measures BOTH stock prefill path AND speculative router-ahead
        #    verify latency + rollback_speculative_cache latency!
        # ------------------------------------------------------------------
        print("\n[2] Live K=1, 2, 3, 4 Speculative Verification Benchmark (real consecutive tokens):", flush=True)
        verify_table: dict[str, Any] = {}
        for K in (1, 2, 3, 4):
            # Test across 5 non-overlapping K-token chunks from real seq_toks
            c_ver = lm.make_cache()
            # Prefill prompt first
            _ = lm(mx.array([prof_prompt], dtype=mx.int32), cache=c_ver)
            mx.eval(c_ver[0][0])

            # Measure unique experts per layer & wall time for speculative_verify_hidden(K tokens) + lm_head!
            reset_cache_stats(paged)
            n_blocks = 5
            tot_v_s = 0.0
            tot_rb_s = 0.0
            unique_counts: list[int] = []
            for bi in range(n_blocks):
                chunk = seq_toks[bi * K : (bi + 1) * K]
                inp = mx.array([chunk], dtype=mx.int32)
                t_v0 = time.perf_counter()
                hidden, _, gdn_states = lm.speculative_verify_hidden(inp, c_ver)
                logits = lm.speculative_logits_from_hidden(hidden)
                mx.eval(logits)
                tot_v_s += time.perf_counter() - t_v0

                # Measure exact rollback cost (simulate rejecting at middle position accept = max(0, K-2))
                if K > 1 and bi == n_blocks - 1:
                    t_rb0 = time.perf_counter()
                    lm.rollback_speculative_cache(c_ver, gdn_states, accepted=max(0, K - 2), block_size=K)
                    mx.synchronize()
                    tot_rb_s = (time.perf_counter() - t_rb0) * 1000.0

            st_v = aggregate_cache_stats(paged)
            v_ms = (tot_v_s / n_blocks) * 1000.0
            # Note: in K>1, PagedMXFP4Experts.weighted groups by unique expert ID, so (hits + misses) / (28 * n_blocks) IS exact mean unique experts/layer!
            uniq_per_layer = (st_v["hits"] + st_v["misses"]) / (28.0 * n_blocks)
            miss_per_layer = st_v["misses"] / (28.0 * n_blocks)
            verify_table[f"K={K}"] = {
                "verify_ms": round(v_ms, 2),
                "unique_experts_per_layer": round(uniq_per_layer, 2),
                "l1_misses_per_layer": round(miss_per_layer, 2),
                "l1_hit_rate": st_v["hit_rate"],
                "io_wait_ms_per_pass": round(st_v["io_wait_ms"] / n_blocks, 2),
                "rollback_ms": round(tot_rb_s, 2),
                "max_tok_s_if_100pct_accept_0draft": round(K * 1000.0 / v_ms, 2),
            }
            print(
                f"  K={K}: verify={v_ms:6.2f} ms/pass | uniq_exp/L={uniq_per_layer:5.2f} (vs {10*K:2d} naive) | "
                f"L1_miss/L={miss_per_layer:5.2f} | io_wait={st_v['io_wait_ms']/n_blocks:5.1f} ms | "
                f"rollback={tot_rb_s:4.1f} ms | ideal_ceil={K*1000/v_ms:5.2f} tok/s",
                flush=True,
            )

        # Estimate 1 MTP draft step cost (= 1 DSA + 1 512-expert MXFP4 ShortcutMoE + lm_head!)
        mtp_step_est_ms = (
            comp_avg["dsa_attention"] / 8.0
            + (comp_avg["router_eval_sync"] + comp_avg["shared_ffn_and_proj"] + comp_avg["routed_mxfp4_qmm"] + comp_avg["up_proj_and_write"]) / 28.0
            + comp_avg["final_norm_and_lm_head"]
            + 2.5  # conservative MTP L1/L2 miss average for 1 MoE layer
        )
        print(f"\n  Estimated single MTP draft step (1 DSA + 1 paged MoE + lm_head): ~{mtp_step_est_ms:.1f} ms/draft_tok", flush=True)
        # Compute net tok/s projections across acceptance rates alpha
        mtp_proj: dict[str, Any] = {"est_draft_step_ms": round(mtp_step_est_ms, 2), "projections": {}}
        for K in (2, 3, 4):
            v_ms = verify_table[f"K={K}"]["verify_ms"]
            rb_ms = verify_table[f"K={K}"]["rollback_ms"]
            # Remember: verifying block_size = K checks (K-1) drafted tokens + yields 1 bonus token from target!
            # Wait: with depth d = K-1 drafts, target runs on [last_accepted, draft_1, ..., draft_{K-1}] -> block_size K!
            # Expected emitted tokens = sum_{i=0}^{K-1} alpha^i = (1 - alpha^K) / (1 - alpha)
            proj_k = {}
            for alpha in (0.65, 0.75, 0.80, 0.85, 0.90):
                e_tok = (1.0 - alpha**K) / (1.0 - alpha)
                p_rej = 1.0 - alpha ** (K - 1)
                step_ms = v_ms + (K - 1) * mtp_step_est_ms + p_rej * rb_ms
                proj_k[f"alpha={alpha:.2f}"] = {
                    "expected_toks": round(e_tok, 2),
                    "total_step_ms": round(step_ms, 1),
                    "net_tok_s": round(e_tok * 1000.0 / step_ms, 2),
                }
            mtp_proj["projections"][f"K={K} (depth={K-1})"] = proj_k
            line = " | ".join(f"a={a:.2f}->{proj_k[f'alpha={a:.2f}']['net_tok_s']:.2f}t/s" for a in (0.65, 0.75, 0.80, 0.85, 0.90))
            print(f"  Projected K={K} (d={K-1}): {line}", flush=True)

        report["mtp_verify"] = verify_table
        report["mtp_projection"] = mtp_proj

        # ------------------------------------------------------------------
        # 3. Diagnose gsm8k_005 & gsm8k_006 Step-0 Token IDs and Top-5 Logits
        # ------------------------------------------------------------------
        gsm_cache = args.gsm8k_json
        if not gsm_cache.exists():
            print(f"\n[3] Skipping GSM8K step-0 diagnostic (cache not found: {gsm_cache})", flush=True)
            gsm_rows = []
        else:
            gsm_rows = json.loads(gsm_cache.read_text())
        diag: dict[str, Any] = {}
        if gsm_rows:
            print("\n[3] Step-0 Raw Token & Top-5 Logit Margin Check on gsm8k_005, 006, 009:", flush=True)
        for idx_g in ((5, 6, 9) if len(gsm_rows) >= 10 else ()):
            item = gsm_rows[idx_g]
            prompt = (
                "Solve the following math problem concisely step by step and finish with '#### <number>'.\n\n"
                f"Question: {item['question']}"
            )
            pids = tok.encode_chat(prompt, skip_think=True)
            c_g = lm.make_cache()
            logits = lm(mx.array([pids], dtype=mx.int32), cache=c_g).logits[0, -1, :].astype(mx.float32)
            mx.eval(logits)
            vals_np = np.asarray(logits)
            top5_ids = np.argsort(-vals_np)[:5].tolist()
            top5 = []
            for tid in top5_ids:
                tstr = next((s for s, r in tok.special_map.items() if r == tid), repr(tok.decode([tid])))
                top5.append({"id": tid, "tok": tstr, "logit": round(float(vals_np[tid]), 3)})
            margin = round(float(vals_np[top5_ids[0]] - vals_np[top5_ids[1]]), 3)
            # Also peek at first 12 raw generated token IDs (without stripping specials!)
            raw_ids = [top5_ids[0]]
            nxt_g = top5_ids[0]
            for _ in range(11):
                l2 = lm(mx.array([[nxt_g]], dtype=mx.int32), cache=c_g).logits[0, -1, :]
                nxt_g = int(mx.argmax(l2).item())
                raw_ids.append(nxt_g)
            diag[item["item_id"]] = {
                "prompt_tail_ids": pids[-6:],
                "top5_step0": top5,
                "top1_top2_margin": margin,
                "first_12_raw_ids": raw_ids,
            }
            print(
                f"  {item['item_id']}: prompt_tail={pids[-4:]} | margin={margin:.3f} | "
                f"top3={[(x['id'], x['tok'], x['logit']) for x in top5[:3]]} | first6={raw_ids[:6]}",
                flush=True,
            )
        report["gsm8k_divergence_diag"] = diag

        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
        print(f"\nSaved profile report to {out_json}", flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
