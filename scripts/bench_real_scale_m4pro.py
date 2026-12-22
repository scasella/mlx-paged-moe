#!/usr/bin/env python3
"""Full-95B-dimension single-layer Metal + NVMe benchmark for mlx-paged-moe on Apple Silicon.

Creates ONE real-scale NemoChonk-Nano MoE block (dim=3072, GDP 24x128/64x3, shared_experts 4096,
512 native-MXFP4 experts = 1.59375 GiB aligned slab on real NVMe SSD), benchmarks decode latency
with and without `shortcut_moe_pos1` router-ahead async prefetch across controlled miss counts
(0, 1, 2, and 3 cold experts/token = 0%, 10%, 20%, and 30% miss rates), and deletes the temporary slab afterward.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_vlm.models.mistral5.config import TextConfig
from mlx_vlm.models.mistral5.language import DecoderLayer

from mlx_paged_moe.paged_experts import (
    PagedMXFP4Experts,
    _make_shortcut_prefetch_class,
    aggregate_cache_stats,
    reset_cache_stats,
)
from mlx_paged_moe.slab import FORMAT_VERSION, ExpertSlabLayout, SlabManifest, SlabStore


def main() -> None:
    E = 512
    layout = ExpertSlabLayout.for_mxfp4_glu2(expert_latent_dim=768, expert_hidden_dim=4096)
    stride = layout.record_stride_bytes
    assert stride == 3_342_336

    with tempfile.TemporaryDirectory(prefix="mlx_paged_95b_bench_") as td:
        slabs_dir = Path(td)
        slab_path = slabs_dir / "layer_00.slab"
        # Write one realistic 512-expert (1.59375 GiB) aligned MXFP4 slab to NVMe and fsync
        rng = np.random.default_rng(42)
        chunk_e = 16
        w1_blk = rng.integers(0, 255, size=(chunk_e, 4096, 384), dtype=np.uint8)
        s1_blk = rng.integers(118, 126, size=(chunk_e, 4096, 24), dtype=np.uint8)
        w2_blk = rng.integers(0, 255, size=(chunk_e, 768, 2048), dtype=np.uint8)
        s2_blk = rng.integers(118, 126, size=(chunk_e, 768, 128), dtype=np.uint8)
        rec16 = bytearray(chunk_e * stride)
        for i in range(chunk_e):
            rec16[i * stride : (i + 1) * stride] = layout.pack_numpy_to_bytes(w1_blk[i], s1_blk[i], w2_blk[i], s2_blk[i])
        with open(slab_path, "wb") as fh:
            for _ in range(E // chunk_e):
                fh.write(rec16)
            fh.flush()
            os.fsync(fh.fileno())

        manifest = SlabManifest(
            format=FORMAT_VERSION,
            source_repo="bench_95b",
            num_moe_layers=1,
            moe_block_indices=[0],
            num_experts=E,
            layout=layout,
            layers={"0": "layer_00.slab"},
            trunk_quant={"bits": 6, "group_size": 64},
        )
        manifest.save(slabs_dir / "manifest.json")

        # Build ONE full-95B-scale NemoChonk GDP + ShortcutMoE DecoderLayer (q6 dense trunk)
        cfg = TextConfig(
            hidden_size=3072,
            intermediate_size=12288,
            vocab_size=262144,
            num_attention_heads=16,
            head_dim=256,
            hybrid_layer_pattern="ME",
            gdp={
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "num_householder": 3,
                "decay": {"lower_bound": None},
            },
            dsa={"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6},
            moe={
                "num_experts": E,
                "num_experts_per_tok": 10,
                "routed_scale": 3.16,
                "expert_hidden_dim": 4096,
                "expert_latent_dim": 768,
                "router_bias_space": "score",
            },
            num_residuals=3,
            max_forget=0.1,
        )

        store = SlabStore(slabs_dir, nocache=True, io_workers=4)
        try:
            layer = DecoderLayer(cfg, "M", "E")
            # Drop 512-expert resident tensors immediately before quantizing dense trunk
            paged = PagedMXFP4Experts(block_idx=0, store=store, slots=152, policy="slru", prefetch_enabled=True)
            layer.ffn.experts = paged
            nn.quantize(
                layer,
                class_predicate=lambda p, m: (
                    {"bits": 6, "group_size": 64}
                    if isinstance(m, nn.Linear)
                    and not p.endswith((".gate", ".w_decay", ".w_beta"))
                    and m.weight.shape[-1] % 64 == 0
                    else False
                ),
            )
            layer.__class__ = _make_shortcut_prefetch_class(type(layer))
            mx.eval(layer.parameters())

            # Warm 152 slots in SLRU cache
            paged.cache.warm_load(list(range(152)))

            # Helper to force exact number of cold misses per decode token while keeping full real layer compute!
            from mlx_vlm.models.cache import ArraysCache

            results = {}
            for prefetch in (False, True):
                paged.prefetch_enabled = prefetch
                for miss_per_tok in (0, 1, 2, 3):
                    cache = ArraysCache(2)
                    # Warmup GDP state
                    s_init = mx.random.normal((1, 1, 3, 3072)).astype(mx.bfloat16)
                    mx.eval(layer(s_init, cache))
                    reset_cache_stats( [paged] )

                    # Override route() deterministically to emit (10 - miss_per_tok) hot hits + miss_per_tok cold misses
                    step_ctr = [0]
                    orig_route = layer.ffn.route

                    def _controlled_route(x, _m=miss_per_tok, _ctr=step_ctr):
                        k = _ctr[0]
                        _ctr[0] += 1
                        # Still run real router GEMV so compute cost is 100% realistic!
                        _, real_w = orig_route(x)
                        hot_ids = list(range(10 - _m))
                        cold_base = 200 + ((k * max(1, _m)) % 280)
                        cold_ids = [cold_base + j for j in range(_m)]
                        ids = mx.array([[[*(hot_ids + cold_ids)]]], dtype=mx.uint32)
                        return ids, real_w

                    layer.ffn.route = _controlled_route  # type: ignore[method-assign]
                    # Strict isolation: clear cache completely, warm ONLY 0..151, and assert exact miss counts!
                    paged.cache.clear()
                    paged.cache.warm_load(list(range(152)))
                    # Promote 0..9 to Protected so hot_ids never evict
                    for h_e in range(10):
                        paged.cache.get(h_e)
                    reset_cache_stats([paged])

                    x_step = mx.random.normal((1, 1, 3, 3072)).astype(mx.bfloat16)
                    mx.eval(x_step)
                    n_steps = 40
                    t0 = time.perf_counter()
                    for _ in range(n_steps):
                        y = layer(x_step, cache)
                        mx.eval(y)
                    dt_ms = (time.perf_counter() - t0) / n_steps * 1000.0
                    layer.ffn.route = orig_route  # type: ignore[method-assign]

                    st = aggregate_cache_stats([paged])
                    expected_misses = n_steps * miss_per_tok
                    assert st["misses"] == expected_misses, f"Expected {expected_misses} misses, got {st['misses']}"
                    if prefetch:
                        assert st["prefetch_used"] == expected_misses, f"Expected {expected_misses} prefetches, got {st['prefetch_used']}"

                    # Extrapolate full 40-block NemoChonk-Nano (28 MoE + 12 dense/attn + q8 lm_head ~2.5 ms)
                    est_total_ms = 28.0 * dt_ms + 9.1
                    est_tps = 1000.0 / est_total_ms
                    key = f"prefetch_{int(prefetch)}_miss{miss_per_tok}"
                    results[key] = {
                        "layer_ms": round(dt_ms, 3),
                        "est_95b_tok_s": round(est_tps, 1),
                        "cache": st,
                    }
                    print(
                        f"prefetch={str(prefetch):5s} | misses={st['misses']:3d}/{n_steps*10} ({miss_per_tok*10:2d}%) | "
                        f"pf_used={st['prefetch_used']:3d} | 1-block={dt_ms:5.2f} ms | est 95B={est_tps:4.1f} tok/s | "
                        f"io_wait={st['io_wait_ms']/n_steps:.2f} ms/L",
                        flush=True,
                    )
            print(f"\nPeak Metal memory during full-95B-scale block bench: {mx.get_peak_memory()/(1<<30):.2f} GiB")
        finally:
            store.close()


if __name__ == "__main__":
    main()
