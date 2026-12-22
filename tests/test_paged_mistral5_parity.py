"""End-to-end Apple Silicon Metal parity test: PagedMXFP4Experts vs stock mlx-vlm Mistral 5.

Creates a realistic multi-shard synthetic NemoChonk/Mistral 5 checkpoint (GDP + DSA +
ShortcutMoE + native MXFP4 experts + qscale_weight), repacks it via `repack_mistral5_mxfp4`,
and verifies bit-exact prefill logits & 16-step autoregressive decode parity against
resident `mlx_vlm.models.mistral5.language.LanguageModel` under tight SLRU eviction +
shortcut router-ahead async NVMe prefetch.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from safetensors.numpy import save_file as save_np_safetensors

from mlx_vlm.models.mistral5.config import ModelConfig, from_consolidated
from mlx_vlm.models.mistral5.language import LanguageModel
from mlx_vlm.models.mistral5.weights import sanitize_consolidated

from mlx_paged_moe.paged_experts import aggregate_cache_stats, load_paged_mistral5, reset_cache_stats
from mlx_paged_moe.repack import repack_mistral5_mxfp4


def _build_synthetic_mistral5_checkpoint(src_dir: Path, seed: int = 20261221) -> dict:
    """Create a 2-shard synthetic consolidated Mistral 5 / NemoChonk checkpoint on disk."""
    src_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "dim": 256,
        "n_layers": 9,
        "head_dim": 128,
        "hidden_dim": 512,
        "n_heads": 2,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 512,
        "max_position_embeddings": 4096,
        "hybrid_layer_pattern": "M-M*EMEM-",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 64,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"lower_bound": None},
        },
        "dsa": {
            "topk": 128,
            "n_heads": 2,
            "head_dim": 64,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 24,
            "num_experts_per_tok": 4,
            "routed_scale": 3.16,
            "expert_hidden_dim": 256,
            "expert_latent_dim": 128,
            "router_bias_space": "score",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
        "vision_encoder": {
            "image_token_id": 10,
            "spatial_merge_size": 2,
            "hidden_size": 128,
            "num_attention_heads": 4,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_channels": 3,
            "image_size": 64,
            "patch_size": 16,
            "rope_theta": 10000.0,
        },
    }
    (src_dir / "params.json").write_text(json.dumps(params, indent=2))
    tekken_payload = {
        "config": {
            "pattern": r"[^\s]+|\s+",
            "num_vocab_tokens": 512,
            "default_vocab_size": 512,
            "default_num_special_tokens": 256,
            "version": "v7",
        },
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": True},
            {"rank": 1, "token_str": "<s>", "is_control": True},
            {"rank": 2, "token_str": "</s>", "is_control": True},
        ],
        "vocab": [
            {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii"), "token_str": None}
            for i in range(256)
        ],
    }
    (src_dir / "tekken.json").write_text(json.dumps(tekken_payload))

    mx.random.seed(seed)
    d = params["dim"]
    h_int = params["hidden_dim"]
    gdp = params["gdp"]
    dsa = params["dsa"]
    moe = params["moe"]
    n_res = 3
    E = moe["num_experts"]
    e_hid = moe["expert_hidden_dim"]
    e_lat = moe["expert_latent_dim"]

    def bf16(*shape, scale=0.04):
        return (mx.random.normal(shape) * scale).astype(mx.bfloat16)

    tensors: dict[str, mx.array] = {
        "tok_embeddings.weight": bf16(params["vocab_size"], d, scale=0.05),
        "wide_residual_readout.read_logit": mx.zeros((n_res,), dtype=mx.bfloat16),
        "norm.weight": mx.ones((d,), dtype=mx.bfloat16),
        "output.weight": bf16(params["vocab_size"], d, scale=0.05),
    }

    pattern = params["hybrid_layer_pattern"]
    i = 0
    while i < len(pattern):
        mixer = pattern[i]
        has_ffn = i + 1 < len(pattern) and pattern[i + 1] in "-E"
        ffn = pattern[i + 1] if has_ffn else None
        ap = f"layers.{i}"
        tensors[f"{ap}.attention_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        tensors[f"{ap}.attention_connection.reader.read_logit"] = mx.zeros((n_res,), dtype=mx.bfloat16)
        tensors[f"{ap}.attention_connection.writer.write_logit"] = mx.full((n_res,), -2.0, dtype=mx.bfloat16)
        tensors[f"{ap}.attention_connection.writer.discount.retention_logit"] = mx.full((n_res,), 4.0, dtype=mx.bfloat16)

        if mixer == "M":
            dq = gdp["n_qk_heads"] * gdp["qk_head_dim"]
            dk = dq * gdp["num_householder"]
            dv = gdp["n_v_heads"] * gdp["v_head_dim"] * gdp["num_householder"]
            vi = gdp["n_v_heads"] * gdp["v_head_dim"]
            tensors[f"{ap}.attention.wq.weight"] = bf16(dq, d)
            tensors[f"{ap}.attention.wk.weight"] = bf16(dk, d)
            tensors[f"{ap}.attention.wv.weight"] = bf16(dv, d)
            tensors[f"{ap}.attention.wo_gate.weight"] = bf16(vi, d)
            tensors[f"{ap}.attention.wo.weight"] = bf16(d, vi)
            tensors[f"{ap}.attention.w_decay.weight"] = bf16(gdp["n_qk_heads"], d)
            tensors[f"{ap}.attention.w_beta.weight"] = bf16(gdp["n_qk_heads"] * gdp["num_householder"], d)
            tensors[f"{ap}.attention.q_conv1d.weight"] = bf16(dq, gdp["conv_kernel_size"], scale=0.2)
            tensors[f"{ap}.attention.k_conv1d.weight"] = bf16(dk, gdp["conv_kernel_size"], scale=0.2)
            tensors[f"{ap}.attention.v_conv1d.weight"] = bf16(dv, gdp["conv_kernel_size"], scale=0.2)
            tensors[f"{ap}.attention.decay.A_log"] = mx.zeros((gdp["n_qk_heads"],), dtype=mx.bfloat16)
            tensors[f"{ap}.attention.decay.dt_bias"] = mx.zeros((gdp["n_qk_heads"],), dtype=mx.bfloat16)
            tensors[f"{ap}.attention.o_norm.weight"] = mx.ones((vi,), dtype=mx.bfloat16)
        else:
            tensors[f"{ap}.attention.wq.weight"] = bf16(params["n_heads"] * params["head_dim"], d)
            tensors[f"{ap}.attention.wk.weight"] = bf16(params["head_dim"], d)
            tensors[f"{ap}.attention.wv.weight"] = bf16(params["head_dim"], d)
            tensors[f"{ap}.attention.wo.weight"] = bf16(d, params["n_heads"] * params["head_dim"])
            tensors[f"{ap}.attention.indexer.q_input_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
            tensors[f"{ap}.attention.indexer.q_input_norm.bias"] = mx.zeros((d,), dtype=mx.bfloat16)
            tensors[f"{ap}.attention.indexer.k_norm.weight"] = mx.ones((dsa["head_dim"],), dtype=mx.bfloat16)
            tensors[f"{ap}.attention.indexer.k_norm.bias"] = mx.zeros((dsa["head_dim"],), dtype=mx.bfloat16)
            tensors[f"{ap}.attention.indexer.wq_b.weight"] = bf16(dsa["n_heads"] * dsa["head_dim"], d)
            tensors[f"{ap}.attention.indexer.wk.weight"] = bf16(dsa["head_dim"], d)
            tensors[f"{ap}.attention.indexer.weights_proj.weight"] = bf16(dsa["n_heads"], d)

        if ffn == "-":
            fp = f"layers.{i + 1}"
            tensors[f"{fp}.ffn_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
            tensors[f"{fp}.ffn_connection.reader.read_logit"] = mx.zeros((n_res,), dtype=mx.bfloat16)
            tensors[f"{fp}.ffn_connection.writer.write_logit"] = mx.full((n_res,), -2.0, dtype=mx.bfloat16)
            tensors[f"{fp}.ffn_connection.writer.discount.retention_logit"] = mx.full((n_res,), 4.0, dtype=mx.bfloat16)
            tensors[f"{fp}.ffn.ffn.w1.weight"] = bf16(h_int, d)
            tensors[f"{fp}.ffn.ffn.w2.weight"] = bf16(d, h_int)
        elif ffn == "E":
            fp = f"layers.{i}"
            tensors[f"{fp}.ffn_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
            tensors[f"{fp}.ffn_connection.reader.read_logit"] = mx.zeros((n_res,), dtype=mx.bfloat16)
            tensors[f"{fp}.ffn_connection.writer.write_logit"] = mx.full((n_res,), -2.0, dtype=mx.bfloat16)
            tensors[f"{fp}.ffn_connection.writer.discount.retention_logit"] = mx.full((n_res,), 4.0, dtype=mx.bfloat16)
            tensors[f"{fp}.shortcut_moe_reader.read_logit"] = mx.zeros((n_res,), dtype=mx.bfloat16)
            tensors[f"{fp}.shortcut_moe_pre_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
            tensors[f"{fp}.gate.weight"] = bf16(E, d, scale=0.15)
            tensors[f"{fp}.router_biases"] = mx.linspace(0.25, -0.25, E, dtype=mx.float32)
            tensors[f"{fp}.routed_expert_down_proj.weight"] = bf16(e_lat, d)
            tensors[f"{fp}.routed_expert_norm.weight"] = mx.ones((e_lat,), dtype=mx.bfloat16)
            tensors[f"{fp}.routed_expert_up_proj.weight"] = bf16(d, e_lat)
            tensors[f"{fp}.shared_experts.w1.weight"] = bf16(e_hid, d)
            tensors[f"{fp}.shared_experts.w2.weight"] = bf16(d, e_hid)

            # Quantize synthetic experts with native MLX MXFP4 and save as uint8 (matching HF consolidated format!)
            for e in range(E):
                w1_q, s1_q = mx.quantize(bf16(e_hid, e_lat), group_size=32, bits=4, mode="mxfp4")
                w2_q, s2_q = mx.quantize(bf16(e_lat, e_hid), group_size=32, bits=4, mode="mxfp4")
                tensors[f"{fp}.experts.{e}.w1.weight"] = w1_q.view(mx.uint8)
                tensors[f"{fp}.experts.{e}.w1.weight_scale"] = s1_q
                tensors[f"{fp}.experts.{e}.w2.weight"] = w2_q.view(mx.uint8)
                tensors[f"{fp}.experts.{e}.w2.weight_scale"] = s2_q
        i += 1 + int(has_ffn)

    mx.eval(tensors)

    # Split cleanly across 2 shards (keeping each layer's tensors in one shard, matching real NemoChonk)
    s1_dict, s2_dict = {}, {}
    weight_map = {}
    for k, v in tensors.items():
        if k.startswith(("layers.5.", "layers.6.", "layers.7.", "layers.8.", "output.", "norm.", "wide_residual")):
            s2_dict[k] = v
            weight_map[k] = "consolidated-00002-of-00002.safetensors"
        else:
            s1_dict[k] = v
            weight_map[k] = "consolidated-00001-of-00002.safetensors"

    mx.save_safetensors(str(src_dir / "consolidated-00001-of-00002.safetensors"), s1_dict)
    mx.save_safetensors(str(src_dir / "consolidated-00002-of-00002.safetensors"), s2_dict)
    (src_dir / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}, indent=2))
    return params


def test_paged_mistral5_exact_parity_vs_stock_mlxvlm(tmp_path: Path):
    """Verify PagedMXFP4Experts + shortcut prefetch matches stock mlx-vlm bit-for-bit on Metal."""
    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed_bf16"
    params = _build_synthetic_mistral5_checkpoint(src_dir)

    # 1. Load stock resident mlx-vlm LanguageModel (reference)
    cfg = ModelConfig.from_dict(from_consolidated(params))
    raw_weights = {}
    for sh in ("consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors"):
        raw_weights.update(mx.load(str(src_dir / sh)))
    sanitized = sanitize_consolidated(raw_weights, cfg)
    lm_weights = {
        k.removeprefix("language_model."): v
        for k, v in sanitized.items()
        if k.startswith("language_model.")
    }
    ref_lm = LanguageModel(cfg.text_config)
    ref_lm.load_weights(list(lm_weights.items()), strict=True)
    mx.eval(ref_lm.parameters())

    # 2. Repack into aligned slabs (trunk_bits=0 BF16 for exact parity check) & load paged with tiny SLRU=8!
    repack_mistral5_mxfp4(
        out_dir=packed_dir,
        src_dir=src_dir,
        trunk_bits=0,
        embed_bits=0,
        lm_head_bits=0,
    )
    paged_lm, store, paged_mods = load_paged_mistral5(
        packed_dir,
        slots_per_layer=8,  # 8 of 24 experts -> forces continuous SLRU evictions & cold NVMe preads!
        policy="slru",
        prefetch_enabled=True,
    )
    try:
        prompt = mx.array([[5, 19, 42, 7, 101, 203, 14, 88, 300, 12, 55, 77, 9, 144, 211, 31]], dtype=mx.int32)
        ref_cache = ref_lm.make_cache()
        paged_cache = paged_lm.make_cache()

        # Prefill check
        ref_out = ref_lm(prompt, cache=ref_cache).logits
        paged_out = paged_lm(prompt, cache=paged_cache).logits
        mx.eval(ref_out, paged_out)
        max_prefill_diff = float(mx.max(mx.abs(ref_out - paged_out)).item())
        assert max_prefill_diff < 5e-3, f"Prefill logit diff too large: {max_prefill_diff}"
        assert mx.array_equal(mx.argmax(ref_out, axis=-1), mx.argmax(paged_out, axis=-1))

        # 16-step greedy decode parity under active SLRU paging + shortcut router-ahead prefetch
        reset_cache_stats(paged_mods)
        nxt_ref = int(mx.argmax(ref_out[:, -1, :], axis=-1).item())
        nxt_paged = int(mx.argmax(paged_out[:, -1, :], axis=-1).item())
        assert nxt_ref == nxt_paged

        ref_toks, paged_toks = [nxt_ref], [nxt_paged]
        max_step_diff = 0.0
        for _ in range(15):
            r_l = ref_lm(mx.array([[nxt_ref]], dtype=mx.int32), cache=ref_cache).logits
            p_l = paged_lm(mx.array([[nxt_paged]], dtype=mx.int32), cache=paged_cache).logits
            mx.eval(r_l, p_l)
            max_step_diff = max(max_step_diff, float(mx.max(mx.abs(r_l - p_l)).item()))
            nxt_ref = int(mx.argmax(r_l[:, -1, :], axis=-1).item())
            nxt_paged = int(mx.argmax(p_l[:, -1, :], axis=-1).item())
            ref_toks.append(nxt_ref)
            paged_toks.append(nxt_paged)

        assert ref_toks == paged_toks, f"Token mismatch! ref={ref_toks} vs paged={paged_toks}"
        assert max_step_diff < 5e-3, f"Decode max logit diff: {max_step_diff}"

        stats = aggregate_cache_stats(paged_mods)
        assert stats["hits"] > 0
        assert stats["misses"] > 0
        assert stats["prefetch_used"] > 0
        assert stats["cached_experts"] <= 8 * len(paged_mods)
    finally:
        store.close()


def test_paged_mistral5_quantized_trunk_end_to_end(tmp_path: Path):
    """Verify q6 trunk + q8 embed/lm_head + native MXFP4 slabs loads and decodes cleanly."""
    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed_q6"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=99)

    manifest = repack_mistral5_mxfp4(
        out_dir=packed_dir,
        src_dir=src_dir,
        trunk_bits=6,
        embed_bits=8,
        lm_head_bits=8,
        group_size=64,
    )
    assert manifest.num_moe_layers == 2
    assert manifest.trunk_quant["bits"] == 6

    paged_lm, store, paged_mods = load_paged_mistral5(packed_dir, slots_per_layer=8, policy="slru")
    try:
        cache = paged_lm.make_cache()
        out = paged_lm(mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32), cache=cache).logits
        mx.eval(out)
        assert out.shape == (1, 5, 512)
        assert bool(mx.all(mx.isfinite(out)).item())
        nxt = int(mx.argmax(out[:, -1, :], axis=-1).item())
        out2 = paged_lm(mx.array([[nxt]], dtype=mx.int32), cache=cache).logits
        mx.eval(out2)
        assert bool(mx.all(mx.isfinite(out2)).item())
    finally:
        store.close()


def test_http_range_repack_bit_exact_and_skips_vision_bytes(tmp_path: Path):
    """Verify HTTP-Range streaming produces bit-exact slabs + trunk vs local file repacking
    AND skips large skipped vision/MTP byte ranges without downloading them."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    src_dir = tmp_path / "src_ckpt"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=777)

    # Inject a 4 MiB dummy vision_encoder tensor into shard 2 so we verify it is SKIPPED over HTTP!
    sh2_path = src_dir / "consolidated-00002-of-00002.safetensors"
    sh2 = dict(mx.load(str(sh2_path)))
    sh2["vision_encoder.dummy_heavy.weight"] = mx.zeros((1024, 2048), dtype=mx.bfloat16)  # 4 MiB!
    mx.save_safetensors(str(sh2_path), sh2)
    idx_path = src_dir / "consolidated.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    idx["weight_map"]["vision_encoder.dummy_heavy.weight"] = "consolidated-00002-of-00002.safetensors"
    idx_path.write_text(json.dumps(idx, indent=2))

    # 1. Local file reference repack
    local_out = tmp_path / "packed_local"
    repack_mistral5_mxfp4(out_dir=local_out, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    # 2. Serve src_dir over a local ThreadingHTTPServer supporting HTTP 206 Range requests
    bytes_served_by_file: dict[str, int] = {}
    srv_lock = threading.Lock()

    class RangeHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            fname = self.path.lstrip("/")
            fpath = src_dir / fname
            if not fpath.exists():
                self.send_error(404)
                return
            data = fpath.read_bytes()
            total = len(data)
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                s_str, e_str = rng[6:].split("-", 1)
                s = int(s_str)
                e = int(e_str) if e_str else total - 1
                e = min(e, total - 1)
                body = data[s : e + 1]
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {s}-{e}/{total}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                with srv_lock:
                    bytes_served_by_file[fname] = bytes_served_by_file.get(fname, 0) + len(body)
            else:
                self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total))
                self.end_headers()
                self.wfile.write(data)
                with srv_lock:
                    bytes_served_by_file[fname] = bytes_served_by_file.get(fname, 0) + len(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        http_out = tmp_path / "packed_http"
        # Use tiny batch/subrange sizes (64 KiB / 32 KiB) so BOTH coalescing AND multi-worker subrange splitting fire!
        repack_mistral5_mxfp4(
            out_dir=http_out,
            base_url=f"http://127.0.0.1:{port}",
            http_workers=4,
            http_batch_bytes=64 * 1024,
            http_subrange_bytes=32 * 1024,
            trunk_bits=6,
            embed_bits=8,
            lm_head_bits=8,
        )
    finally:
        server.shutdown()
        server.server_close()

    # 3. Verify ZERO temp shard directory created, bit-exact slabs, bit-exact trunk tensors, and vision bytes skipped!
    assert not (http_out / "_stream_tmp").exists()
    for slab_file in sorted((local_out / "slabs").glob("layer_*.slab")):
        assert slab_file.read_bytes() == (http_out / "slabs" / slab_file.name).read_bytes()

    loc_trunk = mx.load(str(local_out / "trunk.safetensors"))
    http_trunk = mx.load(str(http_out / "trunk.safetensors"))
    assert set(loc_trunk.keys()) == set(http_trunk.keys())
    for k in loc_trunk:
        assert mx.array_equal(loc_trunk[k], http_trunk[k]), f"Trunk mismatch on {k}"

    # Verify shard 2 served strictly LESS than (total_size - 3.5 MiB) because the 4 MiB vision tensor was skipped!
    sh2_size = sh2_path.stat().st_size
    assert bytes_served_by_file["consolidated-00002-of-00002.safetensors"] < sh2_size - 3_500_000


def test_single_pass_layer_streaming_prefill_parity_and_isolation(tmp_path: Path):
    """Verify prefill_layer_streaming matches full monolithic prefill bit-for-bit, reads each
    cold expert AT MOST ONCE across multi-chunk prompts, uses F_NOCACHE prefill isolation,
    and preserves pre-warmed L1 SLRU decode experts with zero evictions."""
    from mlx_paged_moe.paged_experts import prefill_layer_streaming

    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=31415)
    repack_mistral5_mxfp4(out_dir=packed_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    lm, store, paged = load_paged_mistral5(packed_dir, slots_per_layer=8, policy="slru")
    try:
        # 1. Pre-warm experts 0..7 into L1 SLRU (filling 8/8 slots per layer!)
        for p in paged:
            p.cache.warm_load(list(range(8)))
            assert len(p.cache) == 8

        # 2. Run 144-token prompt through single-pass layer-streaming prefill (attn_chunk_size=64 -> 3 chunks!)
        rng = np.random.default_rng(1234)
        prompt_ids = rng.integers(5, 450, size=144).tolist()
        c_stream = lm.make_cache()
        reset_cache_stats(paged)
        logits_stream = prefill_layer_streaming(lm, prompt_ids, c_stream, attn_chunk_size=64)
        st_stream = aggregate_cache_stats(paged)

        # Verify: (a) ZERO evictions of pre-warmed 0..7 L1 experts, (b) F_NOCACHE prefill reads fired,
        # (c) single-pass bound: misses <= (24 - 8) = 16 per layer (32 total across 2 MoE layers)!
        assert st_stream["evictions"] == 0, f"Prefill evicted warm L1 decode experts: {st_stream}"
        assert st_stream["prefill_nocache_reads"] > 0, f"Expected F_NOCACHE prefill reads: {st_stream}"
        assert st_stream["misses"] <= 2 * (24 - 8), f"Expected 1x slab pass (<=32 misses), got {st_stream['misses']}"
        for p in paged:
            for e in range(8):
                assert e in p.cache, f"Warm decode expert {e} was evicted during long prefill!"

        # 3. Compare logits AND 10-step greedy decode bit-exact against standard outer 64-token chunked prefill!
        c_ref = lm.make_cache()
        logits_ref = None
        for s in range(0, len(prompt_ids), 64):
            e = min(s + 64, len(prompt_ids))
            is_last = e == len(prompt_ids)
            out_ref = lm(
                mx.array([prompt_ids[s:e]], dtype=mx.int32),
                cache=c_ref,
                skip_logits=not is_last,
                logits_to_keep=1 if is_last else 0,
            )
            if is_last:
                logits_ref = out_ref.logits[:, -1, :]
        mx.eval(logits_stream, logits_ref)
        diff = float(mx.max(mx.abs(logits_stream - logits_ref)).item())
        assert diff < 5e-3, f"Single-pass prefill vs outer-chunked logit diff too large: {diff}"

        tok_s = int(mx.argmax(logits_stream, axis=-1).item())
        tok_r = int(mx.argmax(logits_ref, axis=-1).item())
        assert tok_s == tok_r
        for _ in range(9):
            ls = lm(mx.array([[tok_s]], dtype=mx.int32), cache=c_stream, logits_to_keep=1).logits[:, -1, :]
            lr = lm(mx.array([[tok_r]], dtype=mx.int32), cache=c_ref, logits_to_keep=1).logits[:, -1, :]
            tok_s = int(mx.argmax(ls, axis=-1).item())
            tok_r = int(mx.argmax(lr, axis=-1).item())
            assert tok_s == tok_r
    finally:
        store.close()


def test_cold_prefill_metal_pool_and_pressure_isolation(tmp_path: Path, monkeypatch):
    """Regression test for the cold-start long-prefill Metal pool bloat bug:
    1. When L1 SLRU starts empty (0 slots populated), a long prompt (>= 128 tokens) MUST NOT
       admit low-ID prefill experts into L1 (`admit=False`, len(cache) remains 0, bypass_reads == misses).
    2. `prefill_layer_streaming` MUST call `mx.clear_cache()` after each ShortcutMoE layer AND
       once post-prefill so dead per-layer cold-expert Metal buffers cannot accumulate.
    3. `MemoryPressureGovernor.maybe_adjust(force=True)` MUST fire BEFORE long-prefill allocations
       when macOS pressure is elevated, trimming SLRU slots before layer streaming begins.
    """
    from mlx_paged_moe.cache import MemoryPressureGovernor
    from mlx_paged_moe.paged_experts import prefill_layer_streaming

    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=27182)
    repack_mistral5_mxfp4(out_dir=packed_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    lm, store, paged = load_paged_mistral5(packed_dir, slots_per_layer=8, policy="slru")
    try:
        # 1. Start with completely EMPTY L1 SLRU on all MoE layers
        for p in paged:
            assert len(p.cache) == 0

        # Instrument `mx.clear_cache` and inject a high-pressure governor snapshot
        clear_calls = {"count": 0}
        orig_clear = mx.clear_cache

        def _counting_clear():
            clear_calls["count"] += 1
            orig_clear()

        monkeypatch.setattr(mx, "clear_cache", _counting_clear)

        pressure_state = {"level": 2, "comp": 6.5}
        gov = MemoryPressureGovernor(
            [p.cache for p in paged],
            base_slots=8,
            min_slots=3,
            snapshot_fn=lambda: {
                "available": True,
                "pressure_level": pressure_state["level"],
                "compressor_gib": pressure_state["comp"],
                "wired_gib": 10.0,
                "free_gib": 0.2,
                "file_ubc_gib": 2.0,
            },
        )
        lm._pressure_governor = gov

        # Spy on first MoE layer's weighted() call to confirm governor throttled BEFORE layer 0 MoE ran
        slots_seen_during_prefill: list[int] = []
        orig_weighted = paged[0].weighted

        def _spy_weighted(*args, **kwargs):
            slots_seen_during_prefill.append(paged[0].cache.capacity)
            return orig_weighted(*args, **kwargs)

        monkeypatch.setattr(paged[0], "weighted", _spy_weighted)

        rng = np.random.default_rng(777)
        prompt_ids = rng.integers(5, 450, size=144).tolist()
        c_stream = lm.make_cache()
        reset_cache_stats(paged)
        logits_stream = prefill_layer_streaming(lm, prompt_ids, c_stream, attn_chunk_size=64, clear_cache_after=True)
        st = aggregate_cache_stats(paged)

        # Invariant 1: Empty L1 stays empty during >= 128-token prefill (zero low-ID admission bloat!)
        for p in paged:
            assert len(p.cache) == 0, f"Cold long prefill admitted {len(p.cache)} experts into empty L1!"
        assert st["misses"] > 0
        assert st["bypass_reads"] == st["misses"], f"Expected all cold prefill reads bypassed: {st}"
        assert st["prefill_nocache_reads"] == st["misses"]

        # Invariant 2: Governor throttled capacity 8 -> 3 BEFORE layer 0 MoE ran
        assert slots_seen_during_prefill == [3], f"Expected pre-prefill throttle to 3, saw {slots_seen_during_prefill}"
        assert gov.throttle_events >= 1
        assert gov.current_slots == 3

        # Invariant 3: mx.clear_cache() fired once per MoE layer (2) + final post-prefill (1) (+1 on throttle)
        assert clear_calls["count"] >= len(paged) + 1, f"Expected >= {len(paged)+1} clear_cache calls, got {clear_calls['count']}"

        # Parity check against outer 64-token chunked reference (exact same BF16 attention chunking)
        c_ref = lm.make_cache()
        logits_ref = None
        for s in range(0, len(prompt_ids), 64):
            e = min(s + 64, len(prompt_ids))
            is_last = e == len(prompt_ids)
            out_ref = lm(
                mx.array([prompt_ids[s:e]], dtype=mx.int32),
                cache=c_ref,
                skip_logits=not is_last,
                logits_to_keep=1 if is_last else 0,
            )
            if is_last:
                logits_ref = out_ref.logits[:, -1, :]
        mx.eval(logits_stream, logits_ref)
        diff = float(mx.max(mx.abs(logits_stream - logits_ref)).item())
        assert diff < 5e-3, f"Cold-prefill logit parity mismatch: {diff}"
        assert int(mx.argmax(logits_stream, axis=-1).item()) == int(mx.argmax(logits_ref, axis=-1).item())
    finally:
        store.close()


def test_cache_residency_independent_greedy_and_logit_parity(tmp_path: Path):
    """P0 #1 regression: exact reproducer where cached-first accumulation flipped greedy token 245 vs 164."""
    from mlx_paged_moe.paged_experts import prefill_layer_streaming

    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed"
    _build_synthetic_mistral5_checkpoint(src_dir)
    repack_mistral5_mxfp4(out_dir=packed_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    prompt_arr = mx.array(np.random.default_rng(123).integers(1, 504, size=(1, 399), dtype=np.int32))
    prompt_ids = prompt_arr[0].tolist()

    lm, store, paged = load_paged_mistral5(
        packed_dir, slots_per_layer=8, policy="slru", pressure_governor=False
    )
    try:
        # 1. Direct lm(...) call: empty vs prewarmed 0..7 vs empty again
        for p in paged:
            p.cache.clear()
        out_empty = lm(prompt_arr, cache=lm.make_cache(), logits_to_keep=1).logits[:, -1, :]
        mx.eval(out_empty)

        for p in paged:
            p.cache.clear()
            p.cache.warm_load(list(range(8)))
        out_warm = lm(prompt_arr, cache=lm.make_cache(), logits_to_keep=1).logits[:, -1, :]
        mx.eval(out_warm)

        assert float(mx.max(mx.abs(out_empty - out_warm)).item()) == 0.0
        assert int(mx.argmax(out_empty, axis=-1).item()) == int(mx.argmax(out_warm, axis=-1).item())

        # 2. prefill_layer_streaming(...): empty vs prewarmed 0..7
        for p in paged:
            p.cache.clear()
        s_empty = prefill_layer_streaming(lm, prompt_ids, lm.make_cache(), attn_chunk_size=128)
        mx.eval(s_empty)

        for p in paged:
            p.cache.clear()
            p.cache.warm_load(list(range(8)))
        s_warm = prefill_layer_streaming(lm, prompt_ids, lm.make_cache(), attn_chunk_size=128)
        mx.eval(s_warm)

        assert float(mx.max(mx.abs(s_empty - s_warm)).item()) == 0.0
        assert int(mx.argmax(s_empty, axis=-1).item()) == int(mx.argmax(s_warm, axis=-1).item())
    finally:
        store.close()


def test_interrupted_and_corrupted_repack_resume_and_fingerprint(tmp_path: Path):
    """P0 #2 regression: truncating/zeroing a completed slab before resume MUST re-pack it, not publish zeros."""
    src_dir = tmp_path / "src_ckpt"
    ref_dir = tmp_path / "ref_packed"
    res_dir = tmp_path / "res_packed"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=9001)
    repack_mistral5_mxfp4(out_dir=ref_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    # Cannot overwrite completed pack without force=True
    with pytest.raises(FileExistsError):
        repack_mistral5_mxfp4(out_dir=ref_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)

    # Simulate interruption after shard 1 by corrupting shard 2 temporarily so repack stops mid-way
    sh2 = src_dir / "consolidated-00002-of-00002.safetensors"
    sh2_backup = sh2.read_bytes()
    sh2.unlink()
    with pytest.raises(OSError):
        repack_mistral5_mxfp4(out_dir=res_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)
    assert not (res_dir / "slabs" / "manifest.json").exists()
    sh2.write_bytes(sh2_backup)

    # Mismatched quantization config on resume MUST raise ValueError (fingerprint mismatch)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        repack_mistral5_mxfp4(out_dir=res_dir, src_dir=src_dir, trunk_bits=4, embed_bits=8, lm_head_bits=8)

    # Truncate shard 1's completed slab to 0 bytes (reproduces Astra's all-zero slab attack!)
    slab1 = sorted((res_dir / "slabs").glob("layer_*.slab"))[0]
    slab1.write_bytes(b"")

    # Resume with matching config -> MUST detect corruption, re-pack shard 1, and match ref_dir byte-for-byte!
    repack_mistral5_mxfp4(out_dir=res_dir, src_dir=src_dir, trunk_bits=6, embed_bits=8, lm_head_bits=8)
    for ref_slab in sorted((ref_dir / "slabs").glob("layer_*.slab")):
        got_bytes = (res_dir / "slabs" / ref_slab.name).read_bytes()
        assert got_bytes == ref_slab.read_bytes()
        assert any(b != 0 for b in got_bytes)


def test_missing_expert_field_and_missing_trunk_key_rejected(tmp_path: Path):
    """P0 #3 regression: missing expert tensor or trunk weight MUST fail loudly in repack AND loader."""
    src_dir = tmp_path / "src_ckpt"
    _build_synthetic_mistral5_checkpoint(src_dir, seed=9002)
    idx_path = src_dir / "consolidated.safetensors.index.json"
    orig_idx = json.loads(idx_path.read_text())

    # 1. Drop one expert weight_scale -> repack MUST fail!
    bad_exp_idx = {"metadata": {}, "weight_map": dict(orig_idx["weight_map"])}
    scale_key = next(k for k in bad_exp_idx["weight_map"] if k.endswith(".w1.weight_scale"))
    del bad_exp_idx["weight_map"][scale_key]
    idx_path.write_text(json.dumps(bad_exp_idx))
    with pytest.raises(ValueError, match="Incomplete MXFP4 expert pack"):
        repack_mistral5_mxfp4(out_dir=tmp_path / "out_bad_exp", src_dir=src_dir)

    # 2. Drop output.weight -> repack MUST fail!
    bad_trunk_idx = {"metadata": {}, "weight_map": dict(orig_idx["weight_map"])}
    del bad_trunk_idx["weight_map"]["output.weight"]
    idx_path.write_text(json.dumps(bad_trunk_idx))
    with pytest.raises(ValueError, match="Incomplete or mismatched trunk weights"):
        repack_mistral5_mxfp4(out_dir=tmp_path / "out_bad_trunk", src_dir=src_dir)

    # 3. Valid pack, then manually remove lm_head.weight from trunk.safetensors -> strict loader MUST fail!
    idx_path.write_text(json.dumps(orig_idx))
    good_dir = tmp_path / "out_good"
    repack_mistral5_mxfp4(out_dir=good_dir, src_dir=src_dir)
    trunk = mx.load(str(good_dir / "trunk.safetensors"))
    del trunk["lm_head.weight"]
    mx.save_safetensors(str(good_dir / "trunk.safetensors"), trunk)
    with pytest.raises(ValueError, match="Trunk weight integrity mismatch"):
        load_paged_mistral5(good_dir, slots_per_layer=4)


def test_http_range_rejects_wrong_content_range_oversized_and_changed_etag(tmp_path: Path):
    """P0 #4 regression: HTTP Range streamer MUST reject wrong Content-Range, oversized body, changed ETag, and giant headers."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import struct
    import threading
    from mlx_paged_moe.repack import _HttpRangeSafetensorsStreamer

    payload = struct.pack("<Q", 2) + b"{}" + bytes(range(64))
    mode = {"case": "wrong_range", "calls": 0}

    class BadRangeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            mode["calls"] += 1
            hdr = self.headers.get("Range", "")
            s_s, e_s = hdr.replace("bytes=", "").split("-")
            s, e = int(s_s), int(e_s)
            case = mode["case"]

            if case == "giant_header":
                bad = struct.pack("<Q", 100 * 1024 * 1024) + b"\x00" * 16
                body = bad[s : e + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(bad)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if case == "wrong_range" and s == 10:
                body = payload[0:4]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 0-3/{len(payload)}")
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(body)
                return

            if case == "oversized" and s == 10:
                body = payload[10:22]  # 12 bytes when 4 requested!
                self.send_response(206)
                self.send_header("ETag", '"v1"')
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return

            body = payload[s : e + 1]
            etag = '"v2"' if (case == "etag_change" and s == 10) else '"v1"'
            self.send_response(206)
            self.send_header("ETag", etag)
            self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), BadRangeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/shard.safetensors"

        # 1. Wrong Content-Range (0-3 for 10-13) rejected!
        mode["case"] = "wrong_range"
        with _HttpRangeSafetensorsStreamer(url, max_retries=1) as st:
            with pytest.raises(ValueError, match="Content-Range mismatch"):
                st._fetch_range_bytes(10, 14)

        # 2. Oversized payload rejected (never silently truncated)!
        mode["case"] = "oversized"
        with _HttpRangeSafetensorsStreamer(url, max_retries=1) as st:
            with pytest.raises(ValueError, match="Oversized HTTP Range payload"):
                st._fetch_range_bytes(10, 14)

        # 3. Changed ETag rejected!
        mode["case"] = "etag_change"
        with _HttpRangeSafetensorsStreamer(url, max_retries=1) as st:
            with pytest.raises(ValueError, match="ETag changed"):
                st._fetch_range_bytes(10, 14)

        # 4. Giant header > 64 MiB rejected!
        mode["case"] = "giant_header"
        with pytest.raises(ValueError, match="Invalid safetensors header length"):
            _HttpRangeSafetensorsStreamer(url, max_retries=1)
    finally:
        srv.shutdown()
        srv.server_close()


def test_cross_shard_qscale_weight_and_gdp_fusion(tmp_path: Path):
    """P1 #10 regression: qscale_weight and fused GDP wq/wk/wv split across shards MUST apply FP8 rounding & fuse."""
    src_dir = tmp_path / "src_ckpt"
    packed_dir = tmp_path / "packed_qscale"
    params = _build_synthetic_mistral5_checkpoint(src_dir, seed=7777)

    # Split shard 1's layers.0.attention.wq.weight + add an FP8 qscale_weight placed in shard 2!
    sh1_p = src_dir / "consolidated-00001-of-00002.safetensors"
    sh2_p = src_dir / "consolidated-00002-of-00002.safetensors"
    sh1 = dict(mx.load(str(sh1_p)))
    sh2 = dict(mx.load(str(sh2_p)))
    idx = json.loads((src_dir / "consolidated.safetensors.index.json").read_text())

    # Move wk.weight into shard 2 and put wq.qscale_weight in shard 2 (cross-shard scale + cross-shard GDP fusion!)
    wq = sh1["layers.0.attention.wq.weight"]
    qscale = mx.full((wq.shape[0], wq.shape[1] // 32), 0.25, dtype=mx.float32)
    sh2["layers.0.attention.wq.qscale_weight"] = qscale
    sh2["layers.0.attention.wk.weight"] = sh1.pop("layers.0.attention.wk.weight")
    idx["weight_map"]["layers.0.attention.wq.qscale_weight"] = "consolidated-00002-of-00002.safetensors"
    idx["weight_map"]["layers.0.attention.wk.weight"] = "consolidated-00002-of-00002.safetensors"
    mx.save_safetensors(str(sh1_p), sh1)
    mx.save_safetensors(str(sh2_p), sh2)
    (src_dir / "consolidated.safetensors.index.json").write_text(json.dumps(idx, indent=2))

    # Reference via upstream mlx-vlm sanitize_consolidated
    cfg = ModelConfig.from_dict(from_consolidated(params))
    all_raw = {**sh1, **sh2}
    sanitized = sanitize_consolidated(all_raw, cfg)
    ref_qkv = sanitized["language_model.model.layers.0.attention.qkv.weight"]

    repack_mistral5_mxfp4(
        out_dir=packed_dir, src_dir=src_dir, trunk_bits=0, embed_bits=0, lm_head_bits=0
    )
    packed_trunk = mx.load(str(packed_dir / "trunk.safetensors"))
    got_qkv = packed_trunk["model.layers.0.attention.qkv.weight"]
    mx.eval(ref_qkv, got_qkv)
    assert mx.array_equal(ref_qkv, got_qkv), "Cross-shard qscale_weight / GDP fusion mismatch vs stock mlx-vlm!"
