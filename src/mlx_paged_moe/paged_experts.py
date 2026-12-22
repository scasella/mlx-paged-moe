"""Drop-in PagedMXFP4Experts + Shortcut-MoE router-ahead async prefetch for MLX / mlx-vlm.

Replaces `mlx_vlm.models.mistral5.language.PackedExperts` with a dynamic-SLRU NVMe-paged
executor backed by `SlabStore`, and subclasses `DecoderLayer` on ShortcutMoE blocks to
kick off async F_NOCACHE pread() of cold experts BEFORE GDP/DSA attention and shared FFN
compute run (exploiting Mistral 5's `shortcut_moe_pos1` pre-attention routing).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import Future
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .cache import (
    ExpertCacheStats,
    MemoryPressureGovernor,
    SLRUExpertCache,
    auto_slots_per_layer,
    bytes_to_mlx_mxfp4,
)
from .slab import SlabStore


@mx.compile
def _routed_clamped_relu2(x: mx.array, limit: float) -> mx.array:
    """Bit-exact match to mlx_vlm/models/mistral5/language.py:_routed_activation."""
    clamped = nn.relu(limit * mx.tanh(x.astype(mx.float32) / limit))
    return mx.square(clamped.astype(x.dtype))


class PagedMXFP4Experts(nn.Module):
    """Dynamic-SLRU NVMe-paged MXFP4 expert module (zero-loss, O(1) Metal eviction)."""

    def __init__(
        self,
        *,
        block_idx: int,
        store: SlabStore,
        slots: int,
        limit: float = 16.0,
        policy: str = "slru",
        protected_fraction: float = 0.75,
        prefetch_enabled: bool = True,
        cross_layer_lookahead: bool = True,
        prefill_prefetch_window: int = 8,
        prefill_eval_chunk: int = 32,
    ):
        super().__init__()
        self.block_idx = int(block_idx)
        self.store = store
        self.limit = float(limit)
        self.prefetch_enabled = bool(prefetch_enabled)
        self.cross_layer_lookahead = bool(cross_layer_lookahead)
        self.prefill_prefetch_window = int(prefill_prefetch_window)
        self.prefill_eval_chunk = int(prefill_eval_chunk)

        rdr = store.reader(self.block_idx)
        layout = store.layout

        def _decode(raw: bytes):
            return bytes_to_mlx_mxfp4(raw, layout)

        self._decode = _decode
        self._reader = rdr

        def _load(expert_id: int):
            return rdr.read_mlx_decode(expert_id)

        self.cache = SLRUExpertCache(
            slots,
            loader=_load,
            raw_decoder=_decode,
            policy=policy,
            protected_fraction=protected_fraction,
        )

    def _run_one_expert(self, x_in: mx.array, expert_tuple: tuple[mx.array, mx.array, mx.array, mx.array]) -> mx.array:
        w1, s1, w2, s2 = expert_tuple
        h = mx.quantized_matmul(x_in, w1, s1, transpose=True, group_size=32, bits=4, mode="mxfp4")
        h = _routed_clamped_relu2(h, self.limit)
        return mx.quantized_matmul(h, w2, s2, transpose=True, group_size=32, bits=4, mode="mxfp4")

    def weighted(
        self,
        x: mx.array,
        indices: mx.array,
        weights: mx.array,
        *,
        prefetched: dict[int, Future[bytes]] | None = None,
        prefetched_decoded: dict[int, Future[Any]] | None = None,
        prefetched_decode_tagged: dict[int, Future[tuple[Any, bool]]] | None = None,
        indices_list: list[int] | None = None,
        isolate_prefill: bool = True,
    ) -> mx.array:
        """Drop-in replacement for PackedExperts.weighted(x, indices, weights)."""
        orig_shape = x.shape
        d = orig_shape[-1]
        n_tok = int(x.size // d)

        # Fast decode path (B=1, T=1): 10 per-expert mx.quantized_matmul ops in ONE MLX graph
        if n_tok == 1:
            x2 = x.reshape(1, d)
            if indices_list is None:
                mx.eval(indices)
                indices_list = [int(e) for e in indices.reshape(-1).tolist()]
            w_flat = weights.reshape(-1).astype(mx.float32)

            # If caller did not already prefetch cold misses, kick off parallel hybrid fetch right now
            if prefetched is None and prefetched_decoded is None and prefetched_decode_tagged is None and self.prefetch_enabled:
                missing = self.cache.missing_from(indices_list)
                if len(missing) > 1:
                    self.cache.stats.prefetch_submitted += len(missing)
                    prefetched_decode_tagged = self.store.prefetch_decode_mlx(self.block_idx, missing)

            acc = mx.zeros((1, d), dtype=mx.float32)
            for k, e in enumerate(indices_list):
                tup = self.cache.get(
                    e,
                    prefetched=prefetched,
                    prefetched_decoded=prefetched_decoded,
                    prefetched_decode_tagged=prefetched_decode_tagged,
                    admit=True,
                )
                y = self._run_one_expert(x2, tup)
                acc = acc + y.astype(mx.float32) * w_flat[k]
            return acc.astype(x.dtype).reshape(orig_shape)

        # Prefill / batched path (B*T > 1): group by expert ID, run cached first, stream cold in
        # ascending offset order via isolated F_NOCACHE prefill_fd so L1 SLRU & L2 UBC stay clean!
        x_flat = x.reshape(n_tok, d)
        w_flat = weights.reshape(n_tok, -1).astype(mx.float32)
        mx.eval(indices)
        inds_np = np.asarray(indices).reshape(n_tok, -1)

        tok_by_e: dict[int, list[int]] = defaultdict(list)
        slot_by_e: dict[int, list[int]] = defaultdict(list)
        for t in range(n_tok):
            row = inds_np[t]
            for k in range(row.shape[0]):
                e = int(row[k])
                tok_by_e[e].append(t)
                slot_by_e[e].append(k)

        # Canonical ascending expert-ID order decouples numerical reduction order from L1 cache
        # residency (guaranteeing 100% cache-independent logits & greedy outputs) while keeping
        # cold NVMe reads strictly sequential in ascending slab offset order.
        all_e = sorted(tok_by_e.keys())
        cold_e = [e for e in all_e if e not in self.cache]
        cold_set = set(cold_e)

        out = mx.zeros((n_tok, d), dtype=mx.float32)
        eval_chunk = 16 if n_tok >= 1024 else self.prefill_eval_chunk

        def _accumulate(e: int, tup: tuple[mx.array, mx.array, mx.array, mx.array], out_acc: mx.array) -> mx.array:
            t_idx = mx.array(tok_by_e[e], dtype=mx.int32)
            k_idx = mx.array(slot_by_e[e], dtype=mx.int32)
            xe = x_flat[t_idx]
            ye = self._run_one_expert(xe, tup).astype(mx.float32)
            we = w_flat[t_idx, k_idx][:, None]
            return out_acc.at[t_idx].add(ye * we)

        win = max(1, self.prefill_prefetch_window)
        pending: dict[int, Future[Any]] = {}
        use_isolated = isolate_prefill and n_tok >= 32
        if cold_e and self.prefetch_enabled:
            init_slice = cold_e[:win]
            self.cache.stats.prefetch_submitted += len(init_slice)
            if use_isolated:
                pending.update(self.store.prefetch_prefill_mlx(self.block_idx, init_slice))
            else:
                pending.update(self.store.prefetch_decoded(self.block_idx, init_slice, self._decode))
        next_pf = win

        for i, e in enumerate(all_e):
            if e in cold_set and self.prefetch_enabled and next_pf < len(cold_e):
                nxt_e = cold_e[next_pf]
                self.cache.stats.prefetch_submitted += 1
                if use_isolated:
                    pending.update(self.store.prefetch_prefill_mlx(self.block_idx, [nxt_e]))
                else:
                    pending.update(self.store.prefetch_decoded(self.block_idx, [nxt_e], self._decode))
                next_pf += 1

            if e in self.cache:
                tup = self.cache.get(e, admit=True)
            else:
                # Long prefills (>= 128 tokens) stream experts in ascending ID order (0..511);
                # admitting low-ID cold stragglers during prefill wastes up to ~4 GiB of wired Metal
                # at peak activation memory and pollutes L1 with non-hot experts.
                if n_tok >= 128:
                    admit = False
                else:
                    admit = (len(tok_by_e[e]) >= 2) or (len(self.cache) < self.cache.capacity)

                if use_isolated and e not in pending:
                    # Synchronous isolated prefill read when prefetch is disabled (or evicted mid-batch)
                    t0_sync = time.perf_counter()
                    tup = self._reader.read_mlx_prefill(e)
                    self.cache.stats.misses += 1
                    self.cache.stats.prefill_nocache_reads += 1
                    self.cache.stats.io_wait_seconds += time.perf_counter() - t0_sync
                    if admit:
                        self.cache.admit(e, tup)
                    else:
                        self.cache.stats.bypass_reads += 1
                else:
                    tup = self.cache.get(
                        e,
                        prefetched_decoded=pending if e in pending else None,
                        prefill_isolated=use_isolated,
                        admit=admit,
                    )
            pending.pop(e, None)
            out = _accumulate(e, tup, out)
            if (i + 1) % eval_chunk == 0:
                mx.eval(out)

        mx.eval(out)
        return out.astype(x.dtype).reshape(orig_shape)


def _make_shortcut_prefetch_class(base_cls: type) -> type:
    """Create a dynamic subclass of mlx_vlm's DecoderLayer with same-layer + cross-layer lookahead prefetch."""

    class PagedShortcutDecoderLayer(base_cls):  # type: ignore[valid-type, misc]
        def __call__(self, streams, cache, gdn_states=None, padding_mask=None):
            # 1. Shortcut-MoE reads PRE-ATTENTION streams -> compute router FIRST!
            shortcut_in = self.ffn.shortcut_moe_pre_norm(self.shortcut_moe_reader(streams))
            indices, weights = self.ffn.route(shortcut_in)
            n_tok = int(streams.shape[0] * streams.shape[1])

            prefetched_decode_tagged = None
            inds_list = None
            experts = self.ffn.experts
            la_store = getattr(self, "_lookahead_futs", None)
            gov = getattr(self, "_pressure_governor", None)
            if n_tok == 1 and gov is not None and getattr(self, "_is_first_moe", False):
                gov.maybe_adjust()

            if n_tok == 1 and isinstance(experts, PagedMXFP4Experts) and experts.prefetch_enabled:
                mx.eval(indices)
                inds_list = [int(e) for e in indices.reshape(-1).tolist()]
                # Consume any cross-layer lookahead futures submitted by layer bid-1 (zero false-positive admission!)
                carried = la_store.pop(experts.block_idx, None) if la_store is not None else None
                missing = experts.cache.missing_from(inds_list)
                prefetched_decode_tagged = {}
                still_missing = []
                for e in missing:
                    if carried is not None and e in carried:
                        prefetched_decode_tagged[e] = carried[e]
                        experts.cache.stats.lookahead_hits += 1
                    else:
                        still_missing.append(e)
                if still_missing:
                    experts.cache.stats.prefetch_submitted += len(still_missing)
                    prefetched_decode_tagged.update(
                        experts.store.prefetch_decode_mlx(experts.block_idx, still_missing)
                    )
                if not prefetched_decode_tagged:
                    prefetched_decode_tagged = None
            elif n_tok > 1 and la_store is not None:
                la_store.clear()

            # 2. Run GDP/DSA attention + shared_experts + down_proj ON METAL IN PARALLEL with hybrid prefetch!
            x = self.attention_norm(self.attention_connection(streams))
            if self.is_linear and gdn_states is not None:
                gdn_states.append((cache[0], cache[1], x))
            y = self.attention_connection.write(
                streams, self.attention(x, cache, padding_mask=padding_mask)
            )
            x_ffn = self.ffn_norm(self.ffn_connection(y))
            shared_out = self.ffn.shared_experts(x_ffn)
            latent = self.ffn.routed_expert_down_proj(shortcut_in)

            # 2b. Cross-layer lookahead: predict layer bid+1's cold experts on (y + shared_out) BEFORE
            #     layer bid's routed MXFP4 QMM runs, hiding ~54-73% of next layer's cold reads behind
            #     layer bid's QMM + up_proj + layer bid+1's attention (~2.5 ms hide window, 100% bit-exact!).
            nxt_layer = getattr(self, "_next_moe_layer", None)
            if (
                n_tok == 1
                and nxt_layer is not None
                and la_store is not None
                and isinstance(experts, PagedMXFP4Experts)
                and experts.prefetch_enabled
                and experts.cross_layer_lookahead
            ):
                y_sh = self.ffn_connection.write(y, shared_out)
                sc_nxt = nxt_layer.ffn.shortcut_moe_pre_norm(nxt_layer.shortcut_moe_reader(y_sh))
                ind_nxt, _ = nxt_layer.ffn.route(sc_nxt)
                mx.eval(ind_nxt)
                nxt_experts = nxt_layer.ffn.experts
                if isinstance(nxt_experts, PagedMXFP4Experts):
                    pred_list = [int(e) for e in ind_nxt.reshape(-1).tolist()]
                    nxt_missing = nxt_experts.cache.missing_from(pred_list)
                    if nxt_missing:
                        nxt_experts.cache.stats.lookahead_submitted += len(nxt_missing)
                        la_store[nxt_experts.block_idx] = nxt_experts.store.prefetch_decode_mlx(
                            nxt_experts.block_idx, nxt_missing
                        )
            elif prefetched_decode_tagged:
                mx.async_eval(shared_out, latent, weights, y)

            # 3. Consume prefetched cold experts + SLRU-cached hits -> exact residual write!
            if isinstance(experts, PagedMXFP4Experts):
                routed = experts.weighted(
                    latent,
                    indices,
                    weights,
                    prefetched_decode_tagged=prefetched_decode_tagged,
                    indices_list=inds_list,
                )
            else:
                routed = experts.weighted(latent, indices, weights)
            routed = self.ffn.routed_expert_up_proj(self.ffn.routed_expert_norm(routed))
            update = routed.astype(mx.float32) + shared_out
            out_streams = self.ffn_connection.write(y, update)
            if n_tok >= 64:
                mx.eval(out_streams)
            return out_streams

    PagedShortcutDecoderLayer.__name__ = f"PagedShortcut{base_cls.__name__}"
    return PagedShortcutDecoderLayer


_PATCHED_LAYER_CLS_CACHE: dict[type, type] = {}


def attach_paged_experts(
    language_model: nn.Module,
    store: SlabStore,
    *,
    slots_per_layer: int | None = None,
    trunk_bytes: int = 0,
    max_working_set_bytes: int | None = None,
    policy: str = "slru",
    protected_fraction: float = 0.75,
    prefetch_enabled: bool = True,
    cross_layer_lookahead: bool = True,
    pressure_governor: bool = True,
) -> list[PagedMXFP4Experts]:
    """Replace every MoE block's `ffn.experts` with `PagedMXFP4Experts` and enable router-ahead + cross-layer prefetch.

    Works on `mlx_vlm.models.mistral5.language.LanguageModel` (or any model exposing `.layers`
    with `.ffn.experts` and `.shortcut_moe_reader`).
    """
    manifest = store.manifest
    if slots_per_layer is None:
        slots_per_layer = auto_slots_per_layer(
            num_moe_layers=manifest.num_moe_layers,
            num_experts=manifest.num_experts,
            expert_stride_bytes=store.layout.record_stride_bytes,
            trunk_bytes=trunk_bytes,
            max_working_set_bytes=max_working_set_bytes,
        )

    attached: list[PagedMXFP4Experts] = []
    layers = language_model.layers
    limit = float(getattr(getattr(language_model, "config", None), "squared_relu_tanh_clamp_scale", 16.0))
    lookahead_futs: dict[int, dict[int, Future[tuple[Any, bool]]]] = {}
    moe_bid_set = set(manifest.moe_block_indices)

    for idx_m, bid in enumerate(manifest.moe_block_indices):
        layer = layers[bid]
        ffn = getattr(layer, "ffn", None)
        if ffn is None or not hasattr(ffn, "experts"):
            raise ValueError(f"Block {bid} does not have an ffn.experts MoE module")
        paged = PagedMXFP4Experts(
            block_idx=bid,
            store=store,
            slots=slots_per_layer,
            limit=limit,
            policy=policy,
            protected_fraction=protected_fraction,
            prefetch_enabled=prefetch_enabled,
            cross_layer_lookahead=cross_layer_lookahead,
        )
        ffn.experts = paged
        attached.append(paged)

        # Enable router-ahead + cross-layer async prefetch on ShortcutMoE layers
        if hasattr(layer, "shortcut_moe_reader"):
            orig_cls = type(layer)
            if orig_cls not in _PATCHED_LAYER_CLS_CACHE:
                _PATCHED_LAYER_CLS_CACHE[orig_cls] = _make_shortcut_prefetch_class(orig_cls)
            layer.__class__ = _PATCHED_LAYER_CLS_CACHE[orig_cls]
            layer._lookahead_futs = lookahead_futs
            layer._is_first_moe = idx_m == 0
            layer._next_moe_layer = (
                layers[bid + 1]
                if (bid + 1) in moe_bid_set and hasattr(layers[bid + 1], "shortcut_moe_reader")
                else None
            )

    gov = (
        MemoryPressureGovernor([p.cache for p in attached], base_slots=slots_per_layer)
        if pressure_governor and attached
        else None
    )
    if gov is not None:
        language_model._pressure_governor = gov
        layers[manifest.moe_block_indices[0]]._pressure_governor = gov

    return attached


def aggregate_cache_stats(paged_modules: list[PagedMXFP4Experts]) -> dict[str, Any]:
    """Summarize hit rate, evictions, prefetch utilization, and NVMe wait across all MoE layers."""
    tot = ExpertCacheStats()
    cached_experts = 0
    cap_total = 0
    for m in paged_modules:
        s = m.cache.stats
        tot.hits += s.hits
        tot.protected_hits += s.protected_hits
        tot.probation_hits += s.probation_hits
        tot.misses += s.misses
        tot.ubc_hits += s.ubc_hits
        tot.nvme_reads += s.nvme_reads
        tot.prefill_nocache_reads += s.prefill_nocache_reads
        tot.bypass_reads += s.bypass_reads
        tot.evictions += s.evictions
        tot.prefetch_submitted += s.prefetch_submitted
        tot.prefetch_used += s.prefetch_used
        tot.lookahead_submitted += s.lookahead_submitted
        tot.lookahead_hits += s.lookahead_hits
        tot.io_wait_seconds += s.io_wait_seconds
        tot.wrap_seconds += s.wrap_seconds
        cached_experts += len(m.cache)
        cap_total += m.cache.capacity
    d = tot.to_dict()
    d["layers"] = len(paged_modules)
    d["cached_experts"] = cached_experts
    d["capacity_total"] = cap_total
    if paged_modules:
        stride = paged_modules[0].store.layout.record_stride_bytes
        d["cache_gib"] = round(cached_experts * stride / (1 << 30), 3)
        d["miss_gib_total"] = round(tot.misses * stride / (1 << 30), 3)
    return d


def reset_cache_stats(paged_modules: list[PagedMXFP4Experts]) -> None:
    for m in paged_modules:
        m.cache.stats.reset()


def prefill_layer_streaming(
    lm: Any,
    token_ids: list[int],
    cache: list[Any],
    *,
    attn_chunk_size: int = 1024,
    clear_cache_after: bool = True,
) -> mx.array:
    """Single-pass layer-streaming prefill for 4k-16k+ prompts with F_NOCACHE slab isolation.

    Streams each layer's 1.59 GiB MXFP4 slab **exactly once** across ALL `T` prompt tokens
    (eliminating 2x-8x SSD read amplification of naive outer chunked prefill), while chunking
    resident GDP/DSA attention and shared FFNs in `attn_chunk_size` sub-chunks inside each layer
    so peak Metal activation memory stays bounded (~10-12 GiB even at 16k context).
    Calls `mx.clear_cache()` after long prefills so temporary activation buffers return to macOS
    before decode starts. Returns `(1, vocab)` final-token logits.
    """
    n = len(token_ids)
    if n <= attn_chunk_size:
        out = lm(mx.array([token_ids], dtype=mx.int32), cache=cache, logits_to_keep=1)
        logits = out.logits[:, -1, :]
        mx.eval(logits)
        if clear_cache_after and n >= 256:
            mx.clear_cache()
        return logits

    # 0. Trim L1 SLRU under current macOS memory pressure BEFORE allocating long-context buffers
    gov = getattr(lm, "_pressure_governor", None)
    if gov is not None:
        gov.maybe_adjust(force=True)

    # 1. Embed full sequence in bounded chunks -> streams: (1, T, num_residuals, dim) BF16 (~302 MiB @ 16k)
    emb_parts = []
    for s in range(0, n, attn_chunk_size):
        e = min(s + attn_chunk_size, n)
        emb_c = lm.model.embed_tokens(mx.array([token_ids[s:e]], dtype=mx.int32))
        mx.eval(emb_c)
        emb_parts.append(emb_c)
    x_emb = mx.concatenate(emb_parts, axis=1)
    streams = mx.broadcast_to(
        x_emb[..., None, :], (*x_emb.shape[:2], lm.model.num_residuals, x_emb.shape[-1])
    )
    mx.eval(streams)
    del emb_parts, x_emb

    # 2. Layer-by-layer streaming: 1x pass over each MoE slab across ALL T tokens, chunked attention inside
    for layer, entry in zip(lm.layers, cache, strict=True):
        ffn = getattr(layer, "ffn", None)
        experts = getattr(ffn, "experts", None) if ffn is not None else None
        is_shortcut_paged = hasattr(layer, "shortcut_moe_reader") and isinstance(experts, PagedMXFP4Experts)

        if not is_shortcut_paged:
            out_chunks = []
            for s in range(0, n, attn_chunk_size):
                e = min(s + attn_chunk_size, n)
                c_out = layer(streams[:, s:e], entry)
                mx.eval(c_out)
                out_chunks.append(c_out)
            streams = mx.concatenate(out_chunks, axis=1)
            mx.eval(streams)
            del out_chunks
            continue

        # ShortcutMoE block:
        # (a) Pre-attention routing + down_proj chunked -> tiny latent (1, T, 768) + indices + weights
        lat_parts, idx_parts, w_parts = [], [], []
        for s in range(0, n, attn_chunk_size):
            e = min(s + attn_chunk_size, n)
            sc_c = ffn.shortcut_moe_pre_norm(layer.shortcut_moe_reader(streams[:, s:e]))
            ind_c, wt_c = ffn.route(sc_c)
            lat_c = ffn.routed_expert_down_proj(sc_c)
            mx.eval(lat_c, ind_c, wt_c)
            lat_parts.append(lat_c)
            idx_parts.append(ind_c)
            w_parts.append(wt_c)
        latent_all = mx.concatenate(lat_parts, axis=1)
        indices_all = mx.concatenate(idx_parts, axis=1)
        weights_all = mx.concatenate(w_parts, axis=1)
        del lat_parts, idx_parts, w_parts

        # (b) SINGLE-PASS routed MXFP4 MoE over ALL T tokens via F_NOCACHE prefill_fd (1x slab read!)
        routed_latent = experts.weighted(latent_all, indices_all, weights_all, isolate_prefill=True)
        mx.eval(routed_latent)
        del latent_all, indices_all, weights_all

        # (c) Chunked resident attention (GDP/DSA) + shared_experts + up_proj + residual write
        out_chunks = []
        for s in range(0, n, attn_chunk_size):
            e = min(s + attn_chunk_size, n)
            st_c = streams[:, s:e]
            ax = layer.attention_norm(layer.attention_connection(st_c))
            y = layer.attention_connection.write(st_c, layer.attention(ax, entry))
            xf = layer.ffn_norm(layer.ffn_connection(y))
            shared_c = ffn.shared_experts(xf)
            routed_c = ffn.routed_expert_up_proj(ffn.routed_expert_norm(routed_latent[:, s:e]))
            upd_c = routed_c.astype(mx.float32) + shared_c
            res_c = layer.ffn_connection.write(y, upd_c)
            mx.eval(res_c)
            out_chunks.append(res_c)
        del routed_latent
        streams = mx.concatenate(out_chunks, axis=1)
        mx.eval(streams)
        del out_chunks
        # Release dead per-layer cold-expert Metal buffers (~1.5 GiB/layer) so MLX's allocator
        # pool cannot balloon to 18 GiB and trigger macOS swap storms during cold long prefills.
        if clear_cache_after:
            mx.clear_cache()

    # 3. Compute final-token logits only (1.05 MiB instead of 4-17 GiB!) and release prefill scratch!
    h_last = lm.model.norm(lm.model.wide_residual_readout(streams[:, -1:]))
    logits = lm.speculative_logits_from_hidden(h_last)[:, -1, :]
    mx.eval(logits)
    del streams, h_last
    if clear_cache_after:
        mx.clear_cache()
    if gov is not None:
        gov.maybe_adjust(force=True)
    return logits


def load_paged_mistral5(
    packed_dir: Path,
    *,
    slots_per_layer: int | None = None,
    max_vram_gib: float | None = None,
    policy: str = "slru",
    protected_fraction: float = 0.75,
    prefetch_enabled: bool = True,
    cross_layer_lookahead: bool = True,
    pressure_governor: bool = True,
    nocache: bool = False,
    io_workers: int = 4,
) -> tuple[Any, SlabStore, list[PagedMXFP4Experts]]:
    """Load a packed NemoChonk/Mistral 5 text model onto Apple Silicon Metal with dynamic SLRU paging."""
    import json
    from mlx.utils import tree_flatten
    from mlx_vlm.models.mistral5.config import ModelConfig, from_consolidated
    from mlx_vlm.models.mistral5.language import LanguageModel

    root = Path(packed_dir)
    trunk_path = root / "trunk.safetensors"
    if not trunk_path.exists():
        raise FileNotFoundError(f"Missing trunk weights file: {trunk_path}")

    params = json.loads((root / "params.json").read_text())
    cfg_dict = from_consolidated(params)
    model_cfg = ModelConfig.from_dict(cfg_dict)
    text_cfg = model_cfg.text_config

    store = SlabStore(root / "slabs", nocache=nocache, io_workers=io_workers)
    try:
        lm = LanguageModel(text_cfg)

        # Independently verify manifest geometry against model config before attaching slabs!
        model_moe_bids = [
            bid
            for bid, layer in enumerate(lm.layers)
            if getattr(getattr(layer, "ffn", None), "experts", None) is not None
        ]
        if sorted(model_moe_bids) != sorted(store.manifest.moe_block_indices):
            raise ValueError(
                f"Model MoE block indices {sorted(model_moe_bids)} != manifest moe_block_indices "
                f"{sorted(store.manifest.moe_block_indices)}"
            )
        moe_cfg = params.get("moe") or {}
        if int(moe_cfg.get("num_experts", -1)) != store.manifest.num_experts:
            raise ValueError(
                f"Model num_experts ({moe_cfg.get('num_experts')}) != manifest ({store.manifest.num_experts})"
            )
        if int(moe_cfg.get("expert_latent_dim", -1)) != store.manifest.layout.expert_latent_dim:
            raise ValueError(
                f"Model expert_latent_dim ({moe_cfg.get('expert_latent_dim')}) != manifest "
                f"({store.manifest.layout.expert_latent_dim})"
            )
        if int(moe_cfg.get("expert_hidden_dim", -1)) != store.manifest.layout.expert_hidden_dim:
            raise ValueError(
                f"Model expert_hidden_dim ({moe_cfg.get('expert_hidden_dim')}) != manifest "
                f"({store.manifest.layout.expert_hidden_dim})"
            )

        # Quantize dense trunk / embed / lm_head structure to match trunk.safetensors before loading weights
        tq = store.manifest.trunk_quant or {}
        trunk_bits = int(tq.get("bits", 0))
        group_size = int(tq.get("group_size", 64))
        embed_bits = int(tq.get("embed_bits", 0))
        lm_head_bits = int(tq.get("lm_head_bits", 0))

        # Replace experts with lightweight paged stubs BEFORE loading trunk weights (zero 54 GiB allocation!)
        trunk_bytes = trunk_path.stat().st_size

        max_ws = int(max_vram_gib * (1 << 30)) if max_vram_gib is not None else None
        paged = attach_paged_experts(
            lm,
            store,
            slots_per_layer=slots_per_layer,
            trunk_bytes=trunk_bytes,
            max_working_set_bytes=max_ws,
            policy=policy,
            protected_fraction=protected_fraction,
            prefetch_enabled=prefetch_enabled,
            cross_layer_lookahead=cross_layer_lookahead,
            pressure_governor=pressure_governor,
        )
        attached_bids = [p.block_idx for p in paged]
        if sorted(attached_bids) != sorted(store.manifest.moe_block_indices):
            raise ValueError(
                f"Attached MoE blocks {sorted(attached_bids)} != manifest moe_block_indices "
                f"{sorted(store.manifest.moe_block_indices)}"
            )

        # Apply matching MLX quantization layout to dense linear/embedding modules before load_weights
        if trunk_bits > 0 or embed_bits > 0 or lm_head_bits > 0:
            def _pred(path: str, module: nn.Module):
                if isinstance(module, nn.Embedding):
                    return {"bits": embed_bits, "group_size": group_size} if embed_bits > 0 else False
                if path == "lm_head":
                    return {"bits": lm_head_bits, "group_size": group_size} if lm_head_bits > 0 else False
                if isinstance(module, nn.Linear):
                    # Keep router gate, decay/beta, and small indexer projections in native BF16/FP32!
                    if path.endswith((".gate", ".w_decay", ".w_beta", ".weights_proj")):
                        return False
                    if getattr(module.weight, "shape", (0, 0))[-1] % group_size != 0:
                        return False
                    return {"bits": trunk_bits, "group_size": group_size} if trunk_bits > 0 else False
                return False

            nn.quantize(lm, class_predicate=_pred)

        # Strict trunk integrity verification: require exact 1-to-1 key, shape, AND dtype match!
        expected_params = dict(tree_flatten(lm.parameters()))
        weights = mx.load(str(trunk_path))
        missing_keys = sorted(set(expected_params.keys()) - set(weights.keys()))
        extra_keys = sorted(set(weights.keys()) - set(expected_params.keys()))
        if missing_keys or extra_keys:
            raise ValueError(
                f"Trunk weight integrity mismatch for {trunk_path}: "
                f"missing={len(missing_keys)} ({missing_keys[:5]}), extra={len(extra_keys)} ({extra_keys[:5]})"
            )
        for k, exp_arr in expected_params.items():
            got_arr = weights[k]
            if tuple(got_arr.shape) != tuple(exp_arr.shape):
                raise ValueError(f"Trunk tensor shape mismatch for {k}: got {got_arr.shape}, expected {exp_arr.shape}")
            if exp_arr.dtype == mx.uint32 and got_arr.dtype != mx.uint32:
                raise ValueError(
                    f"Trunk packed weight dtype mismatch for {k}: got {got_arr.dtype}, expected uint32"
                )
            if exp_arr.dtype != mx.uint32 and got_arr.dtype == mx.uint32:
                raise ValueError(
                    f"Trunk tensor dtype mismatch for {k}: got unexpected uint32, expected {exp_arr.dtype}"
                )
            if got_arr.dtype not in (exp_arr.dtype, mx.bfloat16, mx.float16, mx.float32) and exp_arr.dtype != mx.uint32:
                raise ValueError(f"Trunk tensor unsupported dtype for {k}: got {got_arr.dtype}, expected {exp_arr.dtype}")

        lm.load_weights(list(weights.items()), strict=True)
        mx.eval(lm.parameters())
        # Keep MLX allocator cache bounded so recycled expert buffers stay fast without exceeding working set
        mx.set_cache_limit(1 << 30)
        return lm, store, paged
    except Exception:
        store.close()
        raise
