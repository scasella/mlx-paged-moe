"""MLX-native token sampling (greedy, temperature, top-p, top-k, min-p, repetition penalty)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mlx.core as mx


@dataclass
class SamplingConfig:
    temp: float = 0.0
    top_p: float = 0.95
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    seed: int | None = None


def sample_next_token(
    logits: mx.array,
    cfg: SamplingConfig,
    generated_ids: Sequence[int] | None = None,
) -> int:
    """Sample one next token ID from `(1, V)` or `(V,)` logits on Apple Silicon Metal."""
    l = logits.reshape(-1).astype(mx.float32)

    if cfg.repetition_penalty != 1.0 and generated_ids:
        uniq = mx.array(sorted(set(int(t) for t in generated_ids)), dtype=mx.int32)
        sel = l[uniq]
        pen = float(cfg.repetition_penalty)
        adj = mx.where(sel < 0, sel * pen, sel / pen)
        l[uniq] = adj

    if cfg.temp <= 0.0:
        return int(mx.argmax(l, axis=-1).item())

    l = l / float(cfg.temp)
    vocab = int(l.shape[-1])

    # Apply top_k / min_p / top_p filters cleanly in FP32
    if 0 < cfg.top_k < vocab:
        k = int(cfg.top_k)
        kth = mx.sort(l)[vocab - k]
        l = mx.where(l >= kth, l, -mx.inf)

    if cfg.min_p > 0.0:
        probs_pre = mx.softmax(l, axis=-1)
        p_max = mx.max(probs_pre)
        thresh = p_max * float(cfg.min_p)
        l = mx.where(probs_pre >= thresh, l, -mx.inf)

    if 0.0 < cfg.top_p < 1.0:
        # Sort descending, mask tail beyond cumulative probability top_p (always keeping top-1)
        order = mx.argsort(-l)
        sorted_l = l[order]
        sorted_probs = mx.softmax(sorted_l, axis=-1)
        cum = mx.cumsum(sorted_probs, axis=-1)
        # Keep any token whose preceding cumulative mass < top_p (always keeps index 0)
        keep_sorted = (cum - sorted_probs) < float(cfg.top_p)
        keep_sorted[0] = True
        masked_sorted = mx.where(keep_sorted, sorted_l, -mx.inf)
        # Sample directly in sorted space then map back through `order` (zero inverse-scatter!)
        picked_rank = int(mx.random.categorical(masked_sorted).item())
        return int(order[picked_rank].item())

    return int(mx.random.categorical(l).item())
