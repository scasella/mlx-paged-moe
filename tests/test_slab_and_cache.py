"""Unit tests for MXFP4 slab layout, F_NOCACHE pread, and dynamic SLRU/LRU expert cache."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mlx_paged_moe.cache import SLRUExpertCache, auto_slots_per_layer
from mlx_paged_moe.slab import (
    DEFAULT_ALIGNMENT,
    FORMAT_VERSION,
    ExpertSlabLayout,
    LayerSlabReader,
    SlabManifest,
    SlabStore,
)


def test_nemochonk_layout_natural_16k_alignment():
    layout = ExpertSlabLayout.for_mxfp4_glu2(
        expert_latent_dim=768,
        expert_hidden_dim=4096,
        group_size=32,
        bits=4,
        alignment=DEFAULT_ALIGNMENT,
    )
    # 1,572,864 + 98,304 + 1,572,864 + 98,304 = 3,342,336 B (exact multiple of 16 KiB, zero padding!)
    assert layout.record_stride_bytes == 3_342_336
    assert layout.record_stride_bytes % 16384 == 0
    assert sum(f.nbytes for f in layout.fields) == layout.record_stride_bytes


def test_slab_pack_unpack_and_pread_roundtrip(tmp_path: Path):
    layout = ExpertSlabLayout.for_mxfp4_glu2(expert_latent_dim=128, expert_hidden_dim=256)
    num_experts = 12
    rng = np.random.default_rng(2026)

    slab_path = tmp_path / "layer_02.slab"
    expected = []
    with open(slab_path, "wb") as fh:
        for _ in range(num_experts):
            w1_u8 = rng.integers(0, 256, size=(256, 64), dtype=np.uint8)
            s1_u8 = rng.integers(100, 140, size=(256, 4), dtype=np.uint8)
            w2_u8 = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
            s2_u8 = rng.integers(100, 140, size=(128, 8), dtype=np.uint8)
            buf = layout.pack_numpy_to_bytes(w1_u8, s1_u8, w2_u8, s2_u8)
            fh.write(buf)
            expected.append((w1_u8.view(np.uint32).reshape(256, 16), s1_u8, w2_u8.view(np.uint32).reshape(128, 32), s2_u8))

    manifest = SlabManifest(
        format=FORMAT_VERSION,
        source_repo="unit_test",
        num_moe_layers=1,
        moe_block_indices=[2],
        num_experts=num_experts,
        layout=layout,
        layers={"2": "layer_02.slab"},
        trunk_quant={"bits": 6, "group_size": 64},
    )
    manifest.save(tmp_path / "manifest.json")

    store = SlabStore(tmp_path, nocache=True, io_workers=2)
    try:
        rdr = store.reader(2)
        futs = store.prefetch_raw(2, [0, 5, 11])
        for e in (0, 5, 11):
            a0, a1, a2, a3 = layout.unpack_bytes_to_numpy(futs[e].result())
            e0, e1, e2, e3 = expected[e]
            assert np.array_equal(a0, e0)
            assert np.array_equal(a1, e1)
            assert np.array_equal(a2, e2)
            assert np.array_equal(a3, e3)
        # Direct sync read
        b0, b1, b2, b3 = rdr.read_numpy(7)
        assert np.array_equal(b0, expected[7][0])
        assert np.array_equal(b3, expected[7][3])
    finally:
        store.close()


def test_slru_scan_resistance_and_domain_adaptation():
    """SLRU must protect hot experts against 1-hit scan bursts AND adapt when a new domain repeats."""
    loaded = []
    cache = SLRUExpertCache(capacity=8, loader=lambda e: (loaded.append(e) or f"E{e}"), policy="slru")
    # 1. Establish 6 protected experts (accessed twice each -> promoted to Protected)
    hot_domain_a = [0, 1, 2, 3, 4, 5]
    for _ in range(2):
        for e in hot_domain_a:
            assert cache.get(e) == f"E{e}"
    assert len(cache) == 6
    assert cache.stats.protected_hits == 0 and cache.stats.probation_hits == 6

    # 2. One-shot scan burst (e.g. prefill noise of 20 unseen experts accessed once)
    for e in range(100, 120):
        cache.get(e)
    assert len(cache) == 8
    # All 6 protected experts MUST still be cached!
    for e in hot_domain_a:
        assert e in cache

    # 3. Real domain shift: 6 NEW experts repeat multiple times -> must promote & achieve 100% hits!
    hot_domain_b = [20, 21, 22, 23, 24, 25]
    for _ in range(3):
        for e in hot_domain_b:
            cache.get(e)
    hits_before = cache.stats.hits
    for e in hot_domain_b:
        cache.get(e)
    assert cache.stats.hits - hits_before == len(hot_domain_b)


def test_auto_slots_per_layer_m4_pro_24gb():
    slots_24 = auto_slots_per_layer(
        num_moe_layers=28,
        num_experts=512,
        expert_stride_bytes=3_342_336,
        trunk_bytes=int(4.22 * (1 << 30)),
        max_working_set_bytes=19_069_665_280,  # 17.76 GiB M4 Pro 24 GB default
        total_memory_bytes=24 * (1 << 30),
    )
    # Zero-swap 2-tier L1 Metal + L2 UBC sweet spot on 24 GB Mac: ~36-50 slots (~7.5-8.6 GiB Metal)
    assert 32 <= slots_24 <= 56

    slots_64 = auto_slots_per_layer(
        num_moe_layers=28,
        num_experts=512,
        expert_stride_bytes=3_342_336,
        trunk_bytes=int(4.22 * (1 << 30)),
        max_working_set_bytes=48 * (1 << 30),
        total_memory_bytes=64 * (1 << 30),
    )
    assert 400 <= slots_64 <= 512


def test_memory_pressure_governor_throttles_and_recovers():
    from mlx_paged_moe.cache import MemoryPressureGovernor

    c1 = SLRUExpertCache(capacity=40, loader=lambda e: f"E{e}", policy="slru")
    c2 = SLRUExpertCache(capacity=40, loader=lambda e: f"E{e}", policy="slru")
    for e in range(40):
        c1.get(e); c1.get(e)
        c2.get(e); c2.get(e)
    assert len(c1) == 40 and len(c2) == 40

    state = {"available": True, "pressure_level": 1, "compressor_gib": 2.0}
    gov = MemoryPressureGovernor([c1, c2], base_slots=40, min_slots=16, check_interval=1, snapshot_fn=lambda: dict(state))
    assert gov.maybe_adjust() == 40

    # High compressor -> warns & trims to 60% = 24 slots!
    state["compressor_gib"] = 4.8
    assert gov.maybe_adjust() == 24
    assert c1.capacity == 24 and len(c1) == 24 and len(c2) == 24
    assert gov.throttle_events == 1

    # Critical pressure -> drops to min_slots=16!
    state["pressure_level"] = 4
    assert gov.maybe_adjust() == 16
    assert c1.capacity == 16 and len(c1) == 16
    assert gov.throttle_events == 2

    # Pressure subsides -> recovers gently (+2 slots/check)!
    state["pressure_level"] = 1
    state["compressor_gib"] = 2.0
    assert gov.maybe_adjust() == 18
    assert c1.capacity == 18
    assert gov.recover_events == 1


def test_warm_load_respects_capacity_on_populated_cache():
    cache = SLRUExpertCache(capacity=8, loader=lambda e: f"E{e}", policy="slru")
    for e in range(8):
        cache.get(e)
    assert len(cache) == 8
    cache.warm_load(list(range(10, 20)))
    assert len(cache) == 8


def test_governor_repeated_resize_preserves_protected_fraction():
    from mlx_paged_moe.cache import MemoryPressureGovernor

    c = SLRUExpertCache(capacity=45, loader=lambda e: f"E{e}", policy="slru", protected_fraction=0.75)
    assert c.protected_cap == 34 and c.probation_cap == 11
    state = {"available": True, "pressure_level": 1, "compressor_gib": 2.0}
    gov = MemoryPressureGovernor([c], base_slots=45, min_slots=16, check_interval=1, snapshot_fn=lambda: dict(state))
    for _ in range(5):
        state["pressure_level"] = 4
        gov.maybe_adjust()
        assert c.capacity == 16 and c.protected_cap == 12 and c.probation_cap == 4
        state["pressure_level"] = 1
        while c.capacity < 45:
            gov.maybe_adjust()
        assert c.capacity == 45
        assert c.protected_cap == 34 and c.probation_cap == 11


def test_auto_slots_rejects_impossible_memory_budget():
    with pytest.raises(ValueError, match="Insufficient Metal memory budget"):
        auto_slots_per_layer(
            num_moe_layers=28,
            num_experts=512,
            expert_stride_bytes=3_342_336,
            trunk_bytes=int(4.22 * (1 << 30)),
            max_working_set_bytes=int(5.0 * (1 << 30)),
            total_memory_bytes=int(6.0 * (1 << 30)),
            min_slots=16,
        )


def test_slab_manifest_reader_and_pwrite_all_integrity(tmp_path: Path, monkeypatch):
    from mlx_paged_moe.slab import pwrite_all

    layout = ExpertSlabLayout.for_mxfp4_glu2(expert_latent_dim=128, expert_hidden_dim=256)
    slab_path = tmp_path / "layer_00.slab"
    expected_sz = 4 * layout.record_stride_bytes

    # Truncated slab rejected
    slab_path.write_bytes(b"\x00" * (expected_sz - 16))
    with pytest.raises(ValueError, match="size mismatch"):
        LayerSlabReader(slab_path, layout, 4)

    # Oversized slab rejected
    slab_path.write_bytes(b"\x00" * (expected_sz + 16))
    with pytest.raises(ValueError, match="size mismatch"):
        LayerSlabReader(slab_path, layout, 4)

    # Tampered manifest stride / path traversal rejected
    m_dict = SlabManifest(
        format=FORMAT_VERSION,
        source_repo="t",
        num_moe_layers=1,
        moe_block_indices=[0],
        num_experts=4,
        layout=layout,
        layers={"0": "layer_00.slab"},
        trunk_quant={},
    ).to_dict()
    bad_stride = dict(m_dict, record_stride_bytes=layout.record_stride_bytes + 64)
    with pytest.raises(ValueError, match="Non-canonical"):
        SlabManifest.from_dict(bad_stride)
    bad_path = dict(m_dict, layers={"0": "../escape.slab"})
    with pytest.raises(ValueError, match="Invalid slab filename"):
        SlabManifest.from_dict(bad_path)

    # pwrite_all loops cleanly across partial os.pwrite writes
    out_p = tmp_path / "partial.bin"
    fd = os.open(str(out_p), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    real_pwrite = os.pwrite
    calls = []

    def _short_pwrite(f, data, off):
        mv = memoryview(data)
        n = min(len(mv), 5)
        calls.append((off, n))
        return real_pwrite(f, mv[:n], off)

    monkeypatch.setattr(os, "pwrite", _short_pwrite)
    try:
        pwrite_all(fd, b"0123456789abcdef", 0)
    finally:
        os.close(fd)
    assert len(calls) == 4
    assert out_p.read_bytes() == b"0123456789abcdef"
