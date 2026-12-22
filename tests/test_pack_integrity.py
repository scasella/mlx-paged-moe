"""Pack, resume, loader, and HTTP Range integrity regression tests."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import struct
import sys
import threading
from pathlib import Path

import mlx.core as mx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_paged_mistral5_parity import _build_synthetic_mistral5_checkpoint

from mlx_paged_moe import load_paged_mistral5
from mlx_paged_moe import repack as rp
from mlx_paged_moe.repack import _HttpRangeSafetensorsStreamer


@pytest.fixture
def source_ckpt(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    _build_synthetic_mistral5_checkpoint(src)
    return src


def _replace_tensor(path: Path, name: str, tensor: mx.array) -> None:
    parts = dict(mx.load(str(path)))
    parts[name] = tensor
    tmp = path.with_name(f"{path.stem}_new.safetensors")
    mx.save_safetensors(str(tmp), parts)
    tmp.replace(path)


def _stop_after_first_shard(src: Path, out: Path) -> None:
    _, second = sorted(src.glob("*.safetensors"))
    paused = second.with_suffix(".saved")
    second.rename(paused)
    try:
        with pytest.raises(FileNotFoundError):
            rp.repack_mistral5_mxfp4(src_dir=src, out_dir=out)
    finally:
        paused.rename(second)
    assert not (out / "slabs" / "manifest.json").exists()


def _slab_bytes(out: Path) -> list[bytes]:
    return [p.read_bytes() for p in sorted((out / "slabs").glob("layer_*.slab"))]


def test_same_length_slab_bitflip_is_detected_and_repaired(source_ckpt: Path, tmp_path: Path):
    ref, out = tmp_path / "ref", tmp_path / "out"
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=ref)
    _stop_after_first_shard(source_ckpt, out)
    slab0 = sorted((out / "slabs").glob("layer_*.slab"))[0]
    with slab0.open("r+b") as fh:
        b0 = fh.read(1)[0]
        fh.seek(0)
        fh.write(bytes([b0 ^ 1]))
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    assert _slab_bytes(out) == _slab_bytes(ref)


def test_changed_local_source_weights_rebuilt_cleanly(source_ckpt: Path, tmp_path: Path):
    out, ref = tmp_path / "out", tmp_path / "ref"
    _stop_after_first_shard(source_ckpt, out)
    _build_synthetic_mistral5_checkpoint(source_ckpt, seed=788)
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=ref)
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    assert _slab_bytes(out) == _slab_bytes(ref)


def test_cross_shard_qscale_survives_interrupted_second_shard(
    source_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    out, ref = tmp_path / "resume", tmp_path / "clean"
    first, _ = sorted(source_ckpt.glob("*.safetensors"))
    idx_p = source_ckpt / "consolidated.safetensors.index.json"
    d = json.loads(idx_p.read_text())
    qkey = "output.qscale_weight"
    d["weight_map"][qkey] = first.name
    idx_p.write_text(json.dumps(d))
    _replace_tensor(first, qkey, mx.full((512, 8), 0.25, dtype=mx.float32))
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=ref)

    orig_write = rp._atomic_write_text

    def _fail_second_state_commit(path: Path, text: str) -> None:
        if path.name == "_repack_state.json" and len(json.loads(text)["shards"]) == 2:
            raise OSError("injected interruption before second shard state commit")
        return orig_write(path, text)

    with monkeypatch.context() as mp:
        mp.setattr(rp, "_atomic_write_text", _fail_second_state_commit)
        with pytest.raises(OSError, match="injected interruption"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    assert not (out / "slabs" / "manifest.json").exists()

    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    assert (out / "slabs" / "manifest.json").exists()
    clean = mx.load(str(ref / "trunk.safetensors"))
    resumed = mx.load(str(out / "trunk.safetensors"))
    for k, x in clean.items():
        if k.startswith("lm_head."):
            assert mx.array_equal(x, resumed[k]), f"Cross-shard FP8 scale lost on resume for {k}"


def test_two_layers_cannot_share_one_slab(source_ckpt: Path, tmp_path: Path):
    out = tmp_path / "out"
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    m_path = out / "slabs" / "manifest.json"
    manifest = json.loads(m_path.read_text())
    a, b = list(manifest["layers"].keys())[:2]
    manifest["layers"][b] = manifest["layers"][a]
    m_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Duplicate|binding"):
        load_paged_mistral5(out, slots_per_layer=4)


def test_reject_float_packed_head_dtype_at_load(source_ckpt: Path, tmp_path: Path):
    out = tmp_path / "out"
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    trunk_p = out / "trunk.safetensors"
    _replace_tensor(trunk_p, "lm_head.weight", mx.load(str(trunk_p))["lm_head.weight"].astype(mx.float32))
    with pytest.raises(ValueError, match="dtype mismatch"):
        load_paged_mistral5(out, slots_per_layer=4)


def test_transposed_expert_tensor_same_byte_count_rejected(source_ckpt: Path, tmp_path: Path):
    first, _ = sorted(source_ckpt.glob("*.safetensors"))
    tensors = mx.load(str(first))
    key = next(k for k in tensors if ".experts." in k and k.endswith(".w1.weight"))
    _replace_tensor(first, key, tensors[key].T)
    with pytest.raises(ValueError, match="unexpected expert tensor metadata"):
        rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=tmp_path / "out")


def test_manifest_fsync_failure_leaves_no_completion_marker(
    source_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    out = tmp_path / "out"
    orig_fsync = rp._fsync_file_path

    def _fail_manifest_sync(path: Path) -> None:
        if path.name.startswith("manifest."):
            raise OSError("injected manifest fsync failure")
        return orig_fsync(path)

    with monkeypatch.context() as mp:
        mp.setattr(rp, "_fsync_file_path", _fail_manifest_sync)
        with pytest.raises(OSError, match="injected manifest fsync failure"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    assert not (out / "slabs" / "manifest.json").exists()
    # Retry succeeds cleanly once fsync works again
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    assert (out / "slabs" / "manifest.json").exists()


def test_http_range_rejects_disappearing_etag_impossible_total_and_oob_offsets():
    bad_hdr = json.dumps({"t": {"dtype": "U8", "shape": [32], "data_offsets": [0, 32]}}).encode("utf-8")
    payload = struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 8  # Truncated object: tensor exceeds total!
    mode = {"case": "disappearing_etag"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            hdr = self.headers.get("Range", "")
            s_s, e_s = hdr.replace("bytes=", "").split("-")
            s, e = int(s_s), int(e_s)
            case = mode["case"]
            body = payload[s : e + 1]
            self.send_response(206)
            if case == "impossible_total" and s == 8:
                self.send_header("Content-Range", f"bytes {s}-{e}/{e}")  # end >= total!
            else:
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
            if not (case == "disappearing_etag" and s >= 8):
                self.send_header("ETag", '"stable-v1"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}/shard.safetensors"

        # 1. Disappearing ETag rejected
        mode["case"] = "disappearing_etag"
        with pytest.raises(ValueError, match="ETag disappeared"):
            _HttpRangeSafetensorsStreamer(url, max_retries=1)

        # 2. Impossible Content-Range total (end >= total) rejected
        mode["case"] = "impossible_total"
        with pytest.raises(ValueError, match="Impossible Content-Range"):
            _HttpRangeSafetensorsStreamer(url, max_retries=1)

        # 3. Out-of-bounds tensor offsets rejected before allocation
        mode["case"] = "normal"
        with _HttpRangeSafetensorsStreamer(url, max_retries=1) as st:
            with pytest.raises(ValueError, match="exceeds object size"):
                st.plan_batches(["t"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_repeated_resume_prunes_stale_downstream_shard_state(
    source_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P0 regression: rebuilding shard 1 then interrupting before shard 2 MUST NOT resurrect stale shard 2 state."""
    out, ref = tmp_path / "resume", tmp_path / "clean"
    first, second = sorted(source_ckpt.glob("*.safetensors"))
    idx_p = source_ckpt / "consolidated.safetensors.index.json"
    d = json.loads(idx_p.read_text())
    qkey = "output.qscale_weight"
    d["weight_map"][qkey] = first.name
    idx_p.write_text(json.dumps(d))
    _replace_tensor(first, qkey, mx.full((512, 8), 0.25, dtype=mx.float32))

    # Run 1: pack both shards cleanly up to manifest fsync failure -> both shards recorded in _repack_state.json
    orig_fsync = rp._fsync_file_path
    with monkeypatch.context() as mp:
        mp.setattr(
            rp,
            "_fsync_file_path",
            lambda p: (_ for _ in ()).throw(OSError("stop before manifest")) if p.name.startswith("manifest.") else orig_fsync(p),
        )
        with pytest.raises(OSError, match="stop before manifest"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)

    # Now mutate shard 1's output.qscale_weight in place (different scale!) and pack clean reference
    _replace_tensor(first, qkey, mx.full((512, 8), 0.75, dtype=mx.float32))
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=ref)

    # Run 2: resume detects shard 1 changed, rebuilds shard 1, then fails BEFORE shard 2 commits!
    orig_write = rp._atomic_write_text

    def _fail_on_second_shard(path: Path, text: str) -> None:
        if path.name == "_repack_state.json" and len(json.loads(text)["shards"]) == 2:
            raise OSError("interrupt during second shard rebuild")
        return orig_write(path, text)

    with monkeypatch.context() as mp:
        mp.setattr(rp, "_atomic_write_text", _fail_on_second_shard)
        with pytest.raises(OSError, match="interrupt during second shard rebuild"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)

    # Run 3: second resume MUST rebuild shard 2 with the NEW scale (0.75), NOT reuse stale shard 2 (0.25)!
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    clean = mx.load(str(ref / "trunk.safetensors"))
    resumed = mx.load(str(out / "trunk.safetensors"))
    for k, x in clean.items():
        if k.startswith("lm_head."):
            assert mx.array_equal(x, resumed[k]), f"Repeated resume published stale lm_head tensor {k}"


def test_force_validates_all_metadata_before_destroying_previous_pack(source_ckpt: Path, tmp_path: Path):
    """P0 regression: --force with invalid hybrid_layer_pattern or malformed tekken.json MUST preserve previous pack."""
    out = tmp_path / "out"
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    orig_manifest = (out / "slabs" / "manifest.json").read_bytes()
    orig_trunk = (out / "trunk.safetensors").read_bytes()

    # 1. Invalid hybrid_layer_pattern -> must fail BEFORE touching out/manifest.json or trunk.safetensors
    bad_params_src = tmp_path / "bad_params"
    _build_synthetic_mistral5_checkpoint(bad_params_src, seed=11)
    p_obj = json.loads((bad_params_src / "params.json").read_text())
    p_obj["hybrid_layer_pattern"] = "INVALID_PATTERN_XYZ"
    (bad_params_src / "params.json").write_text(json.dumps(p_obj))
    with pytest.raises(ValueError):
        rp.repack_mistral5_mxfp4(src_dir=bad_params_src, out_dir=out, force=True)
    assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
    assert (out / "trunk.safetensors").read_bytes() == orig_trunk

    # 2. Malformed tekken.json -> must fail BEFORE touching out/manifest.json or trunk.safetensors
    bad_tok_src = tmp_path / "bad_tok"
    _build_synthetic_mistral5_checkpoint(bad_tok_src, seed=12)
    (bad_tok_src / "tekken.json").write_text("{not valid json")
    with pytest.raises(json.JSONDecodeError):
        rp.repack_mistral5_mxfp4(src_dir=bad_tok_src, out_dir=out, force=True)
    assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
    assert (out / "trunk.safetensors").read_bytes() == orig_trunk


def test_prepublication_rejects_int32_trunk_norm_dtype(source_ckpt: Path, tmp_path: Path):
    """Prepublication trunk validation MUST reject unsupported int32 norm tensors before publishing."""
    first, second = sorted(source_ckpt.glob("*.safetensors"))
    for sh in (first, second):
        d = mx.load(str(sh))
        if "norm.weight" in d:
            _replace_tensor(sh, "norm.weight", d["norm.weight"].astype(mx.int32))
            break
    out = tmp_path / "out_bad_dtype"
    with pytest.raises(ValueError, match="Trunk tensor dtype mismatch"):
        rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    assert not (out / "slabs" / "manifest.json").exists()


def test_hardlinked_slabs_rejected_at_load(source_ckpt: Path, tmp_path: Path):
    """P1 regression: two canonical slab filenames hard-linked to the same inode MUST be rejected."""
    import os

    out = tmp_path / "out_hardlink"
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    slab_paths = sorted((out / "slabs").glob("layer_*.slab"))
    assert len(slab_paths) >= 2
    slab_paths[1].unlink()
    os.link(slab_paths[0], slab_paths[1])
    with pytest.raises(ValueError, match="Physical slab aliasing"):
        load_paged_mistral5(out, slots_per_layer=4)


def test_noninteger_safetensors_offsets_and_shape_rejected():
    """P1 regression: fractional float or bool offsets/dimensions MUST be rejected, never truncated with int()."""
    with pytest.raises(ValueError, match="Expected integer"):
        rp._validate_safetensors_tensor_meta(
            "t", {"dtype": "U8", "shape": [4], "data_offsets": [0.5, 4.5]}, data_start=16, file_size=64
        )
    with pytest.raises(ValueError, match="Expected integer"):
        rp._validate_safetensors_tensor_meta(
            "t", {"dtype": "U8", "shape": [4.5], "data_offsets": [0, 4]}, data_start=16, file_size=64
        )
    with pytest.raises(ValueError, match="Expected integer"):
        rp._validate_safetensors_tensor_meta(
            "t", {"dtype": "U8", "shape": [True], "data_offsets": [0, 1]}, data_start=16, file_size=64
        )


def test_legacy_v3_resume_state_invalidated_and_rebuilt_cleanly(
    source_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P0 regression: resuming a legacy v3 state with stale downstream shard 2 MUST invalidate and rebuild cleanly."""
    out, ref_old, ref_new = tmp_path / "resume", tmp_path / "ref_old", tmp_path / "ref_new"
    first, second = sorted(source_ckpt.glob("*.safetensors"))
    idx_p = source_ckpt / "consolidated.safetensors.index.json"
    d = json.loads(idx_p.read_text())
    qkey = "output.qscale_weight"
    d["weight_map"][qkey] = first.name
    idx_p.write_text(json.dumps(d))
    _replace_tensor(first, qkey, mx.full((512, 8), 0.25, dtype=mx.float32))

    # Build initial incomplete state with both shards packed at scale 0.25
    orig_fsync = rp._fsync_file_path
    with monkeypatch.context() as mp:
        mp.setattr(
            rp,
            "_fsync_file_path",
            lambda p: (_ for _ in ()).throw(OSError("stop before manifest")) if p.name.startswith("manifest.") else orig_fsync(p),
        )
        with pytest.raises(OSError, match="stop before manifest"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)

    state_p = out / "slabs" / "_repack_state.json"
    old_state = json.loads(state_p.read_text())
    old_shard2_rec = dict(old_state["shards"][second.name])
    old_part1_bytes = (out / "slabs" / "_trunk_parts" / "part_001.safetensors").read_bytes()

    # Mutate shard 1 qscale to 0.75, compute clean reference, and simulate a legacy v3 resume that left stale shard 2 intact
    _replace_tensor(first, qkey, mx.full((512, 8), 0.75, dtype=mx.float32))
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=ref_new)

    orig_write = rp._atomic_write_text

    def _fail_second_shard(path: Path, text: str) -> None:
        if path.name == "_repack_state.json" and len(json.loads(text)["shards"]) == 2:
            raise OSError("interrupt before shard 2")
        return orig_write(path, text)

    with monkeypatch.context() as mp:
        mp.setattr(rp, "_atomic_write_text", _fail_second_shard)
        with pytest.raises(OSError, match="interrupt before shard 2"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)

    # Re-inject legacy v3 state containing BOTH updated shard 1 AND stale shard 2 (simulating pre-fix 231714d state)
    cur_state = json.loads(state_p.read_text())
    legacy_v3_shards = {
        first.name: {k: v for k, v in cur_state["shards"][first.name].items() if not k.startswith("input_pending_")},
        second.name: {k: v for k, v in old_shard2_rec.items() if not k.startswith("input_pending_")},
    }
    (out / "slabs" / "_trunk_parts" / "part_001.safetensors").write_bytes(old_part1_bytes)
    state_p.write_text(json.dumps({"version": 3, "fingerprint": cur_state["fingerprint"], "shards": legacy_v3_shards}))

    # Resume WITHOUT --force MUST invalidate legacy v3 state and match clean 0.75 reference!
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    clean = mx.load(str(ref_new / "trunk.safetensors"))
    resumed = mx.load(str(out / "trunk.safetensors"))
    for k, x in clean.items():
        assert mx.array_equal(x, resumed[k]), f"Legacy v3 resume left stale trunk tensor {k}"
    assert _slab_bytes(out) == _slab_bytes(ref_new)


def test_v4_resume_rejects_mismatched_input_pending_chain(
    source_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P0 defense-in-depth: even in v4 state, shard 2 with wrong input_pending_sha256 MUST be rejected & rebuilt."""
    out, ref = tmp_path / "resume", tmp_path / "ref"
    first, second = sorted(source_ckpt.glob("*.safetensors"))
    idx_p = source_ckpt / "consolidated.safetensors.index.json"
    d = json.loads(idx_p.read_text())
    qkey = "output.qscale_weight"
    d["weight_map"][qkey] = first.name
    idx_p.write_text(json.dumps(d))
    _replace_tensor(first, qkey, mx.full((512, 8), 0.25, dtype=mx.float32))

    orig_fsync = rp._fsync_file_path
    with monkeypatch.context() as mp:
        mp.setattr(
            rp,
            "_fsync_file_path",
            lambda p: (_ for _ in ()).throw(OSError("stop before manifest")) if p.name.startswith("manifest.") else orig_fsync(p),
        )
        with pytest.raises(OSError, match="stop before manifest"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)

    # Corrupt shard 2's recorded input_pending_sha256 while keeping all other hashes valid
    state_p = out / "slabs" / "_repack_state.json"
    st = json.loads(state_p.read_text())
    assert st["version"] == 4
    st["shards"][second.name]["input_pending_sha256"] = "0" * 64
    state_p.write_text(json.dumps(st))

    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=ref)
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    assert _slab_bytes(out) == _slab_bytes(ref)
    clean = mx.load(str(ref / "trunk.safetensors"))
    resumed = mx.load(str(out / "trunk.safetensors"))
    for k, x in clean.items():
        assert mx.array_equal(x, resumed[k])


def test_force_preserves_pack_on_bad_index_entries_missing_norm_and_null_special_tokens(
    source_ckpt: Path, tmp_path: Path
):
    """P0 regression: --force MUST validate index types, required coverage, and tekken structure BEFORE deleting live pack."""
    out = tmp_path / "out"
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    orig_manifest = (out / "slabs" / "manifest.json").read_bytes()
    orig_trunk = (out / "trunk.safetensors").read_bytes()

    # 1. List-valued shard reference in weight_map -> ValueError BEFORE touching live pack
    bad_list_src = tmp_path / "bad_list_shard"
    _build_synthetic_mistral5_checkpoint(bad_list_src, seed=21)
    idx_p = bad_list_src / "consolidated.safetensors.index.json"
    idx_d = json.loads(idx_p.read_text())
    idx_d["weight_map"]["norm.weight"] = [idx_d["weight_map"]["norm.weight"]]
    idx_p.write_text(json.dumps(idx_d))
    with pytest.raises(ValueError, match="Invalid shard reference"):
        rp.repack_mistral5_mxfp4(src_dir=bad_list_src, out_dir=out, force=True)
    assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
    assert (out / "trunk.safetensors").read_bytes() == orig_trunk

    # 2. Missing norm.weight in index -> ValueError BEFORE touching live pack
    bad_norm_src = tmp_path / "bad_missing_norm"
    _build_synthetic_mistral5_checkpoint(bad_norm_src, seed=22)
    idx_p2 = bad_norm_src / "consolidated.safetensors.index.json"
    idx_d2 = json.loads(idx_p2.read_text())
    del idx_d2["weight_map"]["norm.weight"]
    idx_p2.write_text(json.dumps(idx_d2))
    with pytest.raises(ValueError, match="Incomplete or mismatched trunk weights"):
        rp.repack_mistral5_mxfp4(src_dir=bad_norm_src, out_dir=out, force=True)
    assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
    assert (out / "trunk.safetensors").read_bytes() == orig_trunk

    # 3. tekken.json with special_tokens: null -> ValueError BEFORE touching live pack (never publish unloadable pack)
    bad_tok_null = tmp_path / "bad_tok_null"
    _build_synthetic_mistral5_checkpoint(bad_tok_null, seed=23)
    tok_p = bad_tok_null / "tekken.json"
    tok_d = json.loads(tok_p.read_text())
    tok_d["special_tokens"] = None
    tok_p.write_text(json.dumps(tok_d))
    with pytest.raises(ValueError, match="special_tokens"):
        rp.repack_mistral5_mxfp4(src_dir=bad_tok_null, out_dir=out, force=True)
    assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
    assert (out / "trunk.safetensors").read_bytes() == orig_trunk


def test_failed_pruning_state_write_does_not_leak_slab_fds(
    source_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fault-injection regression: failed pruning-state write during resume MUST close all opened slab fds."""
    import os

    out = tmp_path / "out_fd"
    _stop_after_first_shard(source_ckpt, out)
    # Trigger shard 1 invalidation on resume by mutating source checkpoint
    _build_synthetic_mistral5_checkpoint(source_ckpt, seed=999)

    opened_slab_fds: set[int] = set()
    ever_opened_slab_fds: list[int] = []
    orig_open = os.open
    orig_close = os.close

    def _track_open(path, flags, *args, **kwargs):
        fd = orig_open(path, flags, *args, **kwargs)
        if str(path).endswith(".slab"):
            opened_slab_fds.add(fd)
            ever_opened_slab_fds.append(fd)
        return fd

    def _track_close(fd):
        opened_slab_fds.discard(fd)
        return orig_close(fd)

    def _fail_prune_write(path: Path, text: str) -> None:
        if path.name == "_repack_state.json":
            raise OSError("injected pruning-state write failure")
        path.write_text(text)

    with monkeypatch.context() as mp:
        mp.setattr(rp.os, "open", _track_open)
        mp.setattr(rp.os, "close", _track_close)
        mp.setattr(rp, "_atomic_write_text", _fail_prune_write)
        with pytest.raises(OSError, match="injected pruning-state write failure"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)

    assert len(ever_opened_slab_fds) >= 2, "Expected at least 2 slab fds to be opened before failure"
    assert opened_slab_fds == set(), f"Leaked open slab file descriptors: {opened_slab_fds}"


def test_v4_resume_rejects_deleted_or_nulled_outgoing_pending_fields(
    source_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P0 regression: deleting or nulling shard 1 outgoing pending_file/pending_sha256 MUST rebuild shard 1 & match clean."""
    import shutil

    out, ref = tmp_path / "base_resume", tmp_path / "clean"
    first, second = sorted(source_ckpt.glob("*.safetensors"))
    idx_p = source_ckpt / "consolidated.safetensors.index.json"
    d = json.loads(idx_p.read_text())
    qkey = "output.qscale_weight"
    d["weight_map"][qkey] = first.name
    idx_p.write_text(json.dumps(d))
    _replace_tensor(first, qkey, mx.full((512, 8), 0.25, dtype=mx.float32))
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=ref)

    orig_fsync = rp._fsync_file_path
    with monkeypatch.context() as mp:
        mp.setattr(
            rp,
            "_fsync_file_path",
            lambda p: (_ for _ in ()).throw(OSError("halt")) if p.name.startswith("manifest.") else orig_fsync(p),
        )
        with pytest.raises(OSError, match="halt"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)

    clean = mx.load(str(ref / "trunk.safetensors"))
    for case in ("missing_keys", "explicit_nulls"):
        dest = tmp_path / case
        shutil.copytree(out, dest)
        st_p = dest / "slabs" / "_repack_state.json"
        st = json.loads(st_p.read_text())
        if case == "missing_keys":
            del st["shards"][first.name]["pending_file"]
            del st["shards"][first.name]["pending_sha256"]
        else:
            st["shards"][first.name]["pending_file"] = None
            st["shards"][first.name]["pending_sha256"] = None
        st_p.write_text(json.dumps(st))

        rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=dest)
        res = mx.load(str(dest / "trunk.safetensors"))
        for k, x in clean.items():
            assert mx.array_equal(x, res[k]), f"{case}: mismatch for {k}"
        assert _slab_bytes(dest) == _slab_bytes(ref)


def test_force_rejects_dot_nul_shard_paths_mixed_gdp_and_oob_tokenizer_ranks(
    source_ckpt: Path, tmp_path: Path
):
    """P0 regression: '.', embedded NUL shard paths, fused+incomplete GDP QKV, and OOB tokenizer ranks MUST fail BEFORE --force deletes live pack."""
    out = tmp_path / "out"
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    orig_manifest = (out / "slabs" / "manifest.json").read_bytes()
    orig_trunk = (out / "trunk.safetensors").read_bytes()

    # 1. '.' and embedded NUL shard paths
    for label, bad_sh in (("dot", "."), ("nul", "consolidated-00001\x00.safetensors")):
        bad_src = tmp_path / f"bad_sh_{label}"
        _build_synthetic_mistral5_checkpoint(bad_src, seed=31)
        idx_p = bad_src / "consolidated.safetensors.index.json"
        idx_d = json.loads(idx_p.read_text())
        idx_d["weight_map"]["norm.weight"] = bad_sh
        idx_p.write_text(json.dumps(idx_d))
        with pytest.raises(ValueError, match="Unsafe shard path"):
            rp.repack_mistral5_mxfp4(src_dir=bad_src, out_dir=out, force=True)
        assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
        assert (out / "trunk.safetensors").read_bytes() == orig_trunk

    # 2. Fused layers.0.attention.qkv.weight alongside incomplete split wq/wk (missing wv)
    bad_gdp = tmp_path / "bad_gdp"
    _build_synthetic_mistral5_checkpoint(bad_gdp, seed=32)
    idx_p = bad_gdp / "consolidated.safetensors.index.json"
    idx_d = json.loads(idx_p.read_text())
    sh1_name = idx_d["weight_map"]["layers.0.attention.wq.weight"]
    del idx_d["weight_map"]["layers.0.attention.wv.weight"]
    idx_d["weight_map"]["layers.0.attention.qkv.weight"] = sh1_name
    idx_p.write_text(json.dumps(idx_d))
    with pytest.raises(ValueError, match="Incomplete GDP QKV"):
        rp.repack_mistral5_mxfp4(src_dir=bad_gdp, out_dir=out, force=True)
    assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
    assert (out / "trunk.safetensors").read_bytes() == orig_trunk

    # 3. Out-of-range special_tokens rank (512 >= 256/512) and vocab rank (512 -> ID 768 >= 512)
    for label, mutate_fn in (
        ("special_oob", lambda t: t["special_tokens"].append({"rank": 512, "token_str": "<bad>", "is_control": True})),
        ("vocab_oob", lambda t: t["vocab"][0].__setitem__("rank", 512)),
    ):
        bad_tok = tmp_path / f"bad_tok_{label}"
        _build_synthetic_mistral5_checkpoint(bad_tok, seed=33)
        tok_p = bad_tok / "tekken.json"
        tok_d = json.loads(tok_p.read_text())
        mutate_fn(tok_d)
        tok_p.write_text(json.dumps(tok_d))
        with pytest.raises(ValueError, match="out of range"):
            rp.repack_mistral5_mxfp4(src_dir=bad_tok, out_dir=out, force=True)
        assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
        assert (out / "trunk.safetensors").read_bytes() == orig_trunk


def test_resume_recovers_from_malformed_spans_and_duplicate_expert_fields(
    source_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression: malformed slab_spans or duplicate expert_fields in _repack_state.json MUST recover cleanly, not abort or skip."""
    import shutil

    out, ref = tmp_path / "base", tmp_path / "ref"
    first, _ = sorted(source_ckpt.glob("*.safetensors"))
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=ref)

    orig_fsync = rp._fsync_file_path
    with monkeypatch.context() as mp:
        mp.setattr(
            rp,
            "_fsync_file_path",
            lambda p: (_ for _ in ()).throw(OSError("halt")) if p.name.startswith("manifest.") else orig_fsync(p),
        )
        with pytest.raises(OSError, match="halt"):
            rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)

    for case in ("malformed_spans", "duplicate_expert_fields"):
        dest = tmp_path / case
        shutil.copytree(out, dest)
        st_p = dest / "slabs" / "_repack_state.json"
        st = json.loads(st_p.read_text())
        if case == "malformed_spans":
            st["shards"][first.name]["slab_spans"] = ["not-a-span"]
        else:
            st["shards"][first.name]["expert_fields"].append(list(st["shards"][first.name]["expert_fields"][0]))
        st_p.write_text(json.dumps(st))
        rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=dest)
        assert _slab_bytes(dest) == _slab_bytes(ref)


def test_force_preserves_pack_on_missing_shard_dangling_symlink_and_c1_control(
    source_ckpt: Path, tmp_path: Path
):
    """Regression: missing local shard, dangling symlink, and C1 U+0085 control char MUST fail BEFORE --force deletes live pack."""
    import os

    out = tmp_path / "out"
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)
    orig_manifest = (out / "slabs" / "manifest.json").read_bytes()
    orig_trunk = (out / "trunk.safetensors").read_bytes()

    # 1. Missing required local shard
    miss_src = tmp_path / "missing_shard"
    _build_synthetic_mistral5_checkpoint(miss_src, seed=41)
    _, second = sorted(miss_src.glob("*.safetensors"))
    second.unlink()
    with pytest.raises(FileNotFoundError, match="missing before --force"):
        rp.repack_mistral5_mxfp4(src_dir=miss_src, out_dir=out, force=True)
    assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
    assert (out / "trunk.safetensors").read_bytes() == orig_trunk

    # 2. Dangling symlink for required shard
    os.symlink(miss_src / "does_not_exist.safetensors", second)
    with pytest.raises(FileNotFoundError, match="dangling symlink"):
        rp.repack_mistral5_mxfp4(src_dir=miss_src, out_dir=out, force=True)
    assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
    assert (out / "trunk.safetensors").read_bytes() == orig_trunk

    # 3. Embedded C1 control character (U+0085 NEL)
    c1_src = tmp_path / "c1_ctrl"
    _build_synthetic_mistral5_checkpoint(c1_src, seed=42)
    idx_p = c1_src / "consolidated.safetensors.index.json"
    idx_d = json.loads(idx_p.read_text())
    idx_d["weight_map"]["norm.weight"] = "consolidated\u0085-00001.safetensors"
    idx_p.write_text(json.dumps(idx_d))
    with pytest.raises(ValueError, match="Unsafe shard path"):
        rp.repack_mistral5_mxfp4(src_dir=c1_src, out_dir=out, force=True)
    assert (out / "slabs" / "manifest.json").read_bytes() == orig_manifest
    assert (out / "trunk.safetensors").read_bytes() == orig_trunk


def test_session_tokenizer_enforces_model_vocab_size_and_trailing_ranks(
    source_ckpt: Path, tmp_path: Path
):
    """Regression: TekkenChatTokenizer and ConversationSession MUST enforce params.vocab_size and trailing vocab ranks."""
    from mlx_paged_moe.session import ConversationSession, TekkenChatTokenizer

    out = tmp_path / "out_tok"
    rp.repack_mistral5_mxfp4(src_dir=source_ckpt, out_dir=out)

    # 1. Trailing out-of-range vocab rank rejected by TekkenChatTokenizer directly
    bad_trail_dir = tmp_path / "bad_trail"
    bad_trail_dir.mkdir()
    tok_d = json.loads((out / "tekken.json").read_text())
    tok_d["vocab"].append({"rank": 99999, "token_bytes": "AA==", "token_str": None})
    (bad_trail_dir / "tekken.json").write_text(json.dumps(tok_d))
    with pytest.raises(ValueError, match="out of range"):
        TekkenChatTokenizer(bad_trail_dir / "tekken.json")

    # 2. Larger tokenizer (default_vocab_size=768) rejected against 512-token sibling params.json AND ConversationSession
    big_tok_dir = tmp_path / "big_tok"
    big_tok_dir.mkdir()
    big_tok = json.loads((out / "tekken.json").read_text())
    big_tok["config"]["default_vocab_size"] = 768
    big_tok["config"]["num_vocab_tokens"] = 768
    big_tok["config"]["default_num_special_tokens"] = 512
    (big_tok_dir / "tekken.json").write_text(json.dumps(big_tok))
    # Standalone (no params.json) initializes cleanly with vocab_size=768...
    standalone_tok = TekkenChatTokenizer(big_tok_dir / "tekken.json")
    # ...but ConversationSession MUST reject it against the 512-token model!
    lm, store, paged = load_paged_mistral5(out, slots_per_layer=4)
    try:
        with pytest.raises(ValueError, match="exceeds model vocab_size"):
            ConversationSession(lm, standalone_tok, paged)
    finally:
        store.close()
    # ...and placing sibling params.json (vocab_size=512) makes TekkenChatTokenizer itself reject it!
    (big_tok_dir / "params.json").write_text((out / "params.json").read_text())
    with pytest.raises(ValueError, match="exceeds model vocab_size"):
        TekkenChatTokenizer(big_tok_dir / "tekken.json")

    # 3. Cross-model enforcement: tokenizer validated with 768-token sibling (trailing rank -> ID 512)
    #    OR num_vocab_tokens=768 MUST be rejected by ConversationSession against a 512-row model!
    lm, store, paged = load_paged_mistral5(out, slots_per_layer=4)
    try:
        # Case A: trailing rank 256 (ID 512) valid under 768-token sibling params.json, invalid for 512-row lm
        tr_dir = tmp_path / "cross_trailing"
        tr_dir.mkdir()
        tr_params = json.loads((out / "params.json").read_text())
        tr_params["vocab_size"] = 768
        (tr_dir / "params.json").write_text(json.dumps(tr_params))
        tr_tok_d = json.loads((out / "tekken.json").read_text())
        tr_tok_d["vocab"].append({"rank": 256, "token_bytes": "YWI=", "token_str": None})
        (tr_dir / "tekken.json").write_text(json.dumps(tr_tok_d))
        tr_tok = TekkenChatTokenizer(tr_dir / "tekken.json")
        assert tr_tok.required_vocab_size == 513
        with pytest.raises(ValueError, match="required_vocab_size"):
            ConversationSession(lm, tr_tok, paged)

        # Case B: standalone tokenizer with num_vocab_tokens=768, default_vocab_size=512 -> rejected by 512-row lm
        cnt_dir = tmp_path / "cross_count"
        cnt_dir.mkdir()
        cnt_tok_d = json.loads((out / "tekken.json").read_text())
        cnt_tok_d["config"]["num_vocab_tokens"] = 768
        (cnt_dir / "tekken.json").write_text(json.dumps(cnt_tok_d))
        cnt_tok = TekkenChatTokenizer(cnt_dir / "tekken.json")
        assert cnt_tok.required_vocab_size == 768
        with pytest.raises(ValueError, match="required_vocab_size"):
            ConversationSession(lm, cnt_tok, paged)
    finally:
        store.close()
