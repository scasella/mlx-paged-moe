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
