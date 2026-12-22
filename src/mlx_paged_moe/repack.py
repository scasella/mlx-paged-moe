"""Low-disk streaming repacker for native MXFP4 MoE checkpoints (NemoChonk / Mistral 5).

Converts HuggingFace `consolidated-*.safetensors` into:
  - `slabs/layer_{bid:02d}.slab` (page-aligned contiguous 3.19 MiB/expert MXFP4 records, native bytes preserved)
  - `slabs/manifest.json` (written atomically last after full slab + trunk verification)
  - `trunk.safetensors` (quantized dense trunk + embed + lm_head, native BF16 routers/norms)
  - `params.json` + `tekken.json`

Supports two HuggingFace streaming modes:
  1. Direct HTTP-Range streaming (default for `--repo`): pins an immutable commit revision,
     validates `Content-Range`, `ETag`, and exact byte counts on every chunk, omits vision/MTP
     tensors from the fetch plan (batch coalescing up to `max_gap_bytes` may read small
     intervening gaps), and writes experts directly to `layer_{bid:02d}.slab` via `pwrite_all()`.
     Avoids storing raw ~54 GiB source shards on disk (peak disk during final trunk merge is
     ~53.1 GiB; final packed size is ~48.84 GiB).
  2. Shard-by-shard fallback (`http_range=False`): downloads one full shard at a time via
     `hf_hub_download`, packs it, and deletes the raw shard immediately (~+18 GiB peak overhead).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import fcntl
import gc
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .slab import (
    DEFAULT_ALIGNMENT,
    FORMAT_VERSION,
    ExpertSlabLayout,
    SlabManifest,
    _DARWIN_F_NOCACHE,
    pwrite_all,
)

MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024  # 64 MiB safety ceiling
_REPACK_STATE_VERSION = 4
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def _require_strict_int(val: Any, label: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f"Expected integer for {label}, got {val!r} ({type(val).__name__})")
    return val


def _validate_safetensors_tensor_meta(
    key: str, meta: dict[str, Any], *, data_start: int, file_size: int | None
) -> tuple[int, int]:
    offsets = meta.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError(f"Invalid data_offsets for {key}: {offsets!r}")
    s = _require_strict_int(offsets[0], f"{key}.data_offsets[0]")
    e = _require_strict_int(offsets[1], f"{key}.data_offsets[1]")
    if s < 0 or e < s:
        raise ValueError(f"Invalid tensor byte range for {key}: {s}..{e}")
    dtype = str(meta.get("dtype", ""))
    shape = meta.get("shape")
    if dtype not in _SAFETENSORS_DTYPE_BYTES or not isinstance(shape, list):
        raise ValueError(f"Invalid dtype/shape metadata for {key}: dtype={dtype!r}, shape={shape!r}")
    n_elem = 1
    for idx_d, dim in enumerate(shape):
        d = _require_strict_int(dim, f"{key}.shape[{idx_d}]")
        if d < 0:
            raise ValueError(f"Negative dimension in shape for {key}: {shape!r}")
        n_elem *= d
    expected_nbytes = n_elem * _SAFETENSORS_DTYPE_BYTES[dtype]
    if (e - s) != expected_nbytes:
        raise ValueError(
            f"Tensor byte span mismatch for {key}: offsets span {e - s} bytes, "
            f"expected {expected_nbytes} for {dtype} {shape}"
        )
    if file_size is not None and (data_start + e) > file_size:
        raise ValueError(
            f"Tensor {key} range [{data_start + s}, {data_start + e}) exceeds object size {file_size}"
        )
    return s, e


def _pread_exact(fd: int, size: int, offset: int, label: str) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = os.pread(fd, size - len(buf), offset + len(buf))
        if not chunk:
            raise IOError(f"Unexpected EOF reading {label} at offset {offset + len(buf)} ({len(buf)}/{size})")
        buf.extend(chunk)
    return bytes(buf)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _fsync_file_path(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(text.encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def _raw_bytes_to_mlx(raw: bytes | memoryview, dtype: str, shape: tuple[int, ...], key: str) -> mx.array:
    """Decode raw safetensors bytes into an owned MLX array (copies out of `raw`)."""
    if dtype == "BF16":
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        out = mx.array(arr).view(mx.bfloat16)
    elif dtype == "F16":
        out = mx.array(np.frombuffer(raw, dtype=np.float16).reshape(shape))
    elif dtype == "F32":
        out = mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape))
    elif dtype == "U8":
        out = mx.array(np.frombuffer(raw, dtype=np.uint8).reshape(shape))
    elif dtype == "U32":
        out = mx.array(np.frombuffer(raw, dtype=np.uint32).reshape(shape))
    elif dtype == "I32":
        out = mx.array(np.frombuffer(raw, dtype=np.int32).reshape(shape))
    else:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r} for key {key}")
    mx.eval(out)
    return out


class _DirectSafetensorsReader:
    """Zero-mmap F_NOCACHE binary safetensors reader supporting BF16, F16, F32, U8, U32 natively."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.fd = os.open(str(self.path), os.O_RDONLY)
        try:
            self.file_size = os.fstat(self.fd).st_size
            if sys.platform == "darwin":
                try:
                    fcntl.fcntl(self.fd, _DARWIN_F_NOCACHE, 1)
                except OSError:
                    pass
            hdr_len = struct.unpack("<Q", _pread_exact(self.fd, 8, 0, f"{self.path} header len"))[0]
            if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES or (8 + hdr_len) > self.file_size:
                raise ValueError(f"Invalid safetensors header size in {self.path}: {hdr_len} bytes")
            raw_hdr = _pread_exact(self.fd, hdr_len, 8, f"{self.path} header")
            self.header: dict[str, Any] = json.loads(raw_hdr.decode("utf-8"))
            self.data_start = 8 + hdr_len
        except Exception:
            self.close()
            raise

    def read_bytes(self, key: str) -> bytes:
        meta = self.header[key]
        start, end = _validate_safetensors_tensor_meta(
            key, meta, data_start=self.data_start, file_size=self.file_size
        )
        return _pread_exact(self.fd, end - start, self.data_start + start, f"{self.path}:{key}")

    def read_mlx(self, key: str) -> mx.array:
        meta = self.header[key]
        return _raw_bytes_to_mlx(self.read_bytes(key), meta["dtype"], tuple(meta["shape"]), key)

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "_DirectSafetensorsReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class _HttpRangeSafetensorsStreamer:
    """Verified HTTP-Range safetensors reader with Content-Range, ETag, and byte-length checks."""

    def __init__(
        self,
        url: str,
        *,
        auth_headers: dict[str, str] | None = None,
        batch_bytes: int = 48 * 1024 * 1024,
        max_gap_bytes: int = 2 * 1024 * 1024,
        subrange_bytes: int = 32 * 1024 * 1024,
        io_workers: int = 4,
        timeout: float = 60.0,
        max_retries: int = 10,
        url_ttl_s: float = 480.0,
    ):
        self.origin_url = url
        self.auth_headers = dict(auth_headers or {})
        self.batch_bytes = int(batch_bytes)
        self.max_gap_bytes = int(max_gap_bytes)
        self.subrange_bytes = int(subrange_bytes)
        self.io_workers = max(1, int(io_workers))
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.url_ttl_s = float(url_ttl_s)

        self._lock = threading.Lock()
        self._resolved_url: str | None = None
        self._resolved_at: float = 0.0
        self._expected_etag: str | None = None
        self._expected_total_size: int | None = None
        self._local = threading.local()
        self._sessions: list[Any] = []

        self.header: dict[str, Any] = {}
        self.data_start: int = 0
        self._load_header()

    def _get_session(self):
        import requests
        from requests.adapters import HTTPAdapter

        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            self._local.session = sess
            with self._lock:
                self._sessions.append(sess)
        return sess

    def _record_or_check_identity(self, etag: str | None, total_size: int | None) -> None:
        with self._lock:
            norm_etag = etag.strip() if etag else None
            if self._expected_etag is None:
                if norm_etag:
                    self._expected_etag = norm_etag
            else:
                if not norm_etag:
                    raise ValueError(
                        f"Remote ETag disappeared mid-download for {self.origin_url} "
                        f"(expected {self._expected_etag!r})"
                    )
                if self._expected_etag != norm_etag:
                    raise ValueError(
                        f"Remote ETag changed mid-download for {self.origin_url}: "
                        f"{self._expected_etag!r} -> {norm_etag!r}"
                    )
            if total_size is not None:
                if total_size <= 0:
                    raise ValueError(f"Invalid remote object total size: {total_size}")
                if self._expected_total_size is None:
                    self._expected_total_size = total_size
                elif self._expected_total_size != total_size:
                    raise ValueError(
                        f"Remote Content-Range total size changed mid-download for {self.origin_url}: "
                        f"{self._expected_total_size} -> {total_size}"
                    )

    @staticmethod
    def _validate_content_range(header_val: str | None, req_start: int, req_end_inclusive: int) -> int | None:
        if not header_val:
            raise ValueError(
                f"Missing Content-Range header on HTTP 206 response for bytes={req_start}-{req_end_inclusive}"
            )
        m = _CONTENT_RANGE_RE.match(header_val.strip())
        if m is None:
            raise ValueError(f"Malformed Content-Range header: {header_val!r}")
        resp_start = int(m.group(1))
        resp_end = int(m.group(2))
        total_str = m.group(3)
        if resp_end < resp_start or resp_start != req_start or resp_end != req_end_inclusive:
            raise ValueError(
                f"Content-Range mismatch: requested bytes={req_start}-{req_end_inclusive}, "
                f"server returned {header_val!r}"
            )
        if total_str != "*":
            total_int = int(total_str)
            if total_int <= 0 or resp_end >= total_int:
                raise ValueError(
                    f"Impossible Content-Range total size: {header_val!r} (end {resp_end} >= total {total_int})"
                )
            return total_int
        return None

    def _get_active_url(self, *, force_refresh: bool = False) -> tuple[str, dict[str, str]]:
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._resolved_url is not None and (now - self._resolved_at) < self.url_ttl_s:
                same_host = self._resolved_url.split("/")[2:3] == self.origin_url.split("/")[2:3]
                return self._resolved_url, (self.auth_headers if same_host else {})
        # Resolve redirects using origin_url + auth headers via a tiny 1-byte streaming Range request
        sess = self._get_session()
        with sess.get(
            self.origin_url,
            headers={**self.auth_headers, "Range": "bytes=0-0"},
            timeout=self.timeout,
            allow_redirects=True,
            stream=True,
        ) as r:
            r.raise_for_status()
            total_sz = None
            if r.status_code == 206:
                total_sz = self._validate_content_range(r.headers.get("Content-Range"), 0, 0)
            self._record_or_check_identity(r.headers.get("ETag"), total_sz)
            final_url = r.url
        with self._lock:
            self._resolved_url = final_url
            self._resolved_at = time.monotonic()
        # Only forward auth headers if staying on the same host (never leak HF tokens to CDN/S3)
        same_host = final_url.split("/")[2:3] == self.origin_url.split("/")[2:3]
        return final_url, (self.auth_headers if same_host else {})

    def _fetch_subrange_into(self, target_mv: memoryview, abs_start: int, abs_end: int) -> None:
        total = abs_end - abs_start
        written = 0
        attempt = 0
        force_refresh = False
        while written < total:
            cur_start = abs_start + written
            req_end_inc = abs_end - 1
            expected_rem = total - written
            try:
                url, extra_hdrs = self._get_active_url(force_refresh=force_refresh)
                force_refresh = False
                sess = self._get_session()
                hdrs = {**extra_hdrs, "Range": f"bytes={cur_start}-{req_end_inc}"}
                with sess.get(url, headers=hdrs, stream=True, timeout=self.timeout) as resp:
                    if resp.status_code in (401, 403, 410):
                        force_refresh = True
                        raise RuntimeError(f"HTTP {resp.status_code} (presigned URL expired?)")
                    if resp.status_code == 206:
                        total_sz = self._validate_content_range(
                            resp.headers.get("Content-Range"), cur_start, req_end_inc
                        )
                        self._record_or_check_identity(resp.headers.get("ETag"), total_sz)
                    elif resp.status_code == 200 and cur_start == 0:
                        # Allow HTTP 200 ONLY when the entire remote object equals the exact requested slice
                        cl = resp.headers.get("Content-Length")
                        if cl is not None and int(cl) != expected_rem:
                            raise ValueError(
                                f"HTTP 200 Content-Length mismatch for bytes=0-{req_end_inc}: "
                                f"got {cl}, expected {expected_rem}"
                            )
                        self._record_or_check_identity(resp.headers.get("ETag"), int(cl) if cl is not None else None)
                    else:
                        raise RuntimeError(
                            f"Expected HTTP 206 for Range {cur_start}-{req_end_inc}, got {resp.status_code}"
                        )

                    cl_hdr = resp.headers.get("Content-Length")
                    if cl_hdr is not None and int(cl_hdr) != expected_rem:
                        raise ValueError(
                            f"HTTP Content-Length mismatch for bytes={cur_start}-{req_end_inc}: "
                            f"got {cl_hdr}, expected {expected_rem}"
                        )

                    req_received = 0
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        n = len(chunk)
                        if req_received + n > expected_rem:
                            raise ValueError(
                                f"Oversized HTTP Range payload for bytes={cur_start}-{req_end_inc}: "
                                f"received {req_received + n} > {expected_rem} bytes"
                            )
                        target_mv[written : written + n] = chunk
                        written += n
                        req_received += n
                if written < total:
                    raise RuntimeError(f"Short HTTP Range read: got {written}/{total} bytes")
            except ValueError:
                # Protocol / integrity violations (wrong Content-Range, changed ETag, oversized body) fail fast!
                raise
            except Exception as exc:
                attempt += 1
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Failed HTTP Range {abs_start}-{abs_end - 1} after {self.max_retries} attempts: {exc}"
                    ) from exc
                wait_s = min(30.0, 1.5 * (2 ** min(attempt - 1, 5)))
                print(
                    f"[repack] HTTP retry {attempt}/{self.max_retries} at byte {cur_start} ({exc}); sleeping {wait_s:.1f}s...",
                    flush=True,
                )
                time.sleep(wait_s)

    def _fetch_range_bytes(self, abs_start: int, abs_end: int, pool: ThreadPoolExecutor | None = None) -> bytearray:
        size = abs_end - abs_start
        buf = bytearray(size)
        mv = memoryview(buf)
        if pool is None or size <= self.subrange_bytes or self.io_workers <= 1:
            pos = 0
            while pos < size:
                step = min(self.subrange_bytes, size - pos)
                self._fetch_subrange_into(mv[pos : pos + step], abs_start + pos, abs_start + pos + step)
                pos += step
        else:
            futs: list[Future[None]] = []
            pos = 0
            while pos < size:
                step = min(self.subrange_bytes, size - pos)
                futs.append(
                    pool.submit(
                        self._fetch_subrange_into,
                        mv[pos : pos + step],
                        abs_start + pos,
                        abs_start + pos + step,
                    )
                )
                pos += step
            for f in futs:
                f.result()
        mv.release()
        return buf

    def _load_header(self) -> None:
        raw_len = self._fetch_range_bytes(0, 8)
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Invalid safetensors header length for {self.origin_url}: {hdr_len} bytes "
                f"(ceiling={MAX_SAFETENSORS_HEADER_BYTES})"
            )
        if self._expected_total_size is not None and (8 + hdr_len) > self._expected_total_size:
            raise ValueError(
                f"Safetensors header end {8 + hdr_len} exceeds object size {self._expected_total_size}"
            )
        raw_hdr = self._fetch_range_bytes(8, 8 + hdr_len)
        self.header = json.loads(bytes(raw_hdr).decode("utf-8"))
        self.data_start = 8 + hdr_len

    def plan_batches(self, keys: list[str]) -> list[tuple[int, int, list[tuple[str, int, int]]]]:
        """Sort needed keys by file offset and coalesce into contiguous <= batch_bytes Range batches."""
        items: list[tuple[int, int, str]] = []
        for k in keys:
            if k not in self.header:
                raise KeyError(f"Key {k!r} missing from safetensors header of {self.origin_url}")
            s, e = _validate_safetensors_tensor_meta(
                k, self.header[k], data_start=self.data_start, file_size=self._expected_total_size
            )
            items.append((self.data_start + s, self.data_start + e, k))
        items.sort(key=lambda x: x[0])

        batches: list[tuple[int, int, list[tuple[str, int, int]]]] = []
        for s, e, k in items:
            if (
                batches
                and (s - batches[-1][1]) <= self.max_gap_bytes
                and (max(batches[-1][1], e) - batches[-1][0]) <= self.batch_bytes
                and (batches[-1][1] - batches[-1][0]) <= self.batch_bytes
            ):
                b_start, b_end, b_items = batches[-1]
                b_items.append((k, s, e))
                batches[-1] = (b_start, max(b_end, e), b_items)
            else:
                batches.append((s, e, [(k, s, e)]))
        return batches

    def stream_batches(
        self, keys: list[str]
    ) -> Iterator[tuple[int, int, list[tuple[str, int, int]], bytearray]]:
        """Yield `(batch_start, batch_end, items, bytearray)` using bounded parallel HTTP Range prefetch."""
        batches = self.plan_batches(keys)
        if not batches:
            return

        with ThreadPoolExecutor(max_workers=self.io_workers, thread_name_prefix="hf-range") as pool:
            pending: list[tuple[tuple[int, int, list[tuple[str, int, int]]], Future[bytearray]]] = []
            idx = 0
            n = len(batches)
            while idx < n or pending:
                while idx < n and len(pending) < self.io_workers:
                    b = batches[idx]
                    b_size = b[1] - b[0]
                    if b_size > self.batch_bytes:
                        if pending:
                            break
                        idx += 1
                        buf = self._fetch_range_bytes(b[0], b[1], pool=pool)
                        yield (b[0], b[1], b[2], buf)
                        continue
                    fut = pool.submit(self._fetch_range_bytes, b[0], b[1], None)
                    pending.append((b, fut))
                    idx += 1
                if pending:
                    b, fut = pending.pop(0)
                    buf = fut.result()
                    yield (b[0], b[1], b[2], buf)

    def close(self) -> None:
        with self._lock:
            for sess in self._sessions:
                try:
                    sess.close()
                except Exception:
                    pass
            self._sessions.clear()

    def __enter__(self) -> "_HttpRangeSafetensorsStreamer":
        return self

    def __exit__(self, *args) -> None:
        self.close()


_EXPERT_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
_SKIP_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mtp.",
    "mtp_",
)


def _parse_hybrid_blocks(pattern: str) -> list[tuple[int, str, str | None]]:
    blocks: list[tuple[int, str, str | None]] = []
    i = 0
    while i < len(pattern):
        if pattern[i] not in "M*":
            raise ValueError(f"Expected mixer M/* at pos {i} in {pattern!r}")
        has_ffn = i + 1 < len(pattern) and pattern[i + 1] in "-E"
        blocks.append((i, pattern[i], pattern[i + 1] if has_ffn else None))
        i += 1 + int(has_ffn)
    return blocks


def _round_fp8_mlx(x: mx.array, scale: mx.array) -> mx.array:
    """Exact match to mlx_vlm/models/mistral5/attention.py:round_fp8."""
    blocks = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 32)
    sc = scale[..., None].astype(mx.float32)
    vals = mx.to_fp8(mx.clip(blocks / sc, -448.0, 448.0))
    return (mx.from_fp8(vals, mx.float32) * sc).reshape(x.shape).astype(x.dtype)


def _trunk_quant_bits(
    name: str,
    shape: tuple[int, ...],
    *,
    trunk_bits: int,
    embed_bits: int,
    lm_head_bits: int,
    group_size: int,
) -> int:
    if len(shape) != 2 or not name.endswith(".weight"):
        return 0
    bits = 0
    if name == "model.embed_tokens.weight":
        bits = embed_bits
    elif name == "lm_head.weight":
        bits = lm_head_bits
    elif name.endswith((".gate.weight", ".w_decay.weight", ".w_beta.weight", ".weights_proj.weight")):
        bits = 0
    elif ".attention." in name or ".ffn." in name:
        bits = trunk_bits
    if bits <= 0 or shape[-1] % group_size != 0:
        return 0
    return bits


def _quantize_trunk_tensor_mlx(
    name: str,
    val: mx.array,
    *,
    trunk_bits: int,
    embed_bits: int,
    lm_head_bits: int,
    group_size: int,
) -> dict[str, mx.array]:
    """Quantize a single dense trunk / embed / lm_head 2D matrix into MLX affine format."""
    bits = _trunk_quant_bits(
        name,
        tuple(val.shape),
        trunk_bits=trunk_bits,
        embed_bits=embed_bits,
        lm_head_bits=lm_head_bits,
        group_size=group_size,
    )
    if bits <= 0:
        return {name: val}

    wq, scales, biases = mx.quantize(val.astype(mx.bfloat16), group_size=group_size, bits=bits, mode="affine")
    mx.eval(wq, scales, biases)
    prefix = name[: -len(".weight")]
    return {
        f"{prefix}.weight": wq,
        f"{prefix}.scales": scales,
        f"{prefix}.biases": biases,
    }


def _expected_trunk_plan(
    params: dict[str, Any],
    *,
    trunk_bits: int,
    embed_bits: int,
    lm_head_bits: int,
    group_size: int,
) -> tuple[dict[str, tuple[tuple[int, ...], tuple[mx.Dtype, ...]]], set[str]]:
    """Derive exact expected trunk specs (post-quant) and base mapped keys (pre-quant)."""
    from mlx.utils import tree_flatten
    from mlx_vlm.models.mistral5.config import ModelConfig, from_consolidated
    from mlx_vlm.models.mistral5.language import LanguageModel

    cfg_dict = from_consolidated(params)
    model_cfg = ModelConfig.from_dict(cfg_dict)
    lm = LanguageModel(model_cfg.text_config)
    for layer in lm.layers:
        ffn = getattr(layer, "ffn", None)
        if ffn is not None and hasattr(ffn, "experts"):
            ffn.experts = nn.Module()

    float_dtypes = (mx.bfloat16, mx.float16, mx.float32)
    expected: dict[str, tuple[tuple[int, ...], tuple[mx.Dtype, ...]]] = {}
    base_keys: set[str] = set()
    for k, arr in tree_flatten(lm.parameters()):
        base_keys.add(k)
        shape = tuple(int(d) for d in arr.shape)
        bits = _trunk_quant_bits(
            k,
            shape,
            trunk_bits=trunk_bits,
            embed_bits=embed_bits,
            lm_head_bits=lm_head_bits,
            group_size=group_size,
        )
        if bits <= 0:
            allowed = float_dtypes if arr.dtype in float_dtypes else (arr.dtype,)
            expected[k] = (shape, allowed)
        else:
            prefix = k[: -len(".weight")]
            packed_cols = (shape[-1] * bits) // 32
            groups = shape[-1] // group_size
            expected[f"{prefix}.weight"] = ((shape[0], packed_cols), (mx.uint32,))
            expected[f"{prefix}.scales"] = ((shape[0], groups), float_dtypes)
            expected[f"{prefix}.biases"] = ((shape[0], groups), float_dtypes)
    return expected, base_keys


def _expected_trunk_specs(
    params: dict[str, Any],
    *,
    trunk_bits: int,
    embed_bits: int,
    lm_head_bits: int,
    group_size: int,
) -> dict[str, tuple[tuple[int, ...], tuple[mx.Dtype, ...]]]:
    """Derive exact expected trunk safetensors keys, shapes, and allowed dtypes with zero weight materialization."""
    expected, _ = _expected_trunk_plan(
        params,
        trunk_bits=trunk_bits,
        embed_bits=embed_bits,
        lm_head_bits=lm_head_bits,
        group_size=group_size,
    )
    return expected


def _validate_tekken_metadata(tekken_bytes: bytes, tekken_obj: Any, *, model_vocab_size: int | None = None) -> None:
    """Strictly validate tekken.json schema, rank bounds against model vocab, and TekkenChatTokenizer init."""
    import base64

    if not isinstance(tekken_obj, dict):
        raise ValueError("tekken.json must decode to a JSON object")
    cfg = tekken_obj.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("tekken.json must contain a 'config' JSON object")
    vocab_size = _require_strict_int(cfg.get("default_vocab_size"), "tekken.config.default_vocab_size")
    if vocab_size <= 0:
        raise ValueError(f"tekken.config.default_vocab_size must be > 0, got {vocab_size}")
    if model_vocab_size is not None and vocab_size > model_vocab_size:
        raise ValueError(
            f"tekken.config.default_vocab_size ({vocab_size}) exceeds model vocab_size ({model_vocab_size})"
        )
    if "num_vocab_tokens" in cfg:
        num_vocab_tokens = _require_strict_int(cfg.get("num_vocab_tokens"), "tekken.config.num_vocab_tokens")
        if num_vocab_tokens <= 0:
            raise ValueError(f"tekken.config.num_vocab_tokens must be > 0, got {num_vocab_tokens}")
        if model_vocab_size is not None and num_vocab_tokens > model_vocab_size:
            raise ValueError(
                f"tekken.config.num_vocab_tokens ({num_vocab_tokens}) exceeds model vocab_size ({model_vocab_size})"
            )
    n_special = _require_strict_int(
        cfg.get("default_num_special_tokens", 1000), "tekken.config.default_num_special_tokens"
    )
    if n_special < 0 or n_special > vocab_size:
        raise ValueError(
            f"tekken.config.default_num_special_tokens ({n_special}) out of range [0, {vocab_size}]"
        )
    pattern = cfg.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("tekken.config.pattern must be a non-empty string")
    if "special_tokens" in tekken_obj:
        special_tokens = tekken_obj["special_tokens"]
        if not isinstance(special_tokens, list):
            raise ValueError(
                f"tekken.json 'special_tokens' must be a list, got {type(special_tokens).__name__}"
            )
        seen_st_ranks: set[int] = set()
        for idx_st, st in enumerate(special_tokens):
            if not isinstance(st, dict) or not isinstance(st.get("token_str"), str):
                raise ValueError(f"tekken.json special_tokens[{idx_st}] must be an object with str 'token_str'")
            rank = _require_strict_int(st.get("rank"), f"tekken.special_tokens[{idx_st}].rank")
            if rank < 0 or rank >= n_special:
                raise ValueError(
                    f"tekken.json special_tokens[{idx_st}].rank ({rank}) out of range [0, {n_special})"
                )
            if model_vocab_size is not None and rank >= model_vocab_size:
                raise ValueError(
                    f"tekken.json special_tokens[{idx_st}].rank ({rank}) >= model vocab_size ({model_vocab_size})"
                )
            if rank in seen_st_ranks:
                raise ValueError(f"Duplicate special_tokens rank in tekken.json: {rank}")
            seen_st_ranks.add(rank)

    vocab = tekken_obj.get("vocab")
    if not isinstance(vocab, list):
        raise ValueError("tekken.json 'vocab' must be a list")
    vocab_n = vocab_size - n_special
    if vocab_n > 0 and len(vocab) < vocab_n:
        raise ValueError(f"tekken.json vocab length ({len(vocab)}) < required ({vocab_n})")
    max_total_rank = (model_vocab_size - n_special) if model_vocab_size is not None else vocab_n
    seen_v_ranks: set[int] = set()
    for idx_v, entry in enumerate(vocab):
        if not isinstance(entry, dict) or not isinstance(entry.get("token_bytes"), str):
            raise ValueError(f"tekken.json vocab[{idx_v}] must be an object with str 'token_bytes'")
        rank = _require_strict_int(entry.get("rank"), f"tekken.vocab[{idx_v}].rank")
        if idx_v < vocab_n:
            if rank < 0 or rank >= vocab_n:
                raise ValueError(
                    f"tekken.json vocab[{idx_v}].rank ({rank}) out of range [0, {vocab_n}) "
                    f"(token ID {n_special + rank} >= default_vocab_size {vocab_size})"
                )
            if rank in seen_v_ranks:
                raise ValueError(f"Duplicate active vocab rank in tekken.json: {rank}")
            seen_v_ranks.add(rank)
        elif rank < 0 or rank >= max_total_rank:
            raise ValueError(
                f"tekken.json vocab[{idx_v}].rank ({rank}) out of range [0, {max_total_rank})"
            )
        if idx_v < vocab_n:
            try:
                base64.b64decode(entry["token_bytes"], validate=True)
            except Exception as exc:
                raise ValueError(f"tekken.json vocab[{idx_v}].token_bytes is invalid base64: {exc}") from exc

    from .session import TekkenChatTokenizer

    with tempfile.TemporaryDirectory(prefix="mlx_paged_tok_") as td:
        tmp_tok = Path(td) / "tekken.json"
        tmp_tok.write_bytes(tekken_bytes)
        tok = TekkenChatTokenizer(tmp_tok)
        limit = model_vocab_size if model_vocab_size is not None else vocab_size
        if tok.bos_id < 0 or tok.bos_id >= limit:
            raise ValueError(f"Tokenizer bos_id ({tok.bos_id}) out of range [0, {limit})")
        if tok.eos_id < 0 or tok.eos_id >= limit:
            raise ValueError(f"Tokenizer eos_id ({tok.eos_id}) out of range [0, {limit})")
        if tok._mode == "mistral_common" and getattr(tok._impl, "n_words", 0) > limit:
            raise ValueError(f"Tokenizer n_words ({tok._impl.n_words}) exceeds vocab limit ({limit})")


def _validate_shard_relpath(raw_k: str, raw_sh: Any, *, src_dir: Path | None = None) -> str:
    """Validate that an index weight_map shard entry is a safe relative file path."""
    if not isinstance(raw_sh, str) or not raw_sh:
        raise ValueError(
            f"Invalid shard reference for tensor {raw_k!r} in index weight_map: "
            f"expected non-empty string, got {type(raw_sh).__name__}"
        )
    if (
        raw_sh != raw_sh.strip()
        or any(ord(c) < 32 or ord(c) == 127 for c in raw_sh)
        or "\\" in raw_sh
        or raw_sh.startswith("/")
        or raw_sh.endswith("/")
    ):
        raise ValueError(f"Unsafe shard path for tensor {raw_k!r} in index weight_map: {raw_sh!r}")
    raw_parts = raw_sh.split("/")
    if any(p in ("", ".", "..") for p in raw_parts):
        raise ValueError(f"Unsafe shard path for tensor {raw_k!r} in index weight_map: {raw_sh!r}")
    sh_path_obj = Path(raw_sh)
    if sh_path_obj.is_absolute() or not sh_path_obj.parts:
        raise ValueError(f"Unsafe shard path for tensor {raw_k!r} in index weight_map: {raw_sh!r}")
    if src_dir is not None:
        cand = Path(src_dir) / sh_path_obj
        if cand.exists() and not cand.is_file():
            raise ValueError(f"Shard path for tensor {raw_k!r} is not a regular file: {raw_sh!r}")
    return raw_sh


def _map_non_expert_key(raw_key: str, slot_to_block: dict[int, str]) -> str | None:
    """Map raw Mistral consolidated key -> mlx_vlm LanguageModel parameter path."""
    if raw_key == "tok_embeddings.weight":
        return "model.embed_tokens.weight"
    if raw_key == "output.weight":
        return "lm_head.weight"
    if raw_key in ("norm.weight", "wide_residual_readout.read_logit"):
        return f"model.{raw_key}"
    if not raw_key.startswith("layers."):
        return None
    parts = raw_key.split(".", 2)
    if len(parts) != 3:
        raise ValueError(f"Malformed layer tensor key: {raw_key!r}")
    _, slot_s, rest = parts
    slot = int(slot_s)
    if slot not in slot_to_block:
        return None
    block = slot_to_block[slot]
    rest = (
        rest.replace(".reader.", ".")
        .replace(".writer.discount.", ".")
        .replace(".writer.", ".")
    )
    if rest.startswith("ffn.ffn."):
        rest = rest.removeprefix("ffn.")
    elif rest.startswith(
        (
            "gate.",
            "router_biases",
            "routed_expert_",
            "shared_experts.",
            "shortcut_moe_pre_norm.",
        )
    ):
        rest = "ffn." + rest
    elif rest.startswith("attention."):
        rest = rest.replace("attention.decay.", "attention.").replace(
            "attention.o_norm.weight", "attention.o_norm"
        )
    return block + rest


def _hash_slab_spans(slab_fds: dict[int, int], spans: list[list[int]]) -> str:
    """Compute canonical SHA-256 over a shard's written `(bid, file_offset, nbytes)` slab spans."""
    h = hashlib.sha256()
    for bid, off, nbytes in sorted((int(x[0]), int(x[1]), int(x[2])) for x in spans):
        data = _pread_exact(slab_fds[bid], nbytes, off, f"slab[{bid}]@{off}")
        h.update(struct.pack("<IQQ", bid, off, nbytes))
        h.update(data)
    return h.hexdigest()


def _build_pack_fingerprint(
    *,
    source_id: str,
    revision: str | None,
    params_bytes: bytes,
    tekken_bytes: bytes,
    index_bytes: bytes,
    layout: ExpertSlabLayout,
    trunk_quant: dict[str, Any],
) -> str:
    payload = {
        "format": FORMAT_VERSION,
        "source_id": source_id,
        "revision": revision or "",
        "params_sha256": hashlib.sha256(params_bytes).hexdigest(),
        "tekken_sha256": hashlib.sha256(tekken_bytes).hexdigest(),
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "stride": layout.record_stride_bytes,
        "alignment": layout.alignment,
        "fields": [(f.name, f.dtype, f.shape, f.offset, f.nbytes) for f in layout.fields],
        "trunk_quant": trunk_quant,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _expected_expert_src_specs(layout: ExpertSlabLayout) -> dict[tuple[str, str], tuple[Any, tuple[tuple[str, tuple[int, ...]], ...]]]:
    """Return allowed `(safetensors_dtype, shape)` pairs for every MXFP4 expert source tensor."""
    l_dim = layout.expert_latent_dim
    h_dim = layout.expert_hidden_dim
    return {
        ("w1", "weight"): (layout.fields[0], (("U8", (h_dim, l_dim // 2)), ("U32", (h_dim, l_dim // 8)))),
        ("w1", "weight_scale"): (layout.fields[1], (("U8", (h_dim, l_dim // 32)),)),
        ("w2", "weight"): (layout.fields[2], (("U8", (l_dim, h_dim // 2)), ("U32", (l_dim, h_dim // 8)))),
        ("w2", "weight_scale"): (layout.fields[3], (("U8", (l_dim, h_dim // 32)),)),
    }


def _probe_url_identity(url: str, auth_headers: dict[str, str], timeout: float = 30.0) -> tuple[str | None, int | None]:
    import requests

    with requests.get(
        url,
        headers={**auth_headers, "Range": "bytes=0-0"},
        timeout=timeout,
        allow_redirects=True,
        stream=True,
    ) as r:
        r.raise_for_status()
        etag = (r.headers.get("ETag") or "").strip() or None
        total = None
        if r.status_code == 206:
            total = _HttpRangeSafetensorsStreamer._validate_content_range(r.headers.get("Content-Range"), 0, 0)
        return etag, total


def repack_mistral5_mxfp4(
    *,
    out_dir: Path,
    src_dir: Path | None = None,
    hf_repo: str | None = None,
    base_url: str | None = None,
    revision: str | None = None,
    force: bool = False,
    http_range: bool = True,
    http_workers: int = 4,
    http_batch_bytes: int = 48 * 1024 * 1024,
    http_subrange_bytes: int = 32 * 1024 * 1024,
    trunk_bits: int = 6,
    embed_bits: int = 8,
    lm_head_bits: int = 8,
    group_size: int = 64,
    alignment: int = DEFAULT_ALIGNMENT,
    delete_shards_after_pack: bool = True,
) -> SlabManifest:
    """Pack Mistral 5 / NemoChonk-Nano MXFP4 checkpoint into aligned slabs + quantized trunk.

    Provide exactly one of:
      - `src_dir`: already downloaded local checkpoint directory
      - `hf_repo`: HuggingFace repo ID (pins immutable commit SHA; HTTP-Range streaming when
        `http_range=True`, or shard-by-shard `hf_hub_download` fallback when `http_range=False`)
      - `base_url`: direct HTTP(S) base URL serving `params.json`, `tekken.json`, index, and shards
    """
    n_sources = sum(x is not None for x in (src_dir, hf_repo, base_url))
    if n_sources != 1:
        raise ValueError("Provide exactly one of `src_dir`, `hf_repo`, or `base_url`")

    out = Path(out_dir)
    slabs_dir = out / "slabs"
    manifest_path = slabs_dir / "manifest.json"
    state_path = slabs_dir / "_repack_state.json"
    trunk_parts_dir = slabs_dir / "_trunk_parts"
    tmp_dir = out / "_stream_tmp"

    # Refuse to overwrite an existing completed pack unless force=True (and never delete it before fetching valid new metadata!)
    had_completed_manifest = manifest_path.exists()
    if had_completed_manifest and not force:
        raise FileExistsError(
            f"Completed pack already exists at {out} ({manifest_path}). "
            "Use a new --out-dir or pass --force to overwrite."
        )

    # Pin immutable HF commit SHA upfront so metadata + all shards come from the exact same revision
    pinned_revision: str | None = revision
    if hf_repo is not None:
        from huggingface_hub import HfApi

        info = HfApi().model_info(hf_repo, revision=revision)
        if not info.sha:
            raise RuntimeError(f"Could not resolve immutable commit SHA for {hf_repo}@{revision!r}")
        pinned_revision = str(info.sha)

    # 1. Fetch & parse fresh metadata BEFORE modifying any existing files on disk!
    meta_files = ("params.json", "tekken.json", "consolidated.safetensors.index.json")
    fetched_meta: dict[str, bytes] = {}
    if base_url is not None:
        import requests

        base = base_url.rstrip("/")
        for fn in meta_files:
            r = requests.get(f"{base}/{fn}", timeout=60)
            r.raise_for_status()
            fetched_meta[fn] = r.content
    elif hf_repo is not None:
        from huggingface_hub import hf_hub_download

        with tempfile.TemporaryDirectory(prefix="mlx_paged_meta_") as mtd:
            for fn in meta_files:
                local_p = Path(
                    hf_hub_download(hf_repo, fn, revision=pinned_revision, local_dir=mtd)
                )
                fetched_meta[fn] = local_p.read_bytes()
    else:
        assert src_dir is not None
        for fn in meta_files:
            src_f = Path(src_dir) / fn
            if not src_f.exists():
                raise FileNotFoundError(f"Required metadata file missing in {src_dir}: {fn}")
            fetched_meta[fn] = src_f.read_bytes()

    # 2. Validate ALL metadata (params, tekken tokenizer, index entries & exact shard key-flow simulation)
    #    BEFORE deleting or modifying any existing live pack on disk under --force!
    params = json.loads(fetched_meta["params.json"].decode("utf-8"))
    if not isinstance(params, dict):
        raise ValueError("params.json must decode to a JSON object")
    model_vocab_size = _require_strict_int(params.get("vocab_size"), "params.vocab_size")
    if model_vocab_size <= 0:
        raise ValueError(f"params.vocab_size must be > 0, got {model_vocab_size}")
    tekken_obj = json.loads(fetched_meta["tekken.json"].decode("utf-8"))
    _validate_tekken_metadata(fetched_meta["tekken.json"], tekken_obj, model_vocab_size=model_vocab_size)

    index = json.loads(fetched_meta["consolidated.safetensors.index.json"].decode("utf-8"))
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict) or not index["weight_map"]:
        raise ValueError("consolidated.safetensors.index.json must contain a non-empty weight_map object")
    raw_weight_map: dict[Any, Any] = index["weight_map"]
    weight_map: dict[str, str] = {}
    for raw_k, raw_sh in raw_weight_map.items():
        if not isinstance(raw_k, str) or not raw_k:
            raise ValueError(f"Invalid tensor key in index weight_map: {raw_k!r}")
        weight_map[raw_k] = _validate_shard_relpath(raw_k, raw_sh, src_dir=src_dir)

    moe = params.get("moe")
    if not isinstance(moe, dict):
        raise ValueError("params.json must contain a 'moe' object")
    num_experts = _require_strict_int(moe.get("num_experts"), "params.moe.num_experts")
    if num_experts <= 0:
        raise ValueError(f"params.moe.num_experts must be > 0, got {num_experts}")
    expert_latent_dim = _require_strict_int(moe.get("expert_latent_dim"), "params.moe.expert_latent_dim")
    expert_hidden_dim = _require_strict_int(moe.get("expert_hidden_dim"), "params.moe.expert_hidden_dim")
    layout = ExpertSlabLayout.for_mxfp4_glu2(
        expert_latent_dim=expert_latent_dim,
        expert_hidden_dim=expert_hidden_dim,
        group_size=32,
        bits=4,
        alignment=alignment,
    )
    expert_src_specs = _expected_expert_src_specs(layout)
    trunk_quant = {
        "bits": trunk_bits,
        "group_size": group_size,
        "embed_bits": embed_bits,
        "lm_head_bits": lm_head_bits,
    }

    hybrid_pattern = params.get("hybrid_layer_pattern")
    if not isinstance(hybrid_pattern, str) or not hybrid_pattern:
        raise ValueError("params.json must contain a non-empty string 'hybrid_layer_pattern'")
    blocks = _parse_hybrid_blocks(hybrid_pattern)
    expected_trunk_specs, expected_base_trunk_keys = _expected_trunk_plan(
        params,
        trunk_bits=trunk_bits,
        embed_bits=embed_bits,
        lm_head_bits=lm_head_bits,
        group_size=group_size,
    )

    slot_to_block: dict[int, str] = {}
    raw_moe_slot_to_bid: dict[int, int] = {}
    moe_block_indices: list[int] = []
    gdp_block_raw_slots: dict[int, tuple[int, str]] = {}

    for bid, (raw_i, mixer, ffn) in enumerate(blocks):
        blk_pref = f"model.layers.{bid}."
        slot_to_block[raw_i] = blk_pref
        if mixer == "M":
            gdp_block_raw_slots[raw_i] = (bid, blk_pref)
        if ffn is not None:
            slot_to_block[raw_i + 1] = blk_pref
            if ffn == "E":
                raw_moe_slot_to_bid[raw_i] = bid
                moe_block_indices.append(bid)
    if not moe_block_indices:
        raise ValueError("params.hybrid_layer_pattern contains no MoE ('E') layers")

    # Group relevant text-only keys by shard & verify complete index coverage BEFORE --force invalidation!
    shard_to_keys: dict[str, list[str]] = {}
    expected_experts_by_shard: dict[str, set[tuple[int, int, str]]] = {}
    expected_spans_by_shard: dict[str, set[tuple[int, int, int]]] = {}
    indexed_expert_fields: set[tuple[int, int, str]] = set()
    indexed_non_expert_keys: set[str] = set()
    for k, sh in weight_map.items():
        if k.startswith(_SKIP_PREFIXES):
            continue
        shard_to_keys.setdefault(sh, []).append(k)
        expected_experts_by_shard.setdefault(sh, set())
        expected_spans_by_shard.setdefault(sh, set())
        m = _EXPERT_RE.match(k)
        if m is not None:
            raw_slot = int(m.group(1))
            exp_id = int(m.group(2))
            proj = m.group(3)
            kind = m.group(4)
            if raw_slot not in raw_moe_slot_to_bid:
                raise ValueError(f"Index contains expert key for non-MoE raw layer slot: {k}")
            if exp_id < 0 or exp_id >= num_experts:
                raise ValueError(f"Index contains out-of-range expert_id {exp_id} for key {k}")
            field, _ = expert_src_specs[(proj, kind)]
            bid = raw_moe_slot_to_bid[raw_slot]
            exp_tuple = (bid, exp_id, field.name)
            span_tuple = (bid, exp_id * layout.record_stride_bytes + field.offset, field.nbytes)
            indexed_expert_fields.add(exp_tuple)
            expected_experts_by_shard[sh].add(exp_tuple)
            expected_spans_by_shard[sh].add(span_tuple)
        else:
            indexed_non_expert_keys.add(k)

    expected_expert_fields = {
        (bid, exp_id, field.name)
        for bid in moe_block_indices
        for exp_id in range(num_experts)
        for field in layout.fields
    }
    missing_indexed_experts = sorted(expected_expert_fields - indexed_expert_fields)
    if missing_indexed_experts:
        raise ValueError(
            f"Incomplete MXFP4 expert pack in index: missing {len(missing_indexed_experts)} of "
            f"{len(expected_expert_fields)} required expert tensors (first 5: {missing_indexed_experts[:5]})"
        )

    orphan_qscales = sorted(
        k
        for k in indexed_non_expert_keys
        if k.endswith(".qscale_weight") and (k[: -len("qscale_weight")] + "weight") not in indexed_non_expert_keys
    )
    if orphan_qscales:
        raise ValueError(
            f"Index contains orphan qscale_weight keys without matching weight tensors: {orphan_qscales[:5]}"
        )

    gdp_hold: set[str] = set()
    for raw_i, (_bid, blk_pref) in gdp_block_raw_slots.items():
        src_p = f"layers.{raw_i}.attention."
        qkv_keys = [f"{src_p}w{p}.weight" for p in "qkv"]
        conv_keys = [f"{src_p}{p}_conv1d.weight" for p in "qkv"]
        gdp_hold.update(qkv_keys)
        gdp_hold.update(conv_keys)
        qkv_present = [k for k in qkv_keys if k in indexed_non_expert_keys]
        if qkv_present and len(qkv_present) != 3:
            missing_qkv = [k for k in qkv_keys if k not in indexed_non_expert_keys]
            raise ValueError(f"Incomplete GDP QKV split projections in index for layer {raw_i}: missing {missing_qkv}")
        if qkv_present and f"{src_p}qkv.weight" in indexed_non_expert_keys:
            raise ValueError(f"Conflicting fused and split GDP QKV keys in index for layer {raw_i}")
        conv_present = [k for k in conv_keys if k in indexed_non_expert_keys]
        if conv_present and len(conv_present) != 3:
            missing_conv = [k for k in conv_keys if k not in indexed_non_expert_keys]
            raise ValueError(f"Incomplete GDP conv1d split projections in index for layer {raw_i}: missing {missing_conv}")
        if conv_present and f"{src_p}conv.weight" in indexed_non_expert_keys:
            raise ValueError(f"Conflicting fused and split GDP conv1d keys in index for layer {raw_i}")

    # Deterministically simulate exact per-shard dense emission & cross-shard pending carry-over BEFORE --force!
    # This simultaneously proves zero unresolved/duplicate/incomplete keys upfront AND computes the exact
    # expected pending snapshot keys for every shard boundary (closing tampered-state resume bypasses).
    sorted_shards = sorted(shard_to_keys)
    sim_weights_needing_qscale: set[str] = {
        k[: -len("qscale_weight")] + "weight"
        for k in indexed_non_expert_keys
        if k.endswith(".qscale_weight")
    }
    sim_pending: set[str] = set()
    sim_emitted_base_keys: set[str] = set()
    expected_pending_by_shard: dict[str, frozenset[str]] = {}
    expected_part_keys_by_shard: dict[str, frozenset[str]] = {}

    def _expand_quant_keys(base_k: str) -> set[str]:
        if base_k.endswith(".weight"):
            pref = base_k[: -len(".weight")]
            if f"{pref}.scales" in expected_trunk_specs:
                return {base_k, f"{pref}.scales", f"{pref}.biases"}
        return {base_k}

    for sh_name in sorted_shards:
        sh_part_keys: set[str] = set()
        for k in shard_to_keys[sh_name]:
            if _EXPERT_RE.match(k) is None:
                sim_pending.add(k)
        for qk in [k for k in list(sim_pending) if k.endswith(".qscale_weight")]:
            wk = qk[: -len("qscale_weight")] + "weight"
            if wk in sim_pending:
                sim_pending.remove(qk)
                sim_weights_needing_qscale.discard(wk)
        for raw_i, (_bid, blk_pref) in gdp_block_raw_slots.items():
            src_p = f"layers.{raw_i}.attention."
            qkv_keys = [f"{src_p}w{p}.weight" for p in "qkv"]
            if all(k in sim_pending and k not in sim_weights_needing_qscale for k in qkv_keys):
                for k in qkv_keys:
                    sim_pending.remove(k)
                target = f"{blk_pref}attention.qkv.weight"
                if target in sim_emitted_base_keys:
                    raise ValueError(f"Duplicate trunk target in index: {target}")
                sim_emitted_base_keys.add(target)
                sh_part_keys.update(_expand_quant_keys(target))
            conv_keys = [f"{src_p}{p}_conv1d.weight" for p in "qkv"]
            if all(k in sim_pending and k not in sim_weights_needing_qscale for k in conv_keys):
                for k in conv_keys:
                    sim_pending.remove(k)
                target = f"{blk_pref}attention.conv.weight"
                if target in sim_emitted_base_keys:
                    raise ValueError(f"Duplicate trunk target in index: {target}")
                sim_emitted_base_keys.add(target)
                sh_part_keys.update(_expand_quant_keys(target))
        for raw_k in list(sim_pending):
            if raw_k.endswith(".qscale_weight") or raw_k in sim_weights_needing_qscale or raw_k in gdp_hold:
                continue
            sim_pending.remove(raw_k)
            mapped = _map_non_expert_key(raw_k, slot_to_block)
            if mapped is None:
                raise ValueError(f"Unrecognized non-expert key in index: {raw_k!r}")
            if mapped in sim_emitted_base_keys:
                raise ValueError(f"Duplicate trunk target {mapped!r} mapped from {raw_k!r}")
            sim_emitted_base_keys.add(mapped)
            sh_part_keys.update(_expand_quant_keys(mapped))
        expected_pending_by_shard[sh_name] = frozenset(sim_pending)
        expected_part_keys_by_shard[sh_name] = frozenset(sh_part_keys)

    if sim_pending:
        raise ValueError(
            f"Unresolved cross-shard or incomplete GDP dense keys in index: {sorted(sim_pending)[:5]}"
        )

    missing_indexed_trunk = sorted(expected_base_trunk_keys - sim_emitted_base_keys)
    extra_indexed_trunk = sorted(sim_emitted_base_keys - expected_base_trunk_keys)
    if missing_indexed_trunk or extra_indexed_trunk:
        raise ValueError(
            f"Incomplete or mismatched trunk weights in index: missing={len(missing_indexed_trunk)} "
            f"({missing_indexed_trunk[:5]}), extra={len(extra_indexed_trunk)} ({extra_indexed_trunk[:5]})"
        )

    source_id = hf_repo or base_url or str(Path(src_dir).resolve())  # type: ignore[arg-type]
    pack_fingerprint = _build_pack_fingerprint(
        source_id=source_id,
        revision=pinned_revision,
        params_bytes=fetched_meta["params.json"],
        tekken_bytes=fetched_meta["tekken.json"],
        index_bytes=fetched_meta["consolidated.safetensors.index.json"],
        layout=layout,
        trunk_quant=trunk_quant,
    )

    # Now that ALL metadata, tokenizer structure, and complete index coverage are validated,
    # invalidate any prior completed pack if force=True.
    slabs_dir.mkdir(parents=True, exist_ok=True)
    if had_completed_manifest and force:
        manifest_path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        if trunk_parts_dir.exists():
            shutil.rmtree(trunk_parts_dir)
        (out / "trunk.safetensors").unlink(missing_ok=True)

    # Validate or initialize resumable state against immutable fingerprint + current state schema version
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except Exception as exc:
            if not force:
                raise ValueError(
                    f"Existing incomplete pack state in {state_path} is unreadable ({exc}). "
                    "Use a clean --out-dir or pass --force."
                ) from exc
            state = None
        if not isinstance(state, dict) or state.get("fingerprint") != pack_fingerprint:
            if not force:
                raise ValueError(
                    f"Existing incomplete pack state in {state_path} does not match current source/revision/config "
                    "(fingerprint mismatch). Use a clean --out-dir or pass --force."
                )
            state = {"version": _REPACK_STATE_VERSION, "fingerprint": pack_fingerprint, "shards": {}}
            if trunk_parts_dir.exists():
                shutil.rmtree(trunk_parts_dir)
            state_path.unlink(missing_ok=True)
        elif state.get("version") != _REPACK_STATE_VERSION or not isinstance(state.get("shards"), dict):
            print(
                f"[repack] Legacy or unsupported resume state (version={state.get('version')!r}, "
                f"expected {_REPACK_STATE_VERSION}); invalidating cached shards and re-packing cleanly from shard 1.",
                flush=True,
            )
            state = {"version": _REPACK_STATE_VERSION, "fingerprint": pack_fingerprint, "shards": {}}
            if trunk_parts_dir.exists():
                shutil.rmtree(trunk_parts_dir)
            _atomic_write_text(state_path, json.dumps(state, indent=2))
    else:
        state = {"version": _REPACK_STATE_VERSION, "fingerprint": pack_fingerprint, "shards": {}}

    # Write verified metadata files atomically
    for fn, content in fetched_meta.items():
        dst = out / fn
        tmp_m = dst.with_suffix(dst.suffix + ".tmp")
        with open(tmp_m, "wb") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_m.replace(dst)

    # Open all layer slab files with F_NOCACHE inside try/finally so ANY subsequent failure
    # (including ftruncate, resume verification, or pruning-state writes) NEVER leaks descriptors!
    layer_files: dict[str, str] = {}
    slab_fds: dict[int, int] = {}
    expected_slab_bytes = num_experts * layout.record_stride_bytes
    slab_size_valid: dict[int, bool] = {}
    t_total = time.perf_counter()
    use_http_range = (base_url is not None) or (hf_repo is not None and http_range)

    try:
        for bid in moe_block_indices:
            fname = f"layer_{bid:02d}.slab"
            layer_files[str(bid)] = fname
            fpath = slabs_dir / fname
            existed = fpath.exists()
            prev_size = fpath.stat().st_size if existed else 0
            slab_size_valid[bid] = existed and (prev_size == expected_slab_bytes)
            fd = os.open(str(fpath), os.O_RDWR | os.O_CREAT, 0o644)
            slab_fds[bid] = fd
            if sys.platform == "darwin":
                try:
                    fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
                except OSError:
                    pass
            if prev_size != expected_slab_bytes:
                os.ftruncate(fd, expected_slab_bytes)

        trunk_parts_dir.mkdir(exist_ok=True)

        # Track written expert fields across ALL shards to guarantee 100% expert coverage
        written_expert_fields: set[tuple[int, int, str]] = set()
        # Cross-shard dense tensors (weights awaiting qscale_weight, orphan qscales, or partial GDP projections)
        pending_dense: dict[str, mx.array] = {}
        shards_state: dict[str, Any] = dict(state.get("shards") or {})

        # Verify any previously completed shards strictly against source identity, incoming pending chain,
        # on-disk slab bytes, trunk part, and outgoing pending snapshot!
        verified_completed: set[str] = set()
        last_verified_rec: dict[str, Any] | None = None
        expected_in_pend_file: str | None = None
        expected_in_pend_sha: str | None = None
        prefix_intact = True
        for sh_idx, sh_name in enumerate(sorted_shards):
            rec = shards_state.get(sh_name)
            part_path = trunk_parts_dir / f"part_{sh_idx:03d}.safetensors"
            if not prefix_intact or not isinstance(rec, dict) or not part_path.exists():
                prefix_intact = False
                continue
            spans = rec.get("slab_spans") or []
            touched_bids = {int(sp[0]) for sp in spans}
            try:
                required_rec_keys = ("input_pending_file", "input_pending_sha256", "pending_file", "pending_sha256")
                if any(rk not in rec for rk in required_rec_keys):
                    raise ValueError("shard resume record missing required pending-chain fields")

                # Verify incoming cross-shard pending snapshot chain matches previous verified shard!
                if (
                    rec["input_pending_file"] != expected_in_pend_file
                    or rec["input_pending_sha256"] != expected_in_pend_sha
                ):
                    raise ValueError("incoming cross-shard pending chain mismatch")

                # Verify source shard identity has NOT changed since it was packed!
                if src_dir is not None:
                    src_sh = Path(src_dir) / sh_name
                    if not src_sh.exists() or _sha256_file(src_sh) != rec.get("source_sha256"):
                        raise ValueError("local source shard changed on disk")
                elif base_url is not None:
                    rec_etag = rec.get("source_etag")
                    rec_size = rec.get("source_size")
                    if not rec_etag or rec_size is None:
                        raise ValueError("direct URL lacks stable ETag/size identity; cannot safely skip")
                    cur_etag, cur_size = _probe_url_identity(f"{base_url.rstrip('/')}/{sh_name}", {})
                    if cur_etag != rec_etag or cur_size != rec_size:
                        raise ValueError("direct URL shard ETag/size changed")

                if any(not slab_size_valid.get(b, False) for b in touched_bids):
                    raise ValueError("slab size invalid before resume")
                span_set = {(int(sp[0]), int(sp[1]), int(sp[2])) for sp in spans}
                if len(spans) != len(expected_spans_by_shard[sh_name]) or span_set != expected_spans_by_shard[sh_name]:
                    raise ValueError("recorded slab_spans do not match expected shard expert layout")
                rec_exp_fields = {(int(b), int(e), str(fn)) for b, e, fn in (rec.get("expert_fields") or [])}
                if rec_exp_fields != expected_experts_by_shard[sh_name]:
                    raise ValueError("recorded expert_fields do not match expected shard expert coverage")
                if _sha256_file(part_path) != rec.get("part_sha256"):
                    raise ValueError("trunk part checksum mismatch")
                part_loaded_keys = set(mx.load(str(part_path)).keys()) - {"_empty"}
                if part_loaded_keys != expected_part_keys_by_shard[sh_name]:
                    raise ValueError("trunk part key set does not match expected shard emissions")
                if _hash_slab_spans(slab_fds, spans) != rec.get("slab_sha256"):
                    raise ValueError("slab byte checksum mismatch")

                # Verify outgoing pending snapshot matches deterministic index-derived pending keys!
                expected_pend_keys = expected_pending_by_shard[sh_name]
                pend_name = rec["pending_file"]
                pend_sha = rec["pending_sha256"]
                if expected_pend_keys:
                    expected_pend_name = f"pending_{sh_idx:03d}.safetensors"
                    if pend_name != expected_pend_name:
                        raise ValueError(
                            f"missing or unexpected outgoing pending_file {pend_name!r} != {expected_pend_name!r}"
                        )
                    if not isinstance(pend_sha, str) or not pend_sha:
                        raise ValueError("missing outgoing pending_sha256 for required cross-shard snapshot")
                    pend_p = trunk_parts_dir / pend_name
                    if not pend_p.exists() or _sha256_file(pend_p) != pend_sha:
                        raise ValueError("pending cross-shard snapshot missing or checksum mismatch")
                    pend_loaded_keys = set(mx.load(str(pend_p)).keys()) - {"_empty"}
                    if pend_loaded_keys != expected_pend_keys:
                        raise ValueError(
                            f"pending cross-shard snapshot keys mismatch: got {sorted(pend_loaded_keys)[:5]}, "
                            f"expected {sorted(expected_pend_keys)[:5]}"
                        )
                else:
                    if pend_name is not None or pend_sha is not None:
                        raise ValueError("unexpected outgoing pending snapshot when no cross-shard keys are pending")
                verified_completed.add(sh_name)
                last_verified_rec = rec
                expected_in_pend_file = pend_name
                expected_in_pend_sha = pend_sha
                for bid_f, eid_f, fname_f in rec.get("expert_fields") or []:
                    written_expert_fields.add((int(bid_f), int(eid_f), str(fname_f)))
            except Exception as exc:
                print(
                    f"[repack] Resume integrity check failed for shard {sh_name} ({exc}); will re-pack from shard {sh_idx + 1}.",
                    flush=True,
                )
                prefix_intact = False

        # Prune ANY invalidated downstream shard records & stray/stale artifacts so repeated resume NEVER resurrects stale shards!
        valid_part_names = {
            f"part_{sh_idx:03d}.safetensors"
            for sh_idx, sh_name in enumerate(sorted_shards)
            if sh_name in verified_completed
        }
        valid_pend_names = {
            str(shards_state[sh_name]["pending_file"])
            for sh_name in verified_completed
            if shards_state[sh_name].get("pending_file") is not None
        }
        for stale_p in trunk_parts_dir.glob("*.safetensors"):
            if stale_p.name not in valid_part_names and stale_p.name not in valid_pend_names:
                stale_p.unlink(missing_ok=True)
        if set(shards_state.keys()) != verified_completed:
            shards_state = {k: v for k, v in shards_state.items() if k in verified_completed}
            if state_path.exists():
                _atomic_write_text(
                    state_path,
                    json.dumps(
                        {"version": _REPACK_STATE_VERSION, "fingerprint": pack_fingerprint, "shards": shards_state},
                        indent=2,
                    ),
                )

        if last_verified_rec is not None and last_verified_rec.get("pending_file") is not None:
            loaded_pend = mx.load(str(trunk_parts_dir / str(last_verified_rec["pending_file"])))
            for pk, pv in loaded_pend.items():
                if pk != "_empty":
                    pending_dense[pk] = pv

        # Only weights whose qscale_weight is still pending (in unverified shards or pending_dense) await FP8 scaling
        weights_needing_qscale: set[str] = {
            k[: -len("qscale_weight")] + "weight"
            for sh_n, sh_keys in shard_to_keys.items()
            if sh_n not in verified_completed
            for k in sh_keys
            if k.endswith(".qscale_weight")
        }
        for pk in pending_dense:
            if pk.endswith(".qscale_weight"):
                weights_needing_qscale.add(pk[: -len("qscale_weight")] + "weight")

        def _emit_ready_dense(
            raw_dense: dict[str, mx.array],
            packed_part: dict[str, mx.array],
        ) -> None:
            # 1. Apply any FP8 block scales whose matching weight is now available
            for qk in [k for k in list(raw_dense.keys()) if k.endswith(".qscale_weight")]:
                wk = qk[: -len("qscale_weight")] + "weight"
                if wk in raw_dense:
                    raw_dense[wk] = _round_fp8_mlx(raw_dense[wk], raw_dense.pop(qk))
                    weights_needing_qscale.discard(wk)

            # 2. Fuse GDP qkv.weight & conv.weight once all 3 projections are present AND FP8-scaled
            for raw_i, (_bid, blk_pref) in gdp_block_raw_slots.items():
                src_p = f"layers.{raw_i}.attention."
                qkv_keys = [f"{src_p}w{p}.weight" for p in "qkv"]
                if all(k in raw_dense and k not in weights_needing_qscale for k in qkv_keys):
                    qkv_w = mx.concatenate([raw_dense.pop(k) for k in qkv_keys], axis=0)
                    packed_part.update(
                        _quantize_trunk_tensor_mlx(
                            f"{blk_pref}attention.qkv.weight",
                            qkv_w,
                            trunk_bits=trunk_bits,
                            embed_bits=embed_bits,
                            lm_head_bits=lm_head_bits,
                            group_size=group_size,
                        )
                    )
                conv_keys = [f"{src_p}{p}_conv1d.weight" for p in "qkv"]
                if all(k in raw_dense and k not in weights_needing_qscale for k in conv_keys):
                    conv_w = mx.concatenate([raw_dense.pop(k) for k in conv_keys], axis=0)[..., None]
                    packed_part[f"{blk_pref}attention.conv.weight"] = conv_w

            # 3. Hold back any weight still awaiting qscale_weight or GDP fusion siblings
            for raw_k in list(raw_dense.keys()):
                if raw_k.endswith(".qscale_weight") or raw_k in weights_needing_qscale or raw_k in gdp_hold:
                    continue
                val = raw_dense.pop(raw_k)
                mapped = _map_non_expert_key(raw_k, slot_to_block)
                if mapped is None:
                    continue
                packed_part.update(
                    _quantize_trunk_tensor_mlx(
                        mapped,
                        val,
                        trunk_bits=trunk_bits,
                        embed_bits=embed_bits,
                        lm_head_bits=lm_head_bits,
                        group_size=group_size,
                    )
                )

        def _write_verified_expert_field(
            k: str,
            match: re.Match[str],
            raw_data: bytes | memoryview,
            meta_dtype: str,
            meta_shape: tuple[int, ...],
            *,
            touched_bids: set[int],
            shard_spans: list[list[int]],
            shard_expert_fields: list[list[Any]],
        ) -> None:
            raw_slot = int(match.group(1))
            exp_id = int(match.group(2))
            proj = match.group(3)
            kind = match.group(4)
            bid = raw_moe_slot_to_bid[raw_slot]
            if exp_id < 0 or exp_id >= num_experts:
                raise ValueError(f"{k}: expert_id {exp_id} out of range [0, {num_experts})")
            field, allowed_specs = expert_src_specs[(proj, kind)]
            if (meta_dtype, meta_shape) not in allowed_specs:
                raise ValueError(
                    f"{k}: unexpected expert tensor metadata dtype={meta_dtype!r} shape={meta_shape}; "
                    f"expected one of {allowed_specs}"
                )
            if len(raw_data) != field.nbytes:
                raise ValueError(f"{k}: byte mismatch {len(raw_data)} != {field.nbytes}")
            file_off = exp_id * layout.record_stride_bytes + field.offset
            pwrite_all(slab_fds[bid], raw_data, file_off)
            touched_bids.add(bid)
            shard_spans.append([bid, file_off, field.nbytes])
            shard_expert_fields.append([bid, exp_id, field.name])
            written_expert_fields.add((bid, exp_id, field.name))

        cur_in_pend_file = expected_in_pend_file
        cur_in_pend_sha = expected_in_pend_sha
        for sh_idx, sh_name in enumerate(sorted_shards):
            part_path = trunk_parts_dir / f"part_{sh_idx:03d}.safetensors"
            if sh_name in verified_completed:
                print(
                    f"[repack] Skipping verified completed shard {sh_idx + 1}/{len(sorted_shards)}: {sh_name}",
                    flush=True,
                )
                continue

            t0 = time.perf_counter()
            keys = shard_to_keys[sh_name]
            raw_dense: dict[str, mx.array] = dict(pending_dense)
            pending_dense.clear()
            n_exp_tensors = 0
            shard_spans: list[list[int]] = []
            shard_expert_fields: list[list[Any]] = []
            touched_bids: set[int] = set()
            source_sha256: str | None = None
            source_etag: str | None = None
            source_size: int | None = None

            if use_http_range:
                if base_url is not None:
                    shard_url = f"{base_url.rstrip('/')}/{sh_name}"
                    auth_headers: dict[str, str] = {}
                else:
                    assert hf_repo is not None
                    from huggingface_hub import hf_hub_url
                    from huggingface_hub.utils import build_hf_headers

                    shard_url = hf_hub_url(hf_repo, sh_name, revision=pinned_revision)
                    auth_headers = build_hf_headers()

                with _HttpRangeSafetensorsStreamer(
                    shard_url,
                    auth_headers=auth_headers,
                    batch_bytes=http_batch_bytes,
                    subrange_bytes=http_subrange_bytes,
                    io_workers=http_workers,
                ) as streamer:
                    source_etag = streamer._expected_etag
                    source_size = streamer._expected_total_size
                    planned = streamer.plan_batches(keys)
                    planned_bytes = sum(e - s for s, e, _ in planned)
                    print(
                        f"[repack] Streaming shard {sh_idx + 1}/{len(sorted_shards)} ({sh_name}) via HTTP Range: "
                        f"{planned_bytes / (1 << 30):.2f} GiB across {len(planned)} batches ({http_workers} workers)...",
                        flush=True,
                    )
                    bytes_done = 0
                    next_report = max(1, planned_bytes // 10)
                    for b_start, b_end, items, buf in streamer.stream_batches(keys):
                        mv = memoryview(buf)
                        for k, abs_s, abs_e in items:
                            rel_s = abs_s - b_start
                            rel_e = abs_e - b_start
                            meta = streamer.header[k]
                            m = _EXPERT_RE.match(k)
                            if m is not None:
                                _write_verified_expert_field(
                                    k,
                                    m,
                                    mv[rel_s:rel_e],
                                    str(meta["dtype"]),
                                    tuple(int(d) for d in meta["shape"]),
                                    touched_bids=touched_bids,
                                    shard_spans=shard_spans,
                                    shard_expert_fields=shard_expert_fields,
                                )
                                n_exp_tensors += 1
                            else:
                                raw_dense[k] = _raw_bytes_to_mlx(mv[rel_s:rel_e], meta["dtype"], tuple(meta["shape"]), k)
                        mv.release()
                        del buf
                        bytes_done += b_end - b_start
                        if bytes_done >= next_report or bytes_done >= planned_bytes:
                            elapsed = max(time.perf_counter() - t0, 1e-3)
                            mib_s = (bytes_done / (1 << 20)) / elapsed
                            pct = 100.0 * bytes_done / max(planned_bytes, 1)
                            print(
                                f"[repack]   shard {sh_idx + 1}/{len(sorted_shards)}: "
                                f"{bytes_done / (1 << 30):.2f}/{planned_bytes / (1 << 30):.2f} GiB ({pct:.1f}%) "
                                f"| {mib_s:.1f} MiB/s | {n_exp_tensors} expert tensors",
                                flush=True,
                            )
                            while next_report <= bytes_done:
                                next_report += max(1, planned_bytes // 10)
            else:
                if hf_repo is not None:
                    from huggingface_hub import hf_hub_download

                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    print(
                        f"[repack] Downloading shard {sh_idx + 1}/{len(sorted_shards)}: {sh_name}...",
                        flush=True,
                    )
                    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
                    sh_path = Path(
                        hf_hub_download(
                            hf_repo,
                            sh_name,
                            revision=pinned_revision,
                            local_dir=str(tmp_dir),
                            cache_dir=str(tmp_dir / "_hf_cache"),
                        )
                    )
                else:
                    assert src_dir is not None
                    sh_path = Path(src_dir) / sh_name
                    source_sha256 = _sha256_file(sh_path)

                with _DirectSafetensorsReader(sh_path) as sr:
                    for k in keys:
                        meta = sr.header[k]
                        m = _EXPERT_RE.match(k)
                        if m is not None:
                            raw_bytes = sr.read_bytes(k)
                            _write_verified_expert_field(
                                k,
                                m,
                                raw_bytes,
                                str(meta["dtype"]),
                                tuple(int(d) for d in meta["shape"]),
                                touched_bids=touched_bids,
                                shard_spans=shard_spans,
                                shard_expert_fields=shard_expert_fields,
                            )
                            n_exp_tensors += 1
                        else:
                            raw_dense[k] = sr.read_mlx(k)

            packed_part: dict[str, mx.array] = {}
            _emit_ready_dense(raw_dense, packed_part)
            # Carry forward any cross-shard unresolved weights/qscales/GDP pieces in an immutable per-shard snapshot!
            pending_dense = raw_dense

            part_tmp = part_path.with_name(f"{part_path.stem}_tmp.safetensors")
            if packed_part:
                mx.save_safetensors(str(part_tmp), packed_part)
            else:
                mx.save_safetensors(str(part_tmp), {"_empty": mx.zeros((1,), dtype=mx.uint8)})
            _fsync_file_path(part_tmp)
            part_tmp.replace(part_path)

            pending_file_name: str | None = None
            pending_sha256: str | None = None
            if pending_dense:
                pending_file_name = f"pending_{sh_idx:03d}.safetensors"
                cur_pend_path = trunk_parts_dir / pending_file_name
                pend_tmp = cur_pend_path.with_name(f"{cur_pend_path.stem}_tmp.safetensors")
                mx.save_safetensors(str(pend_tmp), pending_dense)
                _fsync_file_path(pend_tmp)
                pend_tmp.replace(cur_pend_path)
                pending_sha256 = _sha256_file(cur_pend_path)

            # Durable fsync of touched slabs BEFORE computing checksum and committing resumable state
            for bid in sorted(touched_bids):
                os.fsync(slab_fds[bid])
                slab_size_valid[bid] = True

            shard_slab_sha = _hash_slab_spans(slab_fds, shard_spans)
            part_sha = _sha256_file(part_path)

            del packed_part
            gc.collect()

            if hf_repo is not None and not use_http_range and delete_shards_after_pack and tmp_dir.exists():
                shutil.rmtree(tmp_dir)

            shards_state[sh_name] = {
                "input_pending_file": cur_in_pend_file,
                "input_pending_sha256": cur_in_pend_sha,
                "part_sha256": part_sha,
                "slab_sha256": shard_slab_sha,
                "slab_spans": shard_spans,
                "expert_fields": shard_expert_fields,
                "pending_file": pending_file_name,
                "pending_sha256": pending_sha256,
                "source_sha256": source_sha256,
                "source_etag": source_etag,
                "source_size": source_size,
            }
            cur_in_pend_file = pending_file_name
            cur_in_pend_sha = pending_sha256
            _atomic_write_text(
                state_path,
                json.dumps(
                    {"version": _REPACK_STATE_VERSION, "fingerprint": pack_fingerprint, "shards": shards_state},
                    indent=2,
                ),
            )
            dt = time.perf_counter() - t0
            print(
                f"[repack] Packed shard {sh_idx + 1}/{len(sorted_shards)} ({sh_name}): "
                f"{n_exp_tensors} expert tensors written in {dt:.1f}s",
                flush=True,
            )

        # Verify zero unresolved cross-shard dense dependencies remain
        if pending_dense:
            raise ValueError(
                f"Unresolved cross-shard dense weights or orphan qscale_weight keys after all shards: "
                f"{sorted(pending_dense.keys())[:10]}"
            )

        # Verify 100% expert tensor coverage across every MoE layer, expert, and field!
        missing_expert_fields = sorted(expected_expert_fields - written_expert_fields)
        if missing_expert_fields:
            raise ValueError(
                f"Incomplete MXFP4 expert pack: missing {len(missing_expert_fields)} of "
                f"{len(expected_expert_fields)} required expert tensors (first 5: {missing_expert_fields[:5]})"
            )

        # Merge quantized trunk parts and strictly validate every expected trunk key & shape
        merged_trunk: dict[str, mx.array] = {}
        for part_p in sorted(trunk_parts_dir.glob("part_*.safetensors")):
            part_d = mx.load(str(part_p))
            for k, v in part_d.items():
                if k != "_empty":
                    merged_trunk[k] = v

        missing_trunk = sorted(set(expected_trunk_specs.keys()) - set(merged_trunk.keys()))
        extra_trunk = sorted(set(merged_trunk.keys()) - set(expected_trunk_specs.keys()))
        if missing_trunk or extra_trunk:
            raise ValueError(
                f"Incomplete or mismatched trunk weights: missing={len(missing_trunk)} ({missing_trunk[:5]}), "
                f"extra={len(extra_trunk)} ({extra_trunk[:5]})"
            )
        for k, (exp_shape, allowed_dtypes) in expected_trunk_specs.items():
            got_arr = merged_trunk[k]
            got_shape = tuple(int(d) for d in got_arr.shape)
            if got_shape != exp_shape:
                raise ValueError(f"Trunk tensor shape mismatch for {k}: got {got_shape}, expected {exp_shape}")
            if got_arr.dtype not in allowed_dtypes:
                raise ValueError(
                    f"Trunk tensor dtype mismatch for {k}: got {got_arr.dtype}, expected one of {allowed_dtypes}"
                )

        # Durable fsync of all slabs before publishing trunk.safetensors & manifest.json
        for bid, fd in slab_fds.items():
            if os.fstat(fd).st_size != expected_slab_bytes:
                raise IOError(f"Slab layer_{bid:02d}.slab size mismatch before commit")
            os.fsync(fd)

        trunk_tmp = out / "trunk_tmp.safetensors"
        mx.save_safetensors(str(trunk_tmp), merged_trunk)
        _fsync_file_path(trunk_tmp)
        trunk_tmp.replace(out / "trunk.safetensors")
    finally:
        for fd in slab_fds.values():
            try:
                os.close(fd)
            except OSError:
                pass

    src_label = f"{hf_repo}@{pinned_revision}" if (hf_repo and pinned_revision) else (hf_repo or base_url or str(src_dir))
    manifest = SlabManifest(
        format=FORMAT_VERSION,
        source_repo=src_label,
        num_moe_layers=len(moe_block_indices),
        moe_block_indices=moe_block_indices,
        num_experts=num_experts,
        layout=layout,
        layers=layer_files,
        trunk_quant=trunk_quant,
    )
    # Sync temporary manifest BEFORE replacing live manifest.json, then clean up recovery files only after commit!
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(json.dumps(manifest.to_dict(), indent=2))
    _fsync_file_path(manifest_tmp)
    manifest_tmp.replace(manifest_path)
    try:
        dir_fd = os.open(str(slabs_dir), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass
    if trunk_parts_dir.exists():
        shutil.rmtree(trunk_parts_dir)
    if state_path.exists():
        state_path.unlink()

    tot_slab_gib = len(moe_block_indices) * expected_slab_bytes / (1 << 30)
    trunk_gib = (out / "trunk.safetensors").stat().st_size / (1 << 30)
    print(
        f"[repack] COMPLETE in {time.perf_counter() - t_total:.1f}s: "
        f"{len(moe_block_indices)} MXFP4 slabs ({tot_slab_gib:.2f} GiB) + trunk ({trunk_gib:.2f} GiB) "
        f"= {tot_slab_gib + trunk_gib:.2f} GiB total in {out}",
        flush=True,
    )
    return manifest
