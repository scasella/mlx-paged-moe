"""Low-disk streaming repacker for native MXFP4 MoE checkpoints (NemoChonk / Mistral 5).

Converts HuggingFace `consolidated-*.safetensors` into:
  - `slabs/layer_{bid:02d}.slab` (page-aligned contiguous 3.19 MiB/expert MXFP4 records, 0% expert loss)
  - `slabs/manifest.json`
  - `trunk.safetensors` (quantized dense trunk + embed + lm_head, native BF16 routers/norms)
  - `params.json` + `tekken.json`

Supports two HuggingFace streaming modes:
  1. Direct HTTP-Range streaming (default for `--repo`): reads each shard's safetensors header
     via two tiny HTTP Range requests, skips vision/MTP byte ranges completely without downloading
     them, streams text-only tensors in parallel 48 MiB Range batches, and writes experts directly
     to `layer_{bid:02d}.slab` via `os.pwrite()` — ZERO raw shard files on disk (peak disk ==
     final packed size ≈ 49 GiB instead of ~67.5 GiB).
  2. Shard-by-shard fallback (`http_range=False`): downloads one full shard at a time via
     `hf_hub_download`, packs it, and deletes the raw shard immediately (~+18 GiB peak overhead).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import fcntl
import gc
import json
import os
import re
import shutil
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx
import numpy as np

from .slab import DEFAULT_ALIGNMENT, FORMAT_VERSION, ExpertSlabLayout, SlabManifest, _DARWIN_F_NOCACHE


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
        self.fd = os.open(str(path), os.O_RDONLY)
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(self.fd, _DARWIN_F_NOCACHE, 1)
            except OSError:
                pass
        hdr_len = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.header: dict[str, Any] = json.loads(os.pread(self.fd, hdr_len, 8).decode("utf-8"))
        self.data_start = 8 + hdr_len

    def read_bytes(self, key: str) -> bytes:
        meta = self.header[key]
        start, end = meta["data_offsets"]
        return os.pread(self.fd, end - start, self.data_start + start)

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
    """Zero-disk HTTP-Range safetensors reader with range coalescing, parallel workers, and byte-exact resume."""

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

    def _get_active_url(self, *, force_refresh: bool = False) -> tuple[str, dict[str, str]]:
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._resolved_url is not None and (now - self._resolved_at) < self.url_ttl_s:
                return self._resolved_url, {}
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
            try:
                url, extra_hdrs = self._get_active_url(force_refresh=force_refresh)
                force_refresh = False
                sess = self._get_session()
                hdrs = {**extra_hdrs, "Range": f"bytes={cur_start}-{abs_end - 1}"}
                with sess.get(url, headers=hdrs, stream=True, timeout=self.timeout) as resp:
                    if resp.status_code in (401, 403, 410):
                        force_refresh = True
                        raise RuntimeError(f"HTTP {resp.status_code} (presigned URL expired?)")
                    if resp.status_code != 206:
                        if resp.status_code == 200 and cur_start == 0:
                            pass
                        else:
                            raise RuntimeError(f"Expected HTTP 206 for Range {cur_start}-{abs_end - 1}, got {resp.status_code}")
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        n = len(chunk)
                        rem = total - written
                        if n > rem:
                            chunk = chunk[:rem]
                            n = rem
                        target_mv[written : written + n] = chunk
                        written += n
                        if written >= total:
                            break
                if written < total:
                    raise RuntimeError(f"Short HTTP Range read: got {written}/{total} bytes")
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
            # Sequential subranges (caps each HTTP request to subrange_bytes)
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
        raw_hdr = self._fetch_range_bytes(8, 8 + hdr_len)
        self.header = json.loads(bytes(raw_hdr).decode("utf-8"))
        self.data_start = 8 + hdr_len

    def plan_batches(self, keys: list[str]) -> list[tuple[int, int, list[tuple[str, int, int]]]]:
        """Sort needed keys by file offset and coalesce into contiguous <= batch_bytes Range batches."""
        items: list[tuple[int, int, str]] = []
        for k in keys:
            s, e = self.header[k]["data_offsets"]
            items.append((self.data_start + int(s), self.data_start + int(e), k))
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
                # Keep up to `io_workers` normal batches in flight; giant single-tensor batches run solo using all workers
                while idx < n and len(pending) < self.io_workers:
                    b = batches[idx]
                    b_size = b[1] - b[0]
                    if b_size > self.batch_bytes:
                        if pending:
                            break  # Drain normal batches first to cap peak RAM!
                        # Run giant batch across the pool immediately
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
    if val.ndim != 2 or not name.endswith(".weight"):
        return {name: val}

    bits = 0
    if name == "model.embed_tokens.weight":
        bits = embed_bits
    elif name == "lm_head.weight":
        bits = lm_head_bits
    elif name.endswith((".gate.weight", ".w_decay.weight", ".w_beta.weight", ".weights_proj.weight")):
        bits = 0  # Keep routers and scalar gating projections in native BF16!
    elif ".attention." in name or ".ffn." in name:
        bits = trunk_bits

    if bits <= 0 or val.shape[-1] % group_size != 0:
        return {name: val}

    wq, scales, biases = mx.quantize(val.astype(mx.bfloat16), group_size=group_size, bits=bits, mode="affine")
    mx.eval(wq, scales, biases)
    prefix = name[: -len(".weight")]
    return {
        f"{prefix}.weight": wq,
        f"{prefix}.scales": scales,
        f"{prefix}.biases": biases,
    }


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
    _, slot_s, rest = raw_key.split(".", 2)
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


def repack_mistral5_mxfp4(
    *,
    out_dir: Path,
    src_dir: Path | None = None,
    hf_repo: str | None = None,
    base_url: str | None = None,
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
      - `hf_repo`: HuggingFace repo ID (defaults to zero-temp-disk HTTP-Range streaming when
        `http_range=True`, or shard-by-shard `hf_hub_download` fallback when `http_range=False`)
      - `base_url`: direct HTTP(S) base URL serving `params.json`, `tekken.json`, index, and shards
    """
    n_sources = sum(x is not None for x in (src_dir, hf_repo, base_url))
    if n_sources != 1:
        raise ValueError("Provide exactly one of `src_dir`, `hf_repo`, or `base_url`")

    out = Path(out_dir)
    slabs_dir = out / "slabs"
    slabs_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out / "_stream_tmp"
    state_path = slabs_dir / "_repack_state.json"

    # 1. Fetch or copy small metadata files (params.json, tekken.json, index.json)
    meta_files = ("params.json", "tekken.json", "consolidated.safetensors.index.json")
    if base_url is not None:
        import requests

        base = base_url.rstrip("/")
        for fn in meta_files:
            dst = out / fn
            if not dst.exists():
                r = requests.get(f"{base}/{fn}", timeout=60)
                r.raise_for_status()
                dst.write_bytes(r.content)
    elif hf_repo is not None:
        from huggingface_hub import hf_hub_download

        for fn in meta_files:
            dst = out / fn
            if not dst.exists():
                hf_hub_download(hf_repo, fn, local_dir=str(out))
    else:
        assert src_dir is not None
        for fn in meta_files:
            src_f = Path(src_dir) / fn
            dst = out / fn
            if src_f.exists() and not dst.exists():
                shutil.copy2(src_f, dst)

    params = json.loads((out / "params.json").read_text())
    index = json.loads((out / "consolidated.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]

    moe = params["moe"]
    num_experts = int(moe["num_experts"])
    layout = ExpertSlabLayout.for_mxfp4_glu2(
        expert_latent_dim=int(moe["expert_latent_dim"]),
        expert_hidden_dim=int(moe["expert_hidden_dim"]),
        group_size=32,
        bits=4,
        alignment=alignment,
    )
    field_by_src = {
        ("w1", "weight"): layout.fields[0],
        ("w1", "weight_scale"): layout.fields[1],
        ("w2", "weight"): layout.fields[2],
        ("w2", "weight_scale"): layout.fields[3],
    }

    blocks = _parse_hybrid_blocks(params["hybrid_layer_pattern"])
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

    # Group relevant text-only keys by shard
    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        if k.startswith(_SKIP_PREFIXES):
            continue
        shard_to_keys.setdefault(sh, []).append(k)

    # Load resumable state
    state = json.loads(state_path.read_text()) if state_path.exists() else {"completed_shards": []}
    completed: set[str] = set(state["completed_shards"])

    # Open all layer slab files with F_NOCACHE so 45 GiB of slab writes don't pollute macOS RAM cache
    layer_files: dict[str, str] = {}
    slab_fds: dict[int, int] = {}
    expected_slab_bytes = num_experts * layout.record_stride_bytes
    for bid in moe_block_indices:
        fname = f"layer_{bid:02d}.slab"
        layer_files[str(bid)] = fname
        fpath = slabs_dir / fname
        fd = os.open(str(fpath), os.O_RDWR | os.O_CREAT, 0o644)
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
            except OSError:
                pass
        st_size = os.fstat(fd).st_size
        if st_size < expected_slab_bytes:
            os.ftruncate(fd, expected_slab_bytes)
        slab_fds[bid] = fd

    trunk_parts_dir = slabs_dir / "_trunk_parts"
    trunk_parts_dir.mkdir(exist_ok=True)
    t_total = time.perf_counter()
    use_http_range = (base_url is not None) or (hf_repo is not None and http_range)

    try:
        for sh_idx, sh_name in enumerate(sorted(shard_to_keys)):
            part_path = trunk_parts_dir / f"part_{sh_idx:03d}.safetensors"
            if sh_name in completed and part_path.exists():
                print(f"[repack] Skipping already completed shard {sh_idx + 1}/{len(shard_to_keys)}: {sh_name}", flush=True)
                continue

            t0 = time.perf_counter()
            keys = shard_to_keys[sh_name]
            qscale_keys = {k for k in keys if k.endswith(".qscale_weight")}
            raw_dense: dict[str, mx.array] = {}
            n_exp_tensors = 0

            if use_http_range:
                if base_url is not None:
                    shard_url = f"{base_url.rstrip('/')}/{sh_name}"
                    auth_headers: dict[str, str] = {}
                else:
                    assert hf_repo is not None
                    from huggingface_hub import hf_hub_url
                    from huggingface_hub.utils import build_hf_headers

                    shard_url = hf_hub_url(hf_repo, sh_name)
                    auth_headers = build_hf_headers()

                with _HttpRangeSafetensorsStreamer(
                    shard_url,
                    auth_headers=auth_headers,
                    batch_bytes=http_batch_bytes,
                    subrange_bytes=http_subrange_bytes,
                    io_workers=http_workers,
                ) as streamer:
                    planned = streamer.plan_batches(keys)
                    planned_bytes = sum(e - s for s, e, _ in planned)
                    print(
                        f"[repack] Streaming shard {sh_idx + 1}/{len(shard_to_keys)} ({sh_name}) via HTTP Range: "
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
                            m = _EXPERT_RE.match(k)
                            if m is not None:
                                raw_slot = int(m.group(1))
                                exp_id = int(m.group(2))
                                proj = m.group(3)
                                kind = m.group(4)
                                bid = raw_moe_slot_to_bid[raw_slot]
                                field = field_by_src[(proj, kind)]
                                if (rel_e - rel_s) != field.nbytes:
                                    raise ValueError(f"{k}: byte mismatch {rel_e - rel_s} != {field.nbytes}")
                                os.pwrite(slab_fds[bid], mv[rel_s:rel_e], exp_id * layout.record_stride_bytes + field.offset)
                                n_exp_tensors += 1
                            else:
                                meta = streamer.header[k]
                                raw_dense[k] = _raw_bytes_to_mlx(mv[rel_s:rel_e], meta["dtype"], tuple(meta["shape"]), k)
                        mv.release()
                        del buf
                        bytes_done += b_end - b_start
                        if bytes_done >= next_report or bytes_done >= planned_bytes:
                            elapsed = max(time.perf_counter() - t0, 1e-3)
                            mib_s = (bytes_done / (1 << 20)) / elapsed
                            pct = 100.0 * bytes_done / max(planned_bytes, 1)
                            print(
                                f"[repack]   shard {sh_idx + 1}/{len(shard_to_keys)}: "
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
                        f"[repack] Downloading shard {sh_idx + 1}/{len(shard_to_keys)}: {sh_name}...",
                        flush=True,
                    )
                    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
                    sh_path = Path(
                        hf_hub_download(
                            hf_repo,
                            sh_name,
                            local_dir=str(tmp_dir),
                            cache_dir=str(tmp_dir / "_hf_cache"),
                        )
                    )
                else:
                    assert src_dir is not None
                    sh_path = Path(src_dir) / sh_name

                # Single zero-mmap F_NOCACHE pass: stream experts directly via pwrite, load dense via read_mlx
                with _DirectSafetensorsReader(sh_path) as sr:
                    for k in keys:
                        m = _EXPERT_RE.match(k)
                        if m is not None:
                            raw_slot = int(m.group(1))
                            exp_id = int(m.group(2))
                            proj = m.group(3)
                            kind = m.group(4)
                            bid = raw_moe_slot_to_bid[raw_slot]
                            field = field_by_src[(proj, kind)]
                            raw_bytes = sr.read_bytes(k)
                            if len(raw_bytes) != field.nbytes:
                                raise ValueError(f"{k}: byte mismatch {len(raw_bytes)} != {field.nbytes}")
                            os.pwrite(slab_fds[bid], raw_bytes, exp_id * layout.record_stride_bytes + field.offset)
                            n_exp_tensors += 1
                        else:
                            raw_dense[k] = sr.read_mlx(k)

            # Apply FP8 block scales matching mlx_vlm/models/mistral5/weights.py:apply_scales
            for qk in qscale_keys:
                wk = qk[: -len("qscale_weight")] + "weight"
                if wk in raw_dense:
                    raw_dense[wk] = _round_fp8_mlx(raw_dense[wk], raw_dense.pop(qk))
                else:
                    raw_dense.pop(qk, None)

            # Fuse GDP qkv.weight & conv.weight per layer when present in this shard
            packed_part: dict[str, mx.array] = {}
            for raw_i, (_bid, blk_pref) in gdp_block_raw_slots.items():
                src_p = f"layers.{raw_i}.attention."
                if f"{src_p}wq.weight" in raw_dense:
                    qkv_w = mx.concatenate([raw_dense.pop(f"{src_p}w{p}.weight") for p in "qkv"], axis=0)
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
                if f"{src_p}q_conv1d.weight" in raw_dense:
                    conv_w = mx.concatenate([raw_dense.pop(f"{src_p}{p}_conv1d.weight") for p in "qkv"], axis=0)[..., None]
                    packed_part[f"{blk_pref}attention.conv.weight"] = conv_w

            for raw_k, val in list(raw_dense.items()):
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

            if packed_part:
                mx.save_safetensors(str(part_path), packed_part)
            else:
                mx.save_safetensors(str(part_path), {"_empty": mx.zeros((1,), dtype=mx.uint8)})

            del raw_dense, packed_part
            gc.collect()

            if hf_repo is not None and not use_http_range and delete_shards_after_pack and tmp_dir.exists():
                shutil.rmtree(tmp_dir)

            completed.add(sh_name)
            state_path.write_text(json.dumps({"completed_shards": sorted(completed)}, indent=2))
            dt = time.perf_counter() - t0
            print(
                f"[repack] Packed shard {sh_idx + 1}/{len(shard_to_keys)} ({sh_name}): "
                f"{n_exp_tensors} expert tensors written in {dt:.1f}s",
                flush=True,
            )

        # Merge tiny quantized trunk parts into one final `trunk.safetensors`
        merged_trunk: dict[str, mx.array] = {}
        for part_p in sorted(trunk_parts_dir.glob("part_*.safetensors")):
            part_d = mx.load(str(part_p))
            for k, v in part_d.items():
                if k != "_empty":
                    merged_trunk[k] = v
        trunk_tmp = out / "trunk_tmp.safetensors"
        mx.save_safetensors(str(trunk_tmp), merged_trunk)
        trunk_tmp.replace(out / "trunk.safetensors")
        shutil.rmtree(trunk_parts_dir)
    finally:
        for fd in slab_fds.values():
            try:
                os.fsync(fd)
            except OSError:
                pass
            os.close(fd)

    manifest = SlabManifest(
        format=FORMAT_VERSION,
        source_repo=hf_repo or base_url or str(src_dir),
        num_moe_layers=len(moe_block_indices),
        moe_block_indices=moe_block_indices,
        num_experts=num_experts,
        layout=layout,
        layers=layer_files,
        trunk_quant={
            "bits": trunk_bits,
            "group_size": group_size,
            "embed_bits": embed_bits,
            "lm_head_bits": lm_head_bits,
        },
    )
    manifest.save(slabs_dir / "manifest.json")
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
