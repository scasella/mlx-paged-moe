"""Aligned contiguous MXFP4 expert slab format (v1) + F_NOCACHE async pread reader.

Each expert's 4 MXFP4 tensors (fc1.weight, fc1.scales, fc2.weight, fc2.scales) are packed
contiguously into a single page-aligned record so fetching a cold expert from Apple Silicon
NVMe takes ONE F_NOCACHE pread() syscall (~0.41 ms for 3.19 MiB on M4 Pro) without polluting
the macOS Unified Buffer Cache.
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import math
import mmap
import os
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

# macOS F_NOCACHE fcntl command (bypasses Unified Buffer Cache so SSD streaming never steals Metal RAM)
_DARWIN_F_NOCACHE = 48
_DARWIN_F_RDAHEAD = 45
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 16384

FORMAT_VERSION = "mlx_paged_moe_mxfp4_v1"
DEFAULT_ALIGNMENT = 16384  # Apple Silicon 16 KiB VM page size

_LIBC: Any = None
if sys.platform == "darwin":
    try:
        _LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        _LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
        _LIBC.pread.restype = ctypes.c_ssize_t
        _LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_char)]
        _LIBC.mincore.restype = ctypes.c_int
    except Exception:
        _LIBC = None

_WORKER_TLS = threading.local()


def _get_worker_scratch(nbytes: int) -> np.ndarray:
    """Return a reusable per-worker scratch uint8 buffer (eliminates 3.19 MiB malloc/free churn)."""
    buf = getattr(_WORKER_TLS, "scratch", None)
    if buf is None or buf.nbytes < nbytes:
        buf = np.empty(nbytes, dtype=np.uint8)
        _WORKER_TLS.scratch = buf
    return buf[:nbytes]


def _views_from_u8_record(
    rec_u8: np.ndarray, layout: "ExpertSlabLayout"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f0, f1, f2, f3 = layout.fields
    a0 = rec_u8[f0.offset : f0.offset + f0.nbytes].view(np.uint32).reshape(f0.shape)
    a1 = rec_u8[f1.offset : f1.offset + f1.nbytes].reshape(f1.shape)
    a2 = rec_u8[f2.offset : f2.offset + f2.nbytes].view(np.uint32).reshape(f2.shape)
    a3 = rec_u8[f3.offset : f3.offset + f3.nbytes].reshape(f3.shape)
    return a0, a1, a2, a3


def _align_up(n: int, align: int) -> int:
    if align <= 1:
        return n
    return ((n + align - 1) // align) * align


def pwrite_all(fd: int, data: bytes | bytearray | memoryview, offset: int) -> None:
    """Write every byte of `data` at `offset` via os.pwrite(), looping on partial writes."""
    mv = memoryview(data)
    total = len(mv)
    written = 0
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"Short os.pwrite at offset {offset + written}: wrote {n} bytes ({written}/{total})")
        written += n


_NP_DTYPES: dict[str, np.dtype] = {
    "uint8": np.dtype(np.uint8),
    "uint32": np.dtype(np.uint32),
    "int32": np.dtype(np.int32),
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
}


@dataclass(frozen=True)
class ExpertFieldSpec:
    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExpertFieldSpec":
        return cls(
            name=str(d["name"]),
            dtype=str(d["dtype"]),
            shape=tuple(int(x) for x in d["shape"]),
            offset=int(d["offset"]),
            nbytes=int(d["nbytes"]),
        )


@dataclass(frozen=True)
class ExpertSlabLayout:
    """Byte layout of one contiguous MXFP4 expert record (fc1 + fc2, weights + scales)."""

    expert_latent_dim: int
    expert_hidden_dim: int
    group_size: int
    bits: int
    mode: str
    alignment: int
    record_stride_bytes: int
    fields: tuple[ExpertFieldSpec, ...]

    @classmethod
    def for_mxfp4_glu2(
        cls,
        *,
        expert_latent_dim: int,
        expert_hidden_dim: int,
        group_size: int = 32,
        bits: int = 4,
        alignment: int = DEFAULT_ALIGNMENT,
    ) -> "ExpertSlabLayout":
        """Build layout for 2-projection Squared-ReLU MoE (NemoChonk / Mistral 5).

        MLX MXFP4 packs 8 4-bit nibbles per uint32 along the inner dimension and stores
        1 UE8M0 uint8 scale per `group_size` (32) weights.
        """
        if bits != 4 or group_size != 32:
            raise ValueError(f"Expected MXFP4 bits=4, group_size=32; got bits={bits}, group_size={group_size}")
        if expert_latent_dim % 32 != 0 or expert_hidden_dim % 32 != 0:
            raise ValueError("MXFP4 dimensions must be divisible by 32")

        raw_specs = [
            ("fc1.weight", "uint32", (expert_hidden_dim, expert_latent_dim // 8)),
            ("fc1.scales", "uint8", (expert_hidden_dim, expert_latent_dim // 32)),
            ("fc2.weight", "uint32", (expert_latent_dim, expert_hidden_dim // 8)),
            ("fc2.scales", "uint8", (expert_latent_dim, expert_hidden_dim // 32)),
        ]
        fields: list[ExpertFieldSpec] = []
        offset = 0
        for name, dt_name, shape in raw_specs:
            # Align individual tensor starts to 64 bytes (cacheline / Metal alignment)
            offset = _align_up(offset, 64)
            nbytes = int(math.prod(shape)) * _NP_DTYPES[dt_name].itemsize
            fields.append(ExpertFieldSpec(name=name, dtype=dt_name, shape=shape, offset=offset, nbytes=nbytes))
            offset += nbytes
        stride = _align_up(offset, alignment)
        return cls(
            expert_latent_dim=expert_latent_dim,
            expert_hidden_dim=expert_hidden_dim,
            group_size=group_size,
            bits=bits,
            mode="mxfp4",
            alignment=alignment,
            record_stride_bytes=stride,
            fields=tuple(fields),
        )

    def validate(self) -> None:
        """Verify this layout exactly matches the canonical MXFP4 2-projection slab layout."""
        if self.alignment <= 0:
            raise ValueError(f"Invalid slab alignment: {self.alignment}")
        if self.mode != "mxfp4":
            raise ValueError(f"Unsupported slab mode: {self.mode!r}")
        canonical = ExpertSlabLayout.for_mxfp4_glu2(
            expert_latent_dim=self.expert_latent_dim,
            expert_hidden_dim=self.expert_hidden_dim,
            group_size=self.group_size,
            bits=self.bits,
            alignment=self.alignment,
        )
        if self.record_stride_bytes != canonical.record_stride_bytes or self.fields != canonical.fields:
            raise ValueError(
                f"Non-canonical or corrupted slab layout: stride={self.record_stride_bytes} "
                f"(expected {canonical.record_stride_bytes}), fields={self.fields!r}"
            )

    def unpack_bytes_to_numpy(self, raw: bytes | memoryview) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Zero-copy view of raw expert bytes as 4 NumPy arrays (fc1_w, fc1_s, fc2_w, fc2_s)."""
        if len(raw) < self.record_stride_bytes:
            raise ValueError(f"Short expert record: {len(raw)} < {self.record_stride_bytes}")
        mv = memoryview(raw)
        arrs = []
        for f in self.fields:
            arr = np.frombuffer(mv[f.offset : f.offset + f.nbytes], dtype=_NP_DTYPES[f.dtype]).reshape(f.shape)
            arrs.append(arr)
        return arrs[0], arrs[1], arrs[2], arrs[3]

    def pack_numpy_to_bytes(
        self,
        fc1_w: np.ndarray,
        fc1_s: np.ndarray,
        fc2_w: np.ndarray,
        fc2_s: np.ndarray,
    ) -> bytearray:
        """Pack 4 expert NumPy arrays into a page-aligned contiguous record buffer."""
        buf = bytearray(self.record_stride_bytes)
        tensors = (fc1_w, fc1_s, fc2_w, fc2_s)
        for f, arr in zip(self.fields, tensors, strict=True):
            a = np.ascontiguousarray(arr)
            if f.dtype == "uint32" and a.dtype == np.uint8:
                # Reinterpret packed E2M1 uint8 bytes in little-endian uint32 order (exact MLX convention)
                a = a.view(np.uint32).reshape(f.shape)
            if a.dtype != _NP_DTYPES[f.dtype] or tuple(a.shape) != f.shape:
                raise ValueError(
                    f"Field {f.name} mismatch: expected {f.dtype} {f.shape}, got {a.dtype} {a.shape}"
                )
            b = a.tobytes()
            if len(b) != f.nbytes:
                raise ValueError(f"Field {f.name} byte size mismatch: {len(b)} != {f.nbytes}")
            buf[f.offset : f.offset + f.nbytes] = b
        return buf


@dataclass
class SlabManifest:
    format: str
    source_repo: str
    num_moe_layers: int
    moe_block_indices: list[int]
    num_experts: int
    layout: ExpertSlabLayout
    layers: dict[str, str]
    trunk_quant: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "source_repo": self.source_repo,
            "num_moe_layers": self.num_moe_layers,
            "moe_block_indices": list(self.moe_block_indices),
            "num_experts": self.num_experts,
            "expert_latent_dim": self.layout.expert_latent_dim,
            "expert_hidden_dim": self.layout.expert_hidden_dim,
            "group_size": self.layout.group_size,
            "bits": self.layout.bits,
            "mode": self.layout.mode,
            "alignment": self.layout.alignment,
            "record_stride_bytes": self.layout.record_stride_bytes,
            "fields": [asdict(f) for f in self.layout.fields],
            "layers": dict(self.layers),
            "trunk_quant": dict(self.trunk_quant),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SlabManifest":
        if d.get("format") != FORMAT_VERSION:
            raise ValueError(f"Unsupported slab format: {d.get('format')!r}")
        layout = ExpertSlabLayout(
            expert_latent_dim=int(d["expert_latent_dim"]),
            expert_hidden_dim=int(d["expert_hidden_dim"]),
            group_size=int(d["group_size"]),
            bits=int(d["bits"]),
            mode=str(d["mode"]),
            alignment=int(d["alignment"]),
            record_stride_bytes=int(d["record_stride_bytes"]),
            fields=tuple(ExpertFieldSpec.from_dict(x) for x in d["fields"]),
        )
        layout.validate()
        num_moe_layers = int(d["num_moe_layers"])
        moe_block_indices = [int(x) for x in d["moe_block_indices"]]
        num_experts = int(d["num_experts"])
        layers = {str(k): str(v) for k, v in d["layers"].items()}
        if num_experts <= 0:
            raise ValueError(f"Invalid num_experts: {num_experts}")
        if num_moe_layers <= 0 or len(moe_block_indices) != num_moe_layers or len(set(moe_block_indices)) != num_moe_layers:
            raise ValueError(f"Invalid moe_block_indices ({moe_block_indices}) for num_moe_layers={num_moe_layers}")
        expected_layer_keys = {str(b) for b in moe_block_indices}
        if set(layers.keys()) != expected_layer_keys:
            raise ValueError(f"Manifest layers {sorted(layers.keys())} != moe_block_indices {sorted(expected_layer_keys)}")
        for fname in layers.values():
            if not fname or Path(fname).name != fname or fname in (".", ".."):
                raise ValueError(f"Invalid slab filename in manifest: {fname!r}")
        if len(set(layers.values())) != len(layers):
            raise ValueError(f"Duplicate/aliased slab filenames in manifest: {layers!r}")
        for b in moe_block_indices:
            expected_fname = f"layer_{b:02d}.slab"
            if layers[str(b)] != expected_fname:
                raise ValueError(
                    f"Manifest slab binding mismatch for block {b}: got {layers[str(b)]!r}, expected {expected_fname!r}"
                )
        return cls(
            format=str(d["format"]),
            source_repo=str(d.get("source_repo", "")),
            num_moe_layers=num_moe_layers,
            moe_block_indices=moe_block_indices,
            num_experts=num_experts,
            layout=layout,
            layers=layers,
            trunk_quant=dict(d.get("trunk_quant") or {}),
        )

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "wb") as fh:
            fh.write(json.dumps(self.to_dict(), indent=2).encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

    @classmethod
    def load(cls, path: Path) -> "SlabManifest":
        return cls.from_dict(json.loads(path.read_text()))


class LayerSlabReader:
    """Thread-safe hybrid mmap(MADV_RANDOM) + preallocated libc.pread + isolated F_NOCACHE prefill reader.

    - Decode (`read_mlx_decode`): uses a fast 2-page `mincore()` probe when `mmap` is active:
        * L2 UBC resident -> single-copy `mmap(MADV_RANDOM) -> mx.array` (zero pread syscall/buffer copy!)
        * L3 NVMe cold -> single-DMA `libc.pread` into reusable per-worker scratch buffer (avoids
          macOS's 7.4 ms mmap 204-page fault storm and eliminates 3.19 MiB Python `bytes` malloc/free).
    - Prefill (`read_mlx_prefill`): ALWAYS reads through a dedicated `F_NOCACHE=1` file descriptor into
      the per-worker scratch buffer so 4k-16k single-pass prefill never evicts decode experts from L2 UBC.
    """

    def __init__(
        self,
        slab_path: Path,
        layout: ExpertSlabLayout,
        num_experts: int,
        *,
        nocache: bool = False,
        use_mmap: bool = True,
    ):
        self.path = Path(slab_path)
        self.layout = layout
        self.num_experts = int(num_experts)
        self.stride = layout.record_stride_bytes
        self.fd = -1
        self.prefill_fd = -1
        self.nocache = False
        self.prefill_nocache = False
        self.rdahead_disabled = False
        self._mm: mmap.mmap | None = None
        self._mm_np: np.ndarray | None = None
        self._mm_addr: int = 0

        try:
            self.fd = os.open(str(self.path), os.O_RDONLY)
            self.prefill_fd = os.open(str(self.path), os.O_RDONLY)

            expected_size = self.num_experts * self.stride
            actual_size = os.fstat(self.fd).st_size
            if actual_size != expected_size:
                raise ValueError(
                    f"Slab file size mismatch for {self.path}: got {actual_size} bytes, "
                    f"expected {expected_size} ({self.num_experts} experts * {self.stride} stride)"
                )

            if sys.platform == "darwin":
                rd_ok = True
                for cur_fd in (self.fd, self.prefill_fd):
                    try:
                        fcntl.fcntl(cur_fd, _DARWIN_F_RDAHEAD, 0)
                    except OSError:
                        rd_ok = False
                self.rdahead_disabled = rd_ok
                try:
                    fcntl.fcntl(self.prefill_fd, _DARWIN_F_NOCACHE, 1)
                    self.prefill_nocache = True
                except OSError:
                    self.prefill_nocache = False
                if nocache:
                    try:
                        fcntl.fcntl(self.fd, _DARWIN_F_NOCACHE, 1)
                        self.nocache = True
                    except OSError:
                        self.nocache = False

            if use_mmap and not self.nocache and self.num_experts > 0:
                try:
                    mm = mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ)
                    try:
                        mm.madvise(mmap.MADV_RANDOM)
                    except (AttributeError, OSError):
                        pass
                    mm_np = np.frombuffer(mm, dtype=np.uint8)
                    self._mm = mm
                    self._mm_np = mm_np
                    self._mm_addr = int(mm_np.ctypes.data)
                except OSError:
                    self._mm = None
                    self._mm_np = None
                    self._mm_addr = 0
        except Exception:
            self.close()
            raise

    def _is_resident_in_ubc(self, offset: int) -> bool:
        """Fast 2-page mincore probe (first + last page of the 16 KiB-aligned expert record)."""
        if self._mm_addr == 0 or _LIBC is None:
            return False
        if (self._mm_addr + offset) % _PAGE_SIZE != 0:
            return False
        vec = getattr(_WORKER_TLS, "mincore_vec", None)
        if vec is None:
            vec = (ctypes.c_char * 1)()
            _WORKER_TLS.mincore_vec = vec
        if _LIBC.mincore(self._mm_addr + offset, _PAGE_SIZE, vec) != 0 or (vec[0][0] & 1) == 0:
            return False
        last_off = offset + ((self.stride - 1) // _PAGE_SIZE) * _PAGE_SIZE
        if last_off != offset:
            if _LIBC.mincore(self._mm_addr + last_off, _PAGE_SIZE, vec) != 0 or (vec[0][0] & 1) == 0:
                return False
        return True

    def _pread_into_scratch(self, fd: int, offset: int) -> np.ndarray:
        buf = _get_worker_scratch(self.stride)
        if _LIBC is not None:
            n = int(_LIBC.pread(fd, buf.ctypes.data, self.stride, offset))
            if n != self.stride:
                raise IOError(f"Short libc.pread on {self.path} offset={offset}: {n} != {self.stride}")
            return buf
        raw = os.pread(fd, self.stride, offset)
        if len(raw) != self.stride:
            raise IOError(f"Short pread on {self.path} offset={offset}: {len(raw)} != {self.stride}")
        return np.frombuffer(raw, dtype=np.uint8)

    def read_raw(self, expert_id: int) -> bytes:
        if expert_id < 0 or expert_id >= self.num_experts:
            raise IndexError(f"expert_id {expert_id} out of range [0, {self.num_experts})")
        offset = expert_id * self.stride
        data = os.pread(self.fd, self.stride, offset)
        if len(data) != self.stride:
            raise IOError(f"Short pread on {self.path} expert {expert_id}: {len(data)} != {self.stride}")
        return data

    def read_numpy(self, expert_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self.layout.unpack_bytes_to_numpy(self.read_raw(expert_id))

    def read_mlx_decode(self, expert_id: int) -> tuple[tuple[Any, Any, Any, Any], bool]:
        """Load one expert into 4 leaf MLX arrays for decode; returns `(mlx_tuple, ubc_hit)`."""
        import mlx.core as mx

        if expert_id < 0 or expert_id >= self.num_experts:
            raise IndexError(f"expert_id {expert_id} out of range [0, {self.num_experts})")
        offset = expert_id * self.stride
        if self._mm_np is not None and self._is_resident_in_ubc(offset):
            rec = self._mm_np[offset : offset + self.stride]
            a0, a1, a2, a3 = _views_from_u8_record(rec, self.layout)
            return (mx.array(a0), mx.array(a1), mx.array(a2), mx.array(a3)), True

        rec = self._pread_into_scratch(self.fd, offset)
        a0, a1, a2, a3 = _views_from_u8_record(rec, self.layout)
        return (mx.array(a0), mx.array(a1), mx.array(a2), mx.array(a3)), False

    def read_mlx_prefill(self, expert_id: int) -> tuple[Any, Any, Any, Any]:
        """Load one expert via isolated F_NOCACHE prefill_fd into 4 leaf MLX arrays (0% UBC pollution)."""
        import mlx.core as mx

        if expert_id < 0 or expert_id >= self.num_experts:
            raise IndexError(f"expert_id {expert_id} out of range [0, {self.num_experts})")
        offset = expert_id * self.stride
        rec = self._pread_into_scratch(self.prefill_fd, offset)
        a0, a1, a2, a3 = _views_from_u8_record(rec, self.layout)
        return mx.array(a0), mx.array(a1), mx.array(a2), mx.array(a3)

    def close(self) -> None:
        self._mm_addr = 0
        self._mm_np = None
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if self.prefill_fd >= 0:
            os.close(self.prefill_fd)
            self.prefill_fd = -1
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class SlabStore:
    """Manages hybrid mmap/pread layer slab readers + shared async NVMe thread pool."""

    def __init__(self, slabs_dir: Path, *, nocache: bool = False, io_workers: int = 4, use_mmap: bool = True):
        self.root = Path(slabs_dir)
        self.manifest = SlabManifest.load(self.root / "manifest.json")
        self.layout = self.manifest.layout
        self._readers: dict[int, LayerSlabReader] = {}
        seen_inodes: dict[tuple[int, int], int] = {}
        try:
            for bid_str, fname in self.manifest.layers.items():
                bid = int(bid_str)
                rdr = LayerSlabReader(
                    self.root / fname,
                    self.layout,
                    self.manifest.num_experts,
                    nocache=nocache,
                    use_mmap=use_mmap,
                )
                st = os.fstat(rdr.fd)
                file_id = (int(st.st_dev), int(st.st_ino))
                if file_id in seen_inodes:
                    prev_bid = seen_inodes[file_id]
                    rdr.close()
                    raise ValueError(
                        f"Physical slab aliasing detected: layer {bid} ({fname}) shares underlying file "
                        f"inode with layer {prev_bid}"
                    )
                seen_inodes[file_id] = bid
                self._readers[bid] = rdr
        except Exception:
            for rdr in self._readers.values():
                rdr.close()
            self._readers.clear()
            raise
        self._pool = ThreadPoolExecutor(max_workers=max(1, io_workers), thread_name_prefix="slab-io")

    def reader(self, block_idx: int) -> LayerSlabReader:
        return self._readers[block_idx]

    def prefetch_raw(self, block_idx: int, expert_ids: Sequence[int]) -> dict[int, Future[bytes]]:
        """Submit non-blocking parallel NVMe pread() calls for cold experts."""
        rdr = self._readers[block_idx]
        return {int(e): self._pool.submit(rdr.read_raw, int(e)) for e in expert_ids}

    def prefetch_decoded(
        self,
        block_idx: int,
        expert_ids: Sequence[int],
        decode_fn: Callable[[bytes], Any],
    ) -> dict[int, Future[Any]]:
        """Submit non-blocking parallel NVMe pread() + leaf MLX decoding on I/O worker threads."""
        rdr = self._readers[block_idx]

        def _load_and_decode(eid: int) -> Any:
            return decode_fn(rdr.read_raw(eid))

        return {int(e): self._pool.submit(_load_and_decode, int(e)) for e in expert_ids}

    def prefetch_decode_mlx(self, block_idx: int, expert_ids: Sequence[int]) -> dict[int, Future[tuple[Any, bool]]]:
        """Submit parallel hybrid mmap(UBC)/prealloc-pread(NVMe) decode fetches."""
        rdr = self._readers[block_idx]
        return {int(e): self._pool.submit(rdr.read_mlx_decode, int(e)) for e in expert_ids}

    def prefetch_prefill_mlx(self, block_idx: int, expert_ids: Sequence[int]) -> dict[int, Future[Any]]:
        """Submit parallel F_NOCACHE-isolated prefill fetches (zero L2 UBC pollution)."""
        rdr = self._readers[block_idx]
        return {int(e): self._pool.submit(rdr.read_mlx_prefill, int(e)) for e in expert_ids}

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for rdr in self._readers.values():
            rdr.close()
        self._readers.clear()
