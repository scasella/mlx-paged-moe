# Running a 95B Native-MXFP4 MoE on a 24 GB MacBook Pro — Without Re-Quantizing the Experts

Today we are open-sourcing **`mlx-paged-moe`**, a dynamic-SLRU NVMe-paged inference engine for native-`MXFP4` Mixture-of-Experts models on Apple Silicon MLX, built and verified end-to-end on **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`95.2B` total / `6.7B` active, 28 MoE layers × 512 routed experts, top-10, 3-stream wide residuals, Gated DeltaProduct + DSA `topk=2048`).

![mlx-paged-moe M4 Pro 24 GB benchmark comparison](https://raw.githubusercontent.com/scasella/mlx-paged-moe/main/assets/benchmark_m4pro_24gb.png)

> **Pre-packed Hugging Face weights:** Skip repacking and download the ready-to-run `48.88 GiB` native-`MXFP4` slabs + `q6`/`q8` trunk directly from **[`scasella91/NemoChonk-Nano-95B-A7B-Preview-mlx-paged-mxfp4`](https://huggingface.co/scasella91/NemoChonk-Nano-95B-A7B-Preview-mlx-paged-mxfp4)**.

Instead of double-quantizing already-`MXFP4` routed experts down to 2 bits to fit inside 24 GB unified memory, **`mlx-paged-moe`** preserves every routed expert **byte-for-byte in native `MXFP4`** (`44.625 GiB` across 28 slabs by layout math; dense trunk quantized to affine `q6` and embeddings/`lm_head` to `q8` at `4.22 GiB` on local pack, with an optional all-BF16 trunk via `--trunk-bits 0 --embed-bits 0 --lm-head-bits 0`) and treats Apple Silicon unified memory as a **2-tier cache over NVMe slabs**:

1. **L1 Wired Metal SLRU + Live macOS Pressure Governor (`cache.py`):** Per-expert 4-tensor MLX tuples give `O(1)` eviction, sized to leave clean unwired RAM for macOS and the L2 Unified Buffer Cache (`45` slots/layer on a 24 GB M4 Pro → `3.922 GiB` max L1 cache + `4.221 GiB` trunk active Metal in `results/live_m4pro_nemochonk.json`). A live `MemoryPressureGovernor` polls Mach `host_statistics64` + `kern.memorystatus_vm_pressure_level` to throttle SLRU capacity (`45 → 16–28` slots) under memory pressure and smoothly recover while preserving the protected/probation split.
2. **L2 Clean Unwired macOS UBC + L3 16 KiB-Aligned NVMe Slabs (`slab.py`):** Each expert packs into `3,342,336` bytes (`204` exact 16 KiB Apple Silicon pages, zero padding on NemoChonk-Nano) with `F_RDAHEAD=0`. Decode runs a 2-page `mincore()` probe: UBC-resident experts read via `mmap(MADV_RANDOM)` into leaf MLX arrays, while cold misses use preallocated `libc.pread`.
3. **Same-Layer + Cross-Layer Lookahead Prefetch (`paged_experts.py`):**
   - Mistral 5's `shortcut_moe_pos1` routes from pre-attention streams, overlapping cold expert reads on 4 I/O workers with GPU GDP/DSA attention and `shared_experts` (`0.00 ms` recorded `wrap_ms`; `5.78 → 7.56 tok/s` decode and `4.35 s → 2.51 s` prefill in the sequential 45-slot ablation).
   - Exploiting Mistral 5's `max_forget=0.1` wide residuals, running layer `i+1`'s router speculatively on layer `i`'s `y + shared_out` stream before layer `i`'s routed MoE QMM achieved **`77.1%` speculative precision (`5,568 / 7,225`)**, cutting `io_wait` by **`26.4%`** (`8,090 → 5,953 ms`) and lifting warmed-L1 `F_NOCACHE`-requested decode by **`+8.2%`** on saved durations (`10.485 s → 9.687 s`; `6.10 → 6.61` generated tok/s / `6.01 → 6.50` timed forwards/s) with identical decoded text.
4. **Single-Pass Layer-Streaming `F_NOCACHE` Prefill (`paged_experts.py`):** Streams each layer's `1.59375 GiB` slab **once** in canonical ascending expert-ID order through a dedicated `F_NOCACHE=1` descriptor (`admit=False` for `n_tok >= 128`, `attn_chunk_size=1024/512`, per-layer `mx.clear_cache()`, deterministic ascending reduction independent of L1 residency), holding `4k–16k` clean-desktop prefill Metal peaks to **`8.07–10.22 GiB`** (`12.13 GiB` at `chunk=2048`).
5. **Verified HTTP-Range Streaming Repacker (`repack.py`):** Pins an immutable Hugging Face commit SHA, validates `Content-Range`, exact payload lengths, tensor offset bounds, and `ETag` continuity whenever provided, omits vision and MTP tensors from the fetch plan (batch coalescing up to `max_gap_bytes` may read small intervening gaps), enforces 100% expert and trunk key/shape/dtype coverage before syncing and atomically replacing `manifest.json`, and checksums source identity, slabs, and per-shard pending cross-shard snapshots on resume (`48.84 GiB` local weights / `48.88 GiB` with metadata; `~53.1 GiB` estimated peak disk during final trunk merge, avoiding raw source shards on disk).

## Measured Results on Apple M4 Pro 24 GB

All benchmark figures below come directly from checked-in `results/*.json` artifacts on a **24 GB Apple M4 Pro** (other Mac RAM tiers are unverified projections; 16 GB Macs require an explicit `--slots` override). We compared `mlx-paged-moe` against a `llama.cpp` `master` Metal build running Unsloth's `24.92 GiB` `UD-IQ2_XXS` GGUF in its stronger probed 24 GB mode (`--cpu-moe -ngl 99 -fit off -lm mmap`, beating `-fit on -fitt 8192` at `2.76 tok/s` / `16.45 GiB` wired).

| Metric (Apple M4 Pro 24 GB) | `mlx-paged-moe` (Native `MXFP4` experts) | `llama.cpp --cpu-moe` (`UD-IQ2_XXS`) |
| :--- | :---: | :---: |
| **Disk footprint** | `48.84 GiB` weights (`48.88 GiB` w/ metadata; `~53.1 GiB` est. peak pack)* | **`24.92 GiB`** |
| **Routed expert precision** | **Native `MXFP4` (byte-exact)** | 2-bit (`UD-IQ2_XXS`) |
| **GSM8K (`000–019`) recorded pass flags**† | `18/20` (fails `012`, `016`; `2` hit `384t` cap) | `18/20` (fails `002` `50000` vs `70000`, `012`; `5` hit `384t` cap) |
| **GSM8K tokens / total decode duration** | **`3,077` toks / `521.2 s`** (`5.90` gen tok/s)‡ | `5,502` toks / `870.3 s` (`6.32` gen tok/s / `6.30` fwd/s) |
| **GSM8K `items 000–005` (chronological early)** | **`5.00` gen tok/s** (`4.27–7.19`)‡ | `3.09` gen tok/s / `3.08` fwd/s (`1.77–8.02`) |
| **GSM8K `items 006–019` (chronological later)** | `6.16` gen tok/s (`7.20` on `012–019`, `3.39–8.34`)‡ | **`9.74` gen tok/s / `9.71` fwd/s** (`5.87–13.86`) |
| **`4k` `--think` prefill (`4,060` vs `4,072t`)** | **`214.2 tok/s` (`18.96 s`)** (`chunk=512`, `8.07 GiB` prefill peak)<br>`161.4 tok/s` (`25.15 s`, `7.77 GiB`) w/ desktop load | `17.74 tok/s` (`229.51 s` = `3.8 min`) |
| **`4k` `--think` post-prefill decode** | **`8.12 tok/s`** (`chunk=512` clean) / `3.32` (contended) | `6.39 tok/s` (`107t`) |
| **`8k` `--think` prefill (`8,155`/`8,154` vs `8,166t`)** | **`260.2 tok/s` (`31.34 s`)** (clean v2, `13.93 GiB` peak)<br>`104.7 tok/s` (`77.86 s`, `9.55 GiB`) v3 w/ desktop load | `18.03 tok/s` (`452.84 s` = `7.5 min`) |
| **`8k` `--think` post-prefill decode** | `6.60 tok/s` (clean v2) / `1.64` (v3 contended) | **`7.80 tok/s`** (`122t`) |
| **`16k` `--think` prefill / decode** | **`300.5 tok/s` (`54.40 s`) / `7.44 tok/s`** (`9.80 GiB` prefill peak, clean v3) | — |
| **System-wide macOS memory (`4k` post-decode)** | `comp=5.33 / 4.50 / 3.33 GiB`, `wired=8.87 / 9.83 / 10.19 GiB` (`chunk=512/1024/2048`) | `comp=2.92 GiB`, `wired=7.27 GiB` (`8k`: `3.22 / 7.03 GiB`) |

*\*Disk provenance: `48.84 GiB` weights, `48.88 GiB` total directory size, and `~53.1 GiB` estimated peak pack disk are layout and local-pack measurements (not emitted as a separate JSON file).*
*†Scoring & tokenization transparency: both recorded GSM8K/needle runs used the earlier v1 scorer (scoring combined reasoning+content before `finish_reason` filtering; 3 capped `UD-IQ2_XXS` items passed without retained answer text) and slightly different prompt templates (`91` vs `101` tokens on `gsm8k_000`). The scripts in `scripts/` now score final `content` separately and log `finish_reason` + raw outputs.*
*‡During `mlx-paged-moe` v3 GSM8K (`results/mlx_paged_moe_v3_apples_to_apples.json`), items `001–010` spanned `3.64–8.53 GiB` compressor and macOS pressure `lvl=1–4` (`slots=16–18`), recovering to `slots=37` on `012` and `45` on `013–019` (`7.20` aggregate tok/s on `012–019`, peaking at `8.34 tok/s`). Decode duration totals (`521.2 s` vs `870.3 s` = `1.67×` less decode time) exclude prompt evaluation (`llama.cpp` prompt eval added `276.0 s`; the saved MLX GSM8K artifact logged decode durations only).*

## Honest Trade-offs: Where Each Approach Wins

- **Use `mlx-paged-moe` when** you want **byte-exact native `MXFP4` routed experts**, **fast `4k–8k` long-context prefill (`12.1×–14.4×` faster than `--cpu-moe` on clean desktop; `5.8×–9.1×` even while running `11 GiB` Blender + `2.3 GiB` SimMetalHost)**, faster early-turn GSM8K throughput (`5.00` vs `3.09` gen tok/s on `000–005`), and `1.67×` less total decode time across 20 GSM8K (`1.79×` fewer generated tokens).
- **Use `llama.cpp --cpu-moe` (`UD-IQ2_XXS`) when** SSD space is tight (`24.92 GiB` vs `48.84 GiB`), lower system-wide wired RAM matters, and your workload is short-context chat in a repeated domain where `UD-IQ2_XXS` achieved `9.74` gen tok/s (`13.86` peak on GSM8K `006–019`) — provided you can tolerate 2-bit expert quantization, higher token verbosity (`5` vs `2` items hitting the 384-token cap), and `3.8–7.5 min` long-context CPU prefills.

## Next Baseline & Reproducibility

We have not yet benchmarked `ggml-org`'s `~49.72 GiB` native-`MXFP4` GGUF under `llama.cpp` `mmap` because coexisting alongside our local packed model exceeded free space on our 460 GB SSD; we plan to add that same-precision baseline in a follow-up update, and `scripts/bench_llamacpp_gguf.py` is included for anyone on a 1 TB+ Apple Silicon Mac who wants to reproduce or contribute it.

## Try It Locally

```bash
# Inside a cloned mlx-paged-moe checkout (uv avoids a bundled pip 25.x mlx-audio resolver issue)
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev,bench]"
uv pip check
pytest

# Option A (fastest): download pre-packed weights from Hugging Face (48.88 GiB, no repack step)
HF_XET_HIGH_PERFORMANCE=1 hf download scasella91/NemoChonk-Nano-95B-A7B-Preview-mlx-paged-mxfp4 --local-dir ./models/nemochonk-nano-paged

# Option B: stream-pack directly from Mistral's official repo via verified HTTP Range
mlx-paged-moe pack --repo mistralai/NemoChonk-Nano-95B-A7B-Preview --out-dir ./models/nemochonk-nano-paged

mlx-paged-moe chat --model-dir ./models/nemochonk-nano-paged --temp 0.6 --top-p 0.95 --think
mlx-paged-moe serve --model-dir ./models/nemochonk-nano-paged --host 127.0.0.1 --port 8000
```
