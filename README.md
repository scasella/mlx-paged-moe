# mlx-paged-moe

Zero-loss, dynamic-SLRU NVMe-paged **native `MXFP4` MoE** inference engine for Apple Silicon **MLX** (`mlx-vlm` / `mlx-lm`), built for running frontier 95B–120B native-`MXFP4` Mixture-of-Experts models (starting with `mistralai/NemoChonk-Nano-95B-A7B-Preview`) on **16 GB / 24 GB / 32 GB MacBooks** without re-quantizing routed experts.

## Why Native `MXFP4` Paging Instead of Sub-2-Bit Double-Quantization?

Empirical 4-arm falsification on `NemoChonk-Nano-95B-A7B-Preview` (95.2B total, 6.7B active, 28 MoE layers × 512 native-`MXFP4` experts, top-10, `sc4` dense trunk) on held-out WikiText-2 + Python KL (`16×512`) and `openai/gsm8k` (`0–9`, where native `MXFP4` teacher scored `10/10` and `18/20` overall):

| Arm | MoE Bits | Teacher KL | Top-1 Agree | Mini-GSM8K | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native `MXFP4` (this repo)** | `4.25` | **`~0.00`** | **`~100%`** | **`10/10` (`18/20`)** | **Zero-loss** |
| Unsloth `UD-IQ2_XXS` (ref) | `~2.2` | `0.2286` | `81.84%` | — | Floor |
| `GT-VQ4D vq8/vq8` | `2.07` | `0.2388` | `81.12%` | `9/10` | Double-quant floor |
| `EXL3 1.50 bpw` (256-state) | `1.50` | `0.4033` | `75.70%` | `7/10` | Degraded |
| `GT-VQ4D vq6/vq6` | `1.57` | `0.5207` | `73.01%` | `6/10` | Degraded |
| `GT-VQ4D vq5/vq6` | `1.44` | `0.7740` | `67.44%` | `3/10` | Collapsed |

Meanwhile, replaying `ExpertCache` on NemoChonk's real routing traces showed why static "Hot-K" offloading breaks out of domain (`Hot-256` dropped from `84.0%` on WikiText/Python to `45.0%` on GSM8K), whereas just **`32` dynamic LRU slots** recovered **`+38.9%`** (to `83.9–89.2%`).

## Architecture

1. **2-Tier Apple Silicon Unified-Memory MoE Paging (`slab.py` + `cache.py`):**
   - **L1 Wired Metal SLRU + Live macOS Pressure Governor (`cache.py`):** Stores each cached expert as its own 4-tensor native-`MXFP4` MLX tuple (`O(1)` zero-copy eviction instead of MLX's `16.2 ms` full-tensor slice copy), automatically sized to leave clean unwired RAM for macOS + L2 UBC (`~45` slots/layer → `8.4–8.95 GiB` peak Metal on a 24 GB MacBook Pro, scaling to `472–512` slots on 64–128 GB Macs — zero `sysctl` tweaks). A live `MemoryPressureGovernor` polls Mach `host_statistics64` + `kern.memorystatus_vm_pressure_level` (`~0.8 µs`) to throttle SLRU capacity (`45 → 16–28` slots) under desktop contention or compressor spikes and smoothly recover when pressure subsides.
   - **L2 Clean Unwired macOS Page Cache (UBC) + L3 16 KiB-Aligned NVMe Slabs (`slab.py`):** Packs each expert's `(fc1.weight, fc1.scales, fc2.weight, fc2.scales)` into a single 16 KiB Apple-Silicon-page-aligned record (`3,342,336` bytes = `204` exact pages, zero padding on NemoChonk-Nano) with `F_RDAHEAD=0` unconditional. Decode uses a fast 2-page `mincore()` probe: L2 UBC hits read via single-copy `mmap(MADV_RANDOM) -> mx.array` (`0.083 ms` load, zero `pread` syscall), while cold L3 NVMe misses use single-DMA `libc.pread` into a preallocated per-worker scratch buffer (`6.61 tok/s` true `0%`-UBC floor with lookahead).
   - **Single-Pass Layer-Streaming Prefill with `F_NOCACHE` Isolation (`paged_experts.py`):** Long prompts (`4k–16k+`) stream each layer's `1.59 GiB` expert slab **exactly once** in sequential ascending expert-ID order through a dedicated `F_NOCACHE=1` `prefill_fd` (`admit=False` for `n_tok >= 128` so cold prefill never evicts or pollutes L1/L2), chunking resident GDP/DSA attention and `shared_experts` inside each layer (`attn_chunk_size=1024` default, `logits_to_keep=1`), with pre-prefill pressure throttling and per-layer `mx.clear_cache()` keeping peak Metal at **`7.8–10.2 GiB`** even at `16k` context.
2. **Shortcut-MoE Same-Layer + Cross-Layer Lookahead Prefetch (`paged_experts.py`):**
   - **Same-layer:** Exploits Mistral 5's `shortcut_moe_pos1` (routing from pre-attention streams) to run parallel `mincore()`/`mmap`/`pread` + thread-safe leaf `mx.array(...)` decoding in 4 background I/O workers **before** GDP/DSA attention and `shared_experts` run (`0.00 ms` main-thread wrap overhead).
   - **Cross-layer lookahead (default ON, `--no-lookahead` opt-out):** Exploits Mistral 5's `max_forget=0.1` wide residuals to run layer `i+1`'s router early on layer `i`'s `y + shared_out` stream before layer `i`'s routed MoE QMM (`79.2%` top-10 overlap / `73.4%` cold-miss recall / `77–78%` live precision), cutting `io_wait` by **`26–46%`** (`+8.4%` cold `F_NOCACHE` decode, `+14.3%` warmed UBC decode) with **100% bit-exact** outputs (unmatched speculative futures are discarded without L1 admission).
3. **Zero-Temp-Disk HTTP-Range Streaming Repacker (`repack.py`):** Reads each HuggingFace shard's safetensors header via two `HTTP 206` Range requests, skips vision/MTP byte ranges completely (`~4.9 GiB` never downloaded), streams coalesced `48 MiB` text-only batches directly into `F_NOCACHE` `layer_{bid:02d}.slab` via `os.pwrite()`, and quantizes the dense trunk (`q6` dense / `q8` embed & `lm_head` / native BF16 routers). **Zero raw shard files touch disk** (`48.84 GiB` final = `44.62 GiB` MXFP4 slabs + `4.22 GiB` trunk).

## Verified Live 95.2B End-to-End Benchmarks (Apple M4 Pro 24 GB)

Measured end-to-end on the full **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`95.2B` total / `6.7B` active, `48.84 GiB` packed on NVMe, macOS default `17.76 GiB` Metal limit, zero `sysctl`, `1.70 s` cold load time, `0` missing/extra trunk keys):

### 1. v3 Runtime Upgrades & Reviewer-Hardened Throughput (Live 95.2B on Apple M4 Pro 24 GB)

| Regime / Metric (Live 95.2B on Apple M4 Pro 24 GB) | Measured Value | Peak Metal VRAM | Notes |
| :--- | :---: | :---: | :--- |
| **True `0%`-UBC Cold-NVMe (`F_NOCACHE=True`, Lookahead OFF → ON)** | **`6.10 → 6.61 tok/s`** (`+8.4%`) | `6.80 GiB` | `-26.4%` `io_wait` (`8,090 → 5,953 ms`), `77.1%` lookahead prec, bit-exact |
| **2-Tier UBC Controlled A/B (Lookahead OFF → ON, 6-run)** | **`6.31 → 7.21 tok/s`** (`+14.3%`) | `8.43 GiB` | `-46.2%` `io_wait` (`5,420 → 2,914 ms`), `79.2%` overlap, bit-exact |
| **Full GSM8K (`000–019`, Tekken `enable_thinking=False`)** | **`18 / 20 (90.0%)`** | `8.65–8.95 GiB` | Exact parity with Colab native `MXFP4` teacher (`18/20`); `7.20 tok/s` unthrottled (`5.90 tok/s` incl. desktop spike) |
| **Sharp Domain Shift (`Math → Python/Rust Code`)** | **`5.85 tok/s`** (`192` toks) | `8.85 GiB` | Zero cliff on domain shift (`L1_hit=55.5%`) |
| **`4k` Context + `--think` (`4,060` toks, `chunk=512 / 1024`)** | **`214.2 / 201.1 tok/s` pf** (`19.0–20.2 s`) / **`8.12 / 7.36 tok/s` dec** | **`8.07 / 10.22 GiB`** | Needle `73942` **PASS**, `L2_UBC=42–51%`, `la=78%`, `slots=16–18` |
| **`8k` Context + `--think` (`8,155` toks, single-pass `F_NOCACHE`)** | **`260.2 tok/s` pf** (`31.3 s`) / **`6.60 tok/s` dec** | `13.93 GiB` (v2) / `9.55 GiB` (v3*) | Needle `84109` **PASS**, `L1_evict=0` (*v3 measured under `11G` Blender load) |
| **`16k` Context + `--think` (`16,348` toks, `chunk=1024 / 512`)** | **`300.5 / 297.3 tok/s` pf** (`54.4–55.0 s`) / **`7.44 / 6.48 tok/s` dec** | **`9.80 / 8.56 GiB`** | Needle `95217` **PASS**, `L2_UBC=47.4%`, `la=78.3%`, `2.73×` faster decode vs v2 |

### 2. Apples-to-Apples Local Baseline: `mlx-paged-moe` v3 (Native `MXFP4`) vs. `llama.cpp` `mmap` (Unsloth `UD-IQ2_XXS`)

Measured on the same **24 GB Apple M4 Pro** (`llama.cpp` `master` Metal build with `nemochonk` support, identical 20 GSM8K problems `000–019` and `4k`/`8k` `--think` needles). Note: `llama.cpp` default `-fit on -ngl auto` thrashed at **`0.10 tok/s`** (`9.78 s/tok`) and `-fit on -fitt 8192` hit `2.76 tok/s` (`16.45 GiB` wired, `lvl=2`); we report `llama.cpp`'s strongest 24 GB mode (`--cpu-moe -ngl 99 -fit off -lm mmap`).

| Metric (Apple M4 Pro 24 GB) | `mlx-paged-moe` v3 (Native `MXFP4`) | `llama.cpp --cpu-moe` (Unsloth `UD-IQ2_XXS`) | Honest Takeaway |
| :--- | :---: | :---: | :--- |
| **Disk footprint** | `48.84 GiB` | **`24.92 GiB`** | **`llama.cpp` `UD-IQ2_XXS` wins (`~2×` smaller)** |
| **Expert precision / Teacher KL** | **Native `MXFP4` (`KL ≈ 0.00`)** | 2-bit double-quant (`KL = 0.2286`) | **`mlx-paged-moe` wins (zero expert loss)** |
| **Out-of-the-box 24 GB config** | **Auto-sized + live pressure governor** | Default `-fit on` thrashes (`0.10 tok/s`); needs `--cpu-moe` | **`mlx-paged-moe` wins** |
| **GSM8K (`000–019`) accuracy** | **`18 / 20` (`90.0%`)** (fails `012`, `016` = teacher) | `18 / 20` (`90.0%`) (fails `002` arithmetic, `012`) | Tie on score; `MXFP4` avoids `002` math error & loops |
| **GSM8K verbosity / total decode wall time** | **`3,077` toks / `521.2 s`** (2 caps) | `5,502` toks / `873.7 s` (5 caps at `384t`) | **`mlx-paged-moe` wins (`1.68×` faster wall-clock)** |
| **GSM8K cold-start decode (`items 0–5` / `0%` UBC)** | **`6.61 tok/s`** (`F_NOCACHE` floor) | `3.08 tok/s` (`1.77–5.51 tok/s`) | **`mlx-paged-moe` wins (`~2.1×` faster cold)** |
| **GSM8K warmed short-context decode (`items 6–19`)** | `7.20 tok/s` mean (`7.56–8.34` peak) | **`9.71 tok/s` mean (`9.02–13.86` peak)** | **`llama.cpp` `UD-IQ2_XXS` wins once 2-bit fits in UBC** |
| **`4k` `--think` prefill (`4,060–4,072` toks)** | **`214.2 tok/s` (`18.96 s`)** (`chunk=512`) | `17.74 tok/s` (`229.51 s` = `3.8 min`) | **`mlx-paged-moe` wins (`12.1×` faster)** |
| **`4k` `--think` post-prefill decode** | **`8.12 tok/s`** (`chunk=512`) / `7.36` (`1024`) | `6.39 tok/s` (`107t`) | **`mlx-paged-moe` wins (`+15–27%`)** |
| **`8k` `--think` prefill (`8,155–8,166` toks)** | **`260.2 tok/s` (`31.34 s`)** (`77.9 s` under 11G Blender) | `18.03 tok/s` (`452.84 s` = `7.5 min`) | **`mlx-paged-moe` wins (`14.4×` faster)** |
| **`8k` `--think` post-prefill decode** | `6.60 tok/s` (clean v2) | **`7.80 tok/s`** (`122t`) | **`llama.cpp` `UD-IQ2_XXS` slightly faster after 7.5 min pf** |
| **macOS compressor / wired (`4k`/`8k`)** | `3.3–5.3 GiB` comp / `8.1–10.2 GiB` peak Metal | `2.9–3.2 GiB` comp / `7.0–7.3 GiB` wired | Comparable under clean desktop; `IQ2` has lower wired RAM |

### 3. Controlled Prefetch & 2-Tier Memory Hierarchy Ablation (Live 95.2B on M4 Pro 24 GB)

| Configuration | Peak Metal VRAM | Prefill | Decode | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Naive full `RecWS` sizing (`136` slots, `F_NOCACHE`) | `16.66 GiB` | `8.0–13.3 s` | `0.96–1.21 tok/s` | Hits `12 GiB` macOS compressor / swap cliff |
| `slots=64`, `F_NOCACHE`, `prefetch=OFF` | `10.13 GiB` | `5.37 s` | `3.91 tok/s` | Sync NVMe stalls |
| `slots=64`, `F_NOCACHE`, `prefetch=ON` (`decoded`) | `10.13 GiB` | `3.75 s` | `6.24 tok/s` | **`1.60×` decode / `1.43×` prefill** vs `OFF` |
| `slots=45` (auto), 2-tier L1+L2 UBC, `prefetch=OFF` | `8.43 GiB` | `4.35 s` (`5.98 tok/s`) | `5.78 tok/s` | Bit-exact baseline |
| **`slots=45` (auto), 2-tier L1+L2 UBC, `prefetch=ON`** | **`8.43 GiB`** | **`2.51 s` (`10.35 tok/s`)** | **`5.8–8.8 tok/s`** | **`1.73×` prefill / `1.31×` cold decode**, bit-exact text |
| `slots=32` / `24`, 2-tier L1+L2 UBC, `prefetch=ON` | `7.29 / 6.60 GiB` | `2.33 / 2.35 s` | **`8.52 / 8.30 tok/s`** (warm) | Low enough Metal footprint for 16 GB MacBooks |

## Installation & Quickstart

Requires macOS on Apple Silicon (M1–M4) and Python `>= 3.11` (`mlx-vlm` is pinned in `pyproject.toml` to the verified commit supporting `mistral5`).

```bash
# 0. Install in a fresh virtualenv and verify the 14-test unit suite
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,bench]"
pytest

# 1. Stream-pack NemoChonk-Nano-95B directly from HuggingFace via HTTP Range (zero temp shards!)
mlx-paged-moe pack \
  --repo mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --out-dir ./models/nemochonk-nano-paged

# 2. Interactive multi-turn chat REPL (reuses GDP + DSA KV + SLRU cache across turns!)
mlx-paged-moe chat \
  --model-dir ./models/nemochonk-nano-paged \
  --temp 0.6 --top-p 0.95 --think

# 3. Local OpenAI-compatible streaming server (works with Open WebUI, Cursor, curl, Python openai SDK)
mlx-paged-moe serve \
  --model-dir ./models/nemochonk-nano-paged \
  --host 127.0.0.1 --port 8000 --temp 0.6 --top-p 0.95

# 4. Single-turn CLI generation / benchmark
mlx-paged-moe generate \
  --model-dir ./models/nemochonk-nano-paged \
  --prompt "Prove there are infinitely many primes."
```

## Reproducing the Benchmarks

All benchmark scripts resolve paths relative to the repository root (overridable via `--model-dir` / `--out-json`):

```bash
# v3 lookahead F_NOCACHE A/B + 4k/16k attn_chunk_size sweep + pressure governor
python scripts/bench_v3_lookahead_and_chunk.py

# Apples-to-apples 20 GSM8K + 4k/8k --think needles
python scripts/bench_v3_apples_to_apples.py

# Optional: compare any NemoChonk GGUF (e.g. UD-IQ2_XXS or ggml-org MXFP4) via llama.cpp master
python scripts/bench_llamacpp_gguf.py \
  --gguf /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --label ggml_mxfp4 \
  --out-json results/llamacpp_mxfp4.json
```

> **Roadmap note:** `ggml-org`'s `49.72 GiB` native-`MXFP4` GGUF baseline is pending a follow-up run (coexisting alongside the `48.84 GiB` packed slabs exceeded our 460 GB SSD headroom). PRs contributing `results/llamacpp_mxfp4.json` from 1 TB+ Apple Silicon Macs using `scripts/bench_llamacpp_gguf.py` are very welcome.

## License

MIT — see [LICENSE](LICENSE).
