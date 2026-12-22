# mlx-paged-moe

Dynamic-SLRU NVMe-paged **native-`MXFP4` MoE** inference engine for Apple Silicon **MLX**, built and verified end-to-end on **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`95.2B` total / `6.7B` active, 28 MoE layers × 512 native-`MXFP4` experts, top-10, 3-stream wide residuals, Gated DeltaProduct + DSA `topk=2048`) on a **24 GB Apple M4 Pro MacBook Pro** without re-quantizing routed experts.

![mlx-paged-moe M4 Pro 24 GB benchmark comparison](assets/benchmark_m4pro_24gb.png)

> **Pre-packed weights on Hugging Face:** Ready-to-run NemoChonk-Nano-95B native-`MXFP4` slabs + `q6`/`q8` trunk (`48.88 GiB`) are hosted at **[`scasella91/NemoChonk-Nano-95B-A7B-Preview-mlx-paged-mxfp4`](https://huggingface.co/scasella91/NemoChonk-Nano-95B-A7B-Preview-mlx-paged-mxfp4)** so you can skip repacking with a single `hf download`.
>
> **Precision scope:** Routed `MXFP4` experts (`44.625 GiB` across 28 slabs by layout math: `28 × 512 × 3,342,336 B`) are preserved **byte-for-byte without double-quantization**. By default, `pack` quantizes the dense attention/shared trunk to MLX affine `q6` and embeddings/`lm_head` to `q8` (`4.22 GiB` on local pack, keeping routers and scalar gates in native BF16); pass `--trunk-bits 0 --embed-bits 0 --lm-head-bits 0` for an all-BF16 trunk.
>
> **Hardware scope:** All live 95.2B measurements below were collected on a **24 GB Apple M4 Pro** (`17.76 GiB` default Metal `recommendedMaxWorkingSetSize`). Auto-sizing projects `45 / 135 / 476 / 512` slots/layer on `24 / 32 / 64 / 128 GiB` Macs (unverified on hardware beyond 24 GB M4 Pro); 16 GB Macs require an explicit `--slots` override (e.g., `--slots 8`) because the default `min_slots=16` exceeds the 16 GB auto-sized budget.

## Architecture

1. **2-Tier Apple Silicon Unified-Memory MoE Paging (`slab.py` + `cache.py`):**
   - **L1 Wired Metal SLRU + Live macOS Pressure Governor (`cache.py`):** Stores each cached expert as its own 4-tensor native-`MXFP4` MLX tuple (`O(1)` eviction), automatically sized to leave clean unwired RAM for macOS and the L2 Unified Buffer Cache (`45` slots/layer on 24 GB M4 Pro → `3.922 GiB` max L1 cache + `4.221 GiB` trunk active Metal in `results/live_m4pro_nemochonk.json`). A live `MemoryPressureGovernor` polls Mach `host_statistics64` + `kern.memorystatus_vm_pressure_level` to throttle SLRU capacity (`45 → 16–28` slots) under memory-compressor pressure and smoothly recover while preserving the configured protected/probation split.
   - **L2 Clean Unwired macOS Page Cache (UBC) + L3 16 KiB-Aligned NVMe Slabs (`slab.py`):** Packs each expert's `(fc1.weight, fc1.scales, fc2.weight, fc2.scales)` into a canonical 16 KiB-aligned record (`3,342,336` bytes = `204` exact Apple Silicon pages, zero padding on NemoChonk-Nano) with `F_RDAHEAD=0`. Decode runs a 2-page `mincore()` probe: UBC-resident experts read directly from `mmap(MADV_RANDOM)` into leaf MLX arrays, while cold misses use `libc.pread` into a reusable per-worker scratch buffer.
   - **Single-Pass Layer-Streaming Prefill with `F_NOCACHE` Isolation (`paged_experts.py`):** Long prompts (`4k–16k`) stream each layer's `1.59375 GiB` expert slab **once** in canonical ascending expert-ID order through a dedicated `F_NOCACHE=1` `prefill_fd` (`admit=False` for `n_tok >= 128` so long prefills never evict or pollute L1/L2, and deterministic ascending accumulation ensures cache residency never alters logits or greedy predictions). Resident GDP/DSA attention and `shared_experts` run in `attn_chunk_size` sub-chunks (`1024` default, `logits_to_keep=1`), with pre-prefill governor throttling and per-layer `mx.clear_cache()`.
2. **Shortcut-MoE Same-Layer + Cross-Layer Lookahead Prefetch (`paged_experts.py`):**
   - **Same-layer:** Exploits Mistral 5's `shortcut_moe_pos1` (pre-attention routing) to fetch and wrap cold experts on 4 I/O workers while GDP/DSA attention and `shared_experts` run on GPU (`0.00 ms` recorded `wrap_ms`).
   - **Cross-layer lookahead (default ON, `--no-lookahead` opt-out):** Exploits Mistral 5's `max_forget=0.1` wide residuals to run layer `i+1`'s router speculatively on layer `i`'s `y + shared_out` stream before layer `i`'s routed MoE QMM, discarding unmatched futures without L1 admission.
3. **Verified HTTP-Range Streaming Repacker (`repack.py`):** Pins an immutable Hugging Face commit revision, validates `Content-Range`, exact payload lengths, tensor offset bounds, and `ETag` continuity whenever the server supplies one, omits vision and MTP tensors from the fetch plan (batch coalescing up to `max_gap_bytes` may read small intervening gaps), writes experts directly to `layer_{bid:02d}.slab` via `pwrite_all()`, enforces 100% expert-field/shape/dtype and trunk-key/shape/dtype coverage before syncing and atomically publishing `manifest.json`, and checksums source identity + on-disk slab spans + per-shard pending cross-shard snapshots on resume. Local NemoChonk-Nano pack totals **`48.84 GiB`** of weights (`48.88 GiB` incl. metadata; estimated **`~53.1 GiB`** peak disk during final trunk merge, avoiding raw source shards on disk).

## Verified Live 95.2B Benchmarks (Apple M4 Pro 24 GB)

Every throughput, timing, and memory figure below traces directly to checked-in JSON artifacts in `results/`. Observed load times on this M4 Pro were `1.70 s` (`results/live_m4pro_nemochonk.json`, `4.221 GiB` active trunk Metal, `1,460` verified trunk keys) and `2.34 s` (`results/mlx_paged_moe_v3_apples_to_apples.json`).

### 1. `mlx-paged-moe` Measurements (Clean Desktop vs. Concurrent Desktop Load)

| Regime / Experiment | Prefill | Decode | Peak Metal | Artifact & Conditions |
| :--- | :---: | :---: | :---: | :--- |
| **Same-layer prefetch OFF → ON (`slots=45`, `48t`)** | `4.35 s` → `2.51 s` (`5.98 → 10.35 tok/s`) | `5.78 → 7.56 tok/s` (`8.24` warm T2) | `8.43 GiB` | `results/live_m4pro_nemochonk.json` (sequential OFF→ON on UBC) |
| **Warmed-L1, `F_NOCACHE`-requested Lookahead OFF → ON (`64t`)** | `3.42 s` → `3.00 s` | **`6.10 → 6.61 tok/s`** (`+8.2%` by duration)* | `6.80 GiB` | `results/bench_v3_lookahead_and_chunk.json` (`448` L1 experts = `16/layer`; `10.485 s → 9.687 s`; `io_wait` `8,090 → 5,953 ms` `-26.4%`; `5,568/7,225` = `77.1%` lookahead prec; identical decoded text) |
| **Single Python generation after GSM8K (`192t`)** | `3.64 s` (`12.37 tok/s`) | `5.85 tok/s` | `8.85 GiB` | `results/stress_test_95b.json` (`L1_hit=55.5%`) |
| **v3 `4k` `--think` (`4,060t`, `chunk=512 / 1024 / 2048`)** | **`214.2 / 201.1 / 202.1 tok/s`** (`18.96 / 20.19 / 20.09 s`) | **`8.12 / 7.36 / 7.61 tok/s`** (`128t`) | **`8.07 / 10.22 / 12.13 GiB`** (prefill peak) | `results/bench_v3_lookahead_and_chunk.json` (`L2=50.8 / 42.2 / 44.9%`, `la=77.1–78.0%`, `slots=16 / 18 / 28`, post-decode `comp=5.33 / 4.50 / 3.33 GiB`) |
| **v2 `8k` `--think` (`8,155t`, `chunk=2048`)** | **`260.2 tok/s`** (`31.34 s`) | `6.60 tok/s` (`128t`) | `13.93 GiB` | `results/bench_v2_optimizations.json` (`prefill_l1_evictions=0`, `L1_hit=62.3%`, `comp=3.49 GiB`; run prior to cross-layer lookahead) |
| **v3 `16k` `--think` (`16,348t`, `chunk=1024 / 512`)** | **`300.5 / 297.3 tok/s`** (`54.40 / 54.99 s`) | **`7.44 / 6.48 tok/s`** (`96t`) | **`9.80 / 8.56 GiB`** (prefill peak) | `results/bench_v3_lookahead_and_chunk.json` (`L2=47.4 / 38.3%`, `la=78.3 / 78.1%`, `slots=16`, post-decode `comp=5.16 / 5.94 GiB`; vs v2 `16k`: `238.9` pf / `2.73` dec / `14.43 GiB`) |
| **v3 `4k` / `8k` under heavy desktop load (`4,060` / `8,154t`)** | `161.4 / 104.7 tok/s` (`25.15 / 77.86 s`) | `3.32 / 1.64 tok/s` (`160t / 141t`) | **`7.77 / 9.55 GiB`** | `results/mlx_paged_moe_v3_apples_to_apples.json` (run concurrently with `11 GiB` Blender + `2.3 GiB` SimMetalHost; `prefill_l1_evictions=0`, `slots=18/22`) |

*\*Timing note: saved v1–v3 JSON benchmarks computed `decode_tok_s = gen_tokens / decode_s` (e.g., `64 / 10.485 = 6.10` and `64 / 9.687 = 6.61`, corresponding to `6.01 → 6.50` timed decode forwards/s across 63 forwards). As of v0.1.0, `session.py` and `cli.py` track actual timed decode forwards `decode_steps` (`N - 1` when hitting `max_tokens`, or `N` when stopping on EOS after `N` generated tokens), `ttft_s`, and `decode_steps / decode_s`.*

### 2. Local Baseline Comparison: `mlx-paged-moe` (Native `MXFP4` Experts) vs. `llama.cpp` `mmap` (Unsloth `UD-IQ2_XXS`)

Compared on the same **24 GB Apple M4 Pro** against a `llama.cpp` `master` Metal build running Unsloth's `24.92 GiB` `UD-IQ2_XXS` GGUF (`results/llamacpp_ud_iq2_xxs.json` vs. `results/mlx_paged_moe_v3_apples_to_apples.json`, `results/bench_v3_lookahead_and_chunk.json`, and `results/bench_v2_optimizations.json`). In the 2-mode probe in `results/llamacpp_ud_iq2_xxs.json`, `--cpu-moe -ngl 99 -fit off -lm mmap` (`3.00 tok/s`, `11.03 GiB` wired, `lvl=1`) outperformed `-fit on -ngl auto -fitt 8192 -lm mmap` (`2.76 tok/s`, `16.45 GiB` wired, `lvl=2`) and was selected for the full suite.

| Metric (Apple M4 Pro 24 GB) | `mlx-paged-moe` (Native `MXFP4` experts) | `llama.cpp --cpu-moe` (Unsloth `UD-IQ2_XXS`) | Honest Takeaway |
| :--- | :---: | :---: | :--- |
| **Disk footprint** | `48.84 GiB` weights (`48.88 GiB` w/ metadata; `~53.1 GiB` est. peak pack)* | **`24.92 GiB`** (`results/llamacpp_ud_iq2_xxs.json`) | **`llama.cpp` `UD-IQ2_XXS` is `~2×` smaller on SSD** |
| **Routed expert precision** | **Native `MXFP4` (byte-exact)** | 2-bit double-quantized (`UD-IQ2_XXS`) | **`mlx-paged-moe` preserves native routed experts** |
| **GSM8K (`000–019`) recorded pass flags**† | `18 / 20` (fails `012`, `016`; `2` hit `384t` cap) | `18 / 20` (fails `002` `50000` vs `70000`, `012`; `5` hit `384t` cap) | Equal raw pass flags; `UD-IQ2_XXS` hits `384t` cap `2.5×` more often |
| **GSM8K tokens / total decode duration** | **`3,077` toks / `521.2 s`** (`5.90` gen tok/s)‡ | `5,502` toks / `870.3 s` (`6.32` gen tok/s / `6.30` fwd/s) | **`mlx-paged-moe` spends `1.67×` less decode time (`1.79×` fewer tokens)**§ |
| **GSM8K `items 000–005` (chronological early)** | **`5.00` gen tok/s** (`4.27–7.19`)‡ | `3.09` gen tok/s / `3.08` fwd/s (`1.77–8.02`) | **`mlx-paged-moe` `~1.62×` faster across first 6 items** |
| **GSM8K `items 006–019` (chronological later)** | `6.16` gen tok/s (`7.20` on `012–019`, `3.39–8.34`)‡ | **`9.74` gen tok/s / `9.71` fwd/s** (`5.87–13.86`) | **`llama.cpp` `UD-IQ2_XXS` faster on later GSM8K items** |
| **`4k` `--think` prefill (`4,060` vs `4,072t`)** | **`214.2 tok/s` (`18.96 s`)** (`chunk=512`, clean v3)<br>`161.4 tok/s` (`25.15 s`) (matched v3 w/ desktop load) | `17.74 tok/s` (`229.51 s` = `3.8 min`) | **`mlx-paged-moe` `12.1×` faster clean (`9.1×` contended)** |
| **`4k` `--think` post-prefill decode** | **`8.12 tok/s`** (`chunk=512`, clean v3)<br>`3.32 tok/s` (matched v3 w/ desktop load) | `6.39 tok/s` (`107t`) | **`mlx-paged-moe` faster clean; desktop contention slows decode** |
| **`8k` `--think` prefill (`8,155`/`8,154` vs `8,166t`)** | **`260.2 tok/s` (`31.34 s`)** (clean v2 `chunk=2048`)<br>`104.7 tok/s` (`77.86 s`) (matched v3 w/ desktop load) | `18.03 tok/s` (`452.84 s` = `7.5 min`) | **`mlx-paged-moe` `14.4×` faster clean v2 (`5.8×` v3 contended)** |
| **`8k` `--think` post-prefill decode** | `6.60 tok/s` (clean v2)<br>`1.64 tok/s` (matched v3 w/ desktop load) | **`7.80 tok/s`** (`122t`) | **`llama.cpp` `UD-IQ2_XXS` faster decode after `7.5 min` prefill** |
| **System-wide macOS memory (`4k` post-decode)** | `comp=5.33 / 4.50 / 3.33 GiB`, `wired=8.87 / 9.83 / 10.19 GiB` (`chunk=512/1024/2048`, prefill Metal peaks `8.07 / 10.22 / 12.13 GiB`) | `comp=2.92 GiB`, `wired=7.27 GiB` (`8k`: `comp=3.22 GiB`, `wired=7.03 GiB`) | **`llama.cpp --cpu-moe` uses less system-wide wired & compressor RAM** |

*\*Disk provenance: `48.84 GiB` weights / `48.88 GiB` total directory size / `~53.1 GiB` estimated peak pack disk are layout and local-pack measurements rather than a checked-in pack telemetry JSON.*
*†Scoring & tokenization caveat: both recorded GSM8K/needle runs used the earlier v1 scorer (combining reasoning+content without checking `finish_reason`, so 3 capped `UD-IQ2_XXS` items passed without retained answer text) and slightly different prompt templates (`91` vs `101` tokens on `gsm8k_000`). The scripts in `scripts/` now score final `content` separately and persist `finish_reason` + raw outputs.*
*‡During `mlx-paged-moe` v3 GSM8K (`results/mlx_paged_moe_v3_apples_to_apples.json`), items `001–010` spanned `3.64–8.53 GiB` compressor and macOS pressure `lvl=1–4` (`slots=16–18`), recovering to `slots=37` on `012` and `45` on `013–019` (`7.20` aggregate tok/s on `012–019`, peaking at `8.34 tok/s`).*
*§`521.2 s` vs `870.3 s` compares decode durations alone (`llama.cpp` prompt eval added `276.0 s`; the saved MLX GSM8K artifact logged decode durations only, not end-to-end wall time).*

## Installation & Quickstart

Requires macOS on Apple Silicon and Python `>= 3.11`. Install with **`uv`** (recommended — bundled `pip 25.x` currently rejects a non-PEP-440 transitive version spec in `mlx-audio`, whereas `uv` resolves all 82 packages cleanly and passes `uv pip check` + all tests):

```bash
# 0. Install cleanly with uv and run the unit + integrity test suite
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev,bench]"
uv pip check
pytest

# 1A. Fastest: download pre-packed NemoChonk-Nano-95B weights from Hugging Face (48.88 GiB, no repack step)
HF_XET_HIGH_PERFORMANCE=1 hf download \
  scasella91/NemoChonk-Nano-95B-A7B-Preview-mlx-paged-mxfp4 \
  --local-dir ./models/nemochonk-nano-paged

# 1B. Or stream-pack directly from Mistral's official repo via verified HTTP Range (~53.1 GiB est. peak / 48.84 GiB weights)
mlx-paged-moe pack \
  --repo mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --out-dir ./models/nemochonk-nano-paged

# 2. Interactive multi-turn chat REPL (reuses GDP + DSA KV + SLRU cache across turns)
mlx-paged-moe chat \
  --model-dir ./models/nemochonk-nano-paged \
  --temp 0.6 --top-p 0.95 --think

# 3. Localhost OpenAI-compatible streaming server (binds 127.0.0.1; CORS opt-in via --cors-origin)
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
# Warmed-L1 F_NOCACHE lookahead A/B + 4k/16k attn_chunk_size sweep + pressure governor
python scripts/bench_v3_lookahead_and_chunk.py

# Apples-to-apples 20 GSM8K + 4k/8k --think needles (final-content scoring + finish_reason)
python scripts/bench_v3_apples_to_apples.py

# Compare any local NemoChonk GGUF (e.g. UD-IQ2_XXS or ggml-org MXFP4) via llama.cpp master
python scripts/bench_llamacpp_gguf.py \
  --gguf ./NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --label ggml_mxfp4 \
  --out-json results/llamacpp_mxfp4.json
```

> **Roadmap note:** `ggml-org`'s `~49.72 GiB` native-`MXFP4` GGUF baseline is pending a follow-up run (coexisting alongside our local packed model exceeded free space on our 460 GB SSD). PRs contributing `results/llamacpp_mxfp4.json` from 1 TB+ Apple Silicon Macs using `scripts/bench_llamacpp_gguf.py` are welcome.

## License & Third-Party Notices

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
