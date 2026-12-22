# mlx-paged-moe

Dynamic-SLRU NVMe-paged **native-`MXFP4` MoE** inference engine for Apple Silicon **MLX**, built and verified end-to-end on **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`95.2B` total / `6.7B` active, 28 MoE layers × 512 native-`MXFP4` experts, top-10, 3-stream wide residuals, Gated DeltaProduct + DSA `topk=2048`) on a **24 GB Apple M4 Pro MacBook Pro** without re-quantizing routed experts.

> **Precision scope:** Routed `MXFP4` experts (`44.625 GiB` across 28 slabs) are preserved **byte-for-byte without double-quantization**. By default, `pack` quantizes the dense attention/shared trunk to MLX affine `q6` and embeddings/`lm_head` to `q8` (`4.22 GiB`, keeping routers and scalar gates in native BF16); pass `--trunk-bits 0 --embed-bits 0 --lm-head-bits 0` for an all-BF16 trunk.
>
> **Hardware scope:** All live 95.2B measurements below were collected on a **24 GB Apple M4 Pro** (macOS default `17.76 GiB` Metal working-set limit, zero `sysctl` tweaks). Auto-sizing projects smaller/larger slot counts for 16 GB, 32 GB, 64 GB, and 128 GB Macs, which are currently unverified on hardware.

## Architecture

1. **2-Tier Apple Silicon Unified-Memory MoE Paging (`slab.py` + `cache.py`):**
   - **L1 Wired Metal SLRU + Live macOS Pressure Governor (`cache.py`):** Stores each cached expert as its own 4-tensor native-`MXFP4` MLX tuple (`O(1)` eviction), automatically sized to leave clean unwired RAM for macOS and the L2 Unified Buffer Cache (`45` slots/layer on 24 GB M4 Pro → `3.92 GiB` max L1 cache + `4.22 GiB` dense trunk). A live `MemoryPressureGovernor` polls Mach `host_statistics64` + `kern.memorystatus_vm_pressure_level` to throttle SLRU capacity (`45 → 16–28` slots) under memory-compressor pressure and smoothly recover while preserving the configured protected/probation ratio.
   - **L2 Clean Unwired macOS Page Cache (UBC) + L3 16 KiB-Aligned NVMe Slabs (`slab.py`):** Packs each expert's `(fc1.weight, fc1.scales, fc2.weight, fc2.scales)` into a single canonical 16 KiB-aligned record (`3,342,336` bytes = `204` exact Apple Silicon pages, zero padding on NemoChonk-Nano) with `F_RDAHEAD=0`. Decode uses a fast 2-page `mincore()` probe: UBC-resident experts read directly from `mmap(MADV_RANDOM)` into leaf MLX arrays, while cold misses use `libc.pread` into a reusable per-worker scratch buffer.
   - **Single-Pass Layer-Streaming Prefill with `F_NOCACHE` Isolation (`paged_experts.py`):** Long prompts (`4k–16k`) stream each layer's `1.59375 GiB` expert slab **once** in canonical ascending expert-ID order through a dedicated `F_NOCACHE=1` `prefill_fd` (`admit=False` for `n_tok >= 128` so long prefills never evict or pollute L1/L2, and deterministic ascending accumulation ensures cache residency never alters logits or greedy predictions). Resident GDP/DSA attention and `shared_experts` run in `attn_chunk_size` sub-chunks (`1024` default, `logits_to_keep=1`), with pre-prefill governor throttling and per-layer `mx.clear_cache()`.
2. **Shortcut-MoE Same-Layer + Cross-Layer Lookahead Prefetch (`paged_experts.py`):**
   - **Same-layer:** Exploits Mistral 5's `shortcut_moe_pos1` (pre-attention routing) to fetch and wrap cold experts on 4 I/O workers while GDP/DSA attention and `shared_experts` run on GPU (`0.00 ms` main-thread wrap overhead).
   - **Cross-layer lookahead (default ON, `--no-lookahead` opt-out):** Exploits Mistral 5's `max_forget=0.1` wide residuals to run layer `i+1`'s router speculatively on layer `i`'s `y + shared_out` stream before layer `i`'s routed MoE QMM, discarding unmatched futures without L1 admission so outputs remain bit-exact.
3. **Verified HTTP-Range Streaming Repacker (`repack.py`):** Pins an immutable Hugging Face commit revision, validates `Content-Range`, `ETag`, and exact payload sizes on every chunk, skips vision/MTP byte ranges (`~4.86 GiB` never downloaded), writes experts directly to `layer_{bid:02d}.slab` via `pwrite_all()`, verifies 100% expert-field and trunk-key coverage before atomically publishing `manifest.json`, and checksums on-disk slab spans on resume. Avoids storing raw ~54 GiB source shards on disk (final packed size **`48.84 GiB`**; peak disk during final trunk merge is **`~53.1 GiB`** plus metadata/filesystem overhead).

## Verified Live 95.2B Benchmarks (Apple M4 Pro 24 GB)

Every figure below traces directly to checked-in JSON artifacts in `results/`. All runs used `mistralai/NemoChonk-Nano-95B-A7B-Preview` packed to `48.84 GiB` (`1.70 s` cold load, `4.22 GiB` trunk active Metal, `1,460` verified trunk keys; see `results/live_m4pro_nemochonk.json`).

### 1. `mlx-paged-moe` Measurements (Clean Desktop vs. Concurrent Desktop Load)

| Regime / Experiment | Prefill | Decode | Peak Metal | Artifact & Conditions |
| :--- | :---: | :---: | :---: | :--- |
| **Same-layer prefetch OFF → ON (`slots=45`, `48t`)** | `4.35 s` → `2.51 s` (`5.98 → 10.35 tok/s`) | `5.78 → 7.56 tok/s` (`8.24` warm T2) | `8.43 GiB` | `results/live_m4pro_nemochonk.json` (sequential OFF→ON on UBC) |
| **Warmed-L1, `F_NOCACHE`-requested Lookahead OFF → ON (`64t`)** | `3.42 s` → `3.00 s` | **`6.10 → 6.61 tok/s`** (`+8.4%`)* | `6.80 GiB` | `results/bench_v3_lookahead_and_chunk.json` (`448` L1 experts = `16/layer`; `io_wait` `8,090 → 5,953 ms` `-26.4%`; `5,568/7,225` = `77.1%` lookahead prec; identical output) |
| **Single Python generation after GSM8K (`192t`)** | `3.64 s` (`12.37 tok/s`) | `5.85 tok/s` | `8.85 GiB` | `results/stress_test_95b.json` (`L1_hit=55.5%`) |
| **v3 `4k` `--think` (`4,060t`, `chunk=512 / 1024 / 2048`)** | **`214.2 / 201.1 / 202.1 tok/s`** (`18.96–20.19 s`) | **`8.12 / 7.36 / 7.61 tok/s`** (`128t`) | **`8.07 / 10.22 / 12.13 GiB`** | `results/bench_v3_lookahead_and_chunk.json` (`L2=42–51%`, `la=78%`, `slots=16–28`, `comp=3.33–5.33G`) |
| **v2 `8k` `--think` (`8,155t`, `chunk=2048`, lookahead OFF)** | **`260.2 tok/s`** (`31.34 s`) | `6.60 tok/s` (`128t`) | `13.93 GiB` | `results/bench_v2_optimizations.json` (`L1_evict=0`, `L1_hit=62.3%`, `comp=3.49G`) |
| **v3 `16k` `--think` (`16,348t`, `chunk=1024 / 512`)** | **`300.5 / 297.3 tok/s`** (`54.40–54.99 s`) | **`7.44 / 6.48 tok/s`** (`96t`) | **`9.80 / 8.56 GiB`** | `results/bench_v3_lookahead_and_chunk.json` (`L2=38–47%`, `la=78%`, `slots=16`, `comp=5.16–5.94G`; vs v2 `16k`: `238.9 tok/s` pf / `2.73 tok/s` dec / `14.43 GiB` peak) |
| **v3 `4k` / `8k` cold-start under heavy desktop load** | `161.4 / 104.7 tok/s` (`25.15 / 77.86 s`) | `3.32 / 1.64 tok/s` (`160t / 141t`) | **`7.77 / 9.55 GiB`** | `results/mlx_paged_moe_v3_apples_to_apples.json` (run concurrently with `11 GiB` Blender + `2.3 GiB` iOS Simulator on same 24 GB Mac; `slots=18/22`) |

*\*Timing note: saved v1–v3 JSON benchmarks computed `decode_tok_s = gen_tokens / decode_s` (counting the first prefill-produced token across `N - 1` decode forwards, so the `64`-token lookahead run corresponds to `~6.01 → 6.50` timed forwards/s). As of v0.1.0, `session.py` and `cli.py` report `decode_steps = gen_tokens - 1`, `ttft_s`, and `decode_steps / decode_s` explicitly.*

### 2. Local Baseline Comparison: `mlx-paged-moe` v3 (Native `MXFP4`) vs. `llama.cpp` `mmap` (Unsloth `UD-IQ2_XXS`)

Compared on the same **24 GB Apple M4 Pro** against `llama.cpp` `master` (Metal build with `nemochonk` support) running Unsloth's `24.92 GiB` `UD-IQ2_XXS` GGUF (`results/llamacpp_ud_iq2_xxs.json` vs. `results/mlx_paged_moe_v3_apples_to_apples.json`, `results/bench_v3_lookahead_and_chunk.json`, and `results/bench_v2_optimizations.json`). In the 2-mode probe in `results/llamacpp_ud_iq2_xxs.json`, `--cpu-moe -ngl 99 -fit off -lm mmap` (`3.00 tok/s`, `11.03 GiB` wired, `lvl=1`) outperformed `-fit on -ngl auto -fitt 8192 -lm mmap` (`2.76 tok/s`, `16.45 GiB` wired, `lvl=2`) and was selected for the full suite.

| Metric (Apple M4 Pro 24 GB) | `mlx-paged-moe` (Native `MXFP4` experts) | `llama.cpp --cpu-moe` (Unsloth `UD-IQ2_XXS`) | Honest Takeaway |
| :--- | :---: | :---: | :--- |
| **Disk footprint** | `48.84 GiB` (`~53.1 GiB` peak pack) | **`24.92 GiB`** | **`llama.cpp` `UD-IQ2_XXS` wins (`~2×` smaller)** |
| **Routed expert precision** | **Native `MXFP4` (byte-exact)** | 2-bit double-quantized (`UD-IQ2_XXS`) | **`mlx-paged-moe` avoids 2-bit expert loss** |
| **GSM8K (`000–019`) recorded pass flags*** | `18 / 20` (fails `012`, `016`; `2` hit `384t` cap) | `18 / 20` (fails `002` math, `012`; `5` hit `384t` cap) | Equal raw pass flags; `UD-IQ2_XXS` hits `384t` cap `2.5×` more often |
| **GSM8K total tokens / decode duration** | **`3,077` toks / `521.2 s`** (`5.90 tok/s` overall)** | `5,502` toks / `870.3 s` (`6.32 tok/s` overall) | **`mlx-paged-moe` finishes `1.67×` faster (`1.79×` fewer tokens)** |
| **GSM8K `items 000–005` (cold start)** | **`5.00 tok/s`** (`4.27–7.19 tok/s`)** | `3.09 tok/s` (`1.77–8.02 tok/s`) | **`mlx-paged-moe` `~1.62×` faster cold** |
| **GSM8K `items 006–019` (warmed domain)** | `6.16 tok/s` (`7.20 tok/s` on `012–019`, `3.39–8.34`)** | **`9.74 tok/s`** (`5.87–13.86 tok/s`) | **`llama.cpp` `UD-IQ2_XXS` wins once 2-bit weights warm into UBC** |
| **`4k` `--think` prefill (`4,060` vs `4,072t`)** | **`214.2 tok/s` (`18.96 s`)** (`chunk=512`, clean v3)<br>`161.4 tok/s` (`25.15 s`) (matched v3 w/ 11G Blender) | `17.74 tok/s` (`229.51 s` = `3.8 min`) | **`mlx-paged-moe` `12.1×` faster clean (`9.1×` w/ Blender)** |
| **`4k` `--think` post-prefill decode** | **`8.12 tok/s`** (`chunk=512`, clean v3)<br>`3.32 tok/s` (matched v3 w/ 11G Blender) | `6.39 tok/s` (`107t`) | **`mlx-paged-moe` faster clean; Blender contention slows decode** |
| **`8k` `--think` prefill (`8,155`/`8,154` vs `8,166t`)** | **`260.2 tok/s` (`31.34 s`)** (clean v2 `chunk=2048`)<br>`104.7 tok/s` (`77.86 s`) (matched v3 w/ 11G Blender) | `18.03 tok/s` (`452.84 s` = `7.5 min`) | **`mlx-paged-moe` `14.4×` faster clean v2 (`5.8×` v3 w/ Blender)** |
| **`8k` `--think` post-prefill decode** | `6.60 tok/s` (clean v2)<br>`1.64 tok/s` (matched v3 w/ 11G Blender) | **`7.80 tok/s`** (`122t`) | **`llama.cpp` `UD-IQ2_XXS` faster decode after `7.5 min` prefill** |
| **macOS compressor / wired (`4k`/`8k`)** | `3.33–5.33 GiB` comp / `8.07–10.22 GiB` peak Metal (`4k` clean) | `2.92–3.22 GiB` comp / `7.03–7.27 GiB` wired | Comparable under clean desktop; `IQ2` uses less wired RAM |

*\*Methodological notes:*
1. *Both saved GSM8K and needle artifacts were scored with the earlier v1 scorer (combining reasoning + content without checking `finish_reason`, so 3 capped `UD-IQ2_XXS` GSM8K items were credited without stored answer text). Tokenization templates also differ slightly (`91` vs `101` prompt tokens on `gsm8k_000`). The benchmark scripts in `scripts/` now score final `content` separately and persist `finish_reason` + raw outputs for all future runs.*
2. *During the `mlx-paged-moe` v3 GSM8K run (`results/mlx_paged_moe_v3_apples_to_apples.json`), items `001–010` experienced an external desktop memory-pressure spike (`5.0–8.5 GiB` compressor, `lvl=2–4`) where the governor throttled `slots` `45 → 16`, then recovered to `slots=45` (`7.20 tok/s` mean on `012–019`, peaking at `8.34 tok/s`).*

## Installation & Quickstart

Requires macOS on Apple Silicon and Python `>= 3.11`. Install with **`uv`** (recommended — bundled `pip 25.x` currently rejects a non-PEP-440 transitive version spec in `mlx-audio`, whereas `uv` resolves cleanly and passes `uv pip check` + all 25 unit tests):

```bash
# 0. Install cleanly with uv and run the 25-test suite
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev,bench]"
uv pip check
pytest

# 1. Stream-pack NemoChonk-Nano-95B from Hugging Face via verified HTTP Range (~53.1 GiB peak / 48.84 GiB final)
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

# Compare any NemoChonk GGUF (e.g. UD-IQ2_XXS or ggml-org MXFP4) via llama.cpp master
python scripts/bench_llamacpp_gguf.py \
  --gguf /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --label ggml_mxfp4 \
  --out-json results/llamacpp_mxfp4.json
```

> **Roadmap note:** `ggml-org`'s `~49.72 GiB` native-`MXFP4` GGUF baseline is pending a follow-up run (coexisting alongside the `48.84 GiB` packed slabs exceeded our 460 GB SSD headroom). PRs contributing `results/llamacpp_mxfp4.json` from 1 TB+ Apple Silicon Macs using `scripts/bench_llamacpp_gguf.py` are welcome.

## License & Third-Party Notices

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
