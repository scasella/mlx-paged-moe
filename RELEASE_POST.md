# Running a 95B Native-MXFP4 MoE on a 24 GB MacBook Pro — Without Re-Quantizing the Experts

Today we are open-sourcing **`mlx-paged-moe`**, a zero-loss, dynamic-SLRU NVMe-paged inference engine for native-`MXFP4` Mixture-of-Experts models on Apple Silicon MLX, built and verified end-to-end on **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`95.2B` total / `6.7B` active, 28 MoE layers × 512 routed experts, top-10, 3-stream wide residuals, Gated DeltaProduct + DSA `topk=2048`).

## Why We Stopped Trying to Crush 95B Into 1.5–2.0 Bits

Our first hypothesis was aggressive re-quantization to fit NemoChonk-Nano inside 24 GB unified memory. We ran a 4-arm falsification on held-out WikiText-2 + Python KL (`16×512`) and `openai/gsm8k` against the native `MXFP4` teacher (`18/20`):

| Arm | MoE Bits | Teacher KL | Top-1 Agree | Mini-GSM8K (0–9) |
| :--- | :---: | :---: | :---: | :---: |
| **Native `MXFP4` (`mlx-paged-moe`)** | `4.25` | **`~0.00`** | **`~100%`** | **`10/10` (`18/20` full)** |
| Unsloth `UD-IQ2_XXS` (reference) | `~2.2` | `0.2286` | `81.84%` | — (`18/20` full, `1.79×` tokens) |
| `GT-VQ4D vq8/vq8` | `2.07` | `0.2388` | `81.12%` | `9/10` |
| `EXL3 1.50 bpw` (256-state) | `1.50` | `0.4033` | `75.70%` | `7/10` |
| `GT-VQ4D vq6/vq6` | `1.57` | `0.5207` | `73.01%` | `6/10` |
| `GT-VQ4D vq5/vq6` | `1.44` | `0.7740` | `67.44%` | `3/10` |

Every sub-2-bit double-quantization arm hit a cliff (`KL >= 0.23`), because re-quantizing already-`MXFP4` experts destroys the narrow tail of top-10 routing. Meanwhile, replaying real NemoChonk routing traces showed that static "Hot-K" offloading collapses on domain shift (`Hot-256` dropped from `84.0%` on WikiText/Python to `45.0%` on GSM8K), whereas just **32 dynamic LRU slots/layer** held **`83.9–89.2%`** across domains.

Instead of throwing away precision, **`mlx-paged-moe`** leaves every routed expert in **bit-exact native `MXFP4`** (`48.84 GiB` packed on NVMe — streamed directly via HTTP Range requests with zero temporary shards) and treats Apple Silicon unified memory as a **3-tier cache hierarchy**:

1. **L1 Wired Metal SLRU + Live macOS Pressure Governor (`cache.py`):** Per-expert 4-tensor MLX tuples give `O(1)` zero-copy eviction (replacing MLX's `16.2 ms` full-tensor slice copy). Auto-sizing keeps peak Metal around `8–10 GiB` on a 24 GB Mac (leaving clean unwired RAM for macOS + L2 UBC), while a `0.8 µs` Mach `host_statistics64` governor trims SLRU slots (`45 → 16–28`) during desktop contention and recovers cleanly afterward.
2. **L2 Clean Unwired macOS UBC + L3 16 KiB-Aligned NVMe Slabs (`slab.py`):** Each expert packs into `3,342,336` bytes (`204` exact 16 KiB Apple Silicon pages, zero padding) with `F_RDAHEAD=0`. Decode runs a fast 2-page `mincore()` probe: L2 UBC hits load via `mmap(MADV_RANDOM) -> mx.array` (`0.083 ms`, zero `pread` syscall), while cold L3 NVMe misses use preallocated single-DMA `libc.pread`.
3. **Same-Layer + Cross-Layer Lookahead Prefetch (`paged_experts.py`):**
   - Mistral 5's `shortcut_moe_pos1` routes from pre-attention streams, letting 4 I/O workers fetch and wrap cold experts while GDP/DSA attention and `shared_experts` run on GPU (`0.00 ms` main-thread wrap overhead).
   - Exploiting Mistral 5's `max_forget=0.1` wide residuals, running layer `i+1`'s router speculatively on layer `i`'s `y + shared_out` stream predicts **`79.2%` of layer `i+1`'s top-10 experts (`73.4%` cold-miss recall, `77–78%` live precision)**, cutting `io_wait` by **`26–46%`** (`+8.4%` true `0%`-UBC cold decode, `+14.3%` warmed UBC decode) with **100% bit-exact outputs** (unmatched futures are discarded without L1 admission).
4. **Single-Pass Layer-Streaming `F_NOCACHE` Prefill (`paged_experts.py`):** Streams each layer's `1.59 GiB` slab **once** in sequential ascending expert-ID order via a dedicated `F_NOCACHE=1` descriptor (`admit=False` for `n_tok >= 128`, `attn_chunk_size=1024/512`, per-layer `mx.clear_cache()`), keeping `4k–16k` prefill peak Metal at **`7.8–10.2 GiB`** with zero L1 eviction and zero L2 UBC pollution.

## Measured Results on Apple M4 Pro 24 GB (Zero `sysctl` Tweaks)

Compared head-to-head on the same **24 GB Apple M4 Pro** against `llama.cpp` `master` (Metal + `nemochonk` support) running Unsloth's `24.92 GiB` `UD-IQ2_XXS` GGUF on the exact same 20 GSM8K problems (`000–019`) and `4k`/`8k` `--think` needle prompts. Because `llama.cpp`'s default `-fit on -ngl auto` thrashed at **`0.10 tok/s`** (`9.78 s/tok`) and `-fit on -fitt 8192` hit `2.76 tok/s` (`16.45 GiB` wired, pressure `lvl=2`), we report `llama.cpp`'s strongest 24 GB mode (`--cpu-moe -ngl 99 -fit off -lm mmap`).

| Metric (Apple M4 Pro 24 GB) | `mlx-paged-moe` v3 (Native `MXFP4`) | `llama.cpp --cpu-moe` (`UD-IQ2_XXS`) |
| :--- | :---: | :---: |
| **Disk footprint** | `48.84 GiB` | **`24.92 GiB`** |
| **Expert precision / Teacher KL** | **Native `MXFP4` (`KL ≈ 0.00`)** | 2-bit (`KL = 0.2286`) |
| **Default 24 GB behavior** | **Auto-sized + live pressure governor** | Default `-fit on` thrashes (`0.10 tok/s`); needs `--cpu-moe` |
| **GSM8K (`000–019`) accuracy** | **`18/20` (`90.0%`)** (exact match to native teacher) | `18/20` (`90.0%`) (arithmetic fail on `002`) |
| **GSM8K total tokens / decode wall time** | **`3,077` toks / `521.2 s`** (`2` hit `384t` cap)* | `5,502` toks / `873.7 s` (`5` hit `384t` cap) |
| **Cold-start decode (`0%` UBC / cold)** | **`6.61 tok/s`** (`F_NOCACHE=True`) | `3.08 tok/s` (`items 0–5`) |
| **Warmed short-context decode** | `7.20 tok/s` (`7.56–8.34` peak) | **`9.71 tok/s` (`9.02–13.86` peak)** |
| **`4k` `--think` prefill (`4,060–4,072t`)** | **`214.2 tok/s` (`18.96 s`)** (`8.07 GiB` peak, `chunk=512`) | `17.74 tok/s` (`229.51 s` = `3.8 min`) |
| **`4k` `--think` post-prefill decode** | **`8.12 tok/s`** (`chunk=512`) / `7.36` (`1024`) | `6.39 tok/s` |
| **`8k` `--think` prefill (`8,155–8,166t`)** | **`260.2 tok/s` (`31.34 s`)** (clean v2)** | `18.03 tok/s` (`452.84 s` = `7.5 min`) |
| **`8k` `--think` post-prefill decode** | `6.60 tok/s` (clean v2)** | **`7.80 tok/s`** |
| **`16k` `--think` prefill / decode** | **`300.5 tok/s` (`54.40 s`) / `7.44 tok/s`** (`9.80 GiB` peak) | — |

*\*During `mlx-paged-moe` v3 GSM8K, items `001–010` ran through an external desktop memory-pressure spike (`5.0–8.5 GiB` compressor, `lvl=2–4`); the pressure governor throttled `slots` `45 → 16` (`5.90 tok/s` full-20 weighted mean) and recovered smoothly to `slots=45` (`7.56–8.34 tok/s` on `012–017`).*
*\*\*On v3 cold-start under heavy concurrent desktop load (`11 GiB` Blender + `2.3 GiB` iOS Simulator on the same 24 GB Mac), `mlx-paged-moe` v3 still passed both `4k` and `8k` needles at **`7.77 / 9.55 GiB`** peak Metal (`161.4 / 104.7 tok/s` prefill — still `5.8×–9.1×` faster than clean-desktop `--cpu-moe`).*

## Honest Trade-offs: Where Each Approach Wins

- **Use `mlx-paged-moe` when** you want **zero-loss native `MXFP4` fidelity**, **fast `4k–16k` long-context prefill (`12×–14×` faster than `--cpu-moe`)**, predictable cold-start throughput (`6.6 tok/s` even at `0%` UBC), and zero-config safety alongside desktop apps.
- **Use `llama.cpp --cpu-moe` (`UD-IQ2_XXS`) when** SSD space is tight (`24.9 GiB` vs `48.8 GiB`) and your workload is short-context chat in a narrow domain where 2-bit experts warm into macOS UBC (`9–13.9 tok/s`), provided you can tolerate higher verbosity (`1.79×` tokens on GSM8K), 2-bit quality drift, and `3.8–7.5 min` long-context CPU prefills.

## Next Baseline & Reproducibility

We have not yet benchmarked `ggml-org`'s `49.72 GiB` native-`MXFP4` GGUF under `llama.cpp` `mmap` because coexisting alongside the `48.84 GiB` packed slabs exceeded free space on our 460 GB SSD; we will add that 3-way column in a follow-up update, and `scripts/bench_llamacpp_gguf.py` is included in the repo for anyone on a 1 TB+ Apple Silicon Mac who wants to reproduce or contribute it.

## Try It Locally

```bash
git clone https://github.com/<your-username>/mlx-paged-moe.git
cd mlx-paged-moe
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,bench]"
pytest

mlx-paged-moe pack --repo mistralai/NemoChonk-Nano-95B-A7B-Preview --out-dir ./models/nemochonk-nano-paged
mlx-paged-moe chat --model-dir ./models/nemochonk-nano-paged --temp 0.6 --top-p 0.95 --think
mlx-paged-moe serve --model-dir ./models/nemochonk-nano-paged --host 127.0.0.1 --port 8000
```
