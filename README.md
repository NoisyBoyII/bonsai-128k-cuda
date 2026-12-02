# bonsai-128k-cuda

**Full-speed 128K context (`131,072`) for `Ternary-Bonsai-2.5-27B` (`qwen35` 1.76-bit `PTQ1_0`) on 8 GB NVIDIA GPUs (RTX 3060 Ti / Ampere `sm_86`).**

On an **8 GB RTX 3060 Ti (Windows WDDM)**, switching from `q4_0` KV cache (`9.31 t/s` WDDM spillover at 128K) and prebuilt `pq2_0m` (`19.07 t/s` at 32K) to this patched `sm_86` build (with **native in-place `PQ2_0M` Tensor-Core `MMA_F16` prefill** + **`pq2_0m-pq2_0m` vector FlashAttention decode**) achieves:

* **Zero F16 KV scratch buffer (`0` bytes prefill conversion, `81.89 MiB` total compute buffer at 128K)**
* **`70.87 t/s` live OpenCode decode (`92.7%` MTP accept) at `54,024` tokens (`54K` real session)**, and **`66.0–69.9 t/s`** sustained on a 797-token turn
* **`317.18 t/s` prompt eval & `20.82 t/s` decode** at **96K filled context (`d=98304`)** non-MTP (vs **`7.93 t/s` pp / `3.96–4.76 t/s` tg** when F16 prefill pool spilled to WDDM RAM)
* **`78.03–83.61 t/s` decode** (`98.53–147.36 t/s` prompt eval) at **128K context** with safe WDDM headroom (`--spec-draft-n-max 1`, `259–313 MiB` free VRAM)
* **`96.09 t/s` decode** at **128K context** when desktop idle VRAM is low (`<= 360 MiB` idle, `--spec-draft-n-max 2`)
* **`35.87 t/s` decode** at **32K filled KV depth** (vs **`19.07 t/s`** prebuilt `pq2_0m`, **`+88.1%`**, and faster than `q4_0`'s `35.08 t/s`)

---

## Measured Before vs After (RTX 3060 Ti 8 GB, Windows)

Model: `Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0` (`-mtp.gguf` for MTP runs; `qwen35`, 48 DeltaNet layers + 16 full-attention layers, `head_dim=256`, `head_count_kv=4`).

### A. `llama-bench` Filled-Depth Comparison (Non-MTP, `-fa 1`)

| Build & KV Cache | `pp512` (d=0) | `tg128` (d=0) | `pp512 @ 32K` | `tg128 @ 32K` | `pp512 @ 64K` | `tg128 @ 64K` | `pp512 @ 96K` | `tg128 @ 96K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prebuilt `q4_0 / q4_0` | `432.96 t/s` | `53.85 t/s` | `560.69 t/s` | `35.08 t/s` | — | — | — | — |
| Prebuilt `pq2_0m / pq2_0m` | `649.42 t/s` | `53.96 t/s` | `516.46 t/s` | **`19.07 t/s`** | — | — | — | — |
| **Patched `sm_86` `pq2_0m` (native MMA + Vec)** | `424.73 t/s` | `53.58 t/s` | `526.30 t/s` | **`35.87 t/s`** | `405.34 t/s` | **`26.75 t/s`** | **`317.18 t/s`** | **`20.82 t/s`** |

### B. Full 128K Context (`-c 131072`) on 8 GB VRAM

| Setup | Prompt Eval | Decode `tok/s` | Peak VRAM (`MinFree`) | Notes |
|---|---:|---:|---:|---|
| Prebuilt `128K` `q4_0` + MTP (`ctx-128k_gpu-err.log`) | `18.50 t/s` | **`9.31 t/s`** | `7,789 MiB` (`236 MiB`) | WDDM RAM spillover (`2,304 MiB` KV) |
| **Patched `128K` `pq2_0m` (non-MTP, native MMA)** | `59.92 t/s` | **`54.13 t/s`** | **`7,395 MiB` (`630 MiB`)** | `1,152 MiB` KV + `81.89 MiB` compute (`0` F16 scratch) |
| **Patched `128K` `pq2_0m` + MTP `n_max=1` (Default)** | **`98.53–147.36 t/s`** | **`78.03–83.61 t/s`** | **`7,712–7,766 MiB` (`259–313 MiB`)** | `299.25 MiB` RS + `55.5 MiB` compute (`91.8%` MTP accept) |
| **Live OpenCode session @ `54,024` tokens (`n_max=1`)** | — | **`70.87 t/s`** (`66.0–69.9 t/s` 797-tok turn) | `~7,782 MiB` (`243 MiB`) | `92.7%` MTP accept (`mean len = 1.93`, `0` graph reallocs) |
| Patched `128K` `pq2_0m` + MTP `n_max=2` (`Idle<=360 MiB`) | `146.14 t/s` | `96.09 t/s` | `7,870 MiB` (`155 MiB`) | `448.88 MiB` RS; spills if desktop VRAM > ~380 MiB |

---

## The 4 Root Causes We Found & Fixed

1. **`pq2_0m-pq2_0m` omitted from `GGML_CUDA_FA_QUANTS` in prebuilt binaries:**
   Prebuilt PrismML binaries (`prism-b12232-f702476`) shipped with `FA_QUANTS = q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16`, forcing `converting K and V to f16 instead (slow)` (`19.07 t/s` at 32K). Compiling with `pq2_0m-pq2_0m` restores native register-level `dp4a` vector FlashAttention (`35.87 t/s` at 32K) and locks 128K KV at `1,152.00 MiB`.
2. **Native in-place `GGML_TYPE_PQ2_0M` Tensor-Core `MMA_F16` prefill (`patches/02-native-pq2-mma-prefill.patch`):**
   `fattn-mma-f16.cuh` previously only read `Q4_0` and `Q8_0` natively, forcing `PQ2_0M` prefill to either reserve `512 MiB` upfront or allocate `~367–512 MiB` dynamically via `GGML_CUDA_FA_PREFILL_F16` (causing `94K`-token sessions to spill into WDDM RAM at `7.93 t/s` pp / `3.96 t/s` tg). Adding `flash_attn_ext_f16_store_pq2_0m_half_block` to `fattn-mma-f16.cuh` reads 128-elem `block_pq2_0m` tiles straight into shared memory with **0 bytes of F16 KV scratch** (`317.18 t/s` pp / `20.82 t/s` tg at `d=98304`).
3. **Ampere (`sm_86`) MTP vector-FA guard (`patches/01-ampere-pq2-fa-vec.patch`):**
   Keeps `Q->ne[1] <= 4` speculative batches on `BEST_FATTN_KERNEL_VEC` when MMA KV native isn't active (`fattn.cu`).
4. **DeltaNet checkpoint sizing (`--spec-draft-n-max 1` default):**
   `qwen35` allocates `149.62 MiB` per DeltaNet `RS` checkpoint cell (`1 + n_max`). Using `n_max=1` (`299.25 MiB` RS) leaves **`259–313 MiB` free** at 128K while still delivering **`78–83.6 t/s`** (`91.8%` acceptance).

---

## Quick Start

### 1. One-Click Server Launch (Windows)
Double-click **`scripts\start.bat`** (auto-detects `Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf`, sets `DraftMax=1`, serves `http://127.0.0.1:8080`):
```bat
scripts\start.bat
```
*(Override draft depth anytime with `set BONSAI_DRAFT_MAX=0` for maximum `630 MiB` VRAM headroom or `set BONSAI_DRAFT_MAX=2` if your idle desktop VRAM is under 360 MiB.)*

### 2. Build From Source
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_toolchain.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\build_ggml_cuda.ps1 -CudaArch 86
```

---

## Repository Layout
```text
bonsai-128k-cuda/
├── benchmarks/
│   ├── rtx3060ti_8gb_baseline.md    # Prebuilt baseline measurements
│   └── rtx3060ti_8gb_results.md     # Full before/after results including 96K native MMA prefill
├── kernels/
│   └── wht256_pq2_kv_attn.cu        # Standalone WHT-256 + 2-bit KV FlashAttention decode prototype (compiles on sm_86)
├── patches/
│   ├── 01-ampere-pq2-fa-vec.patch   # Ampere sm_86 vector-FA dispatch guard
│   └── 02-native-pq2-mma-prefill.patch # Native in-place PQ2_0M MMA_F16 prefill tile loader + 16 D=128/256 instances
├── scripts/
│   ├── start.bat                    # One-click Windows launcher (auto-finds Uncensored MTP model, DraftMax=1)
│   ├── start_bonsai_128k.ps1        # Parameterized 128K server launcher
│   ├── install_toolchain.ps1        # Winget installer for CMake, VS 2022 BuildTools, CUDA Toolkit
│   ├── build_ggml_cuda.ps1          # Ninja + MSVC + CUDA build with pq2_0m-pq2_0m FA_QUANTS + patches
│   └── bench_kv.ps1                 # Isolated llama-bench runner across KV types and depths
├── LICENSE
└── README.md
```
