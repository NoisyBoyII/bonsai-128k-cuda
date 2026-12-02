# RTX 3060 Ti 8 GB — Patched `sm_86` `pq2_0m` Results

**Date:** 2026-12-02 / 2026-12-03  
**GPU:** NVIDIA GeForce RTX 3060 Ti (8192 MiB total, SM 8.6, Windows WDDM)  
**Build:** `PrismML-Eng/llama.cpp` (`43f31f4`) + `patches/01-ampere-pq2-fa-vec.patch` + `patches/02-native-pq2-mma-prefill.patch` + `-DCMAKE_CUDA_ARCHITECTURES=86` + `-DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;q4_0-q4_0;pq2_0m-pq2_0m"`

## 1. `llama-bench` Filled-Depth Results (Non-MTP `Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf`)

| Config | `pp512` (d=0) | `tg128` (d=0) | `pp512 @ 32K` | `tg128 @ 32K` | `pp512 @ 64K` | `tg128 @ 64K` | `pp512 @ 96K` | `tg128 @ 96K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prebuilt `q4_0 / q4_0` | `432.96 t/s` | `53.85 t/s` | `560.69 t/s` | `35.08 t/s` | — | — | — | — |
| Prebuilt `pq2_0m / pq2_0m` | `649.42 t/s` | `53.96 t/s` | `516.46 t/s` | **`19.07 t/s`** | — | — | — | — |
| **Patched `sm_86` `pq2_0m` (native MMA)** | `424.73 t/s` | `53.58 t/s` | `526.30 t/s` | **`35.87 t/s`** | `405.34 t/s` | **`26.75 t/s`** | **`317.18 t/s`** | **`20.82 t/s`** |

## 2. Full 128K (`-c 131072`) Server & Completion Benchmarks (0 Bytes F16 KV Scratch)

| Config | `-b / -ub` | `RS buffer` | `Compute buffer` | Peak VRAM (`MinFree`) | Prompt Eval | Decode `tok/s` | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---:|
| **Patched `128K` `pq2_0m` (non-MTP, native MMA)** | `256 / 64` | `149.62 MiB` | `81.89 MiB` | **`7,395 MiB` (`630 MiB`)** | `59.92 t/s` | **`54.13 t/s`** | — |
| **Patched `128K` `pq2_0m` + MTP `n_max=1` (`Idle=416`)** | `256 / 64` | `299.25 MiB` | `39.39 + 16.11 MiB` | **`7,766 MiB` (`259 MiB`)** | **`98.53 t/s`** | **`78.03 t/s`** | `0.918` (len `1.92`) |
| **Live OpenCode session @ `54,024` tokens (`n_max=1`)** | `256 / 64` | `299.25 MiB` | `39.39 + 16.11 MiB` | `7,782 MiB` (`243 MiB`) | — | **`70.87 t/s`** (292 tok) / **`66.00 t/s`** (797 tok) | `0.927` (len `1.93`) |
| Patched `128K` `pq2_0m` + MTP `n_max=1` (`Idle=357`, prev) | `256 / 64` | `299.25 MiB` | `39.39 + 16.11 MiB` | `7,712 MiB` (`313 MiB`) | `147.36 t/s` | `83.61 t/s` | `0.917` (len `1.92`) |
| Patched `128K` `pq2_0m` + MTP `n_max=2` (`Idle=357`, prev) | `256 / 64` | `448.88 MiB` | `42.39 + 16.11 MiB` | `7,870 MiB` (`155 MiB`) | `146.14 t/s` | `96.09 t/s` | `0.794` (len `2.59`) |
| Patched `128K` `pq2_0m` + MTP `n_max=2` (`Idle=409`) | `256 / 64` | `448.88 MiB` | `42.39 + 16.11 MiB` | `7,812 MiB` (`213 MiB`, WDDM spill) | `34.09 t/s` | `16.32 t/s` | `0.735` (len `2.47`) |

*(Note: Before native `PQ2_0M` MMA prefill, using `GGML_CUDA_FA_PREFILL_F16=131072` + `DraftMax=2` in a 93,920-token OpenCode session spiked VRAM to `7,956 MiB / 69 MiB free` and crawled at `7.93 t/s` prompt processing / `3.96–4.76 t/s` decode. Native `PQ2_0M` MMA prefill removes that F16 pool spike completely.)*

## 3. Op Correctness Verification (`test-backend-ops`)
* `test-backend-ops.exe test -b CUDA0 -o FLASH_ATTN_EXT -p pq2_0m`: **`365/365` tests passed (`Backend CUDA0: OK`)**, verifying numerical equivalence against the CPU reference across `hsk=128/256`, `GQA=6` (`nr23=[6,1]`), and `nb=1..75`.
