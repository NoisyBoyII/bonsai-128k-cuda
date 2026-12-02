# RTX 3060 Ti 8 GB Baseline Benchmarks

**Date:** 2026-12-02  
**GPU:** NVIDIA GeForce RTX 3060 Ti (8192 MiB total, SM 8.6, 448 GB/s, Windows WDDM ~392–494 MiB idle)  
**Model:** `Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf` (`qwen35`, 64 layers, 16 full-attn layers, `head_count=24`, `head_count_kv=4`, `head_dim=256`)  
**Engine:** PrismML `llama.cpp` CUDA (`build f70247610 / 12232`)

## 1. `llama-bench` (`-ngl 99 -ot "token_embd\.weight=CPU" -b 512 -ub 128 -lm none -fa 1 -r 1 --no-warmup`)

| `-ctk` | `-ctv` | `pp512` (d=0) | `tg128` (d=0) | `pp512 @ d=32768` | `tg128 @ d=32768` | Live VRAM (`d=32768`) |
|---|---|---:|---:|---:|---:|---:|
| `q4_0` | `q4_0` | `432.96 t/s` | `53.85 t/s` | `560.69 t/s` | **`35.08 t/s`** | — |
| `pq2_0m` | `pq2_0m` | `649.42 t/s` | `53.96 t/s` | `516.46 t/s` | **`19.07 t/s`** | `6,601 MiB` used / `1,424 MiB` free |

## 2. Full-Context Allocation Check (`-c 65536` vs `-c 131072`)

- **64K (`q4_0`, `llama-server`):** `7,374 MiB` peak (`651 MiB` free)
- **128K (`q4_0`, `llama-server`):** `7,789 MiB` peak (`236 MiB` free, WDDM shared-RAM spillover; `9.31 t/s` observed in prior `ctx-128k_gpu-err.log`)
- **128K (`pq2_0m`, `llama-completion`, non-MTP):** `7,821 MiB` peak (`204 MiB` free), completed generation in `7.81s`, logged:
  `ggml_cuda_flash_attn_ext_vec: no FlashAttention vector kernel compiled for K/V types pq2_0m-pq2_0m, converting K and V to f16 instead (slow). Add "pq2_0m-pq2_0m" to GGML_CUDA_FA_QUANTS to compile it.`
