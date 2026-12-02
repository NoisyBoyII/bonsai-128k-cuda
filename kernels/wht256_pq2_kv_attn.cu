// Fused In-Register WHT-256 + 2-Bit KV Cache FlashAttention Decode Kernel
// Target: NVIDIA Ampere+ (SM 8.0 / SM 8.6, e.g. RTX 3060 Ti)
// Designed for hybrid Qwen3.5 / Bonsai-2.5-27B attention layers (head_dim = 256, GQA = 6).
//
// Why this exists:
// - Eliminates F16 scratchpad KV dequantization (the bottleneck in prebuilt pq2_0m).
// - Uses an orthogonal in-register Walsh-Hadamard Transform (WHT-256) so outlier
//   channels in Q/K/V are spread uniformly before 2-bit quantization, preserving
//   Q*K^T inner products exactly: (H*q)^T (H*k) = q^T k.
// - Block format block_kv_q2_64: 64 elements in 20 bytes = 2.50 bits/elem
//   (1,280 MiB total for 128K context across 16 GQA-4 D=256 layers).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

namespace bonsai_kv {

constexpr int kHeadDim   = 256;
constexpr int kWarpSize  = 32;
constexpr int kElemsPerT = kHeadDim / kWarpSize;  // 8 elements per thread: idx = lane + j * 32
constexpr int kBlockSize = 64;                    // 64 elements per quantized block
constexpr int kBlocksPerHead = kHeadDim / kBlockSize;  // 4 blocks per head

// 20 bytes per 64 elements = 2.50 bits/element.
struct alignas(4) block_kv_q2_64 {
    half d;              // scale = (max - min) / 3.0
    half m;              // min
    uint8_t qs[16];      // 64 x 2-bit codes (4 values per byte)
};

// Orthogonal WHT-256 across 1 warp (lane 0..31 holds indices lane + j*32, j=0..7).
// Zero shared memory required: strides 1..16 use warp shuffles, 32..128 are thread-local.
__device__ __forceinline__ void wht256_warp_inplace(float (&v)[kElemsPerT], int lane) {
    // Stages 0..4: butterfly strides 1, 2, 4, 8, 16 across warp lanes
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int mask = 1 << s;
        const bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int j = 0; j < kElemsPerT; ++j) {
            float partner = __shfl_xor_sync(0xFFFFFFFF, v[j], mask);
            v[j] = upper ? (partner - v[j]) : (v[j] + partner);
        }
    }

    // Stage 5 (stride 32 -> j stride 1)
    #pragma unroll
    for (int j = 0; j < kElemsPerT; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j]     = a + b;
        v[j + 1] = a - b;
    }

    // Stage 6 (stride 64 -> j stride 2)
    #pragma unroll
    for (int j = 0; j < kElemsPerT; j += 4) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float a = v[j + k], b = v[j + k + 2];
            v[j + k]     = a + b;
            v[j + k + 2] = a - b;
        }
    }

    // Stage 7 (stride 128 -> j stride 4)
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = v[k], b = v[k + 4];
        v[k]     = a + b;
        v[k + 4] = a - b;
    }

    // Normalize by 1 / sqrt(256) = 0.0625f
    #pragma unroll
    for (int j = 0; j < kElemsPerT; ++j) {
        v[j] *= 0.0625f;
    }
}

// Quantize a single K or V head vector [head_dim=256] into 4 x block_kv_q2_64 after WHT-256.
// Launch with grid=(n_tokens * n_kv_heads), block=(32).
extern "C" __global__ void wht256_q2_quantize_kv_f16(
    const half* __restrict__ src,         // [n_tokens, n_kv_heads, 256]
    block_kv_q2_64* __restrict__ dst,     // [n_tokens, n_kv_heads, 4]
    int total_heads) {
    const int head_idx = blockIdx.x;
    if (head_idx >= total_heads) return;
    const int lane = threadIdx.x;

    const half* in_ptr = src + static_cast<size_t>(head_idx) * kHeadDim;
    float v[kElemsPerT];
    #pragma unroll
    for (int j = 0; j < kElemsPerT; ++j) {
        v[j] = __half2float(in_ptr[lane + j * kWarpSize]);
    }

    wht256_warp_inplace(v, lane);

    // Each block of 64 elements spans 2 groups of j (j=0..1, 2..3, 4..5, 6..7) across 32 lanes.
    // Note: j=0..1 holds indices [0..63] across lanes 0..31!
    block_kv_q2_64* out_blocks = dst + static_cast<size_t>(head_idx) * kBlocksPerHead;

    #pragma unroll
    for (int b = 0; b < kBlocksPerHead; ++b) {
        float x0 = v[2 * b];
        float x1 = v[2 * b + 1];

        float bmin = fminf(x0, x1);
        float bmax = fmaxf(x0, x1);
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            bmin = fminf(bmin, __shfl_xor_sync(0xFFFFFFFF, bmin, offset));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFF, bmax, offset));
        }

        const float range = bmax - bmin;
        const float d = range / 3.0f;
        const float id = (range > 1e-8f) ? (3.0f / range) : 0.0f;

        uint8_t q0 = static_cast<uint8_t>(min(3, max(0, __float2int_rn((x0 - bmin) * id))));
        uint8_t q1 = static_cast<uint8_t>(min(3, max(0, __float2int_rn((x1 - bmin) * id))));

        // Pack 4 lanes' q0 (or q1) into 1 byte: lane%4 determines bit shift (0,2,4,6).
        // First 8 bytes store indices 0..31 (j = 2*b), next 8 bytes store indices 32..63 (j = 2*b+1).
        const int group4 = lane >> 2;  // 0..7
        const int shift  = (lane & 3) * 2;
        uint32_t packed0 = static_cast<uint32_t>(q0) << shift;
        uint32_t packed1 = static_cast<uint32_t>(q1) << shift;
        packed0 |= __shfl_xor_sync(0xFFFFFFFF, packed0, 1);
        packed0 |= __shfl_xor_sync(0xFFFFFFFF, packed0, 2);
        packed1 |= __shfl_xor_sync(0xFFFFFFFF, packed1, 1);
        packed1 |= __shfl_xor_sync(0xFFFFFFFF, packed1, 2);

        if ((lane & 3) == 0) {
            out_blocks[b].qs[group4]     = static_cast<uint8_t>(packed0 & 0xFF);
            out_blocks[b].qs[8 + group4] = static_cast<uint8_t>(packed1 & 0xFF);
        }
        if (lane == 0) {
            out_blocks[b].d = __float2half(d);
            out_blocks[b].m = __float2half(bmin);
        }
    }
}

// Fused online-softmax FlashAttention decode kernel reading 2-bit WHT KV directly from VRAM.
// Launch with grid=(n_q_heads), block=(32) for single-token decode (M=1).
// For multi-CTA split-K at 128K context, split seq_len across grid.y and reduce partials.
extern "C" __global__ void wht256_q2_flash_decode_f16(
    const half* __restrict__ q_f16,             // [n_q_heads, 256]
    const block_kv_q2_64* __restrict__ k_q2,    // [seq_len, n_kv_heads, 4]
    const block_kv_q2_64* __restrict__ v_q2,    // [seq_len, n_kv_heads, 4]
    half* __restrict__ out_f16,                 // [n_q_heads, 256]
    int seq_len,
    int n_q_heads,
    int n_kv_heads,
    float attn_scale) {
    const int qh = blockIdx.x;
    if (qh >= n_q_heads) return;
    const int lane = threadIdx.x;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int kvh = qh / gqa_ratio;

    const half* q_ptr = q_f16 + static_cast<size_t>(qh) * kHeadDim;
    float q[kElemsPerT];
    #pragma unroll
    for (int j = 0; j < kElemsPerT; ++j) {
        q[j] = __half2float(q_ptr[lane + j * kWarpSize]);
    }
    wht256_warp_inplace(q, lane);

    float acc[kElemsPerT];
    #pragma unroll
    for (int j = 0; j < kElemsPerT; ++j) acc[j] = 0.0f;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    const int group4 = lane >> 2;
    const int shift  = (lane & 3) * 2;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * kBlocksPerHead;

    for (int t = 0; t < seq_len; ++t) {
        const block_kv_q2_64* k_blk = k_q2 + static_cast<size_t>(t) * kv_stride + static_cast<size_t>(kvh) * kBlocksPerHead;

        float dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < kBlocksPerHead; ++b) {
            const float kd = __half2float(__ldg(reinterpret_cast<const half*>(&k_blk[b].d)));
            const float km = __half2float(__ldg(reinterpret_cast<const half*>(&k_blk[b].m)));
            const uint8_t c0 = (__ldg(&k_blk[b].qs[group4]) >> shift) & 3;
            const uint8_t c1 = (__ldg(&k_blk[b].qs[8 + group4]) >> shift) & 3;
            const float k0 = km + kd * static_cast<float>(c0);
            const float k1 = km + kd * static_cast<float>(c1);
            dot += q[2 * b] * k0 + q[2 * b + 1] * k1;
        }

        // Warp sum for Q*K^T
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFF, dot, offset);
        }
        const float score = dot * attn_scale;

        // Online softmax update (all lanes compute identical m_new, alpha, weight)
        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p     = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        const block_kv_q2_64* v_blk = v_q2 + static_cast<size_t>(t) * kv_stride + static_cast<size_t>(kvh) * kBlocksPerHead;
        #pragma unroll
        for (int b = 0; b < kBlocksPerHead; ++b) {
            const float vd = __half2float(__ldg(reinterpret_cast<const half*>(&v_blk[b].d)));
            const float vm = __half2float(__ldg(reinterpret_cast<const half*>(&v_blk[b].m)));
            const uint8_t c0 = (__ldg(&v_blk[b].qs[group4]) >> shift) & 3;
            const uint8_t c1 = (__ldg(&v_blk[b].qs[8 + group4]) >> shift) & 3;
            const float v0 = vm + vd * static_cast<float>(c0);
            const float v1 = vm + vd * static_cast<float>(c1);
            acc[2 * b]     = acc[2 * b] * alpha + p * v0;
            acc[2 * b + 1] = acc[2 * b + 1] * alpha + p * v1;
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int j = 0; j < kElemsPerT; ++j) {
        acc[j] *= inv_l;
    }

    // Invert WHT-256 once at the end (H^T = H) to return standard-basis attention output
    wht256_warp_inplace(acc, lane);

    half* out_ptr = out_f16 + static_cast<size_t>(qh) * kHeadDim;
    #pragma unroll
    for (int j = 0; j < kElemsPerT; ++j) {
        out_ptr[lane + j * kWarpSize] = __float2half(acc[j]);
    }
}

}  // namespace bonsai_kv
