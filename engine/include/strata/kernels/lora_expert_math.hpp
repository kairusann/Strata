// include/strata/kernels/lora_expert_math.hpp - the host form of a routed expert's LoRA delta (strata/kernels/lora.hpp,
// lora_experts_apply), shared by lora_experts_host and the CPU expert pool.  The order of the sums is the device
// kernel's: thread l of 256 sums k = l, l + 256, ... as one fma chain, a xor butterfly (16, 8, 4, 2, 1) adds each
// warp's lanes, the 8 warps are added in order, and each output row is one fma chain over r.  So the same h gives the same bits on the host and the device.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels {

/// c[r] = A_e[r, :] . h for r < rank (A_e: rank x n_ff, row-major).
inline void lora_expert_coef(const float* a, const float* h, int64_t n_ff, int rank, float* c) {
    for (int r = 0; r < rank; ++r) {
        const float* ar = a + (int64_t) r * n_ff;
        float p[256];
        for (int l = 0; l < 256; ++l) {   // thread l of the block's 256
            float v = 0.0f;
            for (int64_t k = l; k < n_ff; k += 256) v = std::fma(ar[k], h[k], v);
            p[l] = v;
        }
        for (int o = 16; o > 0; o >>= 1) {   // the butterfly inside each warp of 32
            float q[256];
            for (int l = 0; l < 256; ++l) q[l] = p[l] + p[l ^ o];
            std::memcpy(p, q, sizeof p);
        }
        float v = 0.0f;
        for (int w = 0; w < 8; ++w) v = v + p[32 * w];   // the warps in order
        c[r] = v;
    }
}

/// out[j] += B[j, :] . c for j in [r0, r1) (B: n_embd x rank, row-major, already scaled).
inline void lora_expert_rows(const float* b, const float* c, int rank, float* out, int64_t r0, int64_t r1) {
    for (int64_t j = r0; j < r1; ++j) {
        float d = 0.0f;
        for (int r = 0; r < rank; ++r) d = std::fma(b[j * rank + r], c[r], d);
        out[j] = out[j] + d;
    }
}

}  // namespace strata::kernels
