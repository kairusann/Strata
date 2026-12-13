// src/kernels/cuda/lora.cu - see include/strata/kernels/lora.hpp.
//
// Two paths for y += B (A x), both reading the request flag on the device:
//   * small (n <= SMALL_N tokens per launch, the decode and verify windows): h = A x, then y += B h, two kernels
//     through the layer's own h.  The second is a programmatic dependent launch: it starts while the first runs and
//     loads its column of B before it waits for h.
//   * tiled (the prompt path, eager): h = X A^T and y += h B^T as two tiled fp32 GEMMs through a per-device scratch.
#include "strata/kernels/lora.hpp"

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/lora_expert_math.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int SMALL_N = 8;          // tokens per launch pair of the small path
constexpr int DOWN_THREADS = 256;   // A x: one block per row of A
constexpr int DOWN_WARPS = DOWN_THREADS / 32;
constexpr int UP_THREADS = 128;     // B h: one output per thread
constexpr int TILE = 64, TK = 16, TILE_THREADS = 256;
constexpr int kMaxSplits = 32, kSplitBlocks = 512;   // the tiled A x: K split until about this many blocks

Lora g_lora;
bool g_on_host = false;
constexpr int kDevices = 64;
// a: rank x n_in, bt: rank x n_out (B transposed), h: the small path's A x (SMALL_N x rank).  h is per layer: two
// streams of one device never run the same layer at once, but a layer split with both stages on one card reads a
// prompt on two streams at once, on different layers.
struct LayerDev { float* a = nullptr; float* bt = nullptr; float* h = nullptr; float* sx = nullptr; };   // sx: kShexpDown's silu(g) * up rows
struct Scratch { float* h = nullptr; int64_t tokens = 0; };   // the tiled path's A x, T x rank_max
struct DevTables {
    std::vector<LayerDev> layers;
    int* on = nullptr;
    std::map<cudaStream_t, Scratch> scratch;   // per stream (see LayerDev); g_scratch_mu
    std::map<cudaStream_t, Scratch> sx_big;    // lora_apply_swiglu's eager rows (tokens = floats held); g_scratch_mu
    bool ready() const { return on != nullptr; }
};
DevTables g_dev[kDevices];
// the extensions (lora_stage_ext): host copies (the pool reads them) and per-device copies
std::vector<LoraExpertsHost> g_exp_host;   // per layer
LoraEmbdHost g_embd_host;
bool g_ext_staged = false;
struct ExtDev { std::vector<float*> exp_a, exp_b; float* embd_a = nullptr; float* embd_b = nullptr; bool ready = false; };
ExtDev g_ext[kDevices];
thread_local int64_t t_scope_layer = -1;
thread_local const int32_t* t_scope_ids = nullptr;
thread_local int64_t t_shexp_layer = -1;
struct LayerHost { int64_t rank = 0, n_in = 0, n_out = 0; std::vector<float> a, bt; bool swiglu = false; };
std::vector<LayerHost> g_host;
std::mutex g_scratch_mu;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
void free_tables(DevTables& t) {
    for (LayerDev& l : t.layers) { cudaFree(l.a); cudaFree(l.bt); cudaFree(l.h); cudaFree(l.sx); }
    cudaFree(t.on);
    for (auto& [stream, sc] : t.scratch) cudaFree(sc.h);
    for (auto& [stream, sc] : t.sx_big) cudaFree(sc.h);
    t = DevTables{};
}
bool put(float*& d, const std::vector<float>& v) {
    return cudaMalloc(&d, v.size() * sizeof(float)) == cudaSuccess &&
           cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
}
bool upload_ext_here() {
    ExtDev& e = g_ext[cur_device()];
    if (!g_ext_staged || e.ready) return true;
    e.exp_a.assign(g_exp_host.size(), nullptr);
    e.exp_b.assign(g_exp_host.size(), nullptr);
    for (size_t l = 0; l < g_exp_host.size(); ++l)
        if (g_exp_host[l].rank > 0 && !(put(e.exp_a[l], g_exp_host[l].a) && put(e.exp_b[l], g_exp_host[l].b))) return false;
    if (g_embd_host.rank > 0 && !(put(e.embd_a, g_embd_host.a) && put(e.embd_b, g_embd_host.b))) return false;
    e.ready = true;
    return true;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.ready()) return true;
    const int flag = g_on_host ? 1 : 0;
    t.layers.assign(g_host.size(), LayerDev{});
    bool ok = cudaMalloc(&t.on, sizeof(int)) == cudaSuccess &&
              cudaMemcpy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess;
    for (size_t l = 0; ok && l < g_host.size(); ++l) {
        const LayerHost& h = g_host[l];
        if (h.rank == 0) continue;
        LayerDev& d = t.layers[l];
        ok = cudaMalloc(&d.a, h.a.size() * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&d.bt, h.bt.size() * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&d.h, (size_t) SMALL_N * h.rank * sizeof(float)) == cudaSuccess &&
             cudaMemcpy(d.a, h.a.data(), h.a.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d.bt, h.bt.data(), h.bt.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             (!h.swiglu || cudaMalloc(&d.sx, (size_t) kLoraCaptureTokens * h.n_in * sizeof(float)) == cudaSuccess);
    }
    ok = ok && upload_ext_here();
    if (!ok) {
        err = "lora: device allocation failed";
        free_tables(t);
        return false;
    }
    return true;
}

__device__ __forceinline__ float load_x(const float* x, int64_t i) { return __ldg(x + i); }
__device__ __forceinline__ float load_x(const uint16_t* x, int64_t i) { return f32_from_f16(__ldg(x + i)); }

// The small path (decode, verify, short eager calls), two kernels per SMALL_N tokens, deterministic (fixed
// summation order, no atomics) and capturable (no host sync, the per-layer h allocated at upload):
//   down: h[t, r] = sum_k a[r, k] x[t, k]    one block per row r of A (A read once, x from L2)
//   up:   y[t, o] += sum_r bt[r, o] h[t, r]  one thread per output o (bt coalesced across the warp)
template <typename XT, int NT>
__global__ void __launch_bounds__(DOWN_THREADS) lora_down_kernel(const float* __restrict__ a, const XT* __restrict__ x,
                                                                 int64_t ldx, float* __restrict__ h, int rank, int n_in,
                                                                 const int* __restrict__ on) {
    if (*on == 0) return;
    __shared__ float red[NT][DOWN_WARPS];
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* ar = a + (int64_t) r * n_in;
    float p[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) p[t] = 0.0f;
#pragma unroll 4
    for (int k = threadIdx.x; k < n_in; k += DOWN_THREADS) {
        const float av = __ldg(ar + k);
#pragma unroll
        for (int t = 0; t < NT; ++t) p[t] = fmaf(av, load_x(x, (int64_t) t * ldx + k), p[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = p[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[t][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < NT) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < DOWN_WARPS; ++w) v += red[threadIdx.x][w];
        h[threadIdx.x * rank + r] = v;
    }
}

template <int NT>
__global__ void __launch_bounds__(UP_THREADS) lora_up_kernel(const float* __restrict__ bt, const float* __restrict__ h,
                                                             float* __restrict__ y, int64_t ldy, int rank, int n_out,
                                                             const int* __restrict__ on) {
    if (*on == 0) return;
    extern __shared__ float hs[];   // NT x rank
    for (int i = threadIdx.x; i < NT * rank; i += UP_THREADS) hs[i] = h[i];
    __syncthreads();
    const int o = blockIdx.x * UP_THREADS + threadIdx.x;
    if (o >= n_out) return;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 8
    for (int r = 0; r < rank; ++r) {
        const float bv = __ldg(bt + (int64_t) r * n_out + o);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(bv, hs[t * rank + r], acc[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) y[(int64_t) t * ldy + o] += acc[t];
}

// The up kernel when B fits in registers (rank <= PDL_RANK) and the device has programmatic dependent launch: the
// same sums as lora_up_kernel, but the B column is loaded before cudaGridDependencySynchronize, while the down kernel
// still runs.  The flag is read first, so an off request loads nothing (the host only writes it between syncs).
// CUDA only: HIP has no PDL, and its compiler has no __ldcg.
#if !defined(__HIPCC__)
constexpr bool kPdl = true;
constexpr int PDL_RANK = 64;
template <int NT>
__global__ void __launch_bounds__(UP_THREADS) lora_up_pdl_kernel(const float* __restrict__ bt, const float* h,
                                                                 float* __restrict__ y, int64_t ldy, int rank, int n_out,
                                                                 const int* __restrict__ on) {
    if (*on == 0) return;
    extern __shared__ float hs[];   // NT x rank
    const int o = blockIdx.x * UP_THREADS + threadIdx.x;
    float bv[PDL_RANK];
#pragma unroll
    for (int r = 0; r < PDL_RANK; ++r) bv[r] = (r < rank && o < n_out) ? __ldg(bt + (int64_t) r * n_out + o) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();   // h written and visible; before sm_90 the launch is an ordinary one
#endif
    for (int i = threadIdx.x; i < NT * rank; i += UP_THREADS) hs[i] = __ldcg(h + i);
    __syncthreads();
    if (o >= n_out) return;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int r = 0; r < PDL_RANK; ++r) {
        if (r < rank) {
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fmaf(bv[r], hs[t * rank + r], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) y[(int64_t) t * ldy + o] += acc[t];
}
#endif   // !__HIPCC__

template <typename XT, int NT>
void launch_small(const float* a, const float* bt, float* h, const XT* x, int64_t ldx, float* y, int64_t ldy, int rank,
                  int n_in, int n_out, const int* on, cudaStream_t s) {
    lora_down_kernel<XT, NT><<<(unsigned) rank, DOWN_THREADS, 0, s>>>(a, x, ldx, h, rank, n_in, on);
    const unsigned up_blocks = (unsigned) ((n_out + UP_THREADS - 1) / UP_THREADS);
    const size_t up_smem = (size_t) NT * rank * sizeof(float);
#if !defined(__HIPCC__)
    if (kPdl && rank <= PDL_RANK) {
        cudaLaunchAttribute attr[1] = {};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(up_blocks);
        cfg.blockDim = dim3(UP_THREADS);
        cfg.dynamicSmemBytes = up_smem;
        cfg.stream = s;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, lora_up_pdl_kernel<NT>, bt, (const float*) h, y, ldy, rank, n_out, on);
        return;
    }
#endif
    lora_up_kernel<NT><<<up_blocks, UP_THREADS, up_smem, s>>>(bt, h, y, ldy, rank, n_out, on);
}

// C[T, N] (=, or += with `add`) X[T, K] . W, W given as [N, K] (w_nk) or [K, N] row-major, all fp32 but X.
// 64 x 64 output tile per block, 4 x 4 per thread, K in slabs of 16.  Split K: block z sums k in [z kc, (z+1) kc)
// into C + z * split_stride (the partial sums, added up by lora_sum_kernel in a fixed order).
template <typename XT, bool W_NK>
__global__ void __launch_bounds__(TILE_THREADS) lora_tiled_kernel(const XT* __restrict__ X, int64_t ldx,
                                                                  const float* __restrict__ W, int64_t ldw,
                                                                  float* __restrict__ C, int64_t ldc, int T, int N, int K,
                                                                  int kc, int64_t split_stride, int add,
                                                                  const int* __restrict__ on) {
    if (*on == 0) return;
    const int kb = blockIdx.z * kc, ke = min(K, kb + kc);
    C += blockIdx.z * split_stride;
    __shared__ float xs[TK][TILE + 1];
    __shared__ float ws[TK][TILE + 1];
    const int t0 = blockIdx.y * TILE, n0 = blockIdx.x * TILE;
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;   // outputs (t0 + ty + 16 i, n0 + tx + 16 j)
    float acc[4][4] = {};
    for (int k0 = kb; k0 < ke; k0 += TK) {
        for (int i = threadIdx.x; i < TILE * TK; i += TILE_THREADS) {
            const int row = i / TK, kk = i % TK, k = k0 + kk;   // row-fastest over k: coalesced X and [N, K] W
            const int t = t0 + row, nn = n0 + row;
            xs[kk][row] = t < T && k < ke ? load_x(X, (int64_t) t * ldx + k) : 0.0f;
            if (W_NK) ws[kk][row] = nn < N && k < ke ? __ldg(W + (int64_t) nn * ldw + k) : 0.0f;
        }
        if (!W_NK)
            for (int i = threadIdx.x; i < TILE * TK; i += TILE_THREADS) {
                const int kk = i / TILE, col = i % TILE, k = k0 + kk, nn = n0 + col;   // coalesced [K, N] W
                ws[kk][col] = nn < N && k < ke ? __ldg(W + (int64_t) k * ldw + nn) : 0.0f;
            }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TK; ++kk) {
            float xv[4], wv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { xv[i] = xs[kk][ty + 16 * i]; wv[i] = ws[kk][tx + 16 * i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ty + 16 * i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int nn = n0 + tx + 16 * j;
            if (nn >= N) continue;
            float* c = C + (int64_t) t * ldc + nn;
            *c = add ? *c + acc[i][j] : acc[i][j];
        }
    }
}

// out[i] = sum_z part[z * count + i], z in order
__global__ void lora_sum_kernel(const float* __restrict__ part, int splits, int64_t count, float* __restrict__ out,
                                const int* __restrict__ on) {
    if (*on == 0) return;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = 0.0f;
    for (int z = 0; z < splits; ++z) v += part[z * count + i];
    out[i] = v;
}

// kShexpDown's input: h = silu(g) * up as the engine's SwiGLU rounds it (native_swiglu / swiglu_q8_1_entries)
__global__ void lora_swiglu_rows_kernel(const float* __restrict__ g, const float* __restrict__ u, int64_t ld, int n_in,
                                        int64_t count, float* __restrict__ h, const int* __restrict__ on) {
    if (*on == 0) return;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t t = i / n_in, k = i % n_in;
    const float gv = g[t * ld + k];
    h[i] = __fmul_rn(gv / (1.0f + __expf(-gv)), u[t * ld + k]);
}

// The routed experts: one block per entry.  THE SUMMATION ORDER IS FIXED AND THE HOST REPLAYS IT (lora_experts_host):
// thread l of the 256 sums k = l, l + 256, ... as one fmaf chain, a xor butterfly (16, 8, 4, 2, 1) adds each warp's
// lanes, the 8 warps' sums are added in order, and each output is one fmaf chain over r.  So a GPU entry and a host-pool entry of the same expert and h give the
// same bits (with --expert-cache-cpu-order the result does not depend on where the expert ran).
template <int R>
__global__ void __launch_bounds__(256) lora_experts_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                                           const int32_t* __restrict__ ids, const float* __restrict__ gate,
                                                           const float* __restrict__ up, const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_dst, int n_ff, int n_embd,
                                                           int n_expert, float* __restrict__ out, int64_t ldo,
                                                           const int* __restrict__ on) {
    if (*on == 0) return;
    const int lo = grp_start[0], hi = grp_start[*n_groups];
    const int i = lo + (int) blockIdx.x;
    if (i >= hi) return;
    const int dst = ent_dst[i];
    const int ex = ids[dst];
    if (ex < 0 || ex >= n_expert) return;
    __shared__ float ws[8][R];
    __shared__ float c[R];
    {   // all 8 warps: lane l of the block sums k = l, l + 256, ...; a xor butterfly per warp; the warps in order
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        const float* g = gate + (int64_t) i * n_ff;
        const float* u = up + (int64_t) i * n_ff;
        const float* a = A + (int64_t) ex * R * n_ff;
        float p[R];
#pragma unroll
        for (int r = 0; r < R; ++r) p[r] = 0.0f;
        for (int k = tid; k < n_ff; k += 256) {
            const float gv = g[k];
            const float h = __fmul_rn(gv / (1.0f + __expf(-gv)), u[k]);
#pragma unroll
            for (int r = 0; r < R; ++r) p[r] = fmaf(a[(int64_t) r * n_ff + k], h, p[r]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p[r] = __fadd_rn(p[r], __shfl_xor_sync(0xffffffffu, p[r], o));
            if (lane == 0) ws[warp][r] = p[r];
        }
        __syncthreads();
        if (tid < R) {
            float v = 0.0f;
            for (int w = 0; w < 8; ++w) v = __fadd_rn(v, ws[w][tid]);
            c[tid] = v;
        }
    }
    __syncthreads();
    float* o = out + (int64_t) dst * ldo;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        float d = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) d = fmaf(B[(int64_t) j * R + r], c[r], d);
        o[j] = __fadd_rn(o[j], d);
    }
}

// The prompt path's fused experts (strata/prefill/moe_fused_iq.hpp): H is int8 per 64 values, {64 codes, float4 {d0, d1,
// sum0, sum1}} (80 bytes), h = code * d of its half; the row of pair i is slot[i].  One block per pair; rows in
// [skip_lo, skip_hi) (the CPU's, which the pool adapted) are left alone.
template <int R>
__global__ void __launch_bounds__(256) lora_experts_i8_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                                              const int32_t* __restrict__ ids, const int32_t* __restrict__ slot,
                                                              const uint8_t* __restrict__ ha, int64_t h_ld, int n_ff, int n_embd,
                                                              int n_expert, float* __restrict__ dm, int64_t ldo, int64_t skip_lo,
                                                              int64_t skip_hi, const int* __restrict__ on) {
    if (*on == 0) return;
    const int64_t i = blockIdx.x;
    const int64_t row = slot[i];
    if (row >= skip_lo && row < skip_hi) return;
    const int ex = ids[i];
    if (ex < 0 || ex >= n_expert) return;
    __shared__ float ws[8][R];
    __shared__ float c[R];
    {
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        const uint8_t* hr = ha + row * h_ld;
        const float* a = A + (int64_t) ex * R * n_ff;
        float p[R];
#pragma unroll
        for (int r = 0; r < R; ++r) p[r] = 0.0f;
        for (int k = tid; k < n_ff; k += 256) {
            const uint8_t* blk = hr + (int64_t) (k / 64) * 80;
            const float d = ((const float*) (blk + 64))[(k % 64) / 32];
            const float h = (float) (int8_t) blk[k % 64] * d;
#pragma unroll
            for (int r = 0; r < R; ++r) p[r] = fmaf(a[(int64_t) r * n_ff + k], h, p[r]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p[r] = __fadd_rn(p[r], __shfl_xor_sync(0xffffffffu, p[r], o));
            if (lane == 0) ws[warp][r] = p[r];
        }
        __syncthreads();
        if (tid < R) {
            float v = 0.0f;
            for (int w = 0; w < 8; ++w) v = __fadd_rn(v, ws[w][tid]);
            c[tid] = v;
        }
    }
    __syncthreads();
    float* o = dm + row * ldo;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        float d = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) d = fmaf(B[(int64_t) j * R + r], c[r], d);
        o[j] = __fadd_rn(o[j], d);
    }
}

template <int R>
__global__ void lora_embd_kernel(const float* __restrict__ A, const float* __restrict__ B, const int32_t* __restrict__ tok,
                                 int n_vocab, int n_embd, float* __restrict__ x, int64_t ldx, const int* __restrict__ on,
                                 int one = -1) {
    if (*on == 0) return;
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    const int id = tok != nullptr ? tok[t] : one;
    if (id < 0 || id >= n_vocab) return;
    float d = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) d = fmaf(B[(int64_t) j * R + r], A[(int64_t) id * R + r], d);
    x[(int64_t) t * ldx + j] += d;
}

// The small path in ONE launch for a small adapter (rank <= 8, n_out <= kFusedMaxOut): a block per token computes
// c = A x with all its threads (strided fma chains, a xor butterfly per warp, then the 8 warps in order) and adds
// B c to the token's row.  SW: x = silu(gate) * up, formed as the engine's SwiGLU (kShexpDown), from `x` (gate) and `u`.
constexpr int kFusedMaxRank = 8;
constexpr int64_t kFusedMaxOut = 8192;
template <typename XT, int R, bool SW>
__global__ void __launch_bounds__(256) lora_fused_small_kernel(const float* __restrict__ A, const float* __restrict__ BT,
                                                               const XT* __restrict__ x, const float* __restrict__ u,
                                                               int64_t ldx, float* __restrict__ y, int64_t ldy, int n_in,
                                                               int n_out, const int* __restrict__ on) {
    if (*on == 0) return;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const XT* xr = x + (int64_t) t * ldx;
    float p[R];
#pragma unroll
    for (int r = 0; r < R; ++r) p[r] = 0.0f;
    for (int k = tid; k < n_in; k += 256) {
        float xv;
        if constexpr (SW) {
            const float g = load_x(xr, k);
            xv = __fmul_rn(g / (1.0f + __expf(-g)), __ldg(u + (int64_t) t * ldx + k));
        } else {
            xv = load_x(xr, k);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) p[r] = fmaf(__ldg(A + (int64_t) r * n_in + k), xv, p[r]);
    }
    __shared__ float ws[8][R];
    __shared__ float c[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p[r] = __fadd_rn(p[r], __shfl_xor_sync(0xffffffffu, p[r], o));
        if (lane == 0) ws[warp][r] = p[r];
    }
    __syncthreads();
    if (tid < R) {
        float v = 0.0f;
        for (int w = 0; w < 8; ++w) v = __fadd_rn(v, ws[w][tid]);
        c[tid] = v;
    }
    __syncthreads();
    float* yr = y + (int64_t) t * ldy;
    for (int o = tid; o < n_out; o += 256) {
        float d = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) d = fmaf(__ldg(BT + (int64_t) r * n_out + o), c[r], d);
        yr[o] = __fadd_rn(yr[o], d);
    }
}

template <typename XT, bool SW>
void launch_fused_small(int R, const float* A, const float* BT, const XT* x, const float* u, int64_t ldx, float* y,
                        int64_t ldy, int n_in, int n_out, int64_t n, const int* on, cudaStream_t s) {
    switch (R) {
#define STRATA_LORA_FUSED(RR) case RR: lora_fused_small_kernel<XT, RR, SW><<<(unsigned) n, 256, 0, s>>>(A, BT, x, u, ldx, y, ldy, n_in, n_out, on); break;
    STRATA_LORA_FUSED(1) STRATA_LORA_FUSED(2) STRATA_LORA_FUSED(3) STRATA_LORA_FUSED(4)
    STRATA_LORA_FUSED(5) STRATA_LORA_FUSED(6) STRATA_LORA_FUSED(7) STRATA_LORA_FUSED(8)
#undef STRATA_LORA_FUSED
    default: throw std::runtime_error("lora: fused small path rank");
    }
}

bool capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

template <typename XT>
void apply(int64_t layer, const XT* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream) {
    if (!g_lora.covers(layer) || n < 1) return;
    DevTables& t = g_dev[cur_device()];
    if (!t.ready()) throw std::runtime_error("lora_apply: the adapter is not on this device (lora_replicate)");
    const LayerHost& h = g_host[(size_t) layer];
    const LayerDev& d = t.layers[(size_t) layer];
    const cudaStream_t s = (cudaStream_t) stream;
    if (ldx == 0) ldx = h.n_in;
    if (ldy == 0) ldy = h.n_out;
    const bool cap = capturing(s);
    if (cap && n > kLoraCaptureTokens) throw std::runtime_error("lora_apply: too many tokens for a captured call");
    if ((cap || n <= 4 * SMALL_N) && h.rank <= kFusedMaxRank && h.n_out <= kFusedMaxOut) {   // one launch
        launch_fused_small<XT, false>((int) h.rank, d.a, d.bt, x, nullptr, ldx, y, ldy, (int) h.n_in, (int) h.n_out, n, t.on, s);
        if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("lora_apply: launch failed");
        return;
    }
    if (cap || n <= 4 * SMALL_N) {
        for (int64_t t0 = 0; t0 < n; t0 += SMALL_N) {
            const int nb = (int) std::min<int64_t>(SMALL_N, n - t0);
            const XT* xt = x + t0 * ldx;
            float* yt = y + t0 * ldy;
            const int R = (int) h.rank, I = (int) h.n_in, O = (int) h.n_out;
            switch (nb) {
            case 1: launch_small<XT, 1>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, s); break;
            case 2: launch_small<XT, 2>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, s); break;
            case 3: launch_small<XT, 3>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, s); break;
            case 4: launch_small<XT, 4>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, s); break;
            case 5: launch_small<XT, 5>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, s); break;
            case 6: launch_small<XT, 6>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, s); break;
            case 7: launch_small<XT, 7>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, s); break;
            default: launch_small<XT, 8>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, s); break;
            }
        }
    } else {
        if (!g_on_host) return;   // eager: the host flag is the device flag
        float* hs = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_scratch_mu);
            Scratch& sc = t.scratch[s];
            if (sc.tokens < n) {   // only this stream uses it: what it queued must finish first
                cudaStreamSynchronize(s);
                cudaFree(sc.h);
                sc = Scratch{};
                if (cudaMalloc(&sc.h, (size_t) (kMaxSplits + 1) * n * g_lora.rank_max * sizeof(float)) != cudaSuccess)
                    throw std::runtime_error("lora_apply: scratch allocation failed");
                sc.tokens = n;
            }
            hs = sc.h;
        }
        // A x: rank fits one or two tiles across, so K is split until the GPU has blocks enough
        const int64_t tiles = ((h.rank + TILE - 1) / TILE) * ((n + TILE - 1) / TILE);
        const int64_t slabs = (h.n_in + TK - 1) / TK;
        const int splits = (int) std::max<int64_t>(1, std::min<int64_t>({(int64_t) kMaxSplits, (kSplitBlocks + tiles - 1) / tiles,
                                                                         slabs / 8}));
        const int kc = (int) (((slabs + splits - 1) / splits) * TK);
        const int64_t count = n * h.rank;
        float* hsum = hs + (int64_t) splits * count;
        const dim3 g1((unsigned) ((h.rank + TILE - 1) / TILE), (unsigned) ((n + TILE - 1) / TILE), (unsigned) splits);
        lora_tiled_kernel<XT, true><<<g1, TILE_THREADS, 0, s>>>(x, ldx, d.a, h.n_in, hs, h.rank, (int) n, (int) h.rank,
                                                               (int) h.n_in, kc, count, 0, t.on);
        lora_sum_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, s>>>(hs, splits, count, hsum, t.on);
        const dim3 g2((unsigned) ((h.n_out + TILE - 1) / TILE), (unsigned) ((n + TILE - 1) / TILE));
        lora_tiled_kernel<float, false><<<g2, TILE_THREADS, 0, s>>>(hsum, h.rank, d.bt, h.n_out, y, ldy, (int) n,
                                                                    (int) h.n_out, (int) h.rank, (int) h.rank, 0, 1, t.on);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("lora_apply: launch failed");
}

}  // namespace

const Lora& lora() { return g_lora; }

bool lora_upload(const std::vector<LoraLayerHost>& layers, std::string& err) {
    return lora_upload(layers, (int64_t) layers.size(), err);
}

bool lora_upload(const std::vector<LoraLayerHost>& layers, int64_t n_layers, std::string& err) {
    if (g_lora.loaded) { err = "lora: an adapter is already loaded"; return false; }
    if (n_layers < 1 || layers.size() % (size_t) n_layers != 0 ||
        layers.size() > (size_t) n_layers * (size_t) LoraTarget::kCount) {
        err = "lora: " + std::to_string(layers.size()) + " slots for " + std::to_string((long long) n_layers) + " layers";
        return false;
    }
    g_host.assign(layers.size(), LayerHost{});
    Lora l;
    l.n_layers = n_layers;
    l.adapted.assign(layers.size(), false);
    l.n_out.assign(layers.size(), 0);
    for (size_t i = 0; i < layers.size(); ++i) {
        const LoraLayerHost& src = layers[i];
        if (src.rank == 0) continue;
        if (src.rank < 0 || src.rank > kLoraMaxRank || src.n_in < 1 || src.n_out < 1 ||
            src.a.size() != (size_t) (src.rank * src.n_in) || src.b.size() != (size_t) (src.n_out * src.rank)) {
            err = "lora: bad tables for slot " + std::to_string(i);
            g_host.clear();
            return false;
        }
        LayerHost& h = g_host[i];
        h.rank = src.rank; h.n_in = src.n_in; h.n_out = src.n_out;
        h.a = src.a;
        h.bt.resize(src.b.size());
        for (int64_t o = 0; o < src.n_out; ++o)
            for (int64_t r = 0; r < src.rank; ++r) h.bt[(size_t) (r * src.n_out + o)] = src.b[(size_t) (o * src.rank + r)];
        h.swiglu = (int64_t) i / n_layers == (int64_t) LoraTarget::kShexpDown;
        l.adapted[i] = true;
        l.n_out[i] = src.n_out;
        l.rank_max = std::max(l.rank_max, src.rank);
    }
    if (l.rank_max == 0 && !g_ext_staged) { err = "lora: the adapter covers no projection"; g_host.clear(); return false; }
    g_on_host = true;
    if (!upload_here(err)) { g_host.clear(); return false; }
    l.loaded = true;
    g_lora = l;
    return true;
}

bool lora_add_rows(LoraTarget dst, LoraTarget src, const std::vector<int32_t>& rows, std::string& err) {
    if (!g_lora.covers(src)) return true;
    const int64_t ds = g_lora.slot(dst), ss = g_lora.slot(src);
    if (ds < 0 || ds >= (int64_t) g_host.size() || ds == ss) { err = "lora: no slot for the rows"; return false; }
    const LayerHost& sh = g_host[(size_t) ss];
    if (g_lora.covers(ds)) {
        if (g_host[(size_t) ds].n_out == (int64_t) rows.size()) return true;   // the same subset again (another drafter)
        err = "lora: the draft head's rows differ from the first drafter's";
        return false;
    }
    LayerHost h;
    h.rank = sh.rank; h.n_in = sh.n_in; h.n_out = (int64_t) rows.size();
    h.a = sh.a;
    h.bt.resize((size_t) (h.rank * h.n_out));
    for (int64_t i = 0; i < h.n_out; ++i) {
        const int32_t row = rows[(size_t) i];
        if (row < 0 || row >= sh.n_out) { err = "lora: row " + std::to_string(row) + " is past the head's " + std::to_string(sh.n_out); return false; }
        for (int64_t r = 0; r < h.rank; ++r) h.bt[(size_t) (r * h.n_out + i)] = sh.bt[(size_t) (r * sh.n_out + row)];
    }
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {   // every device that holds the tables gets this slot too
        DevTables& t = g_dev[d];
        if (!t.ready()) continue;
        cudaSetDevice(d);
        LayerDev& ld = t.layers[(size_t) ds];
        const bool ok = cudaMalloc(&ld.a, h.a.size() * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&ld.bt, h.bt.size() * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&ld.h, (size_t) SMALL_N * h.rank * sizeof(float)) == cudaSuccess &&
                        cudaMemcpy(ld.a, h.a.data(), h.a.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaMemcpy(ld.bt, h.bt.data(), h.bt.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok) {
            cudaSetDevice(prev);
            err = "lora: device allocation failed (draft head rows)";
            return false;
        }
    }
    cudaSetDevice(prev);
    g_host[(size_t) ds] = std::move(h);
    g_lora.adapted[(size_t) ds] = true;
    g_lora.n_out[(size_t) ds] = (int64_t) rows.size();
    return true;
}

bool lora_replicate(std::string& err) { return !g_lora.loaded || upload_here(err); }

void lora_set_enabled(bool on) {
    if (!g_lora.loaded || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (!g_dev[d].ready()) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the flag
        cudaMemcpy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool lora_enabled() { return g_lora.loaded && g_on_host; }

uint64_t lora_device_bytes(const std::vector<LoraLayerHost>& layers) {
    uint64_t b = sizeof(int);
    for (const LoraLayerHost& l : layers) b += (uint64_t) (l.a.size() + l.b.size() + SMALL_N * l.rank) * sizeof(float);
    return b;
}

uint64_t lora_device_bytes() {
    uint64_t b = sizeof(int);
    for (const LayerHost& l : g_host)
        b += (uint64_t) (l.a.size() + l.bt.size() + SMALL_N * l.rank + (l.swiglu ? kLoraCaptureTokens * l.n_in : 0)) * sizeof(float);
    for (const LoraExpertsHost& e : g_exp_host) b += (uint64_t) (e.a.size() + e.b.size()) * sizeof(float);
    b += (uint64_t) (g_embd_host.a.size() + g_embd_host.b.size()) * sizeof(float);
    return b;
}

void lora_apply(int64_t layer, const float* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream) {
    apply<float>(layer, x, ldx, n, y, ldy, stream);
}

void lora_apply_f16(int64_t layer, const uint16_t* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream) {
    apply<uint16_t>(layer, x, ldx, n, y, ldy, stream);
}

void lora_apply_swiglu(int64_t slot, const float* gate, const float* up, int64_t ld, int64_t n, float* y, int64_t ldy,
                       void* stream) {
    if (!g_lora.covers(slot) || n < 1) return;
    DevTables& t = g_dev[cur_device()];
    if (!t.ready()) throw std::runtime_error("lora_apply_swiglu: the adapter is not on this device (lora_replicate)");
    const LayerHost& h = g_host[(size_t) slot];
    const LayerDev& d = t.layers[(size_t) slot];
    if (!h.swiglu || d.sx == nullptr) throw std::runtime_error("lora_apply_swiglu: the slot is not a SwiGLU input");
    const cudaStream_t s = (cudaStream_t) stream;
    if (ld == 0) ld = h.n_in;
    if (ldy == 0) ldy = h.n_out;
    if (n <= kLoraCaptureTokens && h.rank <= kFusedMaxRank && h.n_out <= kFusedMaxOut) {   // one launch, SwiGLU on the fly
        launch_fused_small<float, true>((int) h.rank, d.a, d.bt, gate, up, ld, y, ldy, (int) h.n_in, (int) h.n_out, n, t.on, s);
        if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("lora_apply_swiglu: launch failed");
        return;
    }
    if (n > kLoraCaptureTokens && !capturing(s)) {   // the prompt path: every row at once through a per-stream buffer
        if (!g_on_host) return;
        float* sx = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_scratch_mu);
            Scratch& sc = t.sx_big[s];
            if (sc.tokens < n * h.n_in) {   // only this stream uses it: what it queued must finish first
                cudaStreamSynchronize(s);
                cudaFree(sc.h);
                sc = Scratch{};
                if (cudaMalloc(&sc.h, (size_t) (n * h.n_in) * sizeof(float)) != cudaSuccess)
                    throw std::runtime_error("lora_apply_swiglu: scratch allocation failed");
                sc.tokens = n * h.n_in;
            }
            sx = sc.h;
        }
        const int64_t count = n * h.n_in;
        lora_swiglu_rows_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, s>>>(gate, up, ld, (int) h.n_in, count, sx, t.on);
        apply<float>(slot, sx, h.n_in, n, y, ldy, stream);
        return;
    }
    // kLoraCaptureTokens rows at a time through the slot's own buffer: stream-ordered, so a chunk's apply has read
    // the buffer before the next chunk's SwiGLU writes it
    for (int64_t t0 = 0; t0 < n; t0 += kLoraCaptureTokens) {
        const int64_t nb = std::min<int64_t>(kLoraCaptureTokens, n - t0);
        const int64_t count = nb * h.n_in;
        lora_swiglu_rows_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, s>>>(gate + t0 * ld, up + t0 * ld, ld,
                                                                                (int) h.n_in, count, d.sx, t.on);
        apply<float>(slot, d.sx, h.n_in, nb, y + t0 * ldy, ldy, stream);
    }
}

bool lora_stage_ext(const std::vector<LoraExpertsHost>& experts, const LoraEmbdHost& embd, std::string& err) {
    if (g_lora.loaded) { err = "lora: stage the extensions before lora_upload"; return false; }
    for (size_t l = 0; l < experts.size(); ++l) {
        const LoraExpertsHost& e = experts[l];
        if (e.rank == 0) continue;
        if (e.rank < 0 || e.rank > kLoraExtMaxRank || e.n_expert < 1 || e.n_ff < 1 || e.n_embd < 1 ||
            e.a.size() != (size_t) (e.n_expert * e.rank * e.n_ff) || e.b.size() != (size_t) (e.n_embd * e.rank)) {
            err = "lora: bad routed-expert tables for layer " + std::to_string(l);
            return false;
        }
    }
    if (embd.rank != 0 && (embd.rank < 0 || embd.rank > kLoraExtMaxRank || embd.a.size() != (size_t) (embd.n_vocab * embd.rank) ||
                           embd.b.size() != (size_t) (embd.n_embd * embd.rank))) {
        err = "lora: bad token-embedding tables";
        return false;
    }
    g_exp_host = experts;
    g_embd_host = embd;
    bool any = embd.rank > 0;
    for (const LoraExpertsHost& e : experts) any = any || e.rank > 0;
    g_ext_staged = any;
    return true;
}

bool lora_covers_experts(int64_t layer) {
    return g_lora.loaded && layer >= 0 && layer < (int64_t) g_exp_host.size() && g_exp_host[(size_t) layer].rank > 0;
}
bool lora_covers_any_experts() {
    if (!g_lora.loaded) return false;
    for (const LoraExpertsHost& e : g_exp_host)
        if (e.rank > 0) return true;
    return false;
}
bool lora_ext_loaded() {
    if (!g_lora.loaded) return false;
    if (g_ext_staged) return true;
    for (int64_t l = 0; l < g_lora.n_layers; ++l)
        if (g_lora.covers(LoraTarget::kPleValue, l) || g_lora.covers(LoraTarget::kShexpDown, l)) return true;
    return false;
}
bool lora_covers_embd() { return g_lora.loaded && g_embd_host.rank > 0; }

void lora_embd_apply(const int32_t* tokens, int64_t n, float* x, int64_t ldx, void* stream) {
    lora_embd_apply_one(tokens, -1, n, x, ldx, stream);
}

void lora_embd_apply_one(const int32_t* tokens, int64_t token, int64_t n, float* x, int64_t ldx, void* stream) {
    if (!lora_covers_embd() || n < 1) return;
    const ExtDev& e = g_ext[cur_device()];
    const DevTables& t = g_dev[cur_device()];
    if (!e.ready || !t.ready()) throw std::runtime_error("lora_embd_apply: the adapter is not on this device (lora_replicate)");
    if (ldx == 0) ldx = g_embd_host.n_embd;
    const dim3 grid((unsigned) ((g_embd_host.n_embd + 255) / 256), (unsigned) n);
    const cudaStream_t s = (cudaStream_t) stream;
    const int V = (int) g_embd_host.n_vocab, N = (int) g_embd_host.n_embd;
    switch (g_embd_host.rank) {
#define STRATA_LORA_EMBD(R) case R: lora_embd_kernel<R><<<grid, 256, 0, s>>>(e.embd_a, e.embd_b, tokens, V, N, x, ldx, t.on, (int) token); break;
    STRATA_LORA_EMBD(1) STRATA_LORA_EMBD(2) STRATA_LORA_EMBD(3) STRATA_LORA_EMBD(4)
    STRATA_LORA_EMBD(5) STRATA_LORA_EMBD(6) STRATA_LORA_EMBD(7) STRATA_LORA_EMBD(8)
#undef STRATA_LORA_EMBD
    default: throw std::runtime_error("lora_embd_apply: rank");
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("lora_embd_apply: launch failed");
}

void lora_experts_apply(int64_t layer, const int32_t* ids, const float* gate, const float* up, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst, int64_t cap_entries, float* out, int64_t ldo,
                        void* stream) {
    if (!lora_covers_experts(layer) || cap_entries < 1) return;
    const ExtDev& e = g_ext[cur_device()];
    const DevTables& t = g_dev[cur_device()];
    if (!e.ready || !t.ready()) throw std::runtime_error("lora_experts_apply: the adapter is not on this device (lora_replicate)");
    const LoraExpertsHost& h = g_exp_host[(size_t) layer];
    if (ldo == 0) ldo = h.n_embd;
    const cudaStream_t s = (cudaStream_t) stream;
    const float* A = e.exp_a[(size_t) layer];
    const float* B = e.exp_b[(size_t) layer];
    const int F = (int) h.n_ff, N = (int) h.n_embd, X = (int) h.n_expert;
    switch (h.rank) {
#define STRATA_LORA_EXP(R) case R: lora_experts_kernel<R><<<(unsigned) cap_entries, 256, 0, s>>>(A, B, ids, gate, up, grp_start, n_groups, ent_dst, F, N, X, out, ldo, t.on); break;
    STRATA_LORA_EXP(1) STRATA_LORA_EXP(2) STRATA_LORA_EXP(3) STRATA_LORA_EXP(4)
    STRATA_LORA_EXP(5) STRATA_LORA_EXP(6) STRATA_LORA_EXP(7) STRATA_LORA_EXP(8)
#undef STRATA_LORA_EXP
    default: throw std::runtime_error("lora_experts_apply: rank");
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("lora_experts_apply: launch failed");
}

void lora_experts_apply_i8(int64_t layer, const int32_t* ids, const int32_t* slot, int64_t n_pairs, const void* ha,
                           float* dm, int64_t ldo, int64_t skip_lo, int64_t skip_hi, void* stream) {
    if (!lora_covers_experts(layer) || n_pairs < 1) return;
    const ExtDev& e = g_ext[cur_device()];
    const DevTables& t = g_dev[cur_device()];
    if (!e.ready || !t.ready()) throw std::runtime_error("lora_experts_apply_i8: the adapter is not on this device (lora_replicate)");
    const LoraExpertsHost& h = g_exp_host[(size_t) layer];
    if (h.n_ff % 64 != 0) throw std::runtime_error("lora_experts_apply_i8: n_ff is not a multiple of 64");
    if (ldo == 0) ldo = h.n_embd;
    const int64_t h_ld = h.n_ff / 64 * 80;
    const cudaStream_t s = (cudaStream_t) stream;
    const float* A = e.exp_a[(size_t) layer];
    const float* B = e.exp_b[(size_t) layer];
    const uint8_t* H = (const uint8_t*) ha;
    const int F = (int) h.n_ff, N = (int) h.n_embd, X = (int) h.n_expert;
    switch (h.rank) {
#define STRATA_LORA_EXP8(R) case R: lora_experts_i8_kernel<R><<<(unsigned) n_pairs, 256, 0, s>>>(A, B, ids, slot, H, h_ld, F, N, X, dm, ldo, skip_lo, skip_hi, t.on); break;
    STRATA_LORA_EXP8(1) STRATA_LORA_EXP8(2) STRATA_LORA_EXP8(3) STRATA_LORA_EXP8(4)
    STRATA_LORA_EXP8(5) STRATA_LORA_EXP8(6) STRATA_LORA_EXP8(7) STRATA_LORA_EXP8(8)
#undef STRATA_LORA_EXP8
    default: throw std::runtime_error("lora_experts_apply_i8: rank");
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("lora_experts_apply_i8: launch failed");
}

void lora_experts_host(int64_t layer, int64_t expert, const float* h, float* out) {
    if (!g_on_host || !lora_covers_experts(layer)) return;
    const LoraExpertsHost& e = g_exp_host[(size_t) layer];
    if (expert < 0 || expert >= e.n_expert) return;
    float c[kLoraExtMaxRank];
    lora_expert_coef(e.a.data() + expert * e.rank * e.n_ff, h, e.n_ff, (int) e.rank, c);
    lora_expert_rows(e.b.data(), c, (int) e.rank, out, 0, e.n_embd);
}

bool lora_experts_host_tables(int64_t layer, int64_t expert, const float*& a, const float*& b, int& rank) {
    if (!g_on_host || !lora_covers_experts(layer)) return false;
    const LoraExpertsHost& e = g_exp_host[(size_t) layer];
    if (expert < 0 || expert >= e.n_expert) return false;
    a = e.a.data() + expert * e.rank * e.n_ff;
    b = e.b.data();
    rank = (int) e.rank;
    return true;
}

LoraExpertScope::LoraExpertScope(int64_t layer, const int32_t* ids) { t_scope_layer = layer; t_scope_ids = ids; }
LoraExpertScope::~LoraExpertScope() { t_scope_layer = -1; t_scope_ids = nullptr; }
bool lora_expert_scope(int64_t& layer, const int32_t*& ids) {
    if (t_scope_layer < 0 || t_scope_ids == nullptr) return false;
    layer = t_scope_layer;
    ids = t_scope_ids;
    return true;
}

LoraShexpScope::LoraShexpScope(int64_t layer) { t_shexp_layer = layer; }
LoraShexpScope::~LoraShexpScope() { t_shexp_layer = -1; }
int64_t lora_shexp_slot() {
    if (t_shexp_layer < 0 || !g_lora.covers(LoraTarget::kShexpDown, t_shexp_layer)) return -1;
    return g_lora.slot(LoraTarget::kShexpDown, t_shexp_layer);
}

int64_t lora_ple_slot() {
    if (!g_lora.loaded) return -1;
    for (int64_t l = 0; l < g_lora.n_layers; ++l)
        if (g_lora.covers(LoraTarget::kPleValue, l)) return g_lora.slot(LoraTarget::kPleValue, l);
    return -1;
}

}  // namespace strata::kernels
