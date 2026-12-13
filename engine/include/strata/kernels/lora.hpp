// include/strata/kernels/lora.hpp - a LoRA adapter on the mixer's output projections: the engine's side of
// llama.cpp's `llama_adapter_lora` (`--lora` / `--lora-scaled`), for the two projections whose input is the
// mixer's output and whose output is the layer's residual write:
//
//   GDN layers:  ssm_out.weight       (ssm_value_dim -> n_embd)
//   QSA layers:  attn_output.weight   (n_head * head_dim -> n_embd)
//   and the QSA layers' attn_q / attn_k / attn_v (n_embd -> their rows; PEFT's q/k/v_proj), on the mixer's output
//
// For layer l with an adapter there, the projection's output y = W x becomes
//
//   y <- y + s B (A x)        A = lora_a (rank x n_in), B = lora_b (n_out x rank), s = scale * alpha / rank
//
// exactly llama.cpp's `llm_build_lora_mm` (alpha 0: s = scale).  The same holds for the output head (`output.weight`,
// n_embd -> n_vocab, on the final mixer's output that the head reads): its slot follows the layers' (LoraTarget).
// Several files are summed: their ranks are stacked,
// each B already multiplied by its own s.  A and B stay fp32 on every device that runs the layer (tens of MB), the
// products are fp32.  Off unless an adapter is loaded; a loaded one is switched per request through a device flag,
// so the captured graphs are the same either way.  With the flag off the projection's output is untouched: the
// result is bit-identical to the engine without an adapter, EXCEPT with the routed / shared expert targets below
// loaded: their kernel choices stay (the decode experts keep FP32 gate / up instead of the fused em 8 launch, the
// shared expert is not folded in as a 9th route), so an off request then matches only to rounding.  Without --lora
// nothing of this runs.  The MTP draft layer never has an adapter of its own (it drafts; the verified tokens are the
// adapted model's); it reads the token embedding through the same gather, so a token_embd adapter reaches it too.
//
// Beyond the slots (loader in program/generate.cpp, hooks named at each function below): the shared expert's down
// (kShexpDown), the PLE value (kPleValue), the routed experts' down (lora_experts_*: decode / verify GPU groups,
// the host pool, the prompt path's fused int8 kernels) and the token embedding (lora_embd_*).  A prompt path without a
// hook (the layer-major walk, MMQ / FP16 expert layers) declines or stops with an error rather than drop them.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {

/// One layer's adapter as the loader builds it (host): `a` rank x n_in, `b` n_out x rank, B already scaled.
struct LoraLayerHost {
    int64_t rank = 0, n_in = 0, n_out = 0;
    std::vector<float> a, b;
    bool stack(int64_t in, int64_t out, int64_t r, float s, const std::vector<float>& add_a, const std::vector<float>& add_b);
};

/// Largest summed rank of one layer (a block holds a chunk of tokens' A x in shared memory).
constexpr int64_t kLoraMaxRank = 512;
/// Tokens a call may pass while its stream is being captured (the decode and verify windows); a longer call (the
/// prompt path, eager) uses a scratch grown on demand.
constexpr int64_t kLoraCaptureTokens = 64;

inline bool LoraLayerHost::stack(int64_t in, int64_t out, int64_t r, float s,
                                 const std::vector<float>& add_a, const std::vector<float>& add_b) {
    const int64_t r0 = rank, rn = r0 + r;
    if (rn > kLoraMaxRank) return false;
    n_in = in;
    n_out = out;
    a.insert(a.end(), add_a.begin(), add_a.end());
    std::vector<float> nb((size_t) (out * rn));
    for (int64_t i = 0; i < out; ++i) {
        for (int64_t k = 0; k < r0; ++k) nb[(size_t) (i * rn + k)] = b[(size_t) (i * r0 + k)];
        for (int64_t k = 0; k < r; ++k) nb[(size_t) (i * rn + r0 + k)] = s * add_b[(size_t) (i * r + k)];
    }
    b = std::move(nb);
    rank = rn;
    return true;
}

/// What a table slot adapts.  Slot `target * n_layers + layer`: target 0 keeps the slot = the layer (the mixer's
/// output projection, ssm_out / attn_output), the output head is one slot, lora_slot(LoraTarget::kHead).
enum class LoraTarget : int64_t {
    kMixerOut = 0,   ///< blk.<l>.ssm_out.weight (GDN) / blk.<l>.attn_output.weight (QSA)
    kHead = 1,       ///< output.weight (n_embd -> n_vocab), layer 0 only
    kDraftHead = 2,  ///< the MTP draft head's rows of output.weight (its token subset), made by lora_add_rows
    kAttnQ = 3,      ///< blk.<l>.attn_q.weight (QSA: n_embd -> n_head * 2 * head_dim, the q|gate rows), on the mixer's output
    kAttnK = 4,      ///< blk.<l>.attn_k.weight (QSA: n_embd -> n_head_kv * head_dim)
    kAttnV = 5,      ///< blk.<l>.attn_v.weight (QSA: n_embd -> n_head_kv * head_dim)
    kPleValue = 6,   ///< blk.<l>.ple_value.weight (the PLE layer: n_embd -> n_embd, on the gathered n-gram embedding)
    kShexpDown = 7,  ///< blk.<l>.ffn_down_shexp.weight (n_ff_shexp -> n_embd, on silu(gate) * up: lora_apply_swiglu)
    kCount = 8,
};

struct Lora {
    bool loaded = false;
    int64_t rank_max = 0;          ///< the largest summed rank of any slot
    int64_t n_layers = 0;          ///< slots per target
    std::vector<bool> adapted;     ///< per slot: an adapter there
    std::vector<int64_t> n_out;    ///< per slot: the rows it adds to (0 where none)
    /// Slot `slot` (a layer's output projection, see LoraTarget) is followed by the adapter.  Decided at load time,
    /// never per request: it adds kernels to the graphs, so the graphs depend on it.
    bool covers(int64_t slot) const { return loaded && slot >= 0 && slot < (int64_t) adapted.size() && adapted[(size_t) slot]; }
    int64_t slot(LoraTarget t, int64_t layer = 0) const { return (int64_t) t * n_layers + layer; }
    bool covers(LoraTarget t, int64_t layer = 0) const { return loaded && covers(slot(t, layer)); }
};

/// The loaded adapter (empty until `lora_upload`).
const Lora& lora();

/// Upload the adapter built by the loader (`slots` has n_layers * k entries, k <= LoraTarget::kCount, laid out as
/// LoraTarget says; rank 0 = none there).  Starts ON.  Once, before any graph is captured (the graphs hold the
/// tables' addresses).  The first form: the mixers' output projections only (n_layers = slots.size()).
bool lora_upload(const std::vector<LoraLayerHost>& slots, std::string& err);
bool lora_upload(const std::vector<LoraLayerHost>& slots, int64_t n_layers, std::string& err);

/// A slot whose B is `src`'s rows `rows` (A the same): the MTP draft head, which reads a subset of output.weight's rows,
/// gets the head's adapter on the same rows.  No-op (true) when `src` is not covered.  Before any graph that applies
/// `dst` is captured; again with the same rows is a no-op.
bool lora_add_rows(LoraTarget dst, LoraTarget src, const std::vector<int32_t>& rows, std::string& err);

/// A layer split: put the loaded adapter's tables on the CURRENT device too (lora_apply uses the tables of the
/// device it runs on).  No-op without an adapter or when this device has them already.
bool lora_replicate(std::string& err);

/// The per-request switch, on every device that holds the adapter.  Synchronizes them when it changes, so call
/// it between requests.
void lora_set_enabled(bool on);
bool lora_enabled();

/// Device bytes of the tables on one device (the VRAM a layer split's stage pays for them).
uint64_t lora_device_bytes();
/// The same for tables the loader built, before anything is uploaded (a layer split's VRAM estimate).
uint64_t lora_device_bytes(const std::vector<LoraLayerHost>& layers);

/// y[t * ldy + o] += s B (A x[t * ldx + :]) for t < n, o < n_out, gated by the device flag (off: nothing written).
/// `layer` is the slot (Lora::slot; a layer's own number for its mixer output).  No-op for a slot the adapter does not cover.  ldx / ldy 0 = dense rows.  Capturable for n <= kLoraCaptureTokens
/// (two kernels per 8 tokens through the layer's own scratch, the second a programmatic dependent launch where
/// the device has it; no host sync); a longer eager call runs two tiled
/// products through a per-stream scratch grown on demand.
void lora_apply(int64_t layer, const float* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream);
/// The same with x as FP16 bits (the prompt path's gated attention, `attn_h`).
void lora_apply_f16(int64_t layer, const uint16_t* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream);
/// The same with x = silu(gate) * up, formed exactly as the engine's SwiGLU (__fmul_rn of g / (1 + __expf(-g)) and
/// up), from the FP32 gate and up BEFORE the down projection quantizes them: the shared expert's down
/// (LoraTarget::kShexpDown).  ld: the stride of a token's gate / up rows (0 = n_in).  Capturable for any n (the layer's
/// own buffer, kLoraCaptureTokens tokens at a time).
void lora_apply_swiglu(int64_t slot, const float* gate, const float* up, int64_t ld, int64_t n, float* y, int64_t ldy,
                       void* stream);

// ---- Targets the slot table cannot hold (an adapter with them is only taken whole: the loader refuses a file with a
// target no hook covers).  Both read the same per-request device flag as the slots; off, nothing is written.
//
// Routed experts (blk.<l>.ffn_down_exps.weight): expert e's down projection W_e becomes W_e + s B A_e, A_e = rank x n_ff
// per expert, B = n_embd x rank SHARED by the layer's experts (the loader refuses per-expert B).  The delta is added to
// the expert's own output row BEFORE the router weight: the combine then weights it exactly once, whichever path (the
// GPU's VRAM or PCIe groups, the host pool) ran the expert.
//
// Token embedding (token_embd.weight): row t of the embedding gets s B A[:, token]; A is stored token-major.
struct LoraExpertsHost {
    int64_t n_expert = 0, n_ff = 0, n_embd = 0, rank = 0;   ///< rank 0: the layer has none
    std::vector<float> a;   ///< n_expert x rank x n_ff
    std::vector<float> b;   ///< n_embd x rank, already scaled
};
struct LoraEmbdHost {
    int64_t n_vocab = 0, n_embd = 0, rank = 0;              ///< rank 0: none
    std::vector<float> a;   ///< n_vocab x rank (token-major)
    std::vector<float> b;   ///< n_embd x rank, already scaled
};
/// Largest rank of the two extensions (a block keeps one entry's A_e h in registers).
constexpr int64_t kLoraExtMaxRank = 8;
/// Before lora_upload (which then uploads these too, on every device lora_replicate reaches).  `experts` has one entry
/// per layer (rank 0 = none).
bool lora_stage_ext(const std::vector<LoraExpertsHost>& experts, const LoraEmbdHost& embd, std::string& err);
bool lora_covers_experts(int64_t layer);
bool lora_covers_any_experts();
bool lora_covers_embd();
/// Any target beyond PR 9065's projections (routed / shared experts, the PLE value, the embedding): the paths that do not
/// hook them (the prompt path's layer-major walk) step aside.
bool lora_ext_loaded();

/// x[t * ldx + :] += s B A[:, tokens[t]] for t < n (device tokens; ldx 0 = n_embd).  No-op without an embedding adapter.
void lora_embd_apply(const int32_t* tokens, int64_t n, float* x, int64_t ldx, void* stream);
/// The same; tokens null: every row is `token` (a host id: a one-row gather).
void lora_embd_apply_one(const int32_t* tokens, int64_t token, int64_t n, float* x, int64_t ldx, void* stream);

/// A routed-expert call (native_expert_grouped's groups): for each entry i in [grp_start[0], grp_start[*n_groups]),
/// expert = ids[ent_dst[i]] (ent_dst is the routing index t * k + j, `ids` the router's [T, k]), h = silu(gate[i]) *
/// up[i] (FP32 rows of n_ff), out[ent_dst[i] * ldo + :] += s B (A_expert h).  cap_entries bounds the grid.
void lora_experts_apply(int64_t layer, const int32_t* ids, const float* gate, const float* up, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst, int64_t cap_entries, float* out, int64_t ldo,
                        void* stream);
/// The prompt path's fused experts: H as their int8 rows (64 codes + float4 {d0, d1, sum0, sum1} per 64 values, the
/// row of pair i at slot[i]); pair i (routing index t * k + j, `ids` [n_pairs]) adds s B (A_ids[i] h) to dm[slot[i]].
/// Rows in [skip_lo, skip_hi) are skipped (the CPU's share, which the pool adapts itself).  h here is the int8 H the
/// down projection itself reads.
void lora_experts_apply_i8(int64_t layer, const int32_t* ids, const int32_t* slot, int64_t n_pairs, const void* ha,
                           float* dm, int64_t ldo, int64_t skip_lo, int64_t skip_hi, void* stream);
/// The host pool: out[0, n_embd) += s B (A_expert h), h the FP32 silu(gate) * up row the pool quantizes for its down.
void lora_experts_host(int64_t layer, int64_t expert, const float* h, float* out);
/// The host pool's tables for one expert (false: the request has the adapter off, or the layer has none).  A_e is
/// rank x n_ff, B n_embd x rank; the pool applies them with lora_expert_math.hpp.
bool lora_experts_host_tables(int64_t layer, int64_t expert, const float*& a, const float*& b, int& rank);

/// The routed call's identity for native_expert_grouped, which sees only blob pointers: set around the call by the
/// callers whose layer is a model layer (not the MTP draft layer).  A graph captures the launch with the values set.
struct LoraExpertScope {
    LoraExpertScope(int64_t layer, const int32_t* ids);
    ~LoraExpertScope();
};
/// The scope in force (false: none, the call is not adapted).
bool lora_expert_scope(int64_t& layer, const int32_t*& ids);
/// The same for the shared expert's kernels (shared_expert / shared_expert_multi take no layer).
struct LoraShexpScope {
    explicit LoraShexpScope(int64_t layer);
    ~LoraShexpScope();
};
/// The kShexpDown slot of the scope's layer, -1 when there is none or it is not adapted.
int64_t lora_shexp_slot();
/// The adapted kPleValue slot (the model has one PLE layer), -1 for none: ple_block, which takes no layer, adds it to
/// the value projection it runs itself (a caller that hands it pre_value adds it to that).
int64_t lora_ple_slot();

}  // namespace strata::kernels
