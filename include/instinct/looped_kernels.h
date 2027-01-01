#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace instinct {

// Scaled BF16 embedding lookup: out[t, c] = table[tokens[t], c] * scale.
void launch_scaled_embedding_bf16(const std::int32_t* tokens, const __nv_bfloat16* table,
                                  __nv_bfloat16* output, int token_count, int hidden_size,
                                  float scale, cudaStream_t stream);

// Deterministic Philox-4x32-10 truncated-normal N(0, sqrt(2/5)) clipped to [-3*std, 3*std]
// indexed by (batch_index, positions[batch_index], dim) so prefill and decode match identically.
// Set same_sequence=true for multi-token speculative verification of sequence 0.
void launch_init_state_bf16(__nv_bfloat16* state, const std::int32_t* positions,
                            int rows, int hidden_size, std::uint64_t seed,
                            bool sequential_positions, cudaStream_t stream,
                            bool same_sequence = false);

// Vectorized BF16 RMSNorm (FP32 accumulation): out = rmsnorm(in) * weight.
void launch_rmsnorm_bf16(const __nv_bfloat16* input, const __nv_bfloat16* weight,
                         __nv_bfloat16* output, int rows, int hidden_size,
                         float epsilon, cudaStream_t stream);

// Fused Sandwich residual RMSNorm: x = rmsnorm(x + update) * weight (in-place on x).
void launch_sandwich_residual_rmsnorm_bf16(__nv_bfloat16* x, const __nv_bfloat16* update,
                                           const __nv_bfloat16* weight, int rows,
                                           int hidden_size, float epsilon, cudaStream_t stream);

// Vectorized BF16 in-place addition: dst += src.
void launch_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src,
                     std::int64_t elements, cudaStream_t stream);

// Fused SwiGLU on packed [rows, 2 * d_ff] gate_up matrix: out[r, c] = silu(gu[r, c]) * gu[r, d_ff + c].
void launch_silu_mul_packed_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* output,
                                 int rows, int intermediate_size, cudaStream_t stream);

// Fused Q/K bias + interleaved YaRN RoPE + paged KV cache write (BF16 KV cache).
// qkv has shape [rows, q_size + 2 * kv_size]; writes rotated Q to q_out [rows, q_size].
void launch_qkv_bias_yarn_rope_kv_bf16(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_bias, const __nv_bfloat16* k_bias,
    const float* rope_cos, const float* rope_sin, __nv_bfloat16* q_out,
    __nv_bfloat16* kv_cache, const std::int32_t* positions, const std::int32_t* block_tables,
    int rows, int query_heads, int kv_heads, int head_dim, int max_blocks, int block_tokens,
    int kv_layer, int total_kv_layers, bool is_prefill, cudaStream_t stream);

// Same as above, but writes symmetric per-head-token INT8 KV + FP16 scale.
void launch_qkv_bias_yarn_rope_kv_int8(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_bias, const __nv_bfloat16* k_bias,
    const float* rope_cos, const float* rope_sin, __nv_bfloat16* q_out,
    std::int8_t* kv_cache_int8, half* kv_scales, const std::int32_t* positions,
    const std::int32_t* block_tables, int rows, int query_heads, int kv_heads, int head_dim,
    int max_blocks, int block_tokens, int kv_layer, int total_kv_layers, bool is_prefill,
    cudaStream_t stream);

// Shared-KV odd loop: Q bias + interleaved YaRN RoPE on Q only [rows, q_size].
void launch_q_bias_yarn_rope_bf16(
    __nv_bfloat16* q, const __nv_bfloat16* q_bias, const float* rope_cos, const float* rope_sin,
    const std::int32_t* positions, int rows, int query_heads, int head_dim,
    bool is_prefill, cudaStream_t stream);

// Online-softmax paged GQA decode attention (no max-context shared-mem ceiling, supports 8K+).
// Works for both BF16 KV (kv_cache_int8 == nullptr) and INT8 KV (kv_cache_bf16 == nullptr).
void launch_paged_gqa_decode_bf16(
    const __nv_bfloat16* query, const __nv_bfloat16* kv_cache_bf16,
    const std::int8_t* kv_cache_int8, const half* kv_scales, __nv_bfloat16* output,
    const std::int32_t* context_lengths, const std::int32_t* block_tables,
    int batch, int query_heads, int kv_heads, int head_dim, int max_blocks,
    int block_tokens, int kv_layer, int total_kv_layers, cudaStream_t stream);

// FlashDecoding Split-K + 4:1 GQA head-group paged decode attention (supports BF16 or INT8 KV).
// partial_out: [batch, query_heads, num_splits, head_dim] float
// partial_m/l: [batch, query_heads, num_splits] float
void launch_splitk_paged_gqa_decode_bf16(
    const __nv_bfloat16* query, const __nv_bfloat16* kv_cache_bf16,
    const std::int8_t* kv_cache_int8, const half* kv_scales,
    float* partial_out, float* partial_m, float* partial_l, __nv_bfloat16* output,
    const std::int32_t* context_lengths, const std::int32_t* block_tables,
    int batch, int query_heads, int kv_heads, int head_dim, int max_blocks,
    int block_tokens, int kv_layer, int total_kv_layers, int num_splits, cudaStream_t stream);

// Online-softmax causal paged GQA prefill attention (supports 8K+, BF16 or INT8 KV).
void launch_paged_gqa_prefill_bf16(
    const __nv_bfloat16* query, const __nv_bfloat16* kv_cache_bf16,
    const std::int8_t* kv_cache_int8, const half* kv_scales, __nv_bfloat16* output,
    const std::int32_t* block_table, int rows, int query_heads, int kv_heads, int head_dim,
    int block_tokens, int kv_layer, int total_kv_layers, cudaStream_t stream);

// O(1) learned HaltingGate probability for a batch of final_norm(state) rows -> float prob[batch].
void launch_halting_gate_bf16(const __nv_bfloat16* normed_state, const __nv_bfloat16* weight,
                              const __nv_bfloat16* bias, float* prob_out,
                              int batch, int hidden_size, cudaStream_t stream);

// Argmax over [batch, vocab_size] BF16 logits.
void launch_argmax_bf16(const __nv_bfloat16* logits, std::int32_t* tokens,
                        int batch, int vocab_size, cudaStream_t stream);

}  // namespace instinct
