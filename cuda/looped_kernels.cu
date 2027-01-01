#include "instinct/looped_kernels.h"

#include "instinct/cuda_utils.h"
#include "instinct/error.h"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace instinct {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxHeadDim = 128;
constexpr int kMaxBlockTokens = 32;

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffU, value, offset);
  }
  return value;
}

__device__ __forceinline__ float block_sum(float value) {
  __shared__ float warps[32];
  __shared__ float result;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_sum(value);
  if (lane == 0) warps[warp] = value;
  __syncthreads();
  float v = threadIdx.x < (blockDim.x >> 5) ? warps[lane] : 0.0F;
  if (warp == 0) {
    v = warp_sum(v);
    if (lane == 0) result = v;
  }
  __syncthreads();
  return result;
}

__device__ __forceinline__ float warp_max(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffU, value, offset));
  }
  return value;
}

// Philox-4x32-10 stateless PRNG for exact deterministic truncated-normal initial state s_0.
__device__ __forceinline__ void philox_round(std::uint32_t& c0, std::uint32_t& c1,
                                             std::uint32_t& c2, std::uint32_t& c3,
                                             std::uint32_t k0, std::uint32_t k1) {
  constexpr std::uint32_t kM0 = 0xD2511F53U;
  constexpr std::uint32_t kM1 = 0xCD9E8D57U;
  const std::uint64_t p0 = static_cast<std::uint64_t>(kM0) * c0;
  const std::uint64_t p1 = static_cast<std::uint64_t>(kM1) * c2;
  const std::uint32_t hi0 = static_cast<std::uint32_t>(p0 >> 32U);
  const std::uint32_t lo0 = static_cast<std::uint32_t>(p0);
  const std::uint32_t hi1 = static_cast<std::uint32_t>(p1 >> 32U);
  const std::uint32_t lo1 = static_cast<std::uint32_t>(p1);
  c0 = hi1 ^ c1 ^ k0;
  c1 = lo1;
  c2 = hi0 ^ c3 ^ k1;
  c3 = lo0;
}

__device__ __forceinline__ float philox_uniform(std::uint64_t seed, std::uint32_t row_id,
                                                std::uint32_t pos, std::uint32_t col) {
  std::uint32_t c0 = col;
  std::uint32_t c1 = pos;
  std::uint32_t c2 = row_id;
  std::uint32_t c3 = 0x9E3779B9U;
  std::uint32_t k0 = static_cast<std::uint32_t>(seed & 0xffffffffULL);
  std::uint32_t k1 = static_cast<std::uint32_t>(seed >> 32U);
  for (int r = 0; r < 10; ++r) {
    philox_round(c0, c1, c2, c3, k0, k1);
    k0 += 0x9E3779B9U;
    k1 += 0xBB67AE85U;
  }
  // Map uint32 to (0, 1) open interval.
  return (static_cast<float>(c0 >> 8U) + 0.5F) * (1.0F / 16777216.0F);
}

__global__ void scaled_embedding_bf16_kernel(const std::int32_t* tokens,
                                             const __nv_bfloat16* table,
                                             __nv_bfloat16* output, int token_count,
                                             int hidden_size, float scale) {
  const auto idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto total = static_cast<std::int64_t>(token_count) * hidden_size;
  if (idx < total) {
    const int tok_idx = static_cast<int>(idx / hidden_size);
    const int col = static_cast<int>(idx % hidden_size);
    const float v =
        __bfloat162float(table[static_cast<std::int64_t>(tokens[tok_idx]) * hidden_size + col]);
    output[idx] = __float2bfloat16(v * scale);
  }
}

__global__ void init_state_bf16_kernel(__nv_bfloat16* state, const std::int32_t* positions,
                                       int rows, int hidden_size, std::uint64_t seed,
                                       bool sequential_positions, bool same_sequence) {
  const auto idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto total = static_cast<std::int64_t>(rows) * hidden_size;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / hidden_size);
  const int col = static_cast<int>(idx % hidden_size);
  const std::uint32_t pos =
      sequential_positions ? static_cast<std::uint32_t>(row)
                           : static_cast<std::uint32_t>(positions[row]);
  const std::uint32_t seq_id =
      (sequential_positions || same_sequence) ? 0U : static_cast<std::uint32_t>(row);
  // Exact N(0, sqrt(2/5)) truncated to [-3*std, 3*std].
  constexpr float kStd = 0.6324555320336759F;     // sqrt(2/5)
  constexpr float kLower = 0.00134989803163009F;  // 0.5 * (1 + erf(-3 / sqrt(2)))
  constexpr float kUpper = 0.9986501019683699F;   // 0.5 * (1 + erf( 3 / sqrt(2)))
  constexpr float kScale = 0.8944271909999159F;   // sqrt(2/5) * sqrt(2) = sqrt(4/5)
  const float u = kLower + (kUpper - kLower) * philox_uniform(seed, seq_id, pos,
                                                              static_cast<std::uint32_t>(col));
  const float val = erfinvf(2.0F * u - 1.0F) * kScale;
  state[idx] = __float2bfloat16(fminf(fmaxf(val, -3.0F * kStd), 3.0F * kStd));
}

__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16* input, const __nv_bfloat16* weight,
                                    __nv_bfloat16* output, int hidden_size, float epsilon) {
  const auto base = static_cast<std::int64_t>(blockIdx.x) * hidden_size;
  float squares = 0.0F;
  if ((hidden_size & 1) == 0) {
    const int pairs = hidden_size >> 1;
    const auto* in2 = reinterpret_cast<const __nv_bfloat162*>(input + base);
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
      const float2 v = __bfloat1622float2(in2[i]);
      squares += v.x * v.x + v.y * v.y;
    }
    const float inv_rms = rsqrtf(block_sum(squares) / static_cast<float>(hidden_size) + epsilon);
    const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(weight);
    auto* out2 = reinterpret_cast<__nv_bfloat162*>(output + base);
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
      const float2 v = __bfloat1622float2(in2[i]);
      const float2 w = __bfloat1622float2(w2[i]);
      out2[i] = __floats2bfloat162_rn(v.x * inv_rms * w.x, v.y * inv_rms * w.y);
    }
  } else {
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
      const float v = __bfloat162float(input[base + i]);
      squares += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(squares) / static_cast<float>(hidden_size) + epsilon);
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
      const float v = __bfloat162float(input[base + i]);
      output[base + i] = __float2bfloat16(v * inv_rms * __bfloat162float(weight[i]));
    }
  }
}

__global__ void sandwich_residual_rmsnorm_bf16_kernel(__nv_bfloat16* x,
                                                      const __nv_bfloat16* update,
                                                      const __nv_bfloat16* weight,
                                                      int hidden_size, float epsilon) {
  const auto base = static_cast<std::int64_t>(blockIdx.x) * hidden_size;
  float squares = 0.0F;
  if ((hidden_size & 1) == 0) {
    const int pairs = hidden_size >> 1;
    auto* x2 = reinterpret_cast<__nv_bfloat162*>(x + base);
    const auto* u2 = reinterpret_cast<const __nv_bfloat162*>(update + base);
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
      const float2 xv = __bfloat1622float2(x2[i]);
      const float2 uv = __bfloat1622float2(u2[i]);
      const float sx = xv.x + uv.x;
      const float sy = xv.y + uv.y;
      squares += sx * sx + sy * sy;
    }
    const float inv_rms = rsqrtf(block_sum(squares) / static_cast<float>(hidden_size) + epsilon);
    const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(weight);
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
      const float2 xv = __bfloat1622float2(x2[i]);
      const float2 uv = __bfloat1622float2(u2[i]);
      const float2 w = __bfloat1622float2(w2[i]);
      x2[i] = __floats2bfloat162_rn((xv.x + uv.x) * inv_rms * w.x,
                                    (xv.y + uv.y) * inv_rms * w.y);
    }
  } else {
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
      const float s = __bfloat162float(x[base + i]) + __bfloat162float(update[base + i]);
      squares += s * s;
    }
    const float inv_rms = rsqrtf(block_sum(squares) / static_cast<float>(hidden_size) + epsilon);
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
      const float s = __bfloat162float(x[base + i]) + __bfloat162float(update[base + i]);
      x[base + i] = __float2bfloat16(s * inv_rms * __bfloat162float(weight[i]));
    }
  }
}

__global__ void add_bf16_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, std::int64_t n) {
  const auto pair_idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto pairs = n >> 1;
  if (pair_idx < pairs) {
    auto* d2 = reinterpret_cast<__nv_bfloat162*>(dst);
    const auto* s2 = reinterpret_cast<const __nv_bfloat162*>(src);
    const float2 dv = __bfloat1622float2(d2[pair_idx]);
    const float2 sv = __bfloat1622float2(s2[pair_idx]);
    d2[pair_idx] = __floats2bfloat162_rn(dv.x + sv.x, dv.y + sv.y);
  } else if (pair_idx == pairs && (n & 1) != 0) {
    const auto last = n - 1;
    dst[last] = __float2bfloat16(__bfloat162float(dst[last]) + __bfloat162float(src[last]));
  }
}

__global__ void silu_mul_packed_bf16_kernel(const __nv_bfloat16* gate_up, __nv_bfloat16* output,
                                            int rows, int d_ff) {
  if ((d_ff & 1) == 0) {
    const int pairs_per_row = d_ff >> 1;
    const auto idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto total_pairs = static_cast<std::int64_t>(rows) * pairs_per_row;
    if (idx >= total_pairs) return;
    const int row = static_cast<int>(idx / pairs_per_row);
    const int col_pair = static_cast<int>(idx % pairs_per_row);
    const auto row_base = static_cast<std::int64_t>(row) * d_ff;
    const auto* gu2 = reinterpret_cast<const __nv_bfloat162*>(gate_up);
    auto* out2 = reinterpret_cast<__nv_bfloat162*>(output);
    const float2 g = __bfloat1622float2(gu2[row_base + col_pair]);
    const float2 u = __bfloat1622float2(gu2[row_base + pairs_per_row + col_pair]);
    const float y0 = (g.x / (1.0F + expf(-g.x))) * u.x;
    const float y1 = (g.y / (1.0F + expf(-g.y))) * u.y;
    out2[idx] = __floats2bfloat162_rn(y0, y1);
    return;
  }
  const auto idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto total = static_cast<std::int64_t>(rows) * d_ff;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / d_ff);
  const int col = static_cast<int>(idx % d_ff);
  const auto row_base = static_cast<std::int64_t>(row) * (2 * d_ff);
  const float g = __bfloat162float(gate_up[row_base + col]);
  const float u = __bfloat162float(gate_up[row_base + d_ff + col]);
  output[idx] = __float2bfloat16((g / (1.0F + expf(-g))) * u);
}

__device__ __forceinline__ std::int64_t kv_elem_index(int physical_block, int layer, int kv,
                                                      int head, int tok_offset, int dim,
                                                      int total_layers, int kv_heads,
                                                      int block_tokens, int head_dim) {
  auto index = static_cast<std::int64_t>(physical_block) * total_layers + layer;
  index = index * 2 + kv;
  index = index * kv_heads + head;
  index = index * block_tokens + tok_offset;
  return index * head_dim + dim;
}

__device__ __forceinline__ std::int64_t kv_scale_index(int physical_block, int layer, int kv,
                                                       int head, int tok_offset,
                                                       int total_layers, int kv_heads,
                                                       int block_tokens) {
  auto index = static_cast<std::int64_t>(physical_block) * total_layers + layer;
  index = index * 2 + kv;
  index = index * kv_heads + head;
  return index * block_tokens + tok_offset;
}

// Interleaved YaRN RoPE + Q/K bias + BF16 paged KV write.
__global__ void qkv_bias_yarn_rope_kv_bf16_kernel(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_bias, const __nv_bfloat16* k_bias,
    const float* rope_cos, const float* rope_sin, __nv_bfloat16* q_out,
    __nv_bfloat16* kv_cache, const std::int32_t* positions, const std::int32_t* tables,
    int query_heads, int kv_heads, int head_dim, int max_blocks, int block_tokens,
    int kv_layer, int total_kv_layers, bool is_prefill) {
  const int row = blockIdx.x;
  const int pos = is_prefill ? row : positions[row];
  const int logical_block = pos / block_tokens;
  const int tok_offset = pos % block_tokens;
  const int physical_block =
      is_prefill ? tables[logical_block] : tables[row * max_blocks + logical_block];
  const int q_size = query_heads * head_dim;
  const int kv_size = kv_heads * head_dim;
  const int qkv_stride = q_size + 2 * kv_size;
  const auto qkv_base = static_cast<std::int64_t>(row) * qkv_stride;
  const auto q_out_base = static_cast<std::int64_t>(row) * q_size;
  const auto rope_base = static_cast<std::int64_t>(pos) * head_dim;
  const int half_dim = head_dim >> 1;

  // Rotate Q (interleaved pairs: 2*p, 2*p+1).
  for (int idx = threadIdx.x; idx < query_heads * half_dim; idx += blockDim.x) {
    const int head = idx / half_dim;
    const int p = idx % half_dim;
    const int d0 = p << 1;
    const int d1 = d0 + 1;
    const int h_off = head * head_dim;
    float x0 = __bfloat162float(qkv[qkv_base + h_off + d0]);
    float x1 = __bfloat162float(qkv[qkv_base + h_off + d1]);
    if (q_bias != nullptr) {
      x0 += __bfloat162float(q_bias[h_off + d0]);
      x1 += __bfloat162float(q_bias[h_off + d1]);
    }
    const float c = rope_cos[rope_base + d0];
    const float s = rope_sin[rope_base + d0];
    q_out[q_out_base + h_off + d0] = __float2bfloat16(x0 * c - x1 * s);
    q_out[q_out_base + h_off + d1] = __float2bfloat16(x1 * c + x0 * s);
  }

  // Rotate K + write K & V to paged BF16 KV cache.
  for (int idx = threadIdx.x; idx < kv_heads * half_dim; idx += blockDim.x) {
    const int head = idx / half_dim;
    const int p = idx % half_dim;
    const int d0 = p << 1;
    const int d1 = d0 + 1;
    const int h_off = head * head_dim;
    float k0 = __bfloat162float(qkv[qkv_base + q_size + h_off + d0]);
    float k1 = __bfloat162float(qkv[qkv_base + q_size + h_off + d1]);
    if (k_bias != nullptr) {
      k0 += __bfloat162float(k_bias[h_off + d0]);
      k1 += __bfloat162float(k_bias[h_off + d1]);
    }
    const float c = rope_cos[rope_base + d0];
    const float s = rope_sin[rope_base + d0];
    kv_cache[kv_elem_index(physical_block, kv_layer, 0, head, tok_offset, d0, total_kv_layers,
                           kv_heads, block_tokens, head_dim)] = __float2bfloat16(k0 * c - k1 * s);
    kv_cache[kv_elem_index(physical_block, kv_layer, 0, head, tok_offset, d1, total_kv_layers,
                           kv_heads, block_tokens, head_dim)] = __float2bfloat16(k1 * c + k0 * s);
    kv_cache[kv_elem_index(physical_block, kv_layer, 1, head, tok_offset, d0, total_kv_layers,
                           kv_heads, block_tokens, head_dim)] =
        qkv[qkv_base + q_size + kv_size + h_off + d0];
    kv_cache[kv_elem_index(physical_block, kv_layer, 1, head, tok_offset, d1, total_kv_layers,
                           kv_heads, block_tokens, head_dim)] =
        qkv[qkv_base + q_size + kv_size + h_off + d1];
  }
}

// Interleaved YaRN RoPE + Q/K bias + per-head-token symmetric INT8 paged KV write.
__global__ void qkv_bias_yarn_rope_kv_int8_kernel(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_bias, const __nv_bfloat16* k_bias,
    const float* rope_cos, const float* rope_sin, __nv_bfloat16* q_out,
    std::int8_t* kv_cache_int8, half* kv_scales, const std::int32_t* positions,
    const std::int32_t* tables, int query_heads, int kv_heads, int head_dim, int max_blocks,
    int block_tokens, int kv_layer, int total_kv_layers, bool is_prefill) {
  const int row = blockIdx.x;
  const int pos = is_prefill ? row : positions[row];
  const int logical_block = pos / block_tokens;
  const int tok_offset = pos % block_tokens;
  const int physical_block =
      is_prefill ? tables[logical_block] : tables[row * max_blocks + logical_block];
  const int q_size = query_heads * head_dim;
  const int kv_size = kv_heads * head_dim;
  const int qkv_stride = q_size + 2 * kv_size;
  const auto qkv_base = static_cast<std::int64_t>(row) * qkv_stride;
  const auto q_out_base = static_cast<std::int64_t>(row) * q_size;
  const auto rope_base = static_cast<std::int64_t>(pos) * head_dim;
  const int half_dim = head_dim >> 1;

  // 1. Rotate Q.
  for (int idx = threadIdx.x; idx < query_heads * half_dim; idx += blockDim.x) {
    const int head = idx / half_dim;
    const int p = idx % half_dim;
    const int d0 = p << 1;
    const int d1 = d0 + 1;
    const int h_off = head * head_dim;
    float x0 = __bfloat162float(qkv[qkv_base + h_off + d0]);
    float x1 = __bfloat162float(qkv[qkv_base + h_off + d1]);
    if (q_bias != nullptr) {
      x0 += __bfloat162float(q_bias[h_off + d0]);
      x1 += __bfloat162float(q_bias[h_off + d1]);
    }
    const float c = rope_cos[rope_base + d0];
    const float s = rope_sin[rope_base + d0];
    q_out[q_out_base + h_off + d0] = __float2bfloat16(x0 * c - x1 * s);
    q_out[q_out_base + h_off + d1] = __float2bfloat16(x1 * c + x0 * s);
  }

  // 2. Per-KV-head warp quantization for K and V (one warp handles one head_dim <= 128).
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int num_warps = blockDim.x >> 5;
  for (int head = warp_id; head < kv_heads; head += num_warps) {
    const int h_off = head * head_dim;
    float k_rot[4];
    float v_val[4];
    float k_amax = 0.0F;
    float v_amax = 0.0F;
    int count = 0;
    for (int p = lane; p < half_dim; p += 32) {
      const int d0 = p << 1;
      const int d1 = d0 + 1;
      float k0 = __bfloat162float(qkv[qkv_base + q_size + h_off + d0]);
      float k1 = __bfloat162float(qkv[qkv_base + q_size + h_off + d1]);
      if (k_bias != nullptr) {
        k0 += __bfloat162float(k_bias[h_off + d0]);
        k1 += __bfloat162float(k_bias[h_off + d1]);
      }
      const float c = rope_cos[rope_base + d0];
      const float s = rope_sin[rope_base + d0];
      const float rk0 = k0 * c - k1 * s;
      const float rk1 = k1 * c + k0 * s;
      const float vv0 = __bfloat162float(qkv[qkv_base + q_size + kv_size + h_off + d0]);
      const float vv1 = __bfloat162float(qkv[qkv_base + q_size + kv_size + h_off + d1]);
      k_rot[count] = rk0;
      k_rot[count + 1] = rk1;
      v_val[count] = vv0;
      v_val[count + 1] = vv1;
      k_amax = fmaxf(k_amax, fmaxf(fabsf(rk0), fabsf(rk1)));
      v_amax = fmaxf(v_amax, fmaxf(fabsf(vv0), fabsf(vv1)));
      count += 2;
    }
    k_amax = warp_max(k_amax);
    v_amax = warp_max(v_amax);
    const float k_scale = fmaxf(k_amax / 127.0F, 1e-8F);
    const float v_scale = fmaxf(v_amax / 127.0F, 1e-8F);
    const float k_inv = 1.0F / k_scale;
    const float v_inv = 1.0F / v_scale;
    if (lane == 0) {
      kv_scales[kv_scale_index(physical_block, kv_layer, 0, head, tok_offset, total_kv_layers,
                               kv_heads, block_tokens)] = __float2half(k_scale);
      kv_scales[kv_scale_index(physical_block, kv_layer, 1, head, tok_offset, total_kv_layers,
                               kv_heads, block_tokens)] = __float2half(v_scale);
    }
    int cidx = 0;
    for (int p = lane; p < half_dim; p += 32) {
      const int d0 = p << 1;
      const int d1 = d0 + 1;
      const auto qk0 = static_cast<std::int8_t>(
          fminf(fmaxf(rintf(k_rot[cidx] * k_inv), -127.0F), 127.0F));
      const auto qk1 = static_cast<std::int8_t>(
          fminf(fmaxf(rintf(k_rot[cidx + 1] * k_inv), -127.0F), 127.0F));
      const auto qv0 = static_cast<std::int8_t>(
          fminf(fmaxf(rintf(v_val[cidx] * v_inv), -127.0F), 127.0F));
      const auto qv1 = static_cast<std::int8_t>(
          fminf(fmaxf(rintf(v_val[cidx + 1] * v_inv), -127.0F), 127.0F));
      kv_cache_int8[kv_elem_index(physical_block, kv_layer, 0, head, tok_offset, d0,
                                  total_kv_layers, kv_heads, block_tokens, head_dim)] = qk0;
      kv_cache_int8[kv_elem_index(physical_block, kv_layer, 0, head, tok_offset, d1,
                                  total_kv_layers, kv_heads, block_tokens, head_dim)] = qk1;
      kv_cache_int8[kv_elem_index(physical_block, kv_layer, 1, head, tok_offset, d0,
                                  total_kv_layers, kv_heads, block_tokens, head_dim)] = qv0;
      kv_cache_int8[kv_elem_index(physical_block, kv_layer, 1, head, tok_offset, d1,
                                  total_kv_layers, kv_heads, block_tokens, head_dim)] = qv1;
      cidx += 2;
    }
  }
}

__global__ void q_bias_yarn_rope_bf16_kernel(__nv_bfloat16* q, const __nv_bfloat16* q_bias,
                                             const float* rope_cos, const float* rope_sin,
                                             const std::int32_t* positions, int query_heads,
                                             int head_dim, bool is_prefill) {
  const int row = blockIdx.x;
  const int pos = is_prefill ? row : positions[row];
  const auto q_base = static_cast<std::int64_t>(row) * query_heads * head_dim;
  const auto rope_base = static_cast<std::int64_t>(pos) * head_dim;
  const int half_dim = head_dim >> 1;
  for (int idx = threadIdx.x; idx < query_heads * half_dim; idx += blockDim.x) {
    const int head = idx / half_dim;
    const int p = idx % half_dim;
    const int d0 = p << 1;
    const int d1 = d0 + 1;
    const int h_off = head * head_dim;
    float x0 = __bfloat162float(q[q_base + h_off + d0]);
    float x1 = __bfloat162float(q[q_base + h_off + d1]);
    if (q_bias != nullptr) {
      x0 += __bfloat162float(q_bias[h_off + d0]);
      x1 += __bfloat162float(q_bias[h_off + d1]);
    }
    const float c = rope_cos[rope_base + d0];
    const float s = rope_sin[rope_base + d0];
    q[q_base + h_off + d0] = __float2bfloat16(x0 * c - x1 * s);
    q[q_base + h_off + d1] = __float2bfloat16(x1 * c + x0 * s);
  }
}

template <bool UseInt8>
__device__ __forceinline__ float load_kv_val(const __nv_bfloat16* kv_bf16,
                                             const std::int8_t* kv_int8,
                                             const half* kv_scales, int physical, int kv_layer,
                                             int kv, int kv_head, int tok_off, int dim,
                                             int total_kv_layers, int kv_heads, int block_tokens,
                                             int head_dim) {
  const auto eidx = kv_elem_index(physical, kv_layer, kv, kv_head, tok_off, dim, total_kv_layers,
                                  kv_heads, block_tokens, head_dim);
  if constexpr (UseInt8) {
    const float scale = __half2float(kv_scales[kv_scale_index(
        physical, kv_layer, kv, kv_head, tok_off, total_kv_layers, kv_heads, block_tokens)]);
    return static_cast<float>(kv_int8[eidx]) * scale;
  } else {
    return __bfloat162float(kv_bf16[eidx]);
  }
}

// Baseline online-softmax paged GQA decode (1 warp per (batch, q_head), unlimited context).
template <bool UseInt8>
__global__ void online_paged_gqa_decode_kernel(
    const __nv_bfloat16* query, const __nv_bfloat16* kv_bf16, const std::int8_t* kv_int8,
    const half* kv_scales, __nv_bfloat16* output, const std::int32_t* lengths,
    const std::int32_t* tables, int query_heads, int kv_heads, int head_dim, int max_blocks,
    int block_tokens, int kv_layer, int total_kv_layers) {
  const int batch_idx = blockIdx.x;
  const int q_head = blockIdx.y;
  const int kv_head = q_head / (query_heads / kv_heads);
  const int length = lengths[batch_idx];
  const int lane = threadIdx.x;
  const auto q_base = (static_cast<std::int64_t>(batch_idx) * query_heads + q_head) * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  float q_reg[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  int elems = 0;
  for (int d = lane; d < head_dim; d += 32) {
    q_reg[elems++] = __bfloat162float(query[q_base + d]);
  }

  float m = -FLT_MAX;
  float l = 0.0F;
  for (int token = 0; token < length; ++token) {
    const int physical = tables[batch_idx * max_blocks + token / block_tokens];
    const int tok_off = token % block_tokens;
    float dot = 0.0F;
    for (int i = 0; i < elems; ++i) {
      const int d = lane + i * 32;
      dot += q_reg[i] * load_kv_val<UseInt8>(kv_bf16, kv_int8, kv_scales, physical, kv_layer, 0,
                                             kv_head, tok_off, d, total_kv_layers, kv_heads,
                                             block_tokens, head_dim);
    }
    const float score = warp_sum(dot) * scale;
    const float m_new = fmaxf(m, score);
    const float exp_old = (m == -FLT_MAX) ? 0.0F : expf(m - m_new);
    const float exp_cur = expf(score - m_new);
    l = l * exp_old + exp_cur;
    for (int i = 0; i < elems; ++i) {
      const int d = lane + i * 32;
      const float v = load_kv_val<UseInt8>(kv_bf16, kv_int8, kv_scales, physical, kv_layer, 1,
                                           kv_head, tok_off, d, total_kv_layers, kv_heads,
                                           block_tokens, head_dim);
      acc[i] = acc[i] * exp_old + exp_cur * v;
    }
    m = m_new;
  }

  const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
  for (int i = 0; i < elems; ++i) {
    output[q_base + lane + i * 32] = __float2bfloat16(acc[i] * inv_l);
  }
}

// FlashDecoding Split-K + GQA head-group cooperative shared-memory kernel.
// Grid: (batch, kv_heads, num_splits); Block: 128 threads (4 warps).
// Loads each K/V block ONCE into shared memory and serves all GQA query heads in the group.
template <bool UseInt8>
__global__ void splitk_paged_gqa_decode_kernel(
    const __nv_bfloat16* query, const __nv_bfloat16* kv_bf16, const std::int8_t* kv_int8,
    const half* kv_scales, float* partial_out, float* partial_m, float* partial_l,
    const std::int32_t* lengths, const std::int32_t* tables, int query_heads, int kv_heads,
    int head_dim, int max_blocks, int block_tokens, int kv_layer, int total_kv_layers,
    int num_splits) {
  __shared__ float k_tile[kMaxBlockTokens][kMaxHeadDim];
  __shared__ float v_tile[kMaxBlockTokens][kMaxHeadDim];

  const int batch_idx = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int split_idx = blockIdx.z;
  const int gqa_ratio = query_heads / kv_heads;
  const int length = lengths[batch_idx];
  const int num_blocks_total = (length + block_tokens - 1) / block_tokens;
  const int blocks_per_split = (num_blocks_total + num_splits - 1) / num_splits;
  const int blk_start = split_idx * blocks_per_split;
  const int blk_end = min(num_blocks_total, blk_start + blocks_per_split);

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int num_warps = blockDim.x >> 5;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  if (blk_start >= blk_end) {
    for (int g = warp_id; g < gqa_ratio; g += num_warps) {
      const int q_head = kv_head * gqa_ratio + g;
      const auto ml_idx =
          (static_cast<std::int64_t>(batch_idx) * query_heads + q_head) * num_splits + split_idx;
      if (lane == 0) {
        partial_m[ml_idx] = -FLT_MAX;
        partial_l[ml_idx] = 0.0F;
      }
      const auto out_base = ml_idx * head_dim;
      for (int d = lane; d < head_dim; d += 32) partial_out[out_base + d] = 0.0F;
    }
    return;
  }

  // Handle up to 8 query heads per KV head via warp striping (for 4:1 GQA, 1 pass per warp).
  for (int g_base = 0; g_base < gqa_ratio; g_base += num_warps) {
    const int g = g_base + warp_id;
    const bool active_warp = (g < gqa_ratio);
    const int q_head = kv_head * gqa_ratio + g;

    float q_reg[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    int elems = 0;
    if (active_warp) {
      const auto q_base = (static_cast<std::int64_t>(batch_idx) * query_heads + q_head) * head_dim;
      for (int d = lane; d < head_dim; d += 32) {
        q_reg[elems++] = __bfloat162float(query[q_base + d]);
      }
    }

    float m = -FLT_MAX;
    float l = 0.0F;

    for (int lb = blk_start; lb < blk_end; ++lb) {
      const int physical = tables[batch_idx * max_blocks + lb];
      const int valid_tokens = min(block_tokens, length - lb * block_tokens);
      const int total_tile = valid_tokens * head_dim;

      // Cooperatively load K and V tile into shared memory ONCE for all warps in the GQA group.
      // Use 128-bit (8x BF16) coalesced vector loads on aligned BF16 KV caches.
      if constexpr (!UseInt8) {
        if ((head_dim & 7) == 0) {
          const int vecs_per_tok = head_dim >> 3;
          const int total_vecs = valid_tokens * vecs_per_tok;
          const auto k_block_base = kv_elem_index(physical, kv_layer, 0, kv_head, 0, 0,
                                                  total_kv_layers, kv_heads, block_tokens,
                                                  head_dim);
          const auto v_block_base = kv_elem_index(physical, kv_layer, 1, kv_head, 0, 0,
                                                  total_kv_layers, kv_heads, block_tokens,
                                                  head_dim);
          const auto* k_vec = reinterpret_cast<const uint4*>(kv_bf16 + k_block_base);
          const auto* v_vec = reinterpret_cast<const uint4*>(kv_bf16 + v_block_base);
          for (int vidx = threadIdx.x; vidx < total_vecs; vidx += blockDim.x) {
            const int t = vidx / vecs_per_tok;
            const int d0 = (vidx % vecs_per_tok) << 3;
            const uint4 kv_raw = k_vec[vidx];
            const uint4 vv_raw = v_vec[vidx];
            const auto* kp = reinterpret_cast<const __nv_bfloat162*>(&kv_raw);
            const auto* vp = reinterpret_cast<const __nv_bfloat162*>(&vv_raw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 kf = __bfloat1622float2(kp[j]);
              const float2 vf = __bfloat1622float2(vp[j]);
              k_tile[t][d0 + 2 * j] = kf.x;
              k_tile[t][d0 + 2 * j + 1] = kf.y;
              v_tile[t][d0 + 2 * j] = vf.x;
              v_tile[t][d0 + 2 * j + 1] = vf.y;
            }
          }
        } else {
          for (int idx = threadIdx.x; idx < total_tile; idx += blockDim.x) {
            const int t = idx / head_dim;
            const int d = idx % head_dim;
            k_tile[t][d] = load_kv_val<false>(kv_bf16, kv_int8, kv_scales, physical, kv_layer, 0,
                                              kv_head, t, d, total_kv_layers, kv_heads,
                                              block_tokens, head_dim);
            v_tile[t][d] = load_kv_val<false>(kv_bf16, kv_int8, kv_scales, physical, kv_layer, 1,
                                              kv_head, t, d, total_kv_layers, kv_heads,
                                              block_tokens, head_dim);
          }
        }
      } else if ((head_dim & 7) == 0) {
        // 64-bit (8x int8) coalesced vector loads with hoisted per-token FP16 scales.
        const int vecs_per_tok = head_dim >> 3;
        const int total_vecs = valid_tokens * vecs_per_tok;
        const auto k_block_base = kv_elem_index(physical, kv_layer, 0, kv_head, 0, 0,
                                                total_kv_layers, kv_heads, block_tokens, head_dim);
        const auto v_block_base = kv_elem_index(physical, kv_layer, 1, kv_head, 0, 0,
                                                total_kv_layers, kv_heads, block_tokens, head_dim);
        const auto k_scale_base = kv_scale_index(physical, kv_layer, 0, kv_head, 0, total_kv_layers,
                                                 kv_heads, block_tokens);
        const auto v_scale_base = kv_scale_index(physical, kv_layer, 1, kv_head, 0, total_kv_layers,
                                                 kv_heads, block_tokens);
        const auto* k_vec = reinterpret_cast<const uint2*>(kv_int8 + k_block_base);
        const auto* v_vec = reinterpret_cast<const uint2*>(kv_int8 + v_block_base);
        for (int vidx = threadIdx.x; vidx < total_vecs; vidx += blockDim.x) {
          const int t = vidx / vecs_per_tok;
          const int d0 = (vidx % vecs_per_tok) << 3;
          const uint2 k_raw = k_vec[vidx];
          const uint2 v_raw = v_vec[vidx];
          const float ks = __half2float(kv_scales[k_scale_base + t]);
          const float vs = __half2float(kv_scales[v_scale_base + t]);
          const auto* kb = reinterpret_cast<const std::int8_t*>(&k_raw);
          const auto* vb = reinterpret_cast<const std::int8_t*>(&v_raw);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            k_tile[t][d0 + j] = static_cast<float>(kb[j]) * ks;
            v_tile[t][d0 + j] = static_cast<float>(vb[j]) * vs;
          }
        }
      } else {
        for (int idx = threadIdx.x; idx < total_tile; idx += blockDim.x) {
          const int t = idx / head_dim;
          const int d = idx % head_dim;
          k_tile[t][d] = load_kv_val<true>(kv_bf16, kv_int8, kv_scales, physical, kv_layer, 0,
                                           kv_head, t, d, total_kv_layers, kv_heads, block_tokens,
                                           head_dim);
          v_tile[t][d] = load_kv_val<true>(kv_bf16, kv_int8, kv_scales, physical, kv_layer, 1,
                                           kv_head, t, d, total_kv_layers, kv_heads, block_tokens,
                                           head_dim);
        }
      }
      __syncthreads();

      if (active_warp) {
        for (int t = 0; t < valid_tokens; ++t) {
          float dot = 0.0F;
          for (int i = 0; i < elems; ++i) {
            dot += q_reg[i] * k_tile[t][lane + i * 32];
          }
          const float score = warp_sum(dot) * scale;
          const float m_new = fmaxf(m, score);
          const float exp_old = (m == -FLT_MAX) ? 0.0F : expf(m - m_new);
          const float exp_cur = expf(score - m_new);
          l = l * exp_old + exp_cur;
          for (int i = 0; i < elems; ++i) {
            acc[i] = acc[i] * exp_old + exp_cur * v_tile[t][lane + i * 32];
          }
          m = m_new;
        }
      }
      __syncthreads();
    }

    if (active_warp) {
      const auto ml_idx =
          (static_cast<std::int64_t>(batch_idx) * query_heads + q_head) * num_splits + split_idx;
      if (lane == 0) {
        partial_m[ml_idx] = m;
        partial_l[ml_idx] = l;
      }
      const auto out_base = ml_idx * head_dim;
      const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
      for (int i = 0; i < elems; ++i) {
        partial_out[out_base + lane + i * 32] = acc[i] * inv_l;
      }
    }
  }
}

__global__ void splitk_combine_bf16_kernel(const float* partial_out, const float* partial_m,
                                           const float* partial_l, __nv_bfloat16* output,
                                           int query_heads, int head_dim, int num_splits) {
  const int batch_idx = blockIdx.x;
  const int q_head = blockIdx.y;
  const int d = threadIdx.x;
  if (d >= head_dim) return;
  const auto head_base = (static_cast<std::int64_t>(batch_idx) * query_heads + q_head) * num_splits;

  float m_global = -FLT_MAX;
  for (int s = 0; s < num_splits; ++s) {
    m_global = fmaxf(m_global, partial_m[head_base + s]);
  }
  float l_global = 0.0F;
  float acc = 0.0F;
  for (int s = 0; s < num_splits; ++s) {
    const float ls = partial_l[head_base + s];
    if (ls <= 0.0F) continue;
    const float w = ls * expf(partial_m[head_base + s] - m_global);
    l_global += w;
    acc += w * partial_out[(head_base + s) * head_dim + d];
  }
  const auto out_base = (static_cast<std::int64_t>(batch_idx) * query_heads + q_head) * head_dim;
  output[out_base + d] = __float2bfloat16(l_global > 0.0F ? (acc / l_global) : 0.0F);
}

// Online-softmax causal paged GQA prefill (unlimited context, supports 8K+, BF16 or INT8 KV).
template <bool UseInt8>
__global__ void online_paged_gqa_prefill_kernel(
    const __nv_bfloat16* query, const __nv_bfloat16* kv_bf16, const std::int8_t* kv_int8,
    const half* kv_scales, __nv_bfloat16* output, const std::int32_t* table, int query_heads,
    int kv_heads, int head_dim, int block_tokens, int kv_layer, int total_kv_layers) {
  const int q_token = blockIdx.x;
  const int q_head = blockIdx.y;
  const int kv_head = q_head / (query_heads / kv_heads);
  const int length = q_token + 1;
  const int lane = threadIdx.x;
  const auto q_base = (static_cast<std::int64_t>(q_token) * query_heads + q_head) * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  float q_reg[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  int elems = 0;
  for (int d = lane; d < head_dim; d += 32) {
    q_reg[elems++] = __bfloat162float(query[q_base + d]);
  }

  float m = -FLT_MAX;
  float l = 0.0F;
  for (int token = 0; token < length; ++token) {
    const int physical = table[token / block_tokens];
    const int tok_off = token % block_tokens;
    float dot = 0.0F;
    for (int i = 0; i < elems; ++i) {
      const int d = lane + i * 32;
      dot += q_reg[i] * load_kv_val<UseInt8>(kv_bf16, kv_int8, kv_scales, physical, kv_layer, 0,
                                             kv_head, tok_off, d, total_kv_layers, kv_heads,
                                             block_tokens, head_dim);
    }
    const float score = warp_sum(dot) * scale;
    const float m_new = fmaxf(m, score);
    const float exp_old = (m == -FLT_MAX) ? 0.0F : expf(m - m_new);
    const float exp_cur = expf(score - m_new);
    l = l * exp_old + exp_cur;
    for (int i = 0; i < elems; ++i) {
      const int d = lane + i * 32;
      const float v = load_kv_val<UseInt8>(kv_bf16, kv_int8, kv_scales, physical, kv_layer, 1,
                                           kv_head, tok_off, d, total_kv_layers, kv_heads,
                                           block_tokens, head_dim);
      acc[i] = acc[i] * exp_old + exp_cur * v;
    }
    m = m_new;
  }

  const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
  for (int i = 0; i < elems; ++i) {
    output[q_base + lane + i * 32] = __float2bfloat16(acc[i] * inv_l);
  }
}

__global__ void halting_gate_bf16_kernel(const __nv_bfloat16* normed_state,
                                         const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                                         float* prob_out, int hidden_size) {
  const auto base = static_cast<std::int64_t>(blockIdx.x) * hidden_size;
  float sum = 0.0F;
  for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    sum += __bfloat162float(normed_state[base + i]) * __bfloat162float(weight[i]);
  }
  const float total = block_sum(sum);
  if (threadIdx.x == 0) {
    const float logit = total + __bfloat162float(bias[0]);
    prob_out[blockIdx.x] = 1.0F / (1.0F + expf(-logit));
  }
}

struct Bf16Candidate {
  float value;
  int index;
};

__global__ void argmax_bf16_kernel(const __nv_bfloat16* logits, std::int32_t* tokens,
                                   int vocab_size) {
  __shared__ Bf16Candidate candidates[kThreads];
  Bf16Candidate best{-FLT_MAX, 0};
  const auto base = static_cast<std::int64_t>(blockIdx.x) * vocab_size;
  for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    const float v = __bfloat162float(logits[base + i]);
    if (v > best.value || (v == best.value && i < best.index)) best = {v, i};
  }
  candidates[threadIdx.x] = best;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      const auto other = candidates[threadIdx.x + stride];
      if (other.value > candidates[threadIdx.x].value ||
          (other.value == candidates[threadIdx.x].value &&
           other.index < candidates[threadIdx.x].index)) {
        candidates[threadIdx.x] = other;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) tokens[blockIdx.x] = candidates[0].index;
}

void check_launch() { INSTINCT_CUDA(cudaGetLastError()); }

}  // namespace

void launch_scaled_embedding_bf16(const std::int32_t* tokens, const __nv_bfloat16* table,
                                  __nv_bfloat16* output, int token_count, int hidden_size,
                                  float scale, cudaStream_t stream) {
  const auto total = static_cast<std::int64_t>(token_count) * hidden_size;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  scaled_embedding_bf16_kernel<<<blocks, kThreads, 0, stream>>>(tokens, table, output, token_count,
                                                                hidden_size, scale);
  check_launch();
}

void launch_init_state_bf16(__nv_bfloat16* state, const std::int32_t* positions, int rows,
                            int hidden_size, std::uint64_t seed, bool sequential_positions,
                            cudaStream_t stream, bool same_sequence) {
  const auto total = static_cast<std::int64_t>(rows) * hidden_size;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  init_state_bf16_kernel<<<blocks, kThreads, 0, stream>>>(state, positions, rows, hidden_size, seed,
                                                          sequential_positions, same_sequence);
  check_launch();
}

void launch_rmsnorm_bf16(const __nv_bfloat16* input, const __nv_bfloat16* weight,
                         __nv_bfloat16* output, int rows, int hidden_size, float epsilon,
                         cudaStream_t stream) {
  rmsnorm_bf16_kernel<<<rows, kThreads, 0, stream>>>(input, weight, output, hidden_size, epsilon);
  check_launch();
}

void launch_sandwich_residual_rmsnorm_bf16(__nv_bfloat16* x, const __nv_bfloat16* update,
                                           const __nv_bfloat16* weight, int rows, int hidden_size,
                                           float epsilon, cudaStream_t stream) {
  sandwich_residual_rmsnorm_bf16_kernel<<<rows, kThreads, 0, stream>>>(x, update, weight,
                                                                       hidden_size, epsilon);
  check_launch();
}

void launch_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, std::int64_t elements,
                     cudaStream_t stream) {
  const auto work = (elements + 1) >> 1;
  const int blocks = static_cast<int>((work + kThreads - 1) / kThreads);
  add_bf16_kernel<<<blocks, kThreads, 0, stream>>>(dst, src, elements);
  check_launch();
}

void launch_silu_mul_packed_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* output, int rows,
                                 int intermediate_size, cudaStream_t stream) {
  const auto work = ((intermediate_size & 1) == 0)
                        ? static_cast<std::int64_t>(rows) * (intermediate_size >> 1)
                        : static_cast<std::int64_t>(rows) * intermediate_size;
  const int blocks = static_cast<int>((work + kThreads - 1) / kThreads);
  silu_mul_packed_bf16_kernel<<<blocks, kThreads, 0, stream>>>(gate_up, output, rows,
                                                               intermediate_size);
  check_launch();
}

void launch_qkv_bias_yarn_rope_kv_bf16(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_bias, const __nv_bfloat16* k_bias,
    const float* rope_cos, const float* rope_sin, __nv_bfloat16* q_out, __nv_bfloat16* kv_cache,
    const std::int32_t* positions, const std::int32_t* block_tables, int rows, int query_heads,
    int kv_heads, int head_dim, int max_blocks, int block_tokens, int kv_layer,
    int total_kv_layers, bool is_prefill, cudaStream_t stream) {
  qkv_bias_yarn_rope_kv_bf16_kernel<<<rows, kThreads, 0, stream>>>(
      qkv, q_bias, k_bias, rope_cos, rope_sin, q_out, kv_cache, positions, block_tables,
      query_heads, kv_heads, head_dim, max_blocks, block_tokens, kv_layer, total_kv_layers,
      is_prefill);
  check_launch();
}

void launch_qkv_bias_yarn_rope_kv_int8(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_bias, const __nv_bfloat16* k_bias,
    const float* rope_cos, const float* rope_sin, __nv_bfloat16* q_out,
    std::int8_t* kv_cache_int8, half* kv_scales, const std::int32_t* positions,
    const std::int32_t* block_tables, int rows, int query_heads, int kv_heads, int head_dim,
    int max_blocks, int block_tokens, int kv_layer, int total_kv_layers, bool is_prefill,
    cudaStream_t stream) {
  check(head_dim <= kMaxHeadDim, "head_dim exceeds INT8 KV quantization limit");
  qkv_bias_yarn_rope_kv_int8_kernel<<<rows, kThreads, 0, stream>>>(
      qkv, q_bias, k_bias, rope_cos, rope_sin, q_out, kv_cache_int8, kv_scales, positions,
      block_tables, query_heads, kv_heads, head_dim, max_blocks, block_tokens, kv_layer,
      total_kv_layers, is_prefill);
  check_launch();
}

void launch_q_bias_yarn_rope_bf16(__nv_bfloat16* q, const __nv_bfloat16* q_bias,
                                  const float* rope_cos, const float* rope_sin,
                                  const std::int32_t* positions, int rows, int query_heads,
                                  int head_dim, bool is_prefill, cudaStream_t stream) {
  q_bias_yarn_rope_bf16_kernel<<<rows, kThreads, 0, stream>>>(
      q, q_bias, rope_cos, rope_sin, positions, query_heads, head_dim, is_prefill);
  check_launch();
}

void launch_paged_gqa_decode_bf16(
    const __nv_bfloat16* query, const __nv_bfloat16* kv_cache_bf16,
    const std::int8_t* kv_cache_int8, const half* kv_scales, __nv_bfloat16* output,
    const std::int32_t* context_lengths, const std::int32_t* block_tables, int batch,
    int query_heads, int kv_heads, int head_dim, int max_blocks, int block_tokens, int kv_layer,
    int total_kv_layers, cudaStream_t stream) {
  check(head_dim <= kMaxHeadDim, "head_dim exceeds paged GQA limit");
  const dim3 grid(static_cast<unsigned>(batch), static_cast<unsigned>(query_heads));
  if (kv_cache_int8 != nullptr) {
    online_paged_gqa_decode_kernel<true><<<grid, 32, 0, stream>>>(
        query, nullptr, kv_cache_int8, kv_scales, output, context_lengths, block_tables,
        query_heads, kv_heads, head_dim, max_blocks, block_tokens, kv_layer, total_kv_layers);
  } else {
    online_paged_gqa_decode_kernel<false><<<grid, 32, 0, stream>>>(
        query, kv_cache_bf16, nullptr, nullptr, output, context_lengths, block_tables, query_heads,
        kv_heads, head_dim, max_blocks, block_tokens, kv_layer, total_kv_layers);
  }
  check_launch();
}

void launch_splitk_paged_gqa_decode_bf16(
    const __nv_bfloat16* query, const __nv_bfloat16* kv_cache_bf16,
    const std::int8_t* kv_cache_int8, const half* kv_scales, float* partial_out, float* partial_m,
    float* partial_l, __nv_bfloat16* output, const std::int32_t* context_lengths,
    const std::int32_t* block_tables, int batch, int query_heads, int kv_heads, int head_dim,
    int max_blocks, int block_tokens, int kv_layer, int total_kv_layers, int num_splits,
    cudaStream_t stream) {
  check(head_dim <= kMaxHeadDim && block_tokens <= kMaxBlockTokens && num_splits > 0,
        "Split-K GQA parameters out of supported bounds");
  const dim3 split_grid(static_cast<unsigned>(batch), static_cast<unsigned>(kv_heads),
                        static_cast<unsigned>(num_splits));
  if (kv_cache_int8 != nullptr) {
    splitk_paged_gqa_decode_kernel<true><<<split_grid, 128, 0, stream>>>(
        query, nullptr, kv_cache_int8, kv_scales, partial_out, partial_m, partial_l,
        context_lengths, block_tables, query_heads, kv_heads, head_dim, max_blocks, block_tokens,
        kv_layer, total_kv_layers, num_splits);
  } else {
    splitk_paged_gqa_decode_kernel<false><<<split_grid, 128, 0, stream>>>(
        query, kv_cache_bf16, nullptr, nullptr, partial_out, partial_m, partial_l, context_lengths,
        block_tables, query_heads, kv_heads, head_dim, max_blocks, block_tokens, kv_layer,
        total_kv_layers, num_splits);
  }
  check_launch();
  const dim3 combine_grid(static_cast<unsigned>(batch), static_cast<unsigned>(query_heads));
  splitk_combine_bf16_kernel<<<combine_grid, head_dim, 0, stream>>>(
      partial_out, partial_m, partial_l, output, query_heads, head_dim, num_splits);
  check_launch();
}

void launch_paged_gqa_prefill_bf16(
    const __nv_bfloat16* query, const __nv_bfloat16* kv_cache_bf16,
    const std::int8_t* kv_cache_int8, const half* kv_scales, __nv_bfloat16* output,
    const std::int32_t* block_table, int rows, int query_heads, int kv_heads, int head_dim,
    int block_tokens, int kv_layer, int total_kv_layers, cudaStream_t stream) {
  check(head_dim <= kMaxHeadDim, "head_dim exceeds prefill GQA limit");
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(query_heads));
  if (kv_cache_int8 != nullptr) {
    online_paged_gqa_prefill_kernel<true><<<grid, 32, 0, stream>>>(
        query, nullptr, kv_cache_int8, kv_scales, output, block_table, query_heads, kv_heads,
        head_dim, block_tokens, kv_layer, total_kv_layers);
  } else {
    online_paged_gqa_prefill_kernel<false><<<grid, 32, 0, stream>>>(
        query, kv_cache_bf16, nullptr, nullptr, output, block_table, query_heads, kv_heads,
        head_dim, block_tokens, kv_layer, total_kv_layers);
  }
  check_launch();
}

void launch_halting_gate_bf16(const __nv_bfloat16* normed_state, const __nv_bfloat16* weight,
                              const __nv_bfloat16* bias, float* prob_out, int batch,
                              int hidden_size, cudaStream_t stream) {
  halting_gate_bf16_kernel<<<batch, kThreads, 0, stream>>>(normed_state, weight, bias, prob_out,
                                                           hidden_size);
  check_launch();
}

void launch_argmax_bf16(const __nv_bfloat16* logits, std::int32_t* tokens, int batch,
                        int vocab_size, cudaStream_t stream) {
  argmax_bf16_kernel<<<batch, kThreads, 0, stream>>>(logits, tokens, vocab_size);
  check_launch();
}

}  // namespace instinct
