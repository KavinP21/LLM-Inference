#include "instinct/looped_model.h"

#include "instinct/cuda_utils.h"
#include "instinct/error.h"
#include "instinct/looped_kernels.h"
#include "instinct/nvtx.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace instinct {
namespace {

std::size_t looped_activation_bytes(const ModelConfig& c, std::uint32_t rows,
                                    std::uint32_t max_batch, std::uint32_t max_blocks,
                                    std::uint32_t max_model_length,
                                    const LoopedRuntimeOptions& opts) {
  const auto d = static_cast<std::size_t>(c.hidden_size);
  const auto q_width = static_cast<std::size_t>(c.num_attention_heads) * c.head_dim();
  const auto kv_width = static_cast<std::size_t>(c.num_kv_heads) * c.head_dim();
  const auto qkv_width = q_width + 2ULL * kv_width;
  const auto d_ff = static_cast<std::size_t>(c.intermediate_size);
  const auto lora_r = static_cast<std::size_t>(std::max<std::uint32_t>(1U, c.lora_rank));

  const auto bf16_count =
      static_cast<std::size_t>(rows) *
          (8ULL * d + qkv_width + q_width + 3ULL * d_ff + lora_r) +
      static_cast<std::size_t>(max_batch) * c.vocab_size;
  const auto splits = static_cast<std::size_t>(std::max<std::uint32_t>(1U, opts.splitk_partitions));
  const auto float_count =
      2ULL * max_model_length * c.head_dim() + static_cast<std::size_t>(max_batch) +
      static_cast<std::size_t>(max_batch) * c.num_attention_heads * splits *
          (static_cast<std::size_t>(c.head_dim()) + 2ULL);
  const auto int_count =
      static_cast<std::size_t>(rows) + static_cast<std::size_t>(max_batch) * (3ULL + max_blocks);

  return bf16_count * sizeof(__nv_bfloat16) + float_count * sizeof(float) +
         int_count * sizeof(std::int32_t) + 65536U;
}

std::size_t looped_kv_bytes(const ModelConfig& c, std::uint32_t blocks, std::uint32_t block_tokens,
                            std::uint32_t total_kv_layers, bool int8_kv) {
  const auto elem_count = static_cast<std::size_t>(blocks) * total_kv_layers * 2ULL *
                          c.num_kv_heads * block_tokens * c.head_dim();
  if (!int8_kv) {
    return elem_count * sizeof(__nv_bfloat16) + 512U;
  }
  const auto scale_count =
      static_cast<std::size_t>(blocks) * total_kv_layers * 2ULL * c.num_kv_heads * block_tokens;
  return elem_count * sizeof(std::int8_t) + scale_count * sizeof(half) + 1024U;
}

}  // namespace

LoopedModel::LoopedModel(const ModelFile& file, std::uint32_t max_batch,
                         std::uint32_t max_model_length, std::uint32_t kv_blocks,
                         std::uint32_t block_tokens, LoopedRuntimeOptions options)
    : options_(options),
      max_batch_(max_batch),
      max_model_length_(max_model_length),
      max_blocks_per_sequence_((max_model_length + block_tokens - 1U) / block_tokens),
      block_tokens_(block_tokens),
      activation_rows_(std::max(max_batch, max_model_length)),
      total_kv_layers_(file.config().kv_layer_count(options.recurrence_depth,
                                                    options.share_kv_across_loops)),
      context_(),
      weights_(file, context_.stream()),
      activations_(looped_activation_bytes(file.config(), activation_rows_, max_batch_,
                                           max_blocks_per_sequence_, max_model_length_, options_)),
      kv_cache_(looped_kv_bytes(file.config(), kv_blocks, block_tokens, total_kv_layers_,
                                options_.int8_kv_cache)) {
  const auto& c = config();
  check(c.model_type == ModelType::recurrent_depth, "LoopedModel requires a recurrent_depth model");
  check(max_batch > 0 && max_model_length > 0 && max_model_length <= c.max_position_embeddings,
        "invalid batch size or max_model_length for LoopedModel");
  check(kv_blocks > 0 && options_.recurrence_depth >= 1U, "invalid KV blocks or recurrence depth");

  kv_bytes_ = kv_cache_.capacity();
  INSTINCT_CUDA(cudaMemsetAsync(kv_cache_.data(), 0, kv_bytes_, context_.stream()));

  const auto kv_elems = static_cast<std::size_t>(kv_blocks) * total_kv_layers_ * 2ULL *
                        c.num_kv_heads * block_tokens_ * c.head_dim();
  if (options_.int8_kv_cache) {
    kv_int8_ = static_cast<std::int8_t*>(kv_cache_.allocate(kv_elems * sizeof(std::int8_t)));
    const auto scale_elems = static_cast<std::size_t>(kv_blocks) * total_kv_layers_ * 2ULL *
                             c.num_kv_heads * block_tokens_;
    kv_scales_ = static_cast<half*>(kv_cache_.allocate(scale_elems * sizeof(half)));
  } else {
    kv_bf16_ = static_cast<__nv_bfloat16*>(kv_cache_.allocate(kv_elems * sizeof(__nv_bfloat16)));
  }

  device_tokens_ =
      static_cast<std::int32_t*>(activations_.allocate(activation_rows_ * sizeof(std::int32_t)));
  device_positions_ =
      static_cast<std::int32_t*>(activations_.allocate(max_batch_ * sizeof(std::int32_t)));
  device_lengths_ =
      static_cast<std::int32_t*>(activations_.allocate(max_batch_ * sizeof(std::int32_t)));
  device_tables_ = static_cast<std::int32_t*>(activations_.allocate(
      static_cast<std::size_t>(max_batch_) * max_blocks_per_sequence_ * sizeof(std::int32_t)));
  device_output_tokens_ =
      static_cast<std::int32_t*>(activations_.allocate(max_batch_ * sizeof(std::int32_t)));

  rope_cos_ = static_cast<float*>(
      activations_.allocate(static_cast<std::size_t>(max_model_length_) * c.head_dim() * sizeof(float)));
  rope_sin_ = static_cast<float*>(
      activations_.allocate(static_cast<std::size_t>(max_model_length_) * c.head_dim() * sizeof(float)));
  halt_probs_ = static_cast<float*>(activations_.allocate(max_batch_ * sizeof(float)));

  const auto splits = static_cast<std::size_t>(std::max<std::uint32_t>(1U, options_.splitk_partitions));
  const auto split_heads = static_cast<std::size_t>(max_batch_) * c.num_attention_heads * splits;
  splitk_out_ = static_cast<float*>(activations_.allocate(split_heads * c.head_dim() * sizeof(float)));
  splitk_m_ = static_cast<float*>(activations_.allocate(split_heads * sizeof(float)));
  splitk_l_ = static_cast<float*>(activations_.allocate(split_heads * sizeof(float)));

  const auto d = static_cast<std::size_t>(c.hidden_size);
  const auto q_width = static_cast<std::size_t>(c.num_attention_heads) * c.head_dim();
  const auto kv_width = static_cast<std::size_t>(c.num_kv_heads) * c.head_dim();
  const auto qkv_width = q_width + 2ULL * kv_width;
  const auto lora_r = static_cast<std::size_t>(std::max<std::uint32_t>(1U, c.lora_rank));

  embedded_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * d);
  state_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * d);
  q_adapter_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * d);
  state_next_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * d);
  normalized_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * d);
  qkv_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * qkv_width);
  query_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * q_width);
  attention_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * q_width);
  update_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * d);
  gate_up_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * 2ULL * c.intermediate_size);
  mlp_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * c.intermediate_size);
  lora_tmp_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * lora_r);
  logits_ = allocate_bf16(static_cast<std::size_t>(max_batch_) * c.vocab_size);
  debug_init_state_ = allocate_bf16(static_cast<std::size_t>(activation_rows_) * d);

  build_yarn_rope_tables();
  context_.synchronize();
}

LoopedModel::~LoopedModel() {
  for (auto& [_, exec] : decode_graphs_) {
    if (exec != nullptr) cudaGraphExecDestroy(exec);
  }
}

__nv_bfloat16* LoopedModel::allocate_bf16(std::size_t elements) {
  return static_cast<__nv_bfloat16*>(activations_.allocate(elements * sizeof(__nv_bfloat16)));
}

const __nv_bfloat16* LoopedModel::weight(const std::string& name) const {
  return static_cast<const __nv_bfloat16*>(weights_.tensor(name).data);
}

void LoopedModel::build_yarn_rope_tables() {
  const auto& c = config();
  const int dim = static_cast<int>(c.head_dim());
  const int half_dim = dim / 2;
  const double base = static_cast<double>(c.rope_theta);
  const double orig_ctx = static_cast<double>(c.original_max_position_embeddings);
  const double factor =
      (max_model_length_ <= c.original_max_position_embeddings)
          ? 1.0
          : std::max(static_cast<double>(c.rope_factor),
                     static_cast<double>(max_model_length_) / orig_ctx);

  std::vector<double> inv(static_cast<std::size_t>(half_dim));
  for (int i = 0; i < half_dim; ++i) {
    inv[static_cast<std::size_t>(i)] = 1.0 / std::pow(base, static_cast<double>(2 * i) / dim);
  }
  double mag = 1.0;
  if (factor > 1.0) {
    constexpr double kPi = 3.14159265358979323846;
    const auto correction = [&](double rotations) {
      return dim * std::log(orig_ctx / (rotations * 2.0 * kPi)) / (2.0 * std::log(base));
    };
    const double low = std::max(std::floor(correction(32.0)), 0.0);
    double high = std::min(std::ceil(correction(1.0)), static_cast<double>(dim - 1));
    if (low == high) high += 0.001;
    for (int i = 0; i < half_dim; ++i) {
      const double ramp = std::clamp((static_cast<double>(i) - low) / (high - low), 0.0, 1.0);
      inv[static_cast<std::size_t>(i)] =
          inv[static_cast<std::size_t>(i)] * (1.0 - ramp) +
          (inv[static_cast<std::size_t>(i)] / factor) * ramp;
    }
    mag = 1.0 + 0.1 * std::log(factor);
  }

  std::vector<float> host_cos(static_cast<std::size_t>(max_model_length_) * dim);
  std::vector<float> host_sin(static_cast<std::size_t>(max_model_length_) * dim);
  for (std::uint32_t pos = 0; pos < max_model_length_; ++pos) {
    for (int i = 0; i < half_dim; ++i) {
      const double angle = static_cast<double>(pos) * inv[static_cast<std::size_t>(i)];
      const float cv = static_cast<float>(std::cos(angle) * mag);
      const float sv = static_cast<float>(std::sin(angle) * mag);
      const auto base_idx = static_cast<std::size_t>(pos) * dim + static_cast<std::size_t>(2 * i);
      host_cos[base_idx] = cv;
      host_cos[base_idx + 1U] = cv;
      host_sin[base_idx] = sv;
      host_sin[base_idx + 1U] = sv;
    }
  }
  INSTINCT_CUDA(cudaMemcpyAsync(rope_cos_, host_cos.data(), host_cos.size() * sizeof(float),
                                cudaMemcpyHostToDevice, context_.stream()));
  INSTINCT_CUDA(cudaMemcpyAsync(rope_sin_, host_sin.data(), host_sin.size() * sizeof(float),
                                cudaMemcpyHostToDevice, context_.stream()));
}

void LoopedModel::set_debug_init_state(std::span<const float> host_state) {
  std::vector<__nv_bfloat16> bf16(host_state.size());
  for (std::size_t i = 0; i < host_state.size(); ++i) {
    bf16[i] = __float2bfloat16(host_state[i]);
  }
  INSTINCT_CUDA(cudaMemcpyAsync(debug_init_state_, bf16.data(),
                                bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                                context_.stream()));
  context_.synchronize();
  has_debug_init_state_ = true;
}

void LoopedModel::run_sandwich_block(const std::string& prefix, __nv_bfloat16* x, int rows,
                                     int kv_layer, bool is_prefill, bool skip_kv_write,
                                     int loop_idx, int core_block_idx) {
  const auto& c = config();
  const auto stream = context_.stream();
  const auto d = static_cast<std::int64_t>(c.hidden_size);
  const auto q_width = static_cast<std::int64_t>(c.num_attention_heads) * c.head_dim();
  const auto kv_width = static_cast<std::int64_t>(c.num_kv_heads) * c.head_dim();
  const auto qkv_width = q_width + 2 * kv_width;
  const auto d_ff = static_cast<std::int64_t>(c.intermediate_size);
  const bool has_lora = (loop_idx >= 0 && c.lora_rank > 0U);
  const float lora_scale =
      has_lora ? (c.lora_alpha / static_cast<float>(c.lora_rank)) : 0.0F;
  const std::string bp =
      has_lora ? ("loop_adapters.block_loras." + std::to_string(loop_idx) + "." +
                  std::to_string(core_block_idx) + ".")
               : "";
  const auto lora_r = static_cast<std::int64_t>(c.lora_rank);

  // 1. Pre-attention norm.
  launch_rmsnorm_bf16(x, weight(prefix + "norm1.weight"), normalized_, rows,
                      static_cast<int>(d), c.rms_norm_eps, stream);

  const __nv_bfloat16* q_bias = c.qk_bias ? weight(prefix + "attention.q_bias") : nullptr;
  const __nv_bfloat16* k_bias = c.qk_bias ? weight(prefix + "attention.k_bias") : nullptr;

  // 2. QKV (or Q-only when sharing KV from the owning loop) + bias + interleaved YaRN RoPE + KV write.
  if (skip_kv_write) {
    // Project only the top q_width rows of attention.qkv.weight.
    context_.linear_bf16(normalized_, weight(prefix + "attention.qkv.weight"), nullptr, query_,
                         rows, q_width, d);
    if (has_lora) {
      context_.linear_bf16(normalized_, weight(bp + "qkv_lora.A"), nullptr, lora_tmp_, rows, lora_r,
                           d);
      // Top q_width rows of qkv_lora.B match Q slice directly; fused beta=1.0 accumulate.
      context_.linear_bf16(lora_tmp_, weight(bp + "qkv_lora.B"), nullptr, query_, rows, q_width,
                           lora_r, lora_scale, 1.0F);
    }
    launch_q_bias_yarn_rope_bf16(query_, q_bias, rope_cos_, rope_sin_, device_positions_, rows,
                                 static_cast<int>(c.num_attention_heads),
                                 static_cast<int>(c.head_dim()), is_prefill, stream);
  } else {
    context_.linear_bf16(normalized_, weight(prefix + "attention.qkv.weight"), nullptr, qkv_, rows,
                         qkv_width, d);
    if (has_lora) {
      context_.linear_bf16(normalized_, weight(bp + "qkv_lora.A"), nullptr, lora_tmp_, rows, lora_r,
                           d);
      context_.linear_bf16(lora_tmp_, weight(bp + "qkv_lora.B"), nullptr, qkv_, rows, qkv_width,
                           lora_r, lora_scale, 1.0F);
    }
    if (options_.int8_kv_cache) {
      launch_qkv_bias_yarn_rope_kv_int8(
          qkv_, q_bias, k_bias, rope_cos_, rope_sin_, query_, kv_int8_, kv_scales_,
          device_positions_, device_tables_, rows, static_cast<int>(c.num_attention_heads),
          static_cast<int>(c.num_kv_heads), static_cast<int>(c.head_dim()),
          static_cast<int>(max_blocks_per_sequence_), static_cast<int>(block_tokens_), kv_layer,
          static_cast<int>(total_kv_layers_), is_prefill, stream);
    } else {
      launch_qkv_bias_yarn_rope_kv_bf16(
          qkv_, q_bias, k_bias, rope_cos_, rope_sin_, query_, kv_bf16_, device_positions_,
          device_tables_, rows, static_cast<int>(c.num_attention_heads),
          static_cast<int>(c.num_kv_heads), static_cast<int>(c.head_dim()),
          static_cast<int>(max_blocks_per_sequence_), static_cast<int>(block_tokens_), kv_layer,
          static_cast<int>(total_kv_layers_), is_prefill, stream);
    }
  }

  // 3. Paged GQA Attention.
  if (is_prefill) {
    launch_paged_gqa_prefill_bf16(query_, kv_bf16_, kv_int8_, kv_scales_, attention_,
                                  device_tables_, rows, static_cast<int>(c.num_attention_heads),
                                  static_cast<int>(c.num_kv_heads), static_cast<int>(c.head_dim()),
                                  static_cast<int>(block_tokens_), kv_layer,
                                  static_cast<int>(total_kv_layers_), stream);
  } else if (options_.use_splitk_gqa) {
    launch_splitk_paged_gqa_decode_bf16(
        query_, kv_bf16_, kv_int8_, kv_scales_, splitk_out_, splitk_m_, splitk_l_, attention_,
        device_lengths_, device_tables_, rows, static_cast<int>(c.num_attention_heads),
        static_cast<int>(c.num_kv_heads), static_cast<int>(c.head_dim()),
        static_cast<int>(max_blocks_per_sequence_), static_cast<int>(block_tokens_), kv_layer,
        static_cast<int>(total_kv_layers_), static_cast<int>(options_.splitk_partitions), stream);
  } else {
    launch_paged_gqa_decode_bf16(
        query_, kv_bf16_, kv_int8_, kv_scales_, attention_, device_lengths_, device_tables_, rows,
        static_cast<int>(c.num_attention_heads), static_cast<int>(c.num_kv_heads),
        static_cast<int>(c.head_dim()), static_cast<int>(max_blocks_per_sequence_),
        static_cast<int>(block_tokens_), kv_layer, static_cast<int>(total_kv_layers_), stream);
  }

  // 4. Attention out_proj + Sandwich post-attention residual RMSNorm (norm2).
  context_.linear_bf16(attention_, weight(prefix + "attention.out_proj.weight"), nullptr, update_,
                       rows, d, q_width);
  if (has_lora) {
    context_.linear_bf16(attention_, weight(bp + "out_lora.A"), nullptr, lora_tmp_, rows, lora_r,
                         q_width);
    context_.linear_bf16(lora_tmp_, weight(bp + "out_lora.B"), nullptr, update_, rows, d, lora_r,
                         lora_scale, 1.0F);
  }
  if (options_.fuse_sandwich_norm) {
    launch_sandwich_residual_rmsnorm_bf16(x, update_, weight(prefix + "norm2.weight"), rows,
                                          static_cast<int>(d), c.rms_norm_eps, stream);
  } else {
    launch_add_bf16(x, update_, static_cast<std::int64_t>(rows) * d, stream);
    launch_rmsnorm_bf16(x, weight(prefix + "norm2.weight"), x, rows, static_cast<int>(d),
                        c.rms_norm_eps, stream);
  }

  // 5. Pre-MLP norm (norm3) + packed SwiGLU + down_proj + Sandwich post-MLP norm (norm4).
  launch_rmsnorm_bf16(x, weight(prefix + "norm3.weight"), normalized_, rows,
                      static_cast<int>(d), c.rms_norm_eps, stream);
  context_.linear_bf16(normalized_, weight(prefix + "mlp.gate_up.weight"), nullptr, gate_up_, rows,
                       2 * d_ff, d);
  if (has_lora) {
    context_.linear_bf16(normalized_, weight(bp + "gate_up_lora.A"), nullptr, lora_tmp_, rows,
                         lora_r, d);
    context_.linear_bf16(lora_tmp_, weight(bp + "gate_up_lora.B"), nullptr, gate_up_, rows,
                         2 * d_ff, lora_r, lora_scale, 1.0F);
  }
  launch_silu_mul_packed_bf16(gate_up_, mlp_, rows, static_cast<int>(d_ff), stream);
  context_.linear_bf16(mlp_, weight(prefix + "mlp.down_proj.weight"), nullptr, update_, rows, d,
                       d_ff);
  if (has_lora) {
    context_.linear_bf16(mlp_, weight(bp + "down_lora.A"), nullptr, lora_tmp_, rows, lora_r, d_ff);
    context_.linear_bf16(lora_tmp_, weight(bp + "down_lora.B"), nullptr, update_, rows, d, lora_r,
                         lora_scale, 1.0F);
  }
  if (options_.fuse_sandwich_norm) {
    launch_sandwich_residual_rmsnorm_bf16(x, update_, weight(prefix + "norm4.weight"), rows,
                                          static_cast<int>(d), c.rms_norm_eps, stream);
  } else {
    launch_add_bf16(x, update_, static_cast<std::int64_t>(rows) * d, stream);
    launch_rmsnorm_bf16(x, weight(prefix + "norm4.weight"), x, rows, static_cast<int>(d),
                        c.rms_norm_eps, stream);
  }
}

void LoopedModel::enqueue_decode_body(int batch, std::uint32_t depth, bool same_sequence) {
  const auto& c = config();
  const auto stream = context_.stream();
  const auto d = static_cast<std::int64_t>(c.hidden_size);
  const auto interval = (options_.share_kv_across_loops && c.kv_share_interval > 1U)
                            ? c.kv_share_interval
                            : 1U;
  // Always place Coda in its fixed allocated KV slots (after all target-depth core groups)
  // so shallow draft passes (depth < options_.recurrence_depth) never collide with core KV.
  const auto coda_kv_offset = static_cast<int>(total_kv_layers_ - c.coda_layers);

  // 1. Scaled embeddings + Prelude.
  launch_scaled_embedding_bf16(device_tokens_, weight("embedding.weight"), embedded_, batch,
                               static_cast<int>(d), c.embedding_scale, stream);
  for (std::uint32_t i = 0; i < c.prelude_layers; ++i) {
    run_sandwich_block("prelude." + std::to_string(i) + ".", embedded_, batch, static_cast<int>(i),
                       false, false, -1, -1);
  }

  // 2. Initial latent state s_0 (use local pointers so CUDA Graph capture never mutates members).
  __nv_bfloat16* cur_state = state_;
  __nv_bfloat16* nxt_state = state_next_;
  if (has_debug_init_state_) {
    INSTINCT_CUDA(cudaMemcpyAsync(cur_state, debug_init_state_,
                                  static_cast<std::size_t>(batch) * d * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream));
  } else {
    launch_init_state_bf16(cur_state, device_positions_, batch, static_cast<int>(d),
                           options_.state_seed, false, stream, same_sequence);
  }

  // 3. Split-adapter constant term Q = H * W_h^T computed once before the recurrent loop.
  if (options_.split_adapter) {
    context_.linear_bf16(embedded_, weight("adapter.weight_h"), nullptr, q_adapter_, batch, d, d);
  }

  // 4. Recurrent core iterations (R loops).
  const auto lora_r = static_cast<std::int64_t>(c.lora_rank);
  const float lora_scale =
      c.lora_rank > 0U ? (c.lora_alpha / static_cast<float>(c.lora_rank)) : 0.0F;
  const bool check_halt =
      (depth == options_.recurrence_depth) && options_.halt_threshold > 0.0F && c.has_halting_gate;
  for (std::uint32_t r = 0; r < depth; ++r) {
    if (options_.split_adapter) {
      context_.linear_bf16(cur_state, weight("adapter.weight_s"), nullptr, nxt_state, batch, d, d,
                           1.0F, 1.0F, q_adapter_);
    } else {
      context_.linear_bf16(embedded_, weight("adapter.weight_h"), nullptr, q_adapter_, batch, d, d);
      context_.linear_bf16(cur_state, weight("adapter.weight_s"), nullptr, nxt_state, batch, d, d,
                           1.0F, 1.0F, q_adapter_);
    }

    const int loop_idx =
        c.lora_rank > 0U
            ? static_cast<int>(std::min<std::uint32_t>(r, c.lora_max_loops - 1U))
            : -1;
    if (loop_idx >= 0) {
      const auto lp = "loop_adapters.adapter_loras." + std::to_string(loop_idx) + ".";
      context_.linear_bf16(cur_state, weight(lp + "A_s"), nullptr, lora_tmp_, batch, lora_r, d);
      context_.linear_bf16(embedded_, weight(lp + "A_h"), nullptr, lora_tmp_, batch, lora_r, d,
                           1.0F, 1.0F);
      context_.linear_bf16(lora_tmp_, weight(lp + "B"), nullptr, nxt_state, batch, d, lora_r,
                           lora_scale, 1.0F);
    }
    std::swap(cur_state, nxt_state);

    const bool skip_kv_write = (interval > 1U) && ((r % interval) != 0U);
    const int group_base =
        static_cast<int>(c.prelude_layers + (r / interval) * c.core_layers);
    for (std::uint32_t i = 0; i < c.core_layers; ++i) {
      run_sandwich_block("core." + std::to_string(i) + ".", cur_state, batch,
                         group_base + static_cast<int>(i), false, skip_kv_write, loop_idx,
                         static_cast<int>(i));
    }

    if (check_halt && (r + 1U) >= options_.min_depth && (r + 1U) < depth) {
      launch_rmsnorm_bf16(cur_state, weight("final_norm.weight"), normalized_, batch,
                          static_cast<int>(d), c.rms_norm_eps, stream);
      launch_halting_gate_bf16(normalized_, weight("halting_gate.proj.weight"),
                               weight("halting_gate.proj.bias"), halt_probs_, batch,
                               static_cast<int>(d), stream);
      std::vector<float> probs(static_cast<std::size_t>(batch));
      INSTINCT_CUDA(cudaMemcpyAsync(probs.data(), halt_probs_, probs.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
      context_.synchronize();
      const float min_prob = *std::min_element(probs.begin(), probs.end());
      if (min_prob >= options_.halt_threshold) break;
    }
  }

  // 5. Final norm + Coda + Final norm + LM head + Argmax.
  launch_rmsnorm_bf16(cur_state, weight("final_norm.weight"), cur_state, batch, static_cast<int>(d),
                      c.rms_norm_eps, stream);
  for (std::uint32_t i = 0; i < c.coda_layers; ++i) {
    run_sandwich_block("coda." + std::to_string(i) + ".", cur_state, batch,
                       coda_kv_offset + static_cast<int>(i), false, false, -1, -1);
  }
  launch_rmsnorm_bf16(cur_state, weight("final_norm.weight"), normalized_, batch, static_cast<int>(d),
                      c.rms_norm_eps, stream);
  context_.linear_bf16(normalized_, weight("lm_head.weight"), nullptr, logits_, batch,
                       static_cast<std::int64_t>(c.vocab_size), d);
  launch_argmax_bf16(logits_, device_output_tokens_, batch, static_cast<int>(c.vocab_size), stream);
}

std::vector<std::int32_t> LoopedModel::forward(
    std::span<const std::int32_t> tokens, std::span<const std::int32_t> positions,
    std::span<const std::int32_t> context_lengths, std::span<const std::int32_t> block_tables) {
  return forward_at_depth(tokens, positions, context_lengths, block_tables,
                          options_.recurrence_depth, false);
}

std::vector<std::int32_t> LoopedModel::forward_at_depth(
    std::span<const std::int32_t> tokens, std::span<const std::int32_t> positions,
    std::span<const std::int32_t> context_lengths, std::span<const std::int32_t> block_tables,
    std::uint32_t depth, bool same_sequence) {
  const auto batch = static_cast<int>(tokens.size());
  check(batch > 0 && batch <= static_cast<int>(max_batch_), "invalid LoopedModel forward batch");
  check(depth >= 1U && depth <= options_.recurrence_depth, "invalid recurrence depth");
  check(positions.size() == tokens.size() && context_lengths.size() == tokens.size(),
        "token metadata batch mismatch");
  check(block_tables.size() == tokens.size() * max_blocks_per_sequence_, "block table mismatch");

  const auto stream = context_.stream();
  INSTINCT_CUDA(cudaMemcpyAsync(device_tokens_, tokens.data(), tokens.size_bytes(),
                                cudaMemcpyHostToDevice, stream));
  INSTINCT_CUDA(cudaMemcpyAsync(device_positions_, positions.data(), positions.size_bytes(),
                                cudaMemcpyHostToDevice, stream));
  INSTINCT_CUDA(cudaMemcpyAsync(device_lengths_, context_lengths.data(),
                                context_lengths.size_bytes(), cudaMemcpyHostToDevice, stream));
  INSTINCT_CUDA(cudaMemcpyAsync(device_tables_, block_tables.data(), block_tables.size_bytes(),
                                cudaMemcpyHostToDevice, stream));

  const bool can_graph = options_.use_cuda_graphs &&
                         !(depth == options_.recurrence_depth && options_.halt_threshold > 0.0F) &&
                         !has_debug_init_state_;
  if (can_graph) {
    const GraphKey key{batch, depth, same_sequence};
    auto it = decode_graphs_.find(key);
    if (it == decode_graphs_.end()) {
      // Warmup once eagerly so cuBLASLt caches every LinearPlan before stream capture.
      enqueue_decode_body(batch, depth, same_sequence);
      context_.synchronize();

      // Re-capture on the next clean stream pass (with pointer swaps restored identically).
      cudaGraph_t graph{};
      INSTINCT_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      enqueue_decode_body(batch, depth, same_sequence);
      INSTINCT_CUDA(cudaStreamEndCapture(stream, &graph));
      cudaGraphExec_t exec{};
#if CUDART_VERSION >= 12000
      INSTINCT_CUDA(cudaGraphInstantiate(&exec, graph, 0));
#else
      INSTINCT_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
#endif
      cudaGraphDestroy(graph);
      decode_graphs_.emplace(key, exec);
      // Warmup already computed valid outputs in device_output_tokens_ for this step.
    } else {
      const NvtxRange graph_range("looped.cuda_graph_decode", 0xff54a24bU);
      INSTINCT_CUDA(cudaGraphLaunch(it->second, stream));
    }
  } else {
    const NvtxRange eager_range("looped.eager_decode", 0xff4c78a8U);
    enqueue_decode_body(batch, depth, same_sequence);
  }

  std::vector<std::int32_t> output(tokens.size());
  INSTINCT_CUDA(cudaMemcpyAsync(output.data(), device_output_tokens_,
                                output.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                stream));
  context_.synchronize();
  return output;
}

std::int32_t LoopedModel::prefill(std::span<const std::int32_t> tokens,
                                  std::span<const std::int32_t> block_table) {
  const auto rows = static_cast<int>(tokens.size());
  check(rows > 0 && rows <= static_cast<int>(max_model_length_), "invalid prefill length");
  check(block_table.size() == max_blocks_per_sequence_, "prefill block table mismatch");
  const auto& c = config();
  const auto stream = context_.stream();
  const auto d = static_cast<std::int64_t>(c.hidden_size);
  const auto depth = options_.recurrence_depth;
  const auto interval = (options_.share_kv_across_loops && c.kv_share_interval > 1U)
                            ? c.kv_share_interval
                            : 1U;
  const auto coda_kv_offset = static_cast<int>(total_kv_layers_ - c.coda_layers);

  INSTINCT_CUDA(cudaMemcpyAsync(device_tokens_, tokens.data(), tokens.size_bytes(),
                                cudaMemcpyHostToDevice, stream));
  INSTINCT_CUDA(cudaMemcpyAsync(device_tables_, block_table.data(), block_table.size_bytes(),
                                cudaMemcpyHostToDevice, stream));

  launch_scaled_embedding_bf16(device_tokens_, weight("embedding.weight"), embedded_, rows,
                               static_cast<int>(d), c.embedding_scale, stream);
  for (std::uint32_t i = 0; i < c.prelude_layers; ++i) {
    run_sandwich_block("prelude." + std::to_string(i) + ".", embedded_, rows, static_cast<int>(i),
                       true, false, -1, -1);
  }

  __nv_bfloat16* cur_state = state_;
  __nv_bfloat16* nxt_state = state_next_;
  if (has_debug_init_state_) {
    INSTINCT_CUDA(cudaMemcpyAsync(cur_state, debug_init_state_,
                                  static_cast<std::size_t>(rows) * d * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream));
  } else {
    launch_init_state_bf16(cur_state, nullptr, rows, static_cast<int>(d), options_.state_seed, true,
                           stream);
  }

  if (options_.split_adapter) {
    context_.linear_bf16(embedded_, weight("adapter.weight_h"), nullptr, q_adapter_, rows, d, d);
  }

  const auto lora_r = static_cast<std::int64_t>(c.lora_rank);
  const float lora_scale =
      c.lora_rank > 0U ? (c.lora_alpha / static_cast<float>(c.lora_rank)) : 0.0F;
  for (std::uint32_t r = 0; r < depth; ++r) {
    if (!options_.split_adapter) {
      context_.linear_bf16(embedded_, weight("adapter.weight_h"), nullptr, q_adapter_, rows, d, d);
    }
    context_.linear_bf16(cur_state, weight("adapter.weight_s"), nullptr, nxt_state, rows, d, d,
                         1.0F, 1.0F, q_adapter_);

    const int loop_idx =
        c.lora_rank > 0U
            ? static_cast<int>(std::min<std::uint32_t>(r, c.lora_max_loops - 1U))
            : -1;
    if (loop_idx >= 0) {
      const auto lp = "loop_adapters.adapter_loras." + std::to_string(loop_idx) + ".";
      context_.linear_bf16(cur_state, weight(lp + "A_s"), nullptr, lora_tmp_, rows, lora_r, d);
      context_.linear_bf16(embedded_, weight(lp + "A_h"), nullptr, lora_tmp_, rows, lora_r, d,
                           1.0F, 1.0F);
      context_.linear_bf16(lora_tmp_, weight(lp + "B"), nullptr, nxt_state, rows, d, lora_r,
                           lora_scale, 1.0F);
    }
    std::swap(cur_state, nxt_state);

    const bool skip_kv_write = (interval > 1U) && ((r % interval) != 0U);
    const int group_base =
        static_cast<int>(c.prelude_layers + (r / interval) * c.core_layers);
    for (std::uint32_t i = 0; i < c.core_layers; ++i) {
      run_sandwich_block("core." + std::to_string(i) + ".", cur_state, rows,
                         group_base + static_cast<int>(i), true, skip_kv_write, loop_idx,
                         static_cast<int>(i));
    }
  }

  launch_rmsnorm_bf16(cur_state, weight("final_norm.weight"), cur_state, rows, static_cast<int>(d),
                      c.rms_norm_eps, stream);
  for (std::uint32_t i = 0; i < c.coda_layers; ++i) {
    run_sandwich_block("coda." + std::to_string(i) + ".", cur_state, rows,
                       coda_kv_offset + static_cast<int>(i), true, false, -1, -1);
  }
  launch_rmsnorm_bf16(cur_state, weight("final_norm.weight"), normalized_, rows, static_cast<int>(d),
                      c.rms_norm_eps, stream);
  context_.linear_bf16(normalized_ + static_cast<std::int64_t>(rows - 1) * d,
                       weight("lm_head.weight"), nullptr, logits_, 1,
                       static_cast<std::int64_t>(c.vocab_size), d);
  launch_argmax_bf16(logits_, device_output_tokens_, 1, static_cast<int>(c.vocab_size), stream);

  std::int32_t output{};
  INSTINCT_CUDA(cudaMemcpyAsync(&output, device_output_tokens_, sizeof(output),
                                cudaMemcpyDeviceToHost, stream));
  context_.synchronize();
  return output;
}

std::vector<float> LoopedModel::copy_logits(std::uint32_t batch_index) {
  check(batch_index < max_batch_, "logit batch index out of range");
  const auto count = config().vocab_size;
  std::vector<__nv_bfloat16> host(count);
  const auto* src = logits_ + static_cast<std::uint64_t>(batch_index) * count;
  INSTINCT_CUDA(cudaMemcpyAsync(host.data(), src, host.size() * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToHost, context_.stream()));
  context_.synchronize();
  std::vector<float> result(count);
  for (std::size_t i = 0; i < count; ++i) result[i] = __bfloat162float(host[i]);
  return result;
}

std::uint64_t LoopedModel::estimated_decode_bytes_read(int /*batch*/) const {
  const auto& c = config();
  const auto d = static_cast<std::uint64_t>(c.hidden_size);
  const auto q_w = static_cast<std::uint64_t>(c.num_attention_heads) * c.head_dim();
  const auto kv_w = static_cast<std::uint64_t>(c.num_kv_heads) * c.head_dim();
  const auto block_full = d * (q_w + 2 * kv_w) + d * q_w + 3 * d * c.intermediate_size;
  const auto block_q_only = d * q_w + d * q_w + 3 * d * c.intermediate_size;
  const auto r = options_.recurrence_depth;
  const auto interval = (options_.share_kv_across_loops && c.kv_share_interval > 1U)
                            ? c.kv_share_interval
                            : 1U;
  const auto full_loops = (r + interval - 1U) / interval;
  const auto shared_loops = r - full_loops;
  const auto adapter_reads = options_.split_adapter ? ((r + 1) * d * d) : (2 * r * d * d);
  const auto total_params =
      (c.prelude_layers + c.coda_layers) * block_full +
      full_loops * c.core_layers * block_full +
      shared_loops * c.core_layers * block_q_only +
      adapter_reads +
      static_cast<std::uint64_t>(c.vocab_size) * d;
  return total_params * sizeof(__nv_bfloat16);
}

}  // namespace instinct
