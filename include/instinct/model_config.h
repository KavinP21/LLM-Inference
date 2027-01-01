#pragma once

#include <cstdint>

namespace instinct {

enum class ModelType : std::uint32_t {
  qwen2 = 1,
  gemma3_text = 2,
  recurrent_depth = 3,
};

enum class ActivationType : std::uint32_t { silu = 1, gelu_pytorch_tanh = 2 };

struct ModelConfig {
  std::uint32_t vocab_size{};
  std::uint32_t hidden_size{};
  std::uint32_t intermediate_size{};
  std::uint32_t num_layers{};
  std::uint32_t num_attention_heads{};
  std::uint32_t num_kv_heads{};
  std::uint32_t attention_head_dim{};
  std::uint32_t max_position_embeddings{};
  std::uint32_t eos_token_id{};
  ModelType model_type{ModelType::qwen2};
  ActivationType activation{ActivationType::silu};
  std::uint32_t sliding_window{};
  std::uint32_t sliding_window_pattern{};
  float rope_theta{};
  float rope_local_theta{};
  float rms_norm_eps{};
  float query_pre_attn_scalar{};
  float embedding_scale{1.0F};
  float attn_logit_softcapping{};
  float final_logit_softcapping{};
  float norm_weight_offset{};

  // Version-4 fields for ModelType::recurrent_depth (850M-Looped).
  std::uint32_t prelude_layers{};
  std::uint32_t core_layers{};
  std::uint32_t coda_layers{};
  std::uint32_t default_recurrence{8};
  std::uint32_t original_max_position_embeddings{2048};
  std::uint32_t kv_share_interval{1};
  std::uint32_t lora_max_loops{};
  std::uint32_t lora_rank{};
  float rope_factor{1.0F};
  float lora_alpha{32.0F};
  bool has_halting_gate{false};
  bool qk_bias{false};
  bool tie_word_embeddings{false};

  [[nodiscard]] std::uint32_t head_dim() const {
    return attention_head_dim != 0 ? attention_head_dim : hidden_size / num_attention_heads;
  }

  [[nodiscard]] std::uint32_t kv_layer_count(std::uint32_t depth = 0,
                                             bool honor_kv_sharing = true) const {
    if (model_type != ModelType::recurrent_depth) return num_layers;
    const auto r = depth > 0 ? depth : default_recurrence;
    const auto interval = (honor_kv_sharing && kv_share_interval > 1U) ? kv_share_interval : 1U;
    const auto groups = (r + interval - 1U) / interval;
    return prelude_layers + groups * core_layers + coda_layers;
  }

  void validate() const;
};

}  // namespace instinct
