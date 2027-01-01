#include "instinct/model_validation.h"

#include "instinct/error.h"
#include "instinct/qwen_validation.h"

#include <initializer_list>
#include <string>
#include <vector>
#include <unordered_set>

namespace instinct {

void validate_gemma3_weights(const ModelFile& file) {
  const auto& config = file.config();
  check(config.model_type == ModelType::gemma3_text,
        "Gemma 3 validation requires a Gemma 3 text artifact");
  const auto expect = [&file](const std::string& name,
                              std::initializer_list<std::uint32_t> shape) {
    const auto& tensor = file.tensor(name);
    const bool quantized = name.starts_with("model.layers.") && name.ends_with("_proj.weight") &&
                           file.quantization().contains(name);
    check(tensor.dtype == DType::fp16 || (quantized && tensor.dtype == DType::int8),
          "Gemma 3 execution requires an FP16 tensor: " + name);
    check(tensor.shape == std::vector<std::uint32_t>(shape),
          "unexpected shape for " + name);
  };

  expect("model.embed_tokens.weight", {config.vocab_size, config.hidden_size});
  expect("model.norm.weight", {config.hidden_size});
  expect("lm_head.weight", {config.vocab_size, config.hidden_size});
  const auto query_width = config.num_attention_heads * config.head_dim();
  const auto kv_width = config.num_kv_heads * config.head_dim();
  for (std::uint32_t layer = 0; layer < config.num_layers; ++layer) {
    const auto prefix = "model.layers." + std::to_string(layer) + ".";
    expect(prefix + "input_layernorm.weight", {config.hidden_size});
    expect(prefix + "post_attention_layernorm.weight", {config.hidden_size});
    expect(prefix + "pre_feedforward_layernorm.weight", {config.hidden_size});
    expect(prefix + "post_feedforward_layernorm.weight", {config.hidden_size});
    expect(prefix + "self_attn.q_proj.weight", {query_width, config.hidden_size});
    expect(prefix + "self_attn.k_proj.weight", {kv_width, config.hidden_size});
    expect(prefix + "self_attn.v_proj.weight", {kv_width, config.hidden_size});
    expect(prefix + "self_attn.o_proj.weight", {config.hidden_size, query_width});
    expect(prefix + "self_attn.q_norm.weight", {config.head_dim()});
    expect(prefix + "self_attn.k_norm.weight", {config.head_dim()});
    expect(prefix + "mlp.gate_proj.weight", {config.intermediate_size, config.hidden_size});
    expect(prefix + "mlp.up_proj.weight", {config.intermediate_size, config.hidden_size});
    expect(prefix + "mlp.down_proj.weight", {config.hidden_size, config.intermediate_size});
  }
}

void validate_recurrent_depth_weights(const ModelFile& file) {
  const auto& c = file.config();
  check(c.model_type == ModelType::recurrent_depth,
        "recurrent_depth validation requires a recurrent_depth artifact");
  const auto expect = [&file](const std::string& name,
                              std::initializer_list<std::uint32_t> shape) {
    const auto& tensor = file.tensor(name);
    check(tensor.dtype == DType::bf16,
          "recurrent_depth execution requires BF16 tensors: " + name);
    check(tensor.shape == std::vector<std::uint32_t>(shape),
          "unexpected shape for " + name);
  };

  const auto d = c.hidden_size;
  const auto q_width = c.num_attention_heads * c.head_dim();
  const auto kv_width = c.num_kv_heads * c.head_dim();
  const auto qkv_width = q_width + 2U * kv_width;

  expect("embedding.weight", {c.vocab_size, d});
  expect("lm_head.weight", {c.vocab_size, d});
  expect("final_norm.weight", {d});
  expect("adapter.weight_s", {d, d});
  expect("adapter.weight_h", {d, d});

  const auto expect_block = [&](const std::string& prefix) {
    expect(prefix + "norm1.weight", {d});
    expect(prefix + "norm2.weight", {d});
    expect(prefix + "norm3.weight", {d});
    expect(prefix + "norm4.weight", {d});
    expect(prefix + "attention.qkv.weight", {qkv_width, d});
    expect(prefix + "attention.out_proj.weight", {d, q_width});
    if (c.qk_bias) {
      expect(prefix + "attention.q_bias", {c.num_attention_heads, c.head_dim()});
      expect(prefix + "attention.k_bias", {c.num_kv_heads, c.head_dim()});
    }
    expect(prefix + "mlp.gate_up.weight", {2U * c.intermediate_size, d});
    expect(prefix + "mlp.down_proj.weight", {d, c.intermediate_size});
  };

  for (std::uint32_t i = 0; i < c.prelude_layers; ++i) {
    expect_block("prelude." + std::to_string(i) + ".");
  }
  for (std::uint32_t i = 0; i < c.core_layers; ++i) {
    expect_block("core." + std::to_string(i) + ".");
  }
  for (std::uint32_t i = 0; i < c.coda_layers; ++i) {
    expect_block("coda." + std::to_string(i) + ".");
  }

  if (c.lora_rank > 0U) {
    const auto r = c.lora_rank;
    for (std::uint32_t loop = 0; loop < c.lora_max_loops; ++loop) {
      const auto lp = "loop_adapters.adapter_loras." + std::to_string(loop) + ".";
      expect(lp + "A_s", {r, d});
      expect(lp + "A_h", {r, d});
      expect(lp + "B", {d, r});
      for (std::uint32_t i = 0; i < c.core_layers; ++i) {
        const auto bp = "loop_adapters.block_loras." + std::to_string(loop) + "." +
                        std::to_string(i) + ".";
        expect(bp + "qkv_lora.A", {r, d});
        expect(bp + "qkv_lora.B", {qkv_width, r});
        expect(bp + "out_lora.A", {r, d});
        expect(bp + "out_lora.B", {d, r});
        expect(bp + "gate_up_lora.A", {r, d});
        expect(bp + "gate_up_lora.B", {2U * c.intermediate_size, r});
        expect(bp + "down_lora.A", {r, c.intermediate_size});
        expect(bp + "down_lora.B", {d, r});
      }
    }
  }

  if (c.has_halting_gate) {
    expect("halting_gate.proj.weight", {1U, d});
    expect("halting_gate.proj.bias", {1U});
  }
}

void validate_model_weights(const ModelFile& file) {
  std::unordered_set<std::string> supported;
  for (std::uint32_t layer = 0; layer < file.config().num_layers; ++layer) {
    const auto prefix = "model.layers." + std::to_string(layer) + ".";
    for (const auto* name : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                             "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
      supported.insert(prefix + name + ".weight");
    }
  }
  for (const auto& [name, spec] : file.quantization()) {
    check(supported.contains(name),
          "only internal projection weights may be quantized");
  }
  switch (file.config().model_type) {
    case ModelType::qwen2:
      validate_qwen2_weights(file, true);
      return;
    case ModelType::gemma3_text:
      validate_gemma3_weights(file);
      return;
    case ModelType::recurrent_depth:
      validate_recurrent_depth_weights(file);
      return;
  }
  throw Error("no tensor contract for model type");
}

}  // namespace instinct
