#include "instinct/model_file.h"
#include "instinct/model_validation.h"

#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: instinct-inspect-model MODEL.engine\n";
    return 2;
  }
  try {
    const instinct::ModelFile model(argv[1]);
    instinct::validate_model_weights(model);
    const auto& config = model.config();
    const auto model_type = config.model_type == instinct::ModelType::qwen2
                                ? "qwen2"
                                : (config.model_type == instinct::ModelType::gemma3_text
                                       ? "gemma3_text"
                                       : "recurrent_depth");
    std::cout << "format: Instinct v" << model.format_version() << '\n'
              << "model_type: " << model_type << '\n'
              << "vocab_size: " << config.vocab_size << '\n'
              << "hidden_size: " << config.hidden_size << '\n'
              << "intermediate_size: " << config.intermediate_size << '\n'
              << "layers: " << config.num_layers << '\n';
    if (config.model_type == instinct::ModelType::recurrent_depth) {
      std::cout << "recurrent_topology: " << config.prelude_layers << "+"
                << config.core_layers << "x" << config.default_recurrence << "+"
                << config.coda_layers << '\n'
                << "kv_share_interval: " << config.kv_share_interval << '\n'
                << "kv_layers_default: " << config.kv_layer_count() << '\n'
                << "lora_rank: " << config.lora_rank << " (max_loops=" << config.lora_max_loops
                << ")\n"
                << "halting_gate: " << (config.has_halting_gate ? "true" : "false") << '\n';
    }
    std::cout << "attention_heads: " << config.num_attention_heads << '\n'
              << "kv_heads: " << config.num_kv_heads << '\n'
              << "head_dim: " << config.head_dim() << '\n'
              << "max_positions: " << config.max_position_embeddings << '\n'
              << "tensors: " << model.tensors().size() << '\n'
              << "quantized_matrices: " << model.quantization().size() << '\n'
              << "data_sha256: ";
    for (const auto byte : model.data_digest()) {
      std::cout << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(byte);
    }
    std::cout << std::dec << '\n';
  } catch (const std::exception& error) {
    std::cerr << "invalid model: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
