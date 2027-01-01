#pragma once

#include "instinct/cuda_arena.h"
#include "instinct/execution_context.h"
#include "instinct/model_weights.h"

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace instinct {

struct LoopedRuntimeOptions {
  std::uint32_t recurrence_depth{8};
  bool split_adapter{true};         // Iteration 1: precompute Q = H * W_h^T once per pass
  bool fuse_sandwich_norm{true};    // Iteration 1: fused add + RMSNorm
  bool share_kv_across_loops{true}; // Iteration 2: honor kv_share_interval=2
  bool use_splitk_gqa{true};        // Iteration 2: FlashDecoding Split-K + 4:1 GQA sharing
  std::uint32_t splitk_partitions{8};
  bool int8_kv_cache{false};        // Iteration 3: symmetric INT8 paged KV cache
  bool use_cuda_graphs{true};       // Iteration 4: capture decode step into cudaGraphExec_t
  float halt_threshold{0.0F};       // Optional HaltingGate early exit (0 = disabled)
  std::uint32_t min_depth{4};
  std::uint64_t state_seed{42};
};

class LoopedModel {
 public:
  LoopedModel(const ModelFile& file, std::uint32_t max_batch, std::uint32_t max_model_length,
              std::uint32_t kv_blocks, std::uint32_t block_tokens = 16,
              LoopedRuntimeOptions options = {});
  ~LoopedModel();
  LoopedModel(const LoopedModel&) = delete;
  LoopedModel& operator=(const LoopedModel&) = delete;

  [[nodiscard]] std::vector<std::int32_t> forward(
      std::span<const std::int32_t> tokens, std::span<const std::int32_t> positions,
      std::span<const std::int32_t> context_lengths,
      std::span<const std::int32_t> block_tables);

  // Decode or multi-token speculative verify pass at an explicit recurrence depth (1..options.recurrence_depth).
  // When same_sequence=true, all rows use seq_id=0 for deterministic s_0 so K+1 verification
  // matches single-token B=1 decode bit-for-bit.
  [[nodiscard]] std::vector<std::int32_t> forward_at_depth(
      std::span<const std::int32_t> tokens, std::span<const std::int32_t> positions,
      std::span<const std::int32_t> context_lengths,
      std::span<const std::int32_t> block_tables, std::uint32_t depth,
      bool same_sequence = false);

  [[nodiscard]] std::int32_t prefill(std::span<const std::int32_t> tokens,
                                     std::span<const std::int32_t> block_table);

  // Parity test hook: supply explicit host initial latent state [rows * hidden_size] in float32.
  void set_debug_init_state(std::span<const float> host_state);
  void clear_debug_init_state() { has_debug_init_state_ = false; }

  [[nodiscard]] std::vector<float> copy_logits(std::uint32_t batch_index = 0);
  [[nodiscard]] const ModelConfig& config() const { return weights_.config(); }
  [[nodiscard]] const LoopedRuntimeOptions& options() const { return options_; }
  [[nodiscard]] std::uint64_t kv_bytes() const { return kv_bytes_; }
  [[nodiscard]] std::uint64_t model_bytes() const { return weights_.device_bytes(); }
  [[nodiscard]] std::uint32_t total_kv_layers() const { return total_kv_layers_; }
  [[nodiscard]] std::uint64_t estimated_decode_bytes_read(int batch) const;

 private:
  struct GraphKey {
    int batch{};
    std::uint32_t depth{};
    bool same_sequence{};
    bool operator==(const GraphKey&) const = default;
  };
  struct GraphKeyHash {
    std::size_t operator()(const GraphKey& k) const noexcept {
      return (static_cast<std::size_t>(k.batch) << 17U) ^
             (static_cast<std::size_t>(k.depth) << 1U) ^
             static_cast<std::size_t>(k.same_sequence ? 1U : 0U);
    }
  };

  const __nv_bfloat16* weight(const std::string& name) const;
  __nv_bfloat16* allocate_bf16(std::size_t elements);
  void build_yarn_rope_tables();
  void run_sandwich_block(const std::string& prefix, __nv_bfloat16* x, int rows, int kv_layer,
                          bool is_prefill, bool skip_kv_write, int loop_idx, int core_block_idx);
  void enqueue_decode_body(int batch, std::uint32_t depth, bool same_sequence);

  LoopedRuntimeOptions options_{};
  std::uint32_t max_batch_{};
  std::uint32_t max_model_length_{};
  std::uint32_t max_blocks_per_sequence_{};
  std::uint32_t block_tokens_{};
  std::uint32_t activation_rows_{};
  std::uint32_t total_kv_layers_{};
  ExecutionContext context_;
  ModelWeights weights_;
  CudaArena activations_;
  CudaArena kv_cache_;
  std::uint64_t kv_bytes_{};

  std::int32_t* device_tokens_{};
  std::int32_t* device_positions_{};
  std::int32_t* device_lengths_{};
  std::int32_t* device_tables_{};
  std::int32_t* device_output_tokens_{};
  float* rope_cos_{};
  float* rope_sin_{};
  float* halt_probs_{};
  float* splitk_out_{};
  float* splitk_m_{};
  float* splitk_l_{};

  __nv_bfloat16* embedded_{};
  __nv_bfloat16* state_{};
  __nv_bfloat16* q_adapter_{};
  __nv_bfloat16* state_next_{};
  __nv_bfloat16* normalized_{};
  __nv_bfloat16* qkv_{};
  __nv_bfloat16* query_{};
  __nv_bfloat16* attention_{};
  __nv_bfloat16* update_{};
  __nv_bfloat16* gate_up_{};
  __nv_bfloat16* mlp_{};
  __nv_bfloat16* lora_tmp_{};
  __nv_bfloat16* logits_{};
  __nv_bfloat16* debug_init_state_{};
  bool has_debug_init_state_{false};

  __nv_bfloat16* kv_bf16_{};
  std::int8_t* kv_int8_{};
  half* kv_scales_{};

  std::unordered_map<GraphKey, cudaGraphExec_t, GraphKeyHash> decode_graphs_;
};

}  // namespace instinct
