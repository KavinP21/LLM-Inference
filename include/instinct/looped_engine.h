#pragma once

#include "instinct/engine.h"
#include "instinct/looped_model.h"
#include "instinct/model_file.h"
#include "instinct/scheduler.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace instinct {

struct SpeculativeResult {
  std::vector<std::int32_t> tokens;
  std::uint32_t accepted_draft_tokens{};
  std::uint32_t total_draft_tokens{};
  std::uint32_t draft_steps{};
  std::uint32_t verify_steps{};
  double prefill_ms{};
  double decode_ms{};
};

class LoopedEngine {
 public:
  LoopedEngine(const std::filesystem::path& model_path, std::uint32_t max_num_sequences = 16,
               std::uint32_t max_model_length = 2048,
               std::uint64_t kv_cache_bytes = 1024ULL << 20U,
               LoopedRuntimeOptions options = {});

  [[nodiscard]] RequestId submit(std::span<const std::int32_t> input_ids,
                                 std::uint32_t max_new_tokens,
                                 std::span<const std::int32_t> eos_token_ids);
  [[nodiscard]] std::vector<TokenEvent> step();
  void cancel(RequestId id) { scheduler_.cancel(id); }
  void forget(RequestId id) { scheduler_.forget(id); }

  [[nodiscard]] std::vector<std::int32_t> generate(
      std::span<const std::int32_t> input_ids, std::uint32_t max_new_tokens,
      std::span<const std::int32_t> eos_token_ids);

  // Self-speculative looped decoding: draft K tokens at shallow recurrence (draft_depth)
  // using the exact same weights, then verify all K+1 tokens in one batched target-depth pass.
  [[nodiscard]] SpeculativeResult generate_speculative(
      std::span<const std::int32_t> input_ids, std::uint32_t max_new_tokens,
      std::span<const std::int32_t> eos_token_ids, std::uint32_t draft_depth = 2,
      std::uint32_t draft_tokens = 4);

  [[nodiscard]] std::vector<float> debug_prefill_logits(
      std::span<const std::int32_t> input_ids,
      std::span<const float> init_state = {});

  [[nodiscard]] const Sequence& sequence(RequestId id) const { return scheduler_.sequence(id); }
  [[nodiscard]] EngineStats stats() const;
  [[nodiscard]] std::uint64_t estimated_decode_bytes_read(int batch = 1) const {
    return model_.estimated_decode_bytes_read(batch);
  }

 private:
  void append_padded_table(RequestId id, std::vector<std::int32_t>& destination) const;

  ModelFile file_;
  KVBlockPool cache_;
  Scheduler scheduler_;
  LoopedModel model_;
  std::uint32_t max_num_sequences_{};
  std::uint32_t max_model_length_{};
  std::uint32_t max_blocks_per_sequence_{};
  std::vector<std::int32_t> token_scratch_;
  std::vector<std::int32_t> position_scratch_;
  std::vector<std::int32_t> length_scratch_;
  std::vector<std::int32_t> table_scratch_;
};

}  // namespace instinct
