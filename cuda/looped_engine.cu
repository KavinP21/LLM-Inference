#include "instinct/looped_engine.h"

#include "instinct/error.h"
#include "instinct/nvtx.h"

#include <algorithm>
#include <chrono>
#include <limits>

namespace instinct {

LoopedEngine::LoopedEngine(const std::filesystem::path& model_path,
                           std::uint32_t max_num_sequences, std::uint32_t max_model_length,
                           std::uint64_t kv_cache_bytes, LoopedRuntimeOptions options)
    : file_(model_path),
      cache_(kv_cache_bytes,
             file_.config().kv_layer_count(options.recurrence_depth, options.share_kv_across_loops),
             file_.config().num_kv_heads, file_.config().head_dim(), 16U,
             options.int8_kv_cache ? 1U : 2U),
      scheduler_(max_num_sequences, max_model_length, cache_),
      model_(file_, max_num_sequences, max_model_length, cache_.stats().total_blocks, 16U, options),
      max_num_sequences_(max_num_sequences),
      max_model_length_(max_model_length),
      max_blocks_per_sequence_((max_model_length + cache_.block_tokens() - 1U) /
                               cache_.block_tokens()) {
  check(max_model_length <= file_.config().max_position_embeddings,
        "runtime length exceeds model position limit");
  token_scratch_.reserve(max_num_sequences);
  position_scratch_.reserve(max_num_sequences);
  length_scratch_.reserve(max_num_sequences);
  table_scratch_.reserve(static_cast<std::size_t>(max_num_sequences) * max_blocks_per_sequence_);
}

RequestId LoopedEngine::submit(std::span<const std::int32_t> input_ids,
                               std::uint32_t max_new_tokens,
                               std::span<const std::int32_t> eos_token_ids) {
  const auto id = scheduler_.submit(input_ids, max_new_tokens, eos_token_ids);
  if (scheduler_.sequence(id).state == SequenceState::rejected) {
    scheduler_.forget(id);
    check(false, "request rejected: invalid length, concurrency limit, or insufficient KV capacity");
  }
  return id;
}

void LoopedEngine::append_padded_table(RequestId id,
                                       std::vector<std::int32_t>& destination) const {
  const auto& source = cache_.block_table(id);
  check(source.size() <= max_blocks_per_sequence_, "KV block table exceeds configured length");
  destination.insert(destination.end(), source.begin(), source.end());
  destination.insert(destination.end(), max_blocks_per_sequence_ - source.size(), -1);
}

std::vector<TokenEvent> LoopedEngine::step() {
  const auto schedule = scheduler_.next();
  std::vector<TokenEvent> events;
  events.reserve(schedule.decode.size() + (schedule.prefill.has_value() ? 1U : 0U));
  try {
    if (!schedule.decode.empty()) {
      const NvtxRange decode_range("looped_engine.decode", 0xff54a24bU);
      token_scratch_.clear();
      position_scratch_.clear();
      length_scratch_.clear();
      table_scratch_.clear();
      for (const auto id : schedule.decode) {
        const auto& seq = scheduler_.sequence(id);
        check(!seq.output_tokens.empty(), "running sequence has no generated input token");
        token_scratch_.push_back(seq.output_tokens.back());
        position_scratch_.push_back(static_cast<std::int32_t>(seq.live_tokens() - 1U));
        length_scratch_.push_back(static_cast<std::int32_t>(seq.live_tokens()));
        append_padded_table(id, table_scratch_);
      }
      const auto generated =
          model_.forward(token_scratch_, position_scratch_, length_scratch_, table_scratch_);
      for (std::size_t i = 0; i < generated.size(); ++i) {
        const bool finished = scheduler_.append_token(schedule.decode[i], generated[i]);
        events.push_back({schedule.decode[i], generated[i], finished});
      }
    }

    if (schedule.prefill.has_value()) {
      const NvtxRange prefill_range("looped_engine.prefill", 0xfff58518U);
      const auto id = *schedule.prefill;
      const auto& seq = scheduler_.sequence(id);
      table_scratch_.clear();
      append_padded_table(id, table_scratch_);
      const auto generated = model_.prefill(seq.prompt_tokens, table_scratch_);
      scheduler_.finish_prefill(id);
      const bool finished = scheduler_.append_token(id, generated);
      events.push_back({id, generated, finished});
    }
  } catch (...) {
    for (const auto id : schedule.decode) scheduler_.cancel(id);
    if (schedule.prefill.has_value()) scheduler_.cancel(*schedule.prefill);
    throw;
  }
  return events;
}

std::vector<std::int32_t> LoopedEngine::generate(std::span<const std::int32_t> input_ids,
                                                 std::uint32_t max_new_tokens,
                                                 std::span<const std::int32_t> eos_token_ids) {
  const auto id = submit(input_ids, max_new_tokens, eos_token_ids);
  try {
    while (true) {
      static_cast<void>(step());
      const auto& seq = scheduler_.sequence(id);
      if (seq.state == SequenceState::completed) {
        auto output = seq.output_tokens;
        scheduler_.forget(id);
        return output;
      }
      check(seq.state != SequenceState::cancelled, "generation terminated without output");
    }
  } catch (...) {
    scheduler_.cancel(id);
    scheduler_.forget(id);
    throw;
  }
}

SpeculativeResult LoopedEngine::generate_speculative(
    std::span<const std::int32_t> input_ids, std::uint32_t max_new_tokens,
    std::span<const std::int32_t> eos_token_ids, std::uint32_t draft_depth,
    std::uint32_t draft_tokens) {
  const auto scheduler_stats = scheduler_.stats();
  check(scheduler_stats.waiting == 0 && scheduler_stats.running == 0,
        "self-speculative decode requires an idle engine");
  const auto target_depth = model_.options().recurrence_depth;
  check(!input_ids.empty() && max_new_tokens > 0U, "invalid prompt or max_new_tokens");
  check(draft_depth >= 1U && draft_depth < target_depth,
        "draft_depth must be in [1, recurrence_depth - 1]");
  check(draft_tokens >= 1U && draft_tokens + 1U <= max_num_sequences_,
        "max_num_sequences must be >= draft_tokens + 1 for speculative verify batch");
  check(input_ids.size() + max_new_tokens <= max_model_length_,
        "prompt + max_new_tokens exceeds max_model_length");

  const auto is_eos = [&](std::int32_t tok) {
    return std::find(eos_token_ids.begin(), eos_token_ids.end(), tok) != eos_token_ids.end();
  };

  const std::uint32_t needed_tokens = std::min<std::uint32_t>(
      max_model_length_,
      static_cast<std::uint32_t>(input_ids.size()) + max_new_tokens + draft_tokens + 1U);
  constexpr auto spec_id = std::numeric_limits<RequestId>::max() - 1U;
  check(cache_.reserve(spec_id, needed_tokens), "insufficient KV cache for speculative decode");

  SpeculativeResult res;
  res.tokens.reserve(max_new_tokens);
  try {
    check(cache_.ensure_tokens(spec_id, needed_tokens),
          "speculative KV block allocation failed");

    std::vector<std::int32_t> single_table;
    single_table.reserve(max_blocks_per_sequence_);
    append_padded_table(spec_id, single_table);

    std::vector<std::int32_t> verify_tables;
    verify_tables.reserve(static_cast<std::size_t>(draft_tokens + 1U) * max_blocks_per_sequence_);
    for (std::uint32_t i = 0; i <= draft_tokens; ++i) {
      verify_tables.insert(verify_tables.end(), single_table.begin(), single_table.end());
    }

    const auto t_pre0 = std::chrono::steady_clock::now();
    const auto first_tok = model_.prefill(input_ids, single_table);
    const auto t_pre1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    res.tokens.push_back(first_tok);
    if (is_eos(first_tok) || res.tokens.size() >= max_new_tokens) {
      cache_.release(spec_id);
      return res;
    }

    std::uint32_t pos_cur = static_cast<std::uint32_t>(input_ids.size());
    std::int32_t t_cur = first_tok;

    std::vector<std::int32_t> draft_toks(draft_tokens);
    std::vector<std::int32_t> verify_toks(draft_tokens + 1U);
    std::vector<std::int32_t> verify_pos(draft_tokens + 1U);
    std::vector<std::int32_t> verify_len(draft_tokens + 1U);
    std::int32_t one_tok[1]{};
    std::int32_t one_pos[1]{};
    std::int32_t one_len[1]{};

    const auto t_dec0 = std::chrono::steady_clock::now();
    bool done = false;
    while (!done && res.tokens.size() < max_new_tokens && pos_cur < max_model_length_) {
      const auto remaining = static_cast<std::uint32_t>(max_new_tokens - res.tokens.size());
      const auto max_k_ctx =
          (pos_cur + 1U < max_model_length_) ? (max_model_length_ - 1U - pos_cur) : 0U;

      if (remaining == 1U || max_k_ctx == 0U) {
        one_tok[0] = t_cur;
        one_pos[0] = static_cast<std::int32_t>(pos_cur);
        one_len[0] = static_cast<std::int32_t>(pos_cur + 1U);
        const auto out =
            model_.forward_at_depth(one_tok, one_pos, one_len, single_table, target_depth, true);
        ++res.verify_steps;
        res.tokens.push_back(out[0]);
        if (is_eos(out[0]) || res.tokens.size() >= max_new_tokens) {
          done = true;
        } else {
          ++pos_cur;
          t_cur = out[0];
        }
        continue;
      }

      const std::uint32_t k = std::min<std::uint32_t>(draft_tokens, max_k_ctx);
      std::int32_t d_in = t_cur;
      for (std::uint32_t j = 0; j < k; ++j) {
        one_tok[0] = d_in;
        one_pos[0] = static_cast<std::int32_t>(pos_cur + j);
        one_len[0] = static_cast<std::int32_t>(pos_cur + j + 1U);
        const auto d_out =
            model_.forward_at_depth(one_tok, one_pos, one_len, single_table, draft_depth, true);
        ++res.draft_steps;
        draft_toks[j] = d_out[0];
        d_in = d_out[0];
      }

      verify_toks[0] = t_cur;
      verify_pos[0] = static_cast<std::int32_t>(pos_cur);
      verify_len[0] = static_cast<std::int32_t>(pos_cur + 1U);
      for (std::uint32_t j = 0; j < k; ++j) {
        verify_toks[j + 1U] = draft_toks[j];
        verify_pos[j + 1U] = static_cast<std::int32_t>(pos_cur + j + 1U);
        verify_len[j + 1U] = static_cast<std::int32_t>(pos_cur + j + 2U);
      }

      const auto m = k + 1U;
      const auto verified = model_.forward_at_depth(
          std::span<const std::int32_t>(verify_toks.data(), m),
          std::span<const std::int32_t>(verify_pos.data(), m),
          std::span<const std::int32_t>(verify_len.data(), m),
          std::span<const std::int32_t>(verify_tables.data(),
                                        static_cast<std::size_t>(m) * max_blocks_per_sequence_),
          target_depth, true);
      ++res.verify_steps;

      bool all_accepted = true;
      std::uint32_t advance = 0;
      std::int32_t next_tok = 0;
      for (std::uint32_t j = 0; j < k; ++j) {
        const auto v = verified[j];
        res.tokens.push_back(v);
        ++res.total_draft_tokens;
        const bool matched = (v == draft_toks[j]);
        if (matched) ++res.accepted_draft_tokens;
        if (is_eos(v) || res.tokens.size() >= max_new_tokens) {
          done = true;
          all_accepted = false;
          break;
        }
        if (!matched) {
          advance = j + 1U;
          next_tok = v;
          all_accepted = false;
          break;
        }
      }
      if (!done) {
        if (all_accepted) {
          const auto bonus = verified[k];
          res.tokens.push_back(bonus);
          if (is_eos(bonus) || res.tokens.size() >= max_new_tokens) {
            done = true;
          } else {
            pos_cur += k + 1U;
            t_cur = bonus;
          }
        } else {
          pos_cur += advance;
          t_cur = next_tok;
        }
      }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    cache_.release(spec_id);
    return res;
  } catch (...) {
    cache_.release(spec_id);
    throw;
  }
}

std::vector<float> LoopedEngine::debug_prefill_logits(std::span<const std::int32_t> input_ids,
                                                      std::span<const float> init_state) {
  const auto scheduler_stats = scheduler_.stats();
  check(scheduler_stats.waiting == 0 && scheduler_stats.running == 0,
        "debug logits require an idle engine");
  check(!input_ids.empty() && input_ids.size() <= max_model_length_,
        "invalid debug prompt length");
  constexpr auto debug_id = std::numeric_limits<RequestId>::max();
  check(cache_.reserve(debug_id, static_cast<std::uint32_t>(input_ids.size())),
        "insufficient KV cache for debug logits");
  try {
    check(cache_.ensure_tokens(debug_id, static_cast<std::uint32_t>(input_ids.size())),
          "debug KV allocation unexpectedly failed");
    if (!init_state.empty()) {
      model_.set_debug_init_state(init_state);
    }
    table_scratch_.clear();
    append_padded_table(debug_id, table_scratch_);
    static_cast<void>(model_.prefill(input_ids, table_scratch_));
    auto logits = model_.copy_logits();
    model_.clear_debug_init_state();
    cache_.release(debug_id);
    return logits;
  } catch (...) {
    model_.clear_debug_init_state();
    cache_.release(debug_id);
    throw;
  }
}

EngineStats LoopedEngine::stats() const {
  return {scheduler_.stats(), cache_.stats(), model_.model_bytes(), model_.kv_bytes()};
}

}  // namespace instinct
