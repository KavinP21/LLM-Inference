#include "instinct/engine.h"
#include "instinct/looped_engine.h"
#include "instinct/scheduler.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cuda_runtime_api.h>

namespace py = pybind11;

PYBIND11_MODULE(_instinct, module) {
  module.doc() = "Instinct C++/CUDA runtime";
  module.def("build_info", [] {
    int runtime_version = 0;
    int driver_version = 0;
    cudaRuntimeGetVersion(&runtime_version);
    cudaDriverGetVersion(&driver_version);
    py::dict result;
#ifdef NDEBUG
    result["build_type"] = "Release";
#else
    result["build_type"] = "Debug";
#endif
    result["compiler"] = __VERSION__;
    result["cuda_compile_version"] = CUDART_VERSION;
    result["cuda_runtime_version"] = runtime_version;
    result["cuda_driver_version"] = driver_version;
    return result;
  });
  py::enum_<instinct::SequenceState>(module, "SequenceState")
      .value("WAITING", instinct::SequenceState::waiting)
      .value("PREFILLING", instinct::SequenceState::prefilling)
      .value("RUNNING", instinct::SequenceState::running)
      .value("COMPLETED", instinct::SequenceState::completed)
      .value("CANCELLED", instinct::SequenceState::cancelled)
      .value("REJECTED", instinct::SequenceState::rejected);
  py::class_<instinct::TokenEvent>(module, "TokenEvent")
      .def_readonly("request_id", &instinct::TokenEvent::request_id)
      .def_readonly("token", &instinct::TokenEvent::token)
      .def_readonly("finished", &instinct::TokenEvent::finished);
  const auto prefill_logits = [](instinct::Engine& engine,
                                 const std::vector<std::int32_t>& tokens) {
    py::gil_scoped_release release;
    return engine.debug_prefill_logits(tokens);
  };
  py::class_<instinct::Engine>(module, "Engine")
      .def(py::init<const std::filesystem::path&, std::uint32_t, std::uint32_t, std::uint64_t>(),
           py::arg("model_path"), py::arg("max_num_sequences") = 16,
           py::arg("max_model_length") = 2048,
           py::arg("kv_cache_bytes") = 512ULL << 20U)
      .def("submit", [](instinct::Engine& engine, const std::vector<std::int32_t>& tokens,
                         std::uint32_t maximum, const std::vector<std::int32_t>& eos) {
        return engine.submit(tokens, maximum, eos);
      }, py::arg("input_ids"), py::arg("max_new_tokens"), py::arg("eos_token_ids"))
      .def("step", &instinct::Engine::step, py::call_guard<py::gil_scoped_release>())
      .def("cancel", &instinct::Engine::cancel)
      .def("forget", &instinct::Engine::forget)
      .def("stats", [](const instinct::Engine& engine) {
        const auto stats = engine.stats();
        py::dict scheduler;
        scheduler["submitted"] = stats.scheduler.submitted;
        scheduler["completed"] = stats.scheduler.completed;
        scheduler["cancelled"] = stats.scheduler.cancelled;
        scheduler["rejected"] = stats.scheduler.rejected;
        scheduler["waiting"] = stats.scheduler.waiting;
        scheduler["running"] = stats.scheduler.running;
        py::dict cache;
        cache["total_blocks"] = stats.kv_cache.total_blocks;
        cache["allocated_blocks"] = stats.kv_cache.allocated_blocks;
        cache["reserved_blocks"] = stats.kv_cache.reserved_blocks;
        cache["free_blocks"] = stats.kv_cache.free_blocks;
        cache["live_tokens"] = stats.kv_cache.live_tokens;
        cache["internal_fragmentation_tokens"] = stats.kv_cache.internal_fragmentation_tokens;
        cache["allocation_failures"] = stats.kv_cache.allocation_failures;
        cache["occupancy"] = stats.kv_cache.occupancy();
        py::dict result;
        result["scheduler"] = scheduler;
        result["kv_cache"] = cache;
        result["model_bytes"] = stats.model_bytes;
        result["kv_device_bytes"] = stats.kv_device_bytes;
        return result;
      })
      .def("generate", [](instinct::Engine& engine, const std::vector<std::int32_t>& tokens,
                           std::uint32_t maximum, const std::vector<std::int32_t>& eos) {
        py::gil_scoped_release release;
        return engine.generate(tokens, maximum, eos);
      }, py::arg("input_ids"), py::arg("max_new_tokens"), py::arg("eos_token_ids"))
      .def("prefill_logits", prefill_logits, py::arg("input_ids"))
      .def("debug_prefill_logits", prefill_logits, py::arg("input_ids"));

  py::class_<instinct::SpeculativeResult>(module, "SpeculativeResult")
      .def_readonly("tokens", &instinct::SpeculativeResult::tokens)
      .def_readonly("accepted_draft_tokens", &instinct::SpeculativeResult::accepted_draft_tokens)
      .def_readonly("total_draft_tokens", &instinct::SpeculativeResult::total_draft_tokens)
      .def_readonly("draft_steps", &instinct::SpeculativeResult::draft_steps)
      .def_readonly("verify_steps", &instinct::SpeculativeResult::verify_steps)
      .def_readonly("prefill_ms", &instinct::SpeculativeResult::prefill_ms)
      .def_readonly("decode_ms", &instinct::SpeculativeResult::decode_ms);

  py::class_<instinct::LoopedRuntimeOptions>(module, "LoopedRuntimeOptions")
      .def(py::init<>())
      .def_readwrite("recurrence_depth", &instinct::LoopedRuntimeOptions::recurrence_depth)
      .def_readwrite("min_depth", &instinct::LoopedRuntimeOptions::min_depth)
      .def_readwrite("halt_threshold", &instinct::LoopedRuntimeOptions::halt_threshold)
      .def_readwrite("split_adapter", &instinct::LoopedRuntimeOptions::split_adapter)
      .def_readwrite("fuse_sandwich_norm", &instinct::LoopedRuntimeOptions::fuse_sandwich_norm)
      .def_readwrite("share_kv_across_loops",
                     &instinct::LoopedRuntimeOptions::share_kv_across_loops)
      .def_readwrite("use_splitk_gqa", &instinct::LoopedRuntimeOptions::use_splitk_gqa)
      .def_readwrite("int8_kv_cache", &instinct::LoopedRuntimeOptions::int8_kv_cache)
      .def_readwrite("use_cuda_graphs", &instinct::LoopedRuntimeOptions::use_cuda_graphs)
      .def_readwrite("splitk_partitions", &instinct::LoopedRuntimeOptions::splitk_partitions)
      .def_readwrite("state_seed", &instinct::LoopedRuntimeOptions::state_seed);

  const auto looped_prefill_logits = [](instinct::LoopedEngine& engine,
                                        const std::vector<std::int32_t>& tokens,
                                        const std::vector<float>& init_state) {
    py::gil_scoped_release release;
    return engine.debug_prefill_logits(tokens, init_state);
  };
  py::class_<instinct::LoopedEngine>(module, "LoopedEngine")
      .def(py::init<const std::filesystem::path&, std::uint32_t, std::uint32_t, std::uint64_t,
                    instinct::LoopedRuntimeOptions>(),
           py::arg("model_path"), py::arg("max_num_sequences") = 16,
           py::arg("max_model_length") = 2048,
           py::arg("kv_cache_bytes") = 1024ULL << 20U,
           py::arg("options") = instinct::LoopedRuntimeOptions{})
      .def("submit",
           [](instinct::LoopedEngine& engine, const std::vector<std::int32_t>& tokens,
              std::uint32_t maximum, const std::vector<std::int32_t>& eos) {
             return engine.submit(tokens, maximum, eos);
           },
           py::arg("input_ids"), py::arg("max_new_tokens"), py::arg("eos_token_ids"))
      .def("step", &instinct::LoopedEngine::step, py::call_guard<py::gil_scoped_release>())
      .def("cancel", &instinct::LoopedEngine::cancel)
      .def("forget", &instinct::LoopedEngine::forget)
      .def("stats",
           [](const instinct::LoopedEngine& engine) {
             const auto stats = engine.stats();
             py::dict scheduler;
             scheduler["submitted"] = stats.scheduler.submitted;
             scheduler["completed"] = stats.scheduler.completed;
             scheduler["cancelled"] = stats.scheduler.cancelled;
             scheduler["rejected"] = stats.scheduler.rejected;
             scheduler["waiting"] = stats.scheduler.waiting;
             scheduler["running"] = stats.scheduler.running;
             py::dict cache;
             cache["total_blocks"] = stats.kv_cache.total_blocks;
             cache["allocated_blocks"] = stats.kv_cache.allocated_blocks;
             cache["reserved_blocks"] = stats.kv_cache.reserved_blocks;
             cache["free_blocks"] = stats.kv_cache.free_blocks;
             cache["live_tokens"] = stats.kv_cache.live_tokens;
             cache["internal_fragmentation_tokens"] =
                 stats.kv_cache.internal_fragmentation_tokens;
             cache["allocation_failures"] = stats.kv_cache.allocation_failures;
             cache["occupancy"] = stats.kv_cache.occupancy();
             py::dict result;
             result["scheduler"] = scheduler;
             result["kv_cache"] = cache;
             result["model_bytes"] = stats.model_bytes;
             result["kv_device_bytes"] = stats.kv_device_bytes;
             return result;
           })
      .def("generate",
           [](instinct::LoopedEngine& engine, const std::vector<std::int32_t>& tokens,
              std::uint32_t maximum, const std::vector<std::int32_t>& eos) {
             py::gil_scoped_release release;
             return engine.generate(tokens, maximum, eos);
           },
           py::arg("input_ids"), py::arg("max_new_tokens"), py::arg("eos_token_ids"))
      .def("generate_speculative",
           [](instinct::LoopedEngine& engine, const std::vector<std::int32_t>& tokens,
              std::uint32_t maximum, const std::vector<std::int32_t>& eos,
              std::uint32_t draft_depth, std::uint32_t draft_tokens) {
             py::gil_scoped_release release;
             return engine.generate_speculative(tokens, maximum, eos, draft_depth, draft_tokens);
           },
           py::arg("input_ids"), py::arg("max_new_tokens"), py::arg("eos_token_ids"),
           py::arg("draft_depth") = 2, py::arg("draft_tokens") = 4)
      .def("debug_prefill_logits", looped_prefill_logits, py::arg("input_ids"),
           py::arg("init_state") = std::vector<float>{})
      .def("estimated_decode_bytes_read", &instinct::LoopedEngine::estimated_decode_bytes_read,
           py::arg("batch") = 1);
}
