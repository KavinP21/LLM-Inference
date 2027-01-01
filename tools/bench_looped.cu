#include "instinct/looped_engine.h"

#include <chrono>
#include <cuda_runtime_api.h>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct BenchStage {
  const char* name;
  instinct::LoopedRuntimeOptions opts;
};

double peak_mem_bandwidth_gbs() {
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, dev);
  int mem_clock_khz = 0;
  int bus_width_bits = 0;
  cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev);
  cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
  // DDR = 2x memory clock rate.
  return 2.0 * static_cast<double>(mem_clock_khz) * 1e3 *
         (static_cast<double>(bus_width_bits) / 8.0) / 1e9;
}

std::string gpu_name() {
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, dev);
  return prop.name;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: instinct-bench-looped MODEL.engine [depth=8] [prompt_len=256] [decode_tokens=64] [batch=1]\n";
    return 2;
  }
  const std::string model_path = argv[1];
  const std::uint32_t depth = argc > 2 ? static_cast<std::uint32_t>(std::stoul(argv[2])) : 8U;
  const std::uint32_t prompt_len = argc > 3 ? static_cast<std::uint32_t>(std::stoul(argv[3])) : 256U;
  const std::uint32_t decode_tokens = argc > 4 ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 64U;
  const std::uint32_t batch_size = argc > 5 ? static_cast<std::uint32_t>(std::stoul(argv[5])) : 1U;

  const double peak_bw = peak_mem_bandwidth_gbs();
  std::cout << "# 850M-Looped C++/CUDA Iterative Roofline Benchmark\n"
            << "GPU: " << gpu_name() << " (peak DRAM bandwidth: " << std::fixed
            << std::setprecision(1) << peak_bw << " GB/s)\n"
            << "Config: R=" << depth << ", prompt_len=" << prompt_len
            << ", decode_tokens=" << decode_tokens << ", batch=" << batch_size << "\n\n";

  const std::vector<BenchStage> stages = {
      {"Iter 0: Naive BF16 (unshared KV, unfused)",
       {depth, false, false, false, false, 8, false, false, 0.0F, 4, 42}},
      {"Iter 1: + Split-Adapter & Fused Sandwich Norm",
       {depth, true, true, false, false, 8, false, false, 0.0F, 4, 42}},
      {"Iter 2: + Cross-Loop KV Share + Split-K GQA",
       {depth, true, true, true, true, 8, false, false, 0.0F, 4, 42}},
      {"Iter 3: + Vectorized INT8 Paged KV (4x KV cut)",
       {depth, true, true, true, true, 8, true, false, 0.0F, 4, 42}},
      {"Iter 4a: + CUDA Graphs (BF16 KV)",
       {depth, true, true, true, true, 8, false, true, 0.0F, 4, 42}},
      {"Iter 4b: + CUDA Graphs (INT8 KV)",
       {depth, true, true, true, true, 8, true, true, 0.0F, 4, 42}},
  };

  std::vector<std::int32_t> prompt(prompt_len, 42);
  prompt[0] = 1;
  const std::vector<std::int32_t> no_eos = {};
  const std::uint32_t max_len = std::max<std::uint32_t>(2048U, prompt_len + decode_tokens + 64U);

  std::cout << "| Stage | Aggregate tok/s | Per-stream ms/tok | Achieved GB/s | % Peak BW | KV Pool MB |\n"
            << "| :--- | ---: | ---: | ---: | ---: | ---: |\n";

  for (const auto& stage : stages) {
    try {
      const std::uint64_t kv_budget = 2048ULL << 20U;
      instinct::LoopedEngine engine(model_path, batch_size, max_len, kv_budget, stage.opts);

      // Submit batch_size identical prompts; prefill them first to isolate decode throughput.
      std::vector<instinct::RequestId> ids;
      ids.reserve(batch_size);
      for (std::uint32_t b = 0; b < batch_size; ++b) {
        ids.push_back(engine.submit(prompt, decode_tokens + 4U, no_eos));
      }
      // Drain prefills + 4 warmup decode steps (also captures CUDA Graph on Iter 4).
      for (std::uint32_t w = 0; w < batch_size + 4U; ++w) {
        static_cast<void>(engine.step());
      }

      cudaDeviceSynchronize();
      const auto t0 = std::chrono::steady_clock::now();
      std::uint64_t total_gen = 0;
      for (std::uint32_t s = 0; s < decode_tokens; ++s) {
        const auto evs = engine.step();
        total_gen += evs.size();
      }
      cudaDeviceSynchronize();
      const auto t1 = std::chrono::steady_clock::now();
      const double secs = std::chrono::duration<double>(t1 - t0).count();
      const double agg_tps = static_cast<double>(total_gen) / secs;
      const double ms_per_step = (secs / static_cast<double>(decode_tokens)) * 1000.0;
      const double bytes_per_step =
          static_cast<double>(engine.estimated_decode_bytes_read(static_cast<int>(batch_size)));
      const double achieved_gbs = (bytes_per_step * static_cast<double>(decode_tokens)) / secs / 1e9;
      const double bw_pct = peak_bw > 0.0 ? (100.0 * achieved_gbs / peak_bw) : 0.0;
      const auto st = engine.stats();
      const double kv_mb = static_cast<double>(st.kv_device_bytes) / (1024.0 * 1024.0);

      std::cout << "| " << stage.name << " | " << std::fixed << std::setprecision(1) << agg_tps
                << " | " << std::setprecision(2) << ms_per_step << " | " << std::setprecision(1)
                << achieved_gbs << " | " << std::setprecision(1) << bw_pct << "% | "
                << std::setprecision(1) << kv_mb << " |\n";
    } catch (const std::exception& err) {
      std::cout << "| " << stage.name << " | ERROR: " << err.what() << " | - | - | - | - |\n";
    }
  }
  return 0;
}
