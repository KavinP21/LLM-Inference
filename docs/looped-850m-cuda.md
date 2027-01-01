# Running `kavin251/850M-Looped` on NVIDIA RTX 3070 Ti (C++/CUDA, SM 8.6)

This guide builds the from-scratch C++20 / CUDA 12.x backend for the 850M recurrent-depth
transformer (`2 prelude + 4 shared core x R + 2 coda`, `d_model=2816`, `44Q/11KV` 4:1 GQA,
YaRN 8K interleaved RoPE, per-loop rank-16 LoRA, cross-loop KV sharing, `HaltingGate`),
verifies numerical parity against PyTorch, and measures the iterative optimization ladder
(`Iter 0` naive -> `Iter 4` CUDA Graphs) against the RTX 3070 Ti's 608 GB/s GDDR6X roofline.

## Prerequisites (WSL2 Ubuntu 24.04 or Native Linux on RTX 3070 Ti)

- NVIDIA Driver >= 550 + CUDA Toolkit 12.x (`nvcc --version`)
- CMake >= 3.24, Ninja, C++20 compiler (`g++` or `clang++`)
- Python 3.11+ with `torch`, `transformers`, `safetensors`, `huggingface_hub`, `numpy`, `pybind11`

## 1. Build (Release, SM 8.6)

```bash
git checkout looped-850m-cuda
cmake --preset cuda-release
cmake --build --preset cuda-release -j
ctest --preset cuda-release --output-on-failure
```

To also install the Python extension (`_instinct`) and `instinct-export-looped` CLI:

```bash
pip install --no-build-isolation -e ".[export,test]"
```

## 2. Export `kavin251/850M-Looped` to Format v4 `.engine`

Downloads `model.safetensors` + `config.json` from HuggingFace (or points at a local directory),
pre-splits `adapter.weight` into `adapter.weight_s` / `adapter.weight_h` (and `adapter_loras.{r}.A`
into `A_s` / `A_h`), deduplicates tied `lm_head.weight` -> `embedding.weight`, and writes a
256-byte-aligned SHA-256-verified BF16 `.engine` artifact (~1.74 GB):

```bash
mkdir -p models
instinct-export-looped kavin251/850M-Looped models/850m-looped.engine
./build/cuda-release/instinct-inspect-model models/850m-looped.engine
```

## 3. Verify Numerical Parity & Memory Safety

```bash
# CUDA unit tests under NVIDIA Compute Sanitizer (zero races / out-of-bounds)
compute-sanitizer --tool memcheck ./build/cuda-release/instinct_cuda_tests

# End-to-end logit & greedy decode parity vs PyTorch AutoModelForCausalLM
python3 tools/verify_looped_parity.py kavin251/850M-Looped models/850m-looped.engine --depth 8
```

## 4. Run the Iterative Optimization Ladder (`Iter 0` -> `Iter 4`)

Zero-Python C++/CUDA benchmark (`instinct-bench-looped <engine> [depth] [prompt_len] [decode_tokens] [batch]`):

```bash
# Single-stream decode (B=1) at R=4, R=6, R=8
./build/cuda-release/instinct-bench-looped models/850m-looped.engine 4 256 64 1
./build/cuda-release/instinct-bench-looped models/850m-looped.engine 6 256 64 1
./build/cuda-release/instinct-bench-looped models/850m-looped.engine 8 256 64 1

# Batched continuous decoding (B=4, 8, 16) + 2K context stress test
./build/cuda-release/instinct-bench-looped models/850m-looped.engine 8 256 64 8
./build/cuda-release/instinct-bench-looped models/850m-looped.engine 8 1536 64 4
```

### Optimization Stages Measured

| Stage | What Turns On | Target Bottleneck |
| :--- | :--- | :--- |
| `Iter 0: Naive` | Unfused `add + rmsnorm`, recomputed `H*W_h^T` every loop, no KV sharing, 1-warp GQA, eager launches | Baseline |
| `Iter 1: Split-Adapter + Fused Norm` | Hoists `Q = H*W_h^T` once (`beta=1.0` cuBLASLt epilogue) + vectorized `bf16x2` fused Sandwich residual RMSNorm | Kernel launches + adapter HBM reads |
| `Iter 2: KV-Share + Split-K GQA` | Odd loops skip K/V projection & writes (`kv_share_interval=2`) + FlashDecoding Split-K cooperative 4:1 GQA head-group kernel | Attention DRAM reads (4x fewer KV loads) + SM occupancy |
| `Iter 3: INT8 Paged KV Cache` | Per-head-token symmetric INT8 KV (`1 B` + FP16 scale) | 2x KV capacity & attention bandwidth at 4K-8K context |
| `Iter 4: CUDA Graphs Decode` | Single `cudaGraphLaunch` per decode step across all `R` loops | Eliminates ~320 CPU kernel-launch stalls/token on `B=1` |
