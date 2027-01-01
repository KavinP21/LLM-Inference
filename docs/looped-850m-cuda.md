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
| `Iter 3: INT8 Paged KV Cache` | Per-head-token symmetric INT8 KV (`1 B` + FP16 scale, `uint2` 64-bit coalesced loads) | 2x KV capacity & attention bandwidth at 4K-8K context |
| `Iter 4: CUDA Graphs Decode` | Single `cudaGraphLaunch` per decode step across all `R` loops (`4a` BF16 KV, `4b` INT8 KV) | Eliminates ~320 CPU kernel-launch stalls/token on `B=1` |

## 5. Measured Results on RTX 3070 Ti (8 GB GDDR6X, 608.1 GB/s, CUDA 13.5)

- **CUDA unit tests (`instinct_cuda_tests`):** `2/2` passed (`0.99s`).
- **PyTorch vs. C++/CUDA parity (`R=8`, 36 effective layers, identical `s_0`):**
  - `Iter 0` (naive BF16): `max_abs = 0.2188`, `mean_abs = 0.0473`, `cos = 0.999928`, `top1 = 2068` (MATCH)
  - `Iter 2` (fused + Split-K BF16): `max_abs = 0.1875`, `mean_abs = 0.0611`, `cos = 0.999924`, `top1 = 2068` (MATCH)
  - `Iter 3` (INT8 paged KV): `max_abs = 0.1406`, `mean_abs = 0.0242`, `cos = 0.999961`, `top1 = 2068` (MATCH)
  - `Iter 0` vs. `Iter 4` (CUDA Graphs): exact token-for-token greedy decode agreement.

| Workload | `Iter 0` Naive | `Iter 1` Split-Adapter + Fused Norm | `Iter 2` KV-Share + Split-K GQA | `Iter 4` + CUDA Graphs | Speedup | Achieved BW |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1, R=4` (256 ctx) | 52.0 tok/s | 52.5 tok/s | 96.3 tok/s | **103.3 tok/s** | 1.99× | 395.5 GB/s (65.0%) |
| `B=1, R=6` (256 ctx) | 37.4 tok/s | 37.9 tok/s | 69.8 tok/s | **73.1 tok/s** | 1.95× | 382.8 GB/s (62.9%) |
| `B=1, R=8` (256 ctx) | 29.3 tok/s | 31.2 tok/s | 54.5 tok/s | **63.3 tok/s** | 2.16× | 420.7 GB/s (69.2%) |
| `B=8, R=8` (256 ctx) | 207.7 tok/s | 209.9 tok/s | 326.5 tok/s | **333.0 tok/s** | 1.60× | 293.2 GB/s (48.2%) |
| `B=4, R=8` (1536 ctx) | 37.9 tok/s | 38.0 tok/s | **135.5 tok/s** | 123.6 tok/s | 3.58× | 230.9 GB/s (38.0%) |

*(Table above reflects scalar INT8 KV loads prior to `uint2` vectorization in `6af0629`; `Iter 4a/4b` in `bench_looped.cu` now reports both BF16 and vectorized INT8 CUDA Graphs.)*

## 6. Running the Instinct Web App on RTX 3070 Ti

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('kavin251/850M-Looped', local_dir='models/850m-looped-tok', allow_patterns=['*.json'])"
instinct-server --config examples/agents-looped-cuda.json --workspace . --open
```
