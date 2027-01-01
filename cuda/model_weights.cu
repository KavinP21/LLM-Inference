#include "instinct/model_weights.h"

#include "instinct/cuda_utils.h"
#include "instinct/error.h"
#include "instinct/model_validation.h"

#include <unordered_map>
#include <unordered_set>

namespace instinct {

std::size_t ModelWeights::required_bytes(const ModelFile& file) {
  std::size_t total = 0;
  std::unordered_set<std::uint64_t> seen_offsets;
  for (const auto& tensor : file.tensors()) {
    if (seen_offsets.insert(tensor.offset).second) {
      total = (total + 255U) / 256U * 256U + tensor.nbytes;
    }
  }
  return total;
}

ModelWeights::ModelWeights(const ModelFile& file, cudaStream_t stream)
    : config_(file.config()), arena_(required_bytes(file)) {
  validate_model_weights(file);
  const auto expected_dtype =
      file.config().model_type == ModelType::recurrent_depth ? DType::bf16 : DType::fp16;
  std::unordered_map<std::uint64_t, void*> device_by_offset;
  for (const auto& info : file.tensors()) {
    check(info.dtype == expected_dtype,
          "unsupported device tensor dtype for " + info.name);
    void* destination{};
    if (const auto alias = device_by_offset.find(info.offset); alias != device_by_offset.end()) {
      destination = alias->second;
    } else {
      destination = arena_.allocate(info.nbytes);
      const auto source = file.tensor_bytes(info.name);
      INSTINCT_CUDA(
          cudaMemcpyAsync(destination, source.data(), source.size(), cudaMemcpyHostToDevice, stream));
      device_by_offset.emplace(info.offset, destination);
    }
    tensors_.emplace(info.name, DeviceTensor{destination, info.dtype, info.shape, info.nbytes});
  }
  INSTINCT_CUDA(cudaStreamSynchronize(stream));
}

const DeviceTensor& ModelWeights::tensor(const std::string& name) const {
  const auto it = tensors_.find(name);
  check(it != tensors_.end(), "missing device tensor: " + name);
  return it->second;
}

}  // namespace instinct
