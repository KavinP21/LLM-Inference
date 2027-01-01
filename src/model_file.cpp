#include "instinct/model_file.h"

#include "instinct/error.h"
#include "instinct/sha256.h"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <cmath>
#include <limits>
#include <numeric>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace instinct {
namespace {

constexpr std::array<char, 8> kMagic = {'I', 'N', 'S', 'T', 'I', 'N', 'C', 'T'};
// Files written before the project was renamed.
constexpr std::array<char, 8> kPreviousMagic = {0x46, 0x4f, 0x52, 0x47, 0x45, 0x4c, 0x4c, 0x4d};
constexpr std::uint32_t kVersion = 4;
constexpr std::size_t kFixedHeaderBytes = 96;

template <typename T>
T read_scalar(std::span<const std::byte> bytes, std::size_t& cursor) {
  static_assert(std::is_trivially_copyable_v<T>);
  check(cursor <= bytes.size() && sizeof(T) <= bytes.size() - cursor, "truncated model header");
  T value{};
  std::memcpy(&value, bytes.data() + cursor, sizeof(T));
  cursor += sizeof(T);
  return value;
}

std::uint64_t element_count(const TensorInfo& tensor) {
  std::uint64_t count = 1;
  for (auto dim : tensor.shape) {
    check(dim > 0, "tensor has zero dimension: " + tensor.name);
    check(count <= std::numeric_limits<std::uint64_t>::max() / dim,
          "tensor element count overflow: " + tensor.name);
    count *= dim;
  }
  return count;
}

std::size_t dtype_bytes(DType dtype) {
  switch (dtype) {
    case DType::fp16: return 2;
    case DType::fp32: return 4;
    case DType::int32: return 4;
    case DType::int8: return 1;
    case DType::bf16: return 2;
  }
  throw Error("unknown tensor dtype");
}

}  // namespace

void ModelConfig::validate() const {
  check(vocab_size > 0 && hidden_size > 0 && intermediate_size > 0 && num_layers > 0,
        "model dimensions must be non-zero");
  check(vocab_size <= 1'000'000U && hidden_size <= 65'536U &&
            intermediate_size <= 262'144U && num_layers <= 1'024U,
        "model dimensions exceed runtime safety limits");
  check(num_attention_heads > 0 && num_kv_heads > 0, "attention head counts must be non-zero");
  if (model_type == ModelType::qwen2) {
    check(hidden_size % num_attention_heads == 0 &&
              head_dim() * num_attention_heads == hidden_size,
          "Qwen hidden size must match its attention width");
  }
  check(num_attention_heads % num_kv_heads == 0, "query heads must divide KV heads");
  check(head_dim() % 2 == 0, "RoPE requires an even head dimension");
  check(max_position_embeddings > 0, "maximum position count must be non-zero");
  check(max_position_embeddings <= 16'777'216U, "position limit exceeds runtime safety limit");
  check(eos_token_id < vocab_size, "EOS token id is outside the vocabulary");
  check(std::isfinite(rope_theta) && std::isfinite(rope_local_theta) &&
            std::isfinite(rms_norm_eps) && std::isfinite(query_pre_attn_scalar) &&
            std::isfinite(embedding_scale) && std::isfinite(attn_logit_softcapping) &&
            std::isfinite(final_logit_softcapping) && std::isfinite(norm_weight_offset),
        "model configuration contains a non-finite float");
  check(rope_theta > 0.0F && rope_local_theta > 0.0F && rms_norm_eps > 0.0F &&
            query_pre_attn_scalar > 0.0F && embedding_scale > 0.0F &&
            attn_logit_softcapping >= 0.0F && final_logit_softcapping >= 0.0F,
        "invalid model numerical configuration");
  if (model_type == ModelType::gemma3_text) {
    check(activation == ActivationType::gelu_pytorch_tanh && sliding_window > 0U &&
              sliding_window_pattern > 0U && norm_weight_offset == 1.0F,
          "unsupported Gemma 3 architecture configuration");
  } else if (model_type == ModelType::recurrent_depth) {
    check(activation == ActivationType::silu, "recurrent_depth requires SiLU activation");
    check(hidden_size % num_attention_heads == 0 &&
              head_dim() * num_attention_heads == hidden_size,
          "recurrent_depth hidden size must match attention width");
    check(core_layers > 0U && prelude_layers + core_layers + coda_layers == num_layers,
          "recurrent_depth layer counts must sum to num_layers with core_layers > 0");
    check(default_recurrence > 0U && default_recurrence <= 64U,
          "recurrent_depth default_recurrence out of range");
    check(original_max_position_embeddings > 0U &&
              original_max_position_embeddings <= max_position_embeddings,
          "recurrent_depth original_max_position_embeddings out of range");
    check(kv_share_interval >= 1U && kv_share_interval <= 16U,
          "recurrent_depth kv_share_interval out of range");
    check(std::isfinite(rope_factor) && rope_factor >= 1.0F,
          "recurrent_depth rope_factor must be finite and >= 1");
    check(lora_rank == 0U || (lora_max_loops > 0U && std::isfinite(lora_alpha) && lora_alpha > 0.0F),
          "recurrent_depth LoRA configuration is invalid");
  } else {
    check(model_type == ModelType::qwen2 && activation == ActivationType::silu,
          "unsupported model type or activation");
  }
}

ModelFile::ModelFile(const std::filesystem::path& path) {
  file_descriptor_ = ::open(path.c_str(), O_RDONLY);
  check(file_descriptor_ >= 0, "cannot open model file: " + path.string());
  struct stat status {};
  if (::fstat(file_descriptor_, &status) != 0 || status.st_size < 0) {
    ::close(file_descriptor_);
    file_descriptor_ = -1;
    throw Error("cannot determine model file size: " + path.string());
  }
  file_size_ = static_cast<std::size_t>(status.st_size);
  if (file_size_ < kFixedHeaderBytes) {
    ::close(file_descriptor_);
    file_descriptor_ = -1;
    throw Error("model file is too small");
  }
  void* mapped = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, file_descriptor_, 0);
  if (mapped == MAP_FAILED) {
    ::close(file_descriptor_);
    file_descriptor_ = -1;
    throw Error("cannot memory-map model file: " + path.string());
  }
  mapping_ = static_cast<const std::byte*>(mapped);

  try {
  const auto all = std::span<const std::byte>(mapping_, file_size_);
  std::size_t cursor = 0;
  std::array<char, 8> magic{};
  for (char& byte : magic) byte = read_scalar<char>(all, cursor);
  check(magic == kMagic || magic == kPreviousMagic, "invalid model magic");
  const auto version = read_scalar<std::uint32_t>(all, cursor);
  check(version >= 1U && version <= kVersion, "unsupported model format version");
  format_version_ = version;
  const auto metadata_bytes = read_scalar<std::uint32_t>(all, cursor);
  data_start_ = read_scalar<std::uint64_t>(all, cursor);
  const auto data_bytes = read_scalar<std::uint64_t>(all, cursor);
  std::array<std::uint8_t, 32> metadata_digest{};
  for (auto& byte : metadata_digest) byte = read_scalar<std::uint8_t>(all, cursor);
  for (auto& byte : data_digest_) byte = read_scalar<std::uint8_t>(all, cursor);
  check(cursor == kFixedHeaderBytes, "internal header size mismatch");
  check(kFixedHeaderBytes + metadata_bytes <= file_size_, "metadata extends beyond file");
  check(data_start_ % 256U == 0U, "tensor data is not 256-byte aligned");
  check(data_start_ <= file_size_ && data_bytes == file_size_ - data_start_,
        "invalid tensor data extent");
  check(data_start_ >= kFixedHeaderBytes + metadata_bytes, "tensor data overlaps metadata");

  const auto metadata = all.subspan(kFixedHeaderBytes, metadata_bytes);
  check(sha256(metadata) == metadata_digest, "metadata checksum mismatch");
  check(sha256(all.subspan(data_start_, data_bytes)) == data_digest_, "tensor data checksum mismatch");

  cursor = 0;
  config_.vocab_size = read_scalar<std::uint32_t>(metadata, cursor);
  config_.hidden_size = read_scalar<std::uint32_t>(metadata, cursor);
  config_.intermediate_size = read_scalar<std::uint32_t>(metadata, cursor);
  config_.num_layers = read_scalar<std::uint32_t>(metadata, cursor);
  config_.num_attention_heads = read_scalar<std::uint32_t>(metadata, cursor);
  config_.num_kv_heads = read_scalar<std::uint32_t>(metadata, cursor);
  if (version == 1U) {
    config_.max_position_embeddings = read_scalar<std::uint32_t>(metadata, cursor);
    config_.eos_token_id = read_scalar<std::uint32_t>(metadata, cursor);
    config_.rope_theta = read_scalar<float>(metadata, cursor);
    config_.rms_norm_eps = read_scalar<float>(metadata, cursor);
    config_.attention_head_dim = config_.num_attention_heads == 0U
                                     ? 0U
                                     : config_.hidden_size / config_.num_attention_heads;
    config_.rope_local_theta = config_.rope_theta;
    config_.query_pre_attn_scalar = static_cast<float>(config_.attention_head_dim);
  } else {
    config_.attention_head_dim = read_scalar<std::uint32_t>(metadata, cursor);
    config_.max_position_embeddings = read_scalar<std::uint32_t>(metadata, cursor);
    config_.eos_token_id = read_scalar<std::uint32_t>(metadata, cursor);
    config_.model_type = static_cast<ModelType>(read_scalar<std::uint32_t>(metadata, cursor));
    config_.activation = static_cast<ActivationType>(read_scalar<std::uint32_t>(metadata, cursor));
    config_.sliding_window = read_scalar<std::uint32_t>(metadata, cursor);
    config_.sliding_window_pattern = read_scalar<std::uint32_t>(metadata, cursor);
    config_.rope_theta = read_scalar<float>(metadata, cursor);
    config_.rope_local_theta = read_scalar<float>(metadata, cursor);
    config_.rms_norm_eps = read_scalar<float>(metadata, cursor);
    config_.query_pre_attn_scalar = read_scalar<float>(metadata, cursor);
    config_.embedding_scale = read_scalar<float>(metadata, cursor);
    config_.attn_logit_softcapping = read_scalar<float>(metadata, cursor);
    config_.final_logit_softcapping = read_scalar<float>(metadata, cursor);
    config_.norm_weight_offset = read_scalar<float>(metadata, cursor);
    if (version >= 4U && config_.model_type == ModelType::recurrent_depth) {
      config_.prelude_layers = read_scalar<std::uint32_t>(metadata, cursor);
      config_.core_layers = read_scalar<std::uint32_t>(metadata, cursor);
      config_.coda_layers = read_scalar<std::uint32_t>(metadata, cursor);
      config_.default_recurrence = read_scalar<std::uint32_t>(metadata, cursor);
      config_.original_max_position_embeddings = read_scalar<std::uint32_t>(metadata, cursor);
      config_.kv_share_interval = read_scalar<std::uint32_t>(metadata, cursor);
      config_.lora_max_loops = read_scalar<std::uint32_t>(metadata, cursor);
      config_.lora_rank = read_scalar<std::uint32_t>(metadata, cursor);
      config_.rope_factor = read_scalar<float>(metadata, cursor);
      config_.lora_alpha = read_scalar<float>(metadata, cursor);
      const auto flags = read_scalar<std::uint32_t>(metadata, cursor);
      config_.has_halting_gate = (flags & 1U) != 0U;
      config_.qk_bias = (flags & 2U) != 0U;
      config_.tie_word_embeddings = (flags & 4U) != 0U;
    }
  }
  config_.validate();
  const auto tensor_count = read_scalar<std::uint32_t>(metadata, cursor);
  check(tensor_count < 10000U, "implausible tensor count");

  tensors_.reserve(tensor_count);
  for (std::uint32_t index = 0; index < tensor_count; ++index) {
    const auto name_bytes = read_scalar<std::uint16_t>(metadata, cursor);
    const auto dtype_raw = read_scalar<std::uint8_t>(metadata, cursor);
    const auto rank = read_scalar<std::uint8_t>(metadata, cursor);
    TensorInfo info;
    info.offset = read_scalar<std::uint64_t>(metadata, cursor);
    info.nbytes = read_scalar<std::uint64_t>(metadata, cursor);
    check(rank > 0 && rank <= 8, "invalid tensor rank");
    info.shape.reserve(rank);
    for (std::uint8_t dim = 0; dim < rank; ++dim) {
      info.shape.push_back(read_scalar<std::uint32_t>(metadata, cursor));
    }
    check(cursor <= metadata.size() && name_bytes <= metadata.size() - cursor, "truncated tensor name");
    info.name.assign(reinterpret_cast<const char*>(metadata.data() + cursor), name_bytes);
    cursor += name_bytes;
    check(!info.name.empty(), "empty tensor name");
    info.dtype = static_cast<DType>(dtype_raw);
    const auto elements = element_count(info);
    const auto width = dtype_bytes(info.dtype);
    check(elements <= std::numeric_limits<std::uint64_t>::max() / width,
          "tensor byte count overflow");
    check(info.nbytes == elements * width,
          "tensor byte count does not match shape: " + info.name);
    check(info.offset % 256U == 0U, "unaligned tensor: " + info.name);
    check(info.offset <= data_bytes && info.nbytes <= data_bytes - info.offset,
          "tensor outside data section: " + info.name);
    check(by_name_.emplace(info.name, tensors_.size()).second, "duplicate tensor: " + info.name);
    tensors_.push_back(std::move(info));
  }
  if (version == 3U || (version >= 4U && cursor < metadata.size())) {
    const auto count = read_scalar<std::uint32_t>(metadata, cursor);
    check((version >= 4U || count > 0) && count <= tensor_count, "invalid quantization count");
    for (std::uint32_t index = 0; index < count; ++index) {
      const auto name_size = read_scalar<std::uint16_t>(metadata, cursor);
      QuantizationSpec spec;
      spec.scheme = read_scalar<std::uint8_t>(metadata, cursor);
      spec.axis = read_scalar<std::uint8_t>(metadata, cursor);
      const auto scale_size = read_scalar<std::uint16_t>(metadata, cursor);
      check(name_size > 0 && scale_size > 0 && cursor <= metadata.size() &&
                static_cast<std::size_t>(name_size) + scale_size <= metadata.size() - cursor,
            "truncated quantization names");
      std::string name(reinterpret_cast<const char*>(metadata.data() + cursor), name_size);
      cursor += name_size;
      spec.scale_name.assign(reinterpret_cast<const char*>(metadata.data() + cursor), scale_size);
      cursor += scale_size;
      check(spec.scheme == 1U && spec.axis == 0U, "unsupported quantization scheme or axis");
      check(quantization_.emplace(name, spec).second, "duplicate quantization descriptor");
      const auto& weight = tensor(name);
      const auto& scale = tensor(spec.scale_name);
      check(weight.dtype == DType::int8 && weight.shape.size() == 2,
            "INT8 descriptor requires a rank-2 signed INT8 weight");
      check(scale.dtype == DType::fp32 && scale.shape == std::vector<std::uint32_t>{weight.shape[0]},
            "INT8 scales require one FP32 value per output channel");
      std::size_t scale_cursor = 0;
      const auto scales = tensor_bytes(spec.scale_name);
      while (scale_cursor < scales.size()) {
        const auto value = read_scalar<float>(scales, scale_cursor);
        check(std::isfinite(value) && value > 0.0F, "INT8 scales must be positive and finite");
      }
      const auto weights = tensor_bytes(name);
      check(std::find(weights.begin(), weights.end(), std::byte{128}) == weights.end(),
            "symmetric INT8 weights must be in [-127,127]");
    }
  }
  for (const auto& info : tensors_) {
    check(info.dtype != DType::int8 || quantization_.contains(info.name),
          "INT8 tensor lacks quantization metadata");
  }
  check(cursor == metadata.size(), "unexpected trailing model metadata");
  std::vector<const TensorInfo*> by_offset;
  by_offset.reserve(tensors_.size());
  for (const auto& tensor : tensors_) by_offset.push_back(&tensor);
  std::sort(by_offset.begin(), by_offset.end(), [](const auto* left, const auto* right) {
    return left->offset < right->offset;
  });
  for (std::size_t index = 1; index < by_offset.size(); ++index) {
    const auto& previous = *by_offset[index - 1];
    const auto& current = *by_offset[index];
    if (current.offset == previous.offset) {
      check(current.nbytes == previous.nbytes && current.dtype == previous.dtype &&
                current.shape == previous.shape,
            "incompatible tensors share a data offset");
    } else {
      check(previous.offset + previous.nbytes <= current.offset,
            "tensor data regions partially overlap");
    }
  }
  } catch (...) {
    ::munmap(const_cast<std::byte*>(mapping_), file_size_);
    ::close(file_descriptor_);
    mapping_ = nullptr;
    file_descriptor_ = -1;
    file_size_ = 0;
    throw;
  }
}

ModelFile::~ModelFile() {
  if (mapping_ != nullptr) ::munmap(const_cast<std::byte*>(mapping_), file_size_);
  if (file_descriptor_ >= 0) ::close(file_descriptor_);
}

const TensorInfo& ModelFile::tensor(const std::string& name) const {
  const auto it = by_name_.find(name);
  check(it != by_name_.end(), "missing tensor: " + name);
  return tensors_[it->second];
}

std::span<const std::byte> ModelFile::tensor_bytes(const std::string& name) const {
  const auto& info = tensor(name);
  return std::span<const std::byte>(mapping_, file_size_).subspan(data_start_ + info.offset,
                                                                  info.nbytes);
}

}  // namespace instinct
