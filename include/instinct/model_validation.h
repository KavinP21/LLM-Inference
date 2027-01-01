#pragma once

#include "instinct/model_file.h"

namespace instinct {

// Validate the exact tensor contract for any registered model family.
void validate_model_weights(const ModelFile& file);
void validate_gemma3_weights(const ModelFile& file);
void validate_recurrent_depth_weights(const ModelFile& file);

}  // namespace instinct
