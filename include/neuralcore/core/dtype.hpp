// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <limits>
#include <string_view>

namespace neuralcore {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4,
              "NeuralCore requires IEEE-754 binary32 float");

/// Element types. Only FP32 is implemented.
enum class DType { Float32 };

[[nodiscard]] constexpr std::size_t dtype_size(DType dtype) noexcept {
    switch (dtype) {
        case DType::Float32:
            return sizeof(float);
    }
    return 0;
}

[[nodiscard]] constexpr std::string_view dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::Float32:
            return "float32";
    }
    return "unknown";
}

}  // namespace neuralcore
