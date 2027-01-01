// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string_view>

namespace neuralcore {

/// Library version as "major.minor.patch", taken from the CMake project version.
[[nodiscard]] std::string_view version() noexcept;

}  // namespace neuralcore
