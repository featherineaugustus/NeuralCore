// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/core/version.hpp"

namespace neuralcore {

std::string_view version() noexcept {
    return NEURALCORE_VERSION;
}

}  // namespace neuralcore
