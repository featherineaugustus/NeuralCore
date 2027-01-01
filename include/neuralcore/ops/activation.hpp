// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "neuralcore/core/tensor.hpp"

namespace neuralcore {

enum class GeluMode {
    Exact,  ///< x * Phi(x), where Phi is the standard normal CDF.
    Tanh,   ///< 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
};

/// max(x, 0). NaN propagates; negative zero becomes positive zero.
[[nodiscard]] Tensor relu(const Tensor& x);

/// 1 / (1 + exp(-x)), evaluated without overflow for any x. NaN propagates.
[[nodiscard]] Tensor sigmoid(const Tensor& x);

/// Gaussian error linear unit. The two modes differ by up to about 5e-4, so use the one a
/// model was trained with. Negative infinity maps to the limit, zero. NaN propagates.
[[nodiscard]] Tensor gelu(const Tensor& x, GeluMode mode = GeluMode::Exact);

/// Softmax along `axis`, which may be negative to count from the end.
///
/// Finite inputs of any magnitude are safe. An input of -inf receives probability zero if
/// its slice contains a finite value. A slice that contains NaN or +inf, or consists only of
/// -inf, becomes all NaN. An axis of extent zero yields an empty result. Throws IndexError
/// for an invalid axis, including any axis of a scalar.
[[nodiscard]] Tensor softmax(const Tensor& x, std::int64_t axis);

}  // namespace neuralcore
