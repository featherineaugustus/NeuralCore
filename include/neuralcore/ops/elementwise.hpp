// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "neuralcore/core/tensor.hpp"

namespace neuralcore {

/// Shape resulting from NumPy-style broadcasting. Shapes are aligned at their last axis;
/// paired extents must be equal, or one of them must be 1. Throws ShapeError otherwise.
[[nodiscard]] Shape broadcast_shapes(const Shape& a, const Shape& b);

/// Elementwise arithmetic with broadcasting. Each result is the correctly rounded IEEE-754
/// operation, so division by zero yields an infinity or NaN rather than an error.
[[nodiscard]] Tensor add(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor sub(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor mul(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor div(const Tensor& a, const Tensor& b);

}  // namespace neuralcore
