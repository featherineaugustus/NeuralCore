// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "neuralcore/core/tensor.hpp"

namespace neuralcore {

/// Matrix product of [m, k] and [k, n] tensors, giving [m, n]. With k == 0 the result is all
/// zeros. Throws ShapeError unless both operands have rank 2 and equal inner extents.
[[nodiscard]] Tensor matmul(const Tensor& a, const Tensor& b);

/// Transposed copy of a rank-2 tensor; throws ShapeError for any other rank.
[[nodiscard]] Tensor transpose(const Tensor& x);

}  // namespace neuralcore
