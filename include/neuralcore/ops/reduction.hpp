// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "neuralcore/core/tensor.hpp"

namespace neuralcore {

// The one-argument overloads reduce every element to a scalar tensor. The others reduce
// `axis`, which may be negative to count from the end, and either drop it or, if `keepdim`
// is set, retain it with extent 1. An invalid axis throws IndexError.

/// Sum, accumulated in double precision. The sum of no elements is zero.
[[nodiscard]] Tensor sum(const Tensor& x);
[[nodiscard]] Tensor sum(const Tensor& x, std::int64_t axis, bool keepdim = false);

/// Arithmetic mean, accumulated in double precision. Throws ShapeError when reducing over
/// zero elements.
[[nodiscard]] Tensor mean(const Tensor& x);
[[nodiscard]] Tensor mean(const Tensor& x, std::int64_t axis, bool keepdim = false);

/// Maximum. NaN propagates. Throws ShapeError when reducing over zero elements.
[[nodiscard]] Tensor max(const Tensor& x);
[[nodiscard]] Tensor max(const Tensor& x, std::int64_t axis, bool keepdim = false);

}  // namespace neuralcore
