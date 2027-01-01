// SPDX-License-Identifier: Apache-2.0
// Internal helpers shared by operator implementations.
#pragma once

#include <cstddef>

#include "neuralcore/core/shape.hpp"

#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "NeuralCore's numerical contracts require IEEE semantics; do not enable fast-math"
#endif

namespace neuralcore::detail {

/// A row-major tensor seen as [outer, extent, inner] around one axis. The element at position
/// (o, e, i) has flat offset (o * extent + e) * inner + i.
struct AxisView {
    std::size_t outer = 1;
    std::size_t extent = 1;
    std::size_t inner = 1;
};

/// The products cannot overflow because Shape bounds the product of its non-zero extents.
inline AxisView split_at_axis(const Shape& shape, std::size_t axis) {
    AxisView view;
    for (std::size_t i = 0; i < axis; ++i) {
        view.outer *= shape.dims()[i];
    }
    view.extent = shape.dims()[axis];
    for (std::size_t i = axis + 1; i < shape.rank(); ++i) {
        view.inner *= shape.dims()[i];
    }
    return view;
}

}  // namespace neuralcore::detail
