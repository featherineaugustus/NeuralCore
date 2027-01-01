// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/ops/elementwise.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <utility>

#include "neuralcore/core/error.hpp"
#include "ops/common.hpp"

namespace neuralcore {
namespace {

using Extents = std::array<std::size_t, Shape::kMaxRank>;

/// Strides for reading `shape` as if expanded to `rank` axes; broadcast axes get stride 0.
Extents broadcast_strides(const Shape& shape, std::size_t rank) {
    Extents strides{};
    const std::size_t lead = rank - shape.rank();
    for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
        strides[lead + axis] = shape.dims()[axis] == 1 ? 0 : shape.strides()[axis];
    }
    return strides;
}

template <typename Op>
Tensor binary(const Tensor& a, const Tensor& b, Op op) {
    const auto lhs = a.data();
    const auto rhs = b.data();

    if (a.shape() == b.shape()) {
        Buffer result = Buffer::uninitialized(a.numel());
        std::ranges::transform(lhs, rhs, result.span().begin(), op);
        return {a.shape(), std::move(result)};
    }

    const Shape shape = broadcast_shapes(a.shape(), b.shape());
    Buffer result = Buffer::uninitialized(shape.numel());
    const auto out = result.span();

    // The shapes differ, so the output has at least one axis. Run the last axis as the inner
    // loop and step the remaining axes like an odometer.
    const std::size_t last = shape.rank() - 1;
    const std::size_t width = shape.dims()[last];
    const Extents a_strides = broadcast_strides(a.shape(), shape.rank());
    const Extents b_strides = broadcast_strides(b.shape(), shape.rank());
    Extents index{};
    std::size_t a_row = 0;
    std::size_t b_row = 0;
    for (std::size_t row = 0; row < shape.numel(); row += width) {
        for (std::size_t i = 0; i < width; ++i) {
            out[row + i] = op(lhs[a_row + i * a_strides[last]], rhs[b_row + i * b_strides[last]]);
        }
        for (std::size_t axis = last; axis-- > 0;) {
            a_row += a_strides[axis];
            b_row += b_strides[axis];
            if (++index[axis] < shape.dims()[axis]) {
                break;
            }
            a_row -= a_strides[axis] * index[axis];
            b_row -= b_strides[axis] * index[axis];
            index[axis] = 0;
        }
    }
    return {shape, std::move(result)};
}

}  // namespace

Shape broadcast_shapes(const Shape& a, const Shape& b) {
    const std::size_t rank = std::max(a.rank(), b.rank());
    Extents dims{};
    for (std::size_t i = 0; i < rank; ++i) {  // i counts axes from the last one
        const std::size_t a_dim = i < a.rank() ? a.dims()[a.rank() - 1 - i] : 1;
        const std::size_t b_dim = i < b.rank() ? b.dims()[b.rank() - 1 - i] : 1;
        if (a_dim != b_dim && a_dim != 1 && b_dim != 1) {
            throw ShapeError("cannot broadcast shapes " + a.to_string() + " and " + b.to_string());
        }
        dims[rank - 1 - i] = a_dim == 1 ? b_dim : a_dim;
    }
    return Shape(std::span<const std::size_t>(dims.data(), rank));
}

Tensor add(const Tensor& a, const Tensor& b) {
    return binary(a, b, std::plus<float>{});
}

Tensor sub(const Tensor& a, const Tensor& b) {
    return binary(a, b, std::minus<float>{});
}

Tensor mul(const Tensor& a, const Tensor& b) {
    return binary(a, b, std::multiplies<float>{});
}

Tensor div(const Tensor& a, const Tensor& b) {
    return binary(a, b, std::divides<float>{});
}

}  // namespace neuralcore
