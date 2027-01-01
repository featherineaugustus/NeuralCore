// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/ops/reduction.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "neuralcore/core/error.hpp"
#include "ops/common.hpp"

namespace neuralcore {
namespace {

double plus(double acc, double value) {
    return acc + value;
}

double max_or_nan(double acc, double value) {
    return value > acc || std::isnan(value) ? value : acc;  // a NaN accumulator stays NaN
}

constexpr double kLowest = -std::numeric_limits<double>::infinity();

void require_elements(const char* name, std::size_t count, const Shape& shape) {
    if (count == 0) {
        throw ShapeError(std::string(name) + " over zero elements is undefined for shape " +
                         shape.to_string());
    }
}

template <typename Op>
Tensor reduce_all(const Tensor& x, double init, double divisor, Op op) {
    double acc = init;
    for (const float value : x.data()) {
        acc = op(acc, value);
    }
    return Tensor::scalar(static_cast<float>(acc / divisor));
}

Shape reduced_shape(const Shape& shape, std::size_t axis, bool keepdim) {
    std::array<std::size_t, Shape::kMaxRank> dims{};
    std::size_t rank = 0;
    for (std::size_t i = 0; i < shape.rank(); ++i) {
        if (i != axis) {
            dims[rank++] = shape.dims()[i];
        } else if (keepdim) {
            dims[rank++] = 1;
        }
    }
    return Shape(std::span<const std::size_t>(dims.data(), rank));
}

template <typename Op>
Tensor reduce_axis(const Tensor& x, std::size_t axis, bool keepdim, double init, double divisor,
                   Op op) {
    const auto view = detail::split_at_axis(x.shape(), axis);
    const Shape shape = reduced_shape(x.shape(), axis, keepdim);
    Buffer result = Buffer::uninitialized(shape.numel());
    if (shape.numel() == 0) {
        return {shape, std::move(result)};
    }

    const auto in = x.data();
    const auto out = result.span();
    std::vector<double> acc(view.inner);
    for (std::size_t o = 0; o < view.outer; ++o) {
        std::ranges::fill(acc, init);
        for (std::size_t e = 0; e < view.extent; ++e) {
            const std::size_t row = (o * view.extent + e) * view.inner;
            for (std::size_t i = 0; i < view.inner; ++i) {
                acc[i] = op(acc[i], in[row + i]);
            }
        }
        for (std::size_t i = 0; i < view.inner; ++i) {
            out[o * view.inner + i] = static_cast<float>(acc[i] / divisor);
        }
    }
    return {shape, std::move(result)};
}

}  // namespace

Tensor sum(const Tensor& x) {
    return reduce_all(x, 0.0, 1.0, plus);
}

Tensor sum(const Tensor& x, std::int64_t axis, bool keepdim) {
    return reduce_axis(x, x.shape().normalize_axis(axis), keepdim, 0.0, 1.0, plus);
}

Tensor mean(const Tensor& x) {
    require_elements("mean", x.numel(), x.shape());
    return reduce_all(x, 0.0, static_cast<double>(x.numel()), plus);
}

Tensor mean(const Tensor& x, std::int64_t axis, bool keepdim) {
    const std::size_t dim = x.shape().normalize_axis(axis);
    const std::size_t extent = x.shape().dim(dim);
    require_elements("mean", extent, x.shape());
    return reduce_axis(x, dim, keepdim, 0.0, static_cast<double>(extent), plus);
}

Tensor max(const Tensor& x) {
    require_elements("max", x.numel(), x.shape());
    return reduce_all(x, kLowest, 1.0, max_or_nan);
}

Tensor max(const Tensor& x, std::int64_t axis, bool keepdim) {
    const std::size_t dim = x.shape().normalize_axis(axis);
    require_elements("max", x.shape().dim(dim), x.shape());
    return reduce_axis(x, dim, keepdim, kLowest, 1.0, max_or_nan);
}

}  // namespace neuralcore
