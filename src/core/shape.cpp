// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/core/shape.hpp"

#include <algorithm>
#include <limits>

#include "neuralcore/core/error.hpp"

namespace neuralcore {

Shape::Shape(std::initializer_list<std::size_t> dims)
    : Shape(std::span<const std::size_t>(dims.begin(), dims.size())) {}

Shape::Shape(std::span<const std::size_t> dims) : rank_(dims.size()) {
    if (dims.size() > kMaxRank) {
        throw ShapeError("rank " + std::to_string(dims.size()) + " exceeds the maximum of " +
                         std::to_string(kMaxRank));
    }
    std::ranges::copy(dims, dims_.begin());

    std::size_t product = 1;
    for (std::size_t axis = rank_; axis-- > 0;) {
        strides_[axis] = product;
        const std::size_t extent = std::max<std::size_t>(dims_[axis], 1);
        if (product > std::numeric_limits<std::size_t>::max() / extent) {
            throw SizeError("element count overflows for shape " + to_string());
        }
        product *= extent;
    }
    numel_ = std::ranges::find(dims, std::size_t{0}) == dims.end() ? product : 0;
}

Shape Shape::empty() noexcept {
    Shape shape;
    shape.rank_ = 1;
    shape.strides_[0] = 1;
    shape.numel_ = 0;
    return shape;
}

std::size_t Shape::dim(std::size_t axis) const {
    if (axis >= rank_) {
        throw IndexError("axis " + std::to_string(axis) + " is out of range for shape " +
                         to_string());
    }
    return dims_[axis];
}

std::size_t Shape::normalize_axis(std::int64_t axis) const {
    const auto rank = static_cast<std::int64_t>(rank_);
    if (axis < -rank || axis >= rank) {
        throw IndexError("axis " + std::to_string(axis) + " is out of range for shape " +
                         to_string());
    }
    return static_cast<std::size_t>(axis < 0 ? axis + rank : axis);
}

std::size_t Shape::offset(std::span<const std::size_t> index) const {
    if (index.size() != rank_) {
        throw IndexError("index of rank " + std::to_string(index.size()) +
                         " does not match shape " + to_string());
    }
    std::size_t result = 0;
    for (std::size_t axis = 0; axis < rank_; ++axis) {
        if (index[axis] >= dims_[axis]) {
            throw IndexError("index " + std::to_string(index[axis]) + " is out of range for axis " +
                             std::to_string(axis) + " of shape " + to_string());
        }
        result += index[axis] * strides_[axis];
    }
    return result;
}

std::string Shape::to_string() const {
    std::string text = "[";
    for (std::size_t axis = 0; axis < rank_; ++axis) {
        if (axis > 0) {
            text += ", ";
        }
        text += std::to_string(dims_[axis]);
    }
    return text + "]";
}

}  // namespace neuralcore
