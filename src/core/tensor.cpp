// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/core/tensor.hpp"

#include <algorithm>
#include <locale>
#include <sstream>
#include <string>
#include <utility>

#include "neuralcore/core/error.hpp"

namespace neuralcore {
namespace {

void require_numel(const Shape& shape, std::size_t count) {
    if (shape.numel() != count) {
        throw ShapeError("shape " + shape.to_string() + " requires " +
                         std::to_string(shape.numel()) + " elements, got " + std::to_string(count));
    }
}

void write(std::ostream& out, const Shape& shape, std::span<const float> data, std::size_t axis,
           std::size_t offset) {
    if (axis == shape.rank()) {
        out << data[offset];
        return;
    }
    out << '[';
    for (std::size_t i = 0; i < shape.dims()[axis]; ++i) {
        if (i > 0) {
            out << ", ";
        }
        write(out, shape, data, axis + 1, offset + i * shape.strides()[axis]);
    }
    out << ']';
}

}  // namespace

Tensor::Tensor(const Shape& shape, Buffer buffer) : shape_(shape), buffer_(std::move(buffer)) {
    require_numel(shape_, buffer_.size());
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::exchange(other.shape_, Shape::empty())), buffer_(std::move(other.buffer_)) {}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        shape_ = std::exchange(other.shape_, Shape::empty());
        buffer_ = std::move(other.buffer_);
    }
    return *this;
}

Tensor Tensor::zeros(const Shape& shape) {
    return {shape, Buffer::zeros(shape.numel())};
}

Tensor Tensor::ones(const Shape& shape) {
    return full(shape, 1.0F);
}

Tensor Tensor::full(const Shape& shape, float value) {
    Buffer buffer = Buffer::uninitialized(shape.numel());
    std::ranges::fill(buffer.span(), value);
    return {shape, std::move(buffer)};
}

Tensor Tensor::scalar(float value) {
    return full(Shape(), value);
}

Tensor Tensor::from_data(const Shape& shape, std::span<const float> values) {
    require_numel(shape, values.size());
    Buffer buffer = Buffer::uninitialized(values.size());
    std::ranges::copy(values, buffer.span().begin());
    return {shape, std::move(buffer)};
}

Tensor Tensor::from_data(const Shape& shape, std::initializer_list<float> values) {
    return from_data(shape, std::span<const float>(values.begin(), values.size()));
}

Tensor Tensor::clone() const {
    return from_data(shape_, data());
}

float& Tensor::at(std::initializer_list<std::size_t> index) & {
    return data()[shape_.offset({index.begin(), index.size()})];
}

float Tensor::at(std::initializer_list<std::size_t> index) const& {
    return data()[shape_.offset({index.begin(), index.size()})];
}

float Tensor::item() const {
    if (numel() != 1) {
        throw ShapeError("item() requires exactly one element, got shape " + shape_.to_string());
    }
    return data()[0];
}

void Tensor::reshape(const Shape& shape) {
    require_numel(shape, numel());
    shape_ = shape;
}

std::string to_string(const Tensor& tensor) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    write(out, tensor.shape(), tensor.data(), 0, 0);
    return out.str();
}

}  // namespace neuralcore
