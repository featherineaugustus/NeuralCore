// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <initializer_list>
#include <span>
#include <string>

#include "neuralcore/core/buffer.hpp"
#include "neuralcore/core/dtype.hpp"
#include "neuralcore/core/shape.hpp"

namespace neuralcore {

/// A contiguous, row-major FP32 tensor that uniquely owns its storage.
///
/// Tensors are move-only so that copying element data is always visible as clone().
/// A default-constructed or moved-from tensor has shape [0] and owns no storage.
/// Distinct tensors never alias.
class Tensor {
public:
    Tensor() noexcept = default;

    /// Adopts `buffer`; throws ShapeError unless its size equals shape.numel().
    Tensor(const Shape& shape, Buffer buffer);

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor() = default;

    [[nodiscard]] static Tensor zeros(const Shape& shape);
    [[nodiscard]] static Tensor ones(const Shape& shape);
    [[nodiscard]] static Tensor full(const Shape& shape, float value);
    [[nodiscard]] static Tensor scalar(float value);

    /// Copies row-major `values`; throws ShapeError unless there are shape.numel() of them.
    [[nodiscard]] static Tensor from_data(const Shape& shape, std::span<const float> values);
    [[nodiscard]] static Tensor from_data(const Shape& shape, std::initializer_list<float> values);

    /// Deep copy.
    [[nodiscard]] Tensor clone() const;

    [[nodiscard]] const Shape& shape() const& noexcept { return shape_; }
    [[nodiscard]] Shape shape() const&& noexcept { return shape_; }
    [[nodiscard]] std::size_t rank() const noexcept { return shape_.rank(); }
    [[nodiscard]] std::size_t numel() const noexcept { return shape_.numel(); }
    [[nodiscard]] DType dtype() const noexcept { return DType::Float32; }

    /// Row-major elements, valid until the tensor is destroyed, assigned to or moved from.
    /// Not callable on temporaries, which would dangle.
    [[nodiscard]] std::span<float> data() & noexcept { return buffer_.span(); }
    [[nodiscard]] std::span<const float> data() const& noexcept { return buffer_.span(); }
    std::span<const float> data() const&& = delete;

    /// Bounds-checked element access; throws IndexError. Use {} to index a scalar.
    [[nodiscard]] float& at(std::initializer_list<std::size_t> index) &;
    [[nodiscard]] float at(std::initializer_list<std::size_t> index) const&;

    /// The value of a one-element tensor of any rank; throws ShapeError otherwise.
    [[nodiscard]] float item() const;

    /// Changes the shape in place without touching element data. Throws ShapeError and
    /// leaves the tensor unchanged if the element counts differ.
    void reshape(const Shape& shape);

private:
    // Invariant: buffer_.size() == shape_.numel().
    Shape shape_ = Shape::empty();
    Buffer buffer_;
};

/// Nested-bracket rendering of every element, such as "[[1, 2], [3, 4]]".
[[nodiscard]] std::string to_string(const Tensor& tensor);

}  // namespace neuralcore
