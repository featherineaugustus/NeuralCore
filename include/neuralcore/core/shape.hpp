// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>

namespace neuralcore {

/// Dimensions and row-major strides of a contiguous tensor.
///
/// Rank 0 denotes a scalar with one element; any zero extent denotes an empty tensor.
/// Storage is inline, so copying a Shape never allocates. Shapes are immutable except
/// through assignment.
class Shape {
public:
    static constexpr std::size_t kMaxRank = 8;

    /// Scalar shape: rank 0, one element.
    Shape() noexcept = default;

    /// Throws ShapeError if the rank exceeds kMaxRank, and SizeError if the product of the
    /// non-zero extents overflows std::size_t. Zero extents do not hide such an overflow.
    Shape(std::initializer_list<std::size_t> dims);
    explicit Shape(std::span<const std::size_t> dims);

    /// The one-dimensional shape with zero elements.
    [[nodiscard]] static Shape empty() noexcept;

    [[nodiscard]] std::size_t rank() const noexcept { return rank_; }
    [[nodiscard]] std::size_t numel() const noexcept { return numel_; }

    /// Extent of `axis`; throws IndexError if out of range.
    [[nodiscard]] std::size_t dim(std::size_t axis) const;

    /// Views into this object; not callable on temporaries, which would dangle.
    [[nodiscard]] std::span<const std::size_t> dims() const& noexcept {
        return {dims_.data(), rank_};
    }
    std::span<const std::size_t> dims() const&& = delete;

    /// Row-major strides, in elements. Zero extents count as one when computing strides.
    [[nodiscard]] std::span<const std::size_t> strides() const& noexcept {
        return {strides_.data(), rank_};
    }
    std::span<const std::size_t> strides() const&& = delete;

    /// Maps an axis in [-rank, rank) to [0, rank); throws IndexError otherwise.
    [[nodiscard]] std::size_t normalize_axis(std::int64_t axis) const;

    /// Flat offset of a multi-dimensional index; throws IndexError on a rank mismatch or an
    /// out-of-range index.
    [[nodiscard]] std::size_t offset(std::span<const std::size_t> index) const;

    /// For example "[2, 3]", or "[]" for a scalar.
    [[nodiscard]] std::string to_string() const;

    friend bool operator==(const Shape&, const Shape&) noexcept = default;

private:
    // Entries at or beyond rank_ are always zero, which keeps defaulted equality valid.
    std::array<std::size_t, kMaxRank> dims_{};
    std::array<std::size_t, kMaxRank> strides_{};
    std::size_t rank_ = 0;
    std::size_t numel_ = 1;
};

}  // namespace neuralcore
