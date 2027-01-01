// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <memory>
#include <span>

namespace neuralcore {

/// Uniquely owned, cache-line-aligned FP32 storage. Move-only; a moved-from buffer is empty.
class Buffer {
public:
    static constexpr std::size_t kAlignment = 64;

    Buffer() noexcept = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    ~Buffer() = default;

    /// Allocates `count` elements set to zero. Throws SizeError if the byte size is not
    /// representable, std::bad_alloc if allocation fails. A zero count does not allocate.
    [[nodiscard]] static Buffer zeros(std::size_t count);

    /// As zeros(), but leaves the elements indeterminate. Every element must be written
    /// before it is read.
    [[nodiscard]] static Buffer uninitialized(std::size_t count);

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    /// Views are valid until the buffer is destroyed, assigned to or moved from.
    [[nodiscard]] std::span<float> span() & noexcept { return {data_.get(), size_}; }
    [[nodiscard]] std::span<const float> span() const& noexcept { return {data_.get(), size_}; }
    std::span<const float> span() const&& = delete;

private:
    struct Deleter {
        void operator()(float* ptr) const noexcept;
    };

    std::unique_ptr<float[], Deleter> data_;
    std::size_t size_ = 0;
};

}  // namespace neuralcore
