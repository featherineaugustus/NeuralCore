// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/core/buffer.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <utility>

#include "neuralcore/core/error.hpp"

namespace neuralcore {

Buffer::Buffer(Buffer&& other) noexcept
    : data_(std::move(other.data_)), size_(std::exchange(other.size_, 0)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        data_ = std::move(other.data_);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void Buffer::Deleter::operator()(float* ptr) const noexcept {
    ::operator delete(ptr, std::align_val_t{kAlignment});
}

Buffer Buffer::uninitialized(std::size_t count) {
    // Objects larger than PTRDIFF_MAX bytes would make pointer differences undefined.
    constexpr auto kMaxBytes = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (count > kMaxBytes / sizeof(float)) {
        throw SizeError("cannot allocate " + std::to_string(count) +
                        " float32 elements: byte size is too large");
    }
    Buffer buffer;
    if (count > 0) {
        // float is an implicit-lifetime type, so this allocation starts the array's lifetime.
        buffer.data_.reset(static_cast<float*>(
            ::operator new(count * sizeof(float), std::align_val_t{kAlignment})));
        buffer.size_ = count;
    }
    return buffer;
}

Buffer Buffer::zeros(std::size_t count) {
    Buffer buffer = uninitialized(count);
    std::ranges::fill(buffer.span(), 0.0F);
    return buffer;
}

}  // namespace neuralcore
