// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/ops/linalg.hpp"

#include <utility>

#include "neuralcore/core/error.hpp"
#include "ops/common.hpp"

namespace neuralcore {

Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2 || a.shape().dim(1) != b.shape().dim(0)) {
        throw ShapeError("matmul requires shapes [m, k] and [k, n], got " + a.shape().to_string() +
                         " and " + b.shape().to_string());
    }
    const std::size_t rows = a.shape().dim(0);
    const std::size_t inner = a.shape().dim(1);
    const std::size_t cols = b.shape().dim(1);

    const Shape shape{rows, cols};
    Buffer result = Buffer::zeros(shape.numel());
    const float* lhs = a.data().data();
    const float* rhs = b.data().data();
    float* out = result.span().data();

    // The i-k-j order reads both operands sequentially, yet adds the products for each output
    // element in the same order as the textbook dot product. Zeros in `a` are deliberately not
    // skipped: 0 * inf must still produce NaN.
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t k = 0; k < inner; ++k) {
            const float scale = lhs[i * inner + k];
            for (std::size_t j = 0; j < cols; ++j) {
                out[i * cols + j] += scale * rhs[k * cols + j];
            }
        }
    }
    return {shape, std::move(result)};
}

Tensor transpose(const Tensor& x) {
    if (x.rank() != 2) {
        throw ShapeError("transpose requires a rank-2 tensor, got " + x.shape().to_string());
    }
    const std::size_t rows = x.shape().dim(0);
    const std::size_t cols = x.shape().dim(1);
    Buffer result = Buffer::uninitialized(x.numel());
    const auto in = x.data();
    const auto out = result.span();
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out[c * rows + r] = in[r * cols + c];
        }
    }
    return {Shape{cols, rows}, std::move(result)};
}

}  // namespace neuralcore
