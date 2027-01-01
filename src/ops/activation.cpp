// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/ops/activation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

#include "ops/common.hpp"

namespace neuralcore {
namespace {

// Transcendental functions are evaluated in double and rounded once, so this reference path
// contributes negligible error when it is later compared with optimized kernels.

template <typename Op>
Tensor unary(const Tensor& x, Op op) {
    Buffer result = Buffer::uninitialized(x.numel());
    std::ranges::transform(x.data(), result.span().begin(), op);
    return {x.shape(), std::move(result)};
}

double logistic(double x) {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);  // also the NaN path
    return e / (1.0 + e);
}

float gelu_exact(float value) {
    if (value == -std::numeric_limits<float>::infinity()) {
        return 0.0F;  // the formula would give -inf * 0
    }
    // erfc avoids the cancellation that 1 + erf(x / sqrt(2)) suffers for negative x.
    const double x = value;
    return static_cast<float>(0.5 * x * std::erfc(-x / std::numbers::sqrt2));
}

float gelu_tanh(float value) {
    if (value == -std::numeric_limits<float>::infinity()) {
        return 0.0F;
    }
    // 0.5 * (1 + tanh(u)) == logistic(2u), which does not cancel for negative u.
    constexpr double kSqrtTwoOverPi = std::numbers::sqrt2 * std::numbers::inv_sqrtpi;
    const double x = value;
    return static_cast<float>(x * logistic(2.0 * kSqrtTwoOverPi * (x + 0.044715 * x * x * x)));
}

}  // namespace

Tensor relu(const Tensor& x) {
    // MSVC compiles the conditional to a max instruction that can return -0 for -0. Adding +0
    // restores the documented +0 and changes no other value.
    return unary(x, [](float v) { return (v <= 0.0F ? 0.0F : v) + 0.0F; });
}

Tensor sigmoid(const Tensor& x) {
    return unary(x, [](float v) { return static_cast<float>(logistic(v)); });
}

Tensor gelu(const Tensor& x, GeluMode mode) {
    return mode == GeluMode::Exact ? unary(x, gelu_exact) : unary(x, gelu_tanh);
}

Tensor softmax(const Tensor& x, std::int64_t axis) {
    const auto view = detail::split_at_axis(x.shape(), x.shape().normalize_axis(axis));
    Buffer result = Buffer::uninitialized(x.numel());
    if (x.numel() == 0) {
        return {x.shape(), std::move(result)};
    }

    const auto in = x.data();
    const auto out = result.span();
    std::vector<double> weights(view.extent);
    for (std::size_t o = 0; o < view.outer; ++o) {
        for (std::size_t i = 0; i < view.inner; ++i) {
            const std::size_t base = o * view.extent * view.inner + i;

            double peak = -std::numeric_limits<double>::infinity();
            for (std::size_t e = 0; e < view.extent; ++e) {
                peak = std::max(peak, static_cast<double>(in[base + e * view.inner]));
            }
            // Shifting by the maximum bounds every exponent by zero, so exp cannot overflow
            // and the total is at least one. Non-finite peaks turn the total into NaN, which
            // gives the documented all-NaN slice.
            double total = 0.0;
            for (std::size_t e = 0; e < view.extent; ++e) {
                weights[e] = std::exp(static_cast<double>(in[base + e * view.inner]) - peak);
                total += weights[e];
            }
            for (std::size_t e = 0; e < view.extent; ++e) {
                out[base + e * view.inner] = static_cast<float>(weights[e] / total);
            }
        }
    }
    return {x.shape(), std::move(result)};
}

}  // namespace neuralcore
