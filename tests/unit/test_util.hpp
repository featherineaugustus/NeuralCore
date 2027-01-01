// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <span>
#include <vector>

#include "neuralcore/neuralcore.hpp"

namespace neuralcore::test {

inline constexpr float kInf = std::numeric_limits<float>::infinity();
inline constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

/// Passes if both are NaN, they compare equal (covering infinities), or they differ by at
/// most `tolerance`.
inline bool close(float actual, float expected, double tolerance) {
    if (std::isnan(expected) || std::isnan(actual)) {
        return std::isnan(expected) && std::isnan(actual);
    }
    return actual == expected ||
           std::abs(static_cast<double>(actual) - static_cast<double>(expected)) <= tolerance;
}

/// Checks the shape and every element: |actual - expected| <= atol + rtol * |expected|. The
/// default tolerances require equality.
inline void expect_tensor(const Tensor& actual, const Shape& shape, std::span<const float> expected,
                          double rtol = 0.0, double atol = 0.0) {
    ASSERT_EQ(actual.shape(), shape) << actual.shape().to_string() << " vs " << shape.to_string();
    ASSERT_EQ(actual.numel(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double tolerance = std::isfinite(expected[i])
                                     ? atol + rtol * std::abs(static_cast<double>(expected[i]))
                                     : 0.0;
        EXPECT_TRUE(close(actual.data()[i], expected[i], tolerance))
            << "element " << i << ": got " << actual.data()[i] << ", expected " << expected[i];
    }
}

inline void expect_tensor(const Tensor& actual, const Shape& shape,
                          std::initializer_list<float> expected, double rtol = 0.0,
                          double atol = 0.0) {
    expect_tensor(actual, shape, std::span<const float>(expected.begin(), expected.size()), rtol,
                  atol);
}

}  // namespace neuralcore::test
