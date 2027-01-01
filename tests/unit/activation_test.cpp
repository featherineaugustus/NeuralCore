// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/ops/activation.hpp"

#include "test_util.hpp"

namespace neuralcore {
namespace {

using test::expect_tensor;
using test::kInf;
using test::kNaN;

constexpr double kRtol = 1e-6;

TEST(Relu, ClampsNegativesAndPropagatesNaN) {
    const auto y = relu(Tensor::from_data({6}, {-2, -0.0F, 0, 3, kNaN, -kInf}));
    expect_tensor(y, {6}, {0, 0, 0, 3, kNaN, 0});
    EXPECT_FALSE(std::signbit(y.at({1})));
}

TEST(Sigmoid, KnownAndExtremeValues) {
    expect_tensor(sigmoid(Tensor::from_data({7}, {0, 1, -1, 1000, -1000, kInf, -kInf})), {7},
                  {0.5F, 0.731058579F, 0.268941421F, 1, 0, 1, 0}, kRtol);
    expect_tensor(sigmoid(Tensor::scalar(kNaN)), {}, {kNaN});
}

TEST(Gelu, ExactKnownAndExtremeValues) {
    expect_tensor(gelu(Tensor::from_data({6}, {0, 1, -1, 1e20F, -1e20F, -kInf})), {6},
                  {0, 0.841344746F, -0.158655254F, 1e20F, 0, 0}, kRtol);
    expect_tensor(gelu(Tensor::from_data({2}, {kInf, kNaN})), {2}, {kInf, kNaN});
    // Deep in the tail, where computing 1 + erf(x / sqrt(2)) in double would return zero.
    expect_tensor(gelu(Tensor::scalar(-10)), {}, {-7.61985302e-23F}, kRtol);
}

TEST(Gelu, TanhKnownAndExtremeValues) {
    expect_tensor(gelu(Tensor::from_data({6}, {0, 1, -1, 1e20F, -1e20F, -kInf}), GeluMode::Tanh),
                  {6}, {0, 0.841191991F, -0.158808009F, 1e20F, 0, 0}, kRtol);
    expect_tensor(gelu(Tensor::from_data({2}, {kInf, kNaN}), GeluMode::Tanh), {2}, {kInf, kNaN});
}

TEST(Activation, PreservesShape) {
    EXPECT_EQ(relu(Tensor::ones({2, 1, 3})).shape(), (Shape{2, 1, 3}));
    EXPECT_EQ(sigmoid(Tensor::zeros({0, 4})).shape(), (Shape{0, 4}));
}

TEST(Softmax, KnownValuesAlongEachAxis) {
    const auto x = Tensor::from_data({2, 2}, {0, std::log(3.0F), 0, 0});
    expect_tensor(softmax(x, 1), {2, 2}, {0.25F, 0.75F, 0.5F, 0.5F}, kRtol);
    expect_tensor(softmax(x, -2), {2, 2}, {0.5F, 0.75F, 0.5F, 0.25F}, kRtol);
}

TEST(Softmax, IsStableForExtremeFiniteInputs) {
    const std::initializer_list<float> expected{0.0900305732F, 0.244728471F, 0.665240956F};
    expect_tensor(softmax(Tensor::from_data({3}, {1000, 1001, 1002}), 0), {3}, expected, kRtol);
    expect_tensor(softmax(Tensor::from_data({3}, {-1002, -1001, -1000}), 0), {3}, expected, kRtol);
    constexpr float kMax = std::numeric_limits<float>::max();
    expect_tensor(softmax(Tensor::from_data({2}, {kMax, -kMax}), 0), {2}, {1, 0});
    expect_tensor(softmax(Tensor::from_data({2}, {-kMax, -kMax}), 0), {2}, {0.5F, 0.5F});
}

TEST(Softmax, NonFiniteContractAppliesPerSlice) {
    const auto x = Tensor::from_data({5, 2}, {0, -kInf, kNaN, 0, kInf, 0, -kInf, -kInf, 1, 1});
    expect_tensor(softmax(x, 1), {5, 2}, {1, 0, kNaN, kNaN, kNaN, kNaN, kNaN, kNaN, 0.5F, 0.5F});
    expect_tensor(softmax(Tensor::from_data({2}, {0, kNaN}), 0), {2}, {kNaN, kNaN});
}

TEST(Softmax, EdgeShapes) {
    expect_tensor(softmax(Tensor::from_data({3, 1}, {-5, 0, 5}), 1), {3, 1}, {1, 1, 1});
    expect_tensor(softmax(Tensor::zeros({2, 0}), 1), {2, 0}, {});
    expect_tensor(softmax(Tensor::zeros({0, 2}), 1), {0, 2}, {});
    EXPECT_THROW((void)softmax(Tensor::scalar(1), 0), IndexError);
    EXPECT_THROW((void)softmax(Tensor::ones({2}), 1), IndexError);
}

}  // namespace
}  // namespace neuralcore
