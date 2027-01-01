// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/ops/reduction.hpp"

#include "test_util.hpp"

namespace neuralcore {
namespace {

using test::expect_tensor;
using test::kInf;
using test::kNaN;

TEST(Reduction, WholeTensor) {
    const auto x = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, -6});
    expect_tensor(sum(x), {}, {9});
    expect_tensor(mean(x), {}, {1.5F});
    expect_tensor(max(x), {}, {5});
    expect_tensor(sum(Tensor::scalar(3)), {}, {3});
}

TEST(Reduction, AlongAxis) {
    const auto x = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, -6});
    expect_tensor(sum(x, 0), {3}, {5, 7, -3});
    expect_tensor(sum(x, -1), {2}, {6, 3});
    expect_tensor(mean(x, 0), {3}, {2.5F, 3.5F, -1.5F});
    expect_tensor(max(x, 1), {2}, {3, 5});
    expect_tensor(max(x, 1, true), {2, 1}, {3, 5});
    expect_tensor(sum(x, 0, true), {1, 3}, {5, 7, -3});
    expect_tensor(sum(Tensor::from_data({2}, {1, 2}), 0), {}, {3});
}

TEST(Reduction, MiddleAxis) {
    const auto x = Tensor::from_data({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
    expect_tensor(sum(x, 1), {2, 2}, {4, 6, 12, 14});
}

TEST(Reduction, AccumulatesInDouble) {
    // In float, 2^24 + 1 rounds back to 2^24 and both additions would be lost.
    expect_tensor(sum(Tensor::from_data({3}, {16777216, 1, 1})), {}, {16777218});
    // The intermediate sum exceeds the largest float.
    constexpr float kMax = std::numeric_limits<float>::max();
    expect_tensor(mean(Tensor::from_data({2}, {kMax, kMax})), {}, {kMax});
}

TEST(Reduction, EmptyInputs) {
    expect_tensor(sum(Tensor()), {}, {0});
    expect_tensor(sum(Tensor::zeros({2, 0}), 1), {2}, {0, 0});
    expect_tensor(sum(Tensor::zeros({2, 0}), 0), {0}, {});
    EXPECT_THROW((void)mean(Tensor()), ShapeError);
    EXPECT_THROW((void)max(Tensor()), ShapeError);
    EXPECT_THROW((void)mean(Tensor::zeros({2, 0}), 1), ShapeError);
    EXPECT_THROW((void)max(Tensor::zeros({2, 0}), 1), ShapeError);
    // Every reduction here covers two elements; there just are none to compute.
    expect_tensor(max(Tensor::zeros({2, 0}), 0), {0}, {});
    expect_tensor(mean(Tensor::zeros({2, 0}), 0), {0}, {});
}

TEST(Reduction, NonFiniteValues) {
    for (const auto& x :
         {Tensor::from_data({3}, {kNaN, 1, 2}), Tensor::from_data({3}, {1, kNaN, 2}),
          Tensor::from_data({3}, {1, 2, kNaN})}) {
        expect_tensor(max(x), {}, {kNaN});
        expect_tensor(max(x, 0), {}, {kNaN});
        expect_tensor(sum(x), {}, {kNaN});
    }
    expect_tensor(max(Tensor::from_data({2}, {-kInf, -kInf})), {}, {-kInf});
    expect_tensor(sum(Tensor::from_data({2}, {kInf, 1})), {}, {kInf});
    expect_tensor(sum(Tensor::from_data({2}, {kInf, -kInf})), {}, {kNaN});
}

TEST(Reduction, RejectsInvalidAxis) {
    EXPECT_THROW((void)sum(Tensor::ones({2}), 1), IndexError);
    EXPECT_THROW((void)mean(Tensor::ones({2}), -2), IndexError);
    EXPECT_THROW((void)max(Tensor::scalar(1), 0), IndexError);
}

}  // namespace
}  // namespace neuralcore
