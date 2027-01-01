// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/ops/elementwise.hpp"

#include "test_util.hpp"

namespace neuralcore {
namespace {

using test::expect_tensor;
using test::kInf;
using test::kNaN;

TEST(Elementwise, KnownValues) {
    const auto a = Tensor::from_data({2, 2}, {1, 2, 3, 4});
    const auto b = Tensor::from_data({2, 2}, {5, 6, 7, 8});
    expect_tensor(add(a, b), {2, 2}, {6, 8, 10, 12});
    expect_tensor(sub(a, b), {2, 2}, {-4, -4, -4, -4});
    expect_tensor(mul(a, b), {2, 2}, {5, 12, 21, 32});
    expect_tensor(div(b, a), {2, 2}, {5, 3, 7.0F / 3.0F, 2});
}

TEST(Elementwise, OperandsMayBeTheSameTensor) {
    const auto a = Tensor::from_data({2}, {3, 4});
    expect_tensor(mul(a, a), {2}, {9, 16});
    expect_tensor(a, {2}, {3, 4});
}

TEST(Elementwise, FollowsIeeeSemantics) {
    const auto a = Tensor::from_data({4}, {1, -1, 0, kInf});
    const auto zero = Tensor::zeros({4});
    expect_tensor(div(a, zero), {4}, {kInf, -kInf, kNaN, kInf});
    expect_tensor(mul(a, zero), {4}, {0, 0, 0, kNaN});
    expect_tensor(sub(a, a), {4}, {0, 0, 0, kNaN});
}

TEST(Elementwise, Broadcasts) {
    const auto m = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    const auto row = Tensor::from_data({3}, {10, 20, 30});
    const auto col = Tensor::from_data({2, 1}, {100, 200});
    expect_tensor(add(m, row), {2, 3}, {11, 22, 33, 14, 25, 36});
    expect_tensor(sub(row, m), {2, 3}, {9, 18, 27, 6, 15, 24});
    expect_tensor(add(m, col), {2, 3}, {101, 102, 103, 204, 205, 206});
    expect_tensor(add(col, row), {2, 3}, {110, 120, 130, 210, 220, 230});
    expect_tensor(mul(m, Tensor::scalar(2)), {2, 3}, {2, 4, 6, 8, 10, 12});
    expect_tensor(sub(Tensor::scalar(1), Tensor::scalar(3)), {}, {-2});
}

TEST(Elementwise, BroadcastsEmptyExtents) {
    expect_tensor(add(Tensor::zeros({0}), Tensor::ones({1})), {0}, {});
    expect_tensor(add(Tensor::zeros({2, 0}), Tensor::ones({2, 1})), {2, 0}, {});
    expect_tensor(add(Tensor(), Tensor()), {0}, {});
    EXPECT_THROW((void)add(Tensor::zeros({0}), Tensor::ones({2})), ShapeError);
}

TEST(Elementwise, RejectsIncompatibleShapes) {
    EXPECT_THROW((void)add(Tensor::ones({2, 3}), Tensor::ones({2})), ShapeError);
    EXPECT_THROW((void)mul(Tensor::ones({2, 3}), Tensor::ones({3, 2})), ShapeError);
}

TEST(BroadcastShapes, CombinesExtents) {
    EXPECT_EQ(broadcast_shapes({4, 1, 3}, {2, 1}), (Shape{4, 2, 3}));
    EXPECT_EQ(broadcast_shapes({}, {5}), (Shape{5}));
    constexpr std::size_t kHuge = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)broadcast_shapes({kHuge, 1}, {1, 2}), SizeError);
}

}  // namespace
}  // namespace neuralcore
