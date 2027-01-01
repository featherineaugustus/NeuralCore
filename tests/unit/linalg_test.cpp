// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/ops/linalg.hpp"

#include "test_util.hpp"

namespace neuralcore {
namespace {

using test::expect_tensor;
using test::kInf;
using test::kNaN;

TEST(Matmul, KnownProduct) {
    const auto a = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    const auto b = Tensor::from_data({3, 2}, {7, 8, 9, 10, 11, 12});
    expect_tensor(matmul(a, b), {2, 2}, {58, 64, 139, 154});
}

TEST(Matmul, IdentityAndVectors) {
    const auto identity = Tensor::from_data({2, 2}, {1, 0, 0, 1});
    const auto x = Tensor::from_data({2, 2}, {1, 2, 3, 4});
    expect_tensor(matmul(identity, x), {2, 2}, {1, 2, 3, 4});
    expect_tensor(matmul(x, x), {2, 2}, {7, 10, 15, 22});

    const auto row = Tensor::from_data({1, 2}, {1, 2});
    const auto col = Tensor::from_data({2, 1}, {3, 4});
    expect_tensor(matmul(row, col), {1, 1}, {11});
    expect_tensor(matmul(col, row), {2, 2}, {3, 6, 4, 8});
}

TEST(Matmul, EmptyExtents) {
    expect_tensor(matmul(Tensor::zeros({2, 0}), Tensor::zeros({0, 2})), {2, 2}, {0, 0, 0, 0});
    expect_tensor(matmul(Tensor::zeros({0, 3}), Tensor::ones({3, 2})), {0, 2}, {});
    expect_tensor(matmul(Tensor::ones({2, 3}), Tensor::zeros({3, 0})), {2, 0}, {});
}

TEST(Matmul, ZeroTimesInfinityIsNaN) {
    const auto a = Tensor::from_data({1, 2}, {0, 1});
    const auto b = Tensor::from_data({2, 1}, {kInf, 1});
    expect_tensor(matmul(a, b), {1, 1}, {kNaN});
}

TEST(Matmul, RejectsIncompatibleShapes) {
    EXPECT_THROW((void)matmul(Tensor::ones({2, 3}), Tensor::ones({2, 3})), ShapeError);
    EXPECT_THROW((void)matmul(Tensor::ones({3}), Tensor::ones({3, 1})), ShapeError);
    EXPECT_THROW((void)matmul(Tensor::ones({1, 3}), Tensor::ones({3})), ShapeError);
    EXPECT_THROW((void)matmul(Tensor::scalar(1), Tensor::scalar(1)), ShapeError);
}

TEST(Matmul, RejectsOversizedResult) {
    // Empty operands cost nothing, but their product would be astronomically large.
    constexpr std::size_t kHuge = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)matmul(Tensor::zeros({kHuge, 0}), Tensor::zeros({0, kHuge})), SizeError);
}

TEST(Transpose, KnownAndEdgeShapes) {
    const auto x = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    expect_tensor(transpose(x), {3, 2}, {1, 4, 2, 5, 3, 6});
    expect_tensor(transpose(Tensor::zeros({0, 2})), {2, 0}, {});
    EXPECT_THROW((void)transpose(Tensor::ones({3})), ShapeError);
}

}  // namespace
}  // namespace neuralcore
