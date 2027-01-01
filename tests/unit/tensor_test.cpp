// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/core/tensor.hpp"

#include <algorithm>
#include <type_traits>
#include <utility>
#include <vector>

#include "test_util.hpp"

namespace neuralcore {
namespace {

using test::expect_tensor;

static_assert(!std::is_copy_constructible_v<Tensor> && !std::is_copy_assignable_v<Tensor>);
static_assert(std::is_nothrow_move_constructible_v<Tensor> &&
              std::is_nothrow_move_assignable_v<Tensor>);

TEST(Version, MatchesExpectedFormat) {
    EXPECT_EQ(std::ranges::count(version(), '.'), 2);
}

TEST(Tensor, DefaultIsEmpty) {
    const Tensor tensor;
    EXPECT_EQ(tensor.shape(), (Shape{0}));
    EXPECT_EQ(tensor.numel(), 0U);
    EXPECT_TRUE(tensor.data().empty());
}

TEST(Tensor, Factories) {
    expect_tensor(Tensor::zeros({2, 2}), {2, 2}, {0, 0, 0, 0});
    expect_tensor(Tensor::ones({3}), {3}, {1, 1, 1});
    expect_tensor(Tensor::full({1, 2}, -2.5F), {1, 2}, {-2.5F, -2.5F});
    expect_tensor(Tensor::scalar(7), {}, {7});
    expect_tensor(Tensor::zeros({}), {}, {0});
    expect_tensor(Tensor::from_data({2, 1}, {1, 2}), {2, 1}, {1, 2});
    expect_tensor(Tensor::from_data({2, 0}, {}), {2, 0}, {});
    EXPECT_EQ(Tensor::ones({1}).dtype(), DType::Float32);
}

TEST(Tensor, FromDataCopiesItsInput) {
    std::vector<float> values{1, 2};
    const Tensor tensor = Tensor::from_data({2}, values);
    values[0] = 9;
    expect_tensor(tensor, {2}, {1, 2});
}

TEST(Tensor, RejectsElementCountMismatch) {
    EXPECT_THROW((void)Tensor::from_data({2, 2}, {1, 2, 3}), ShapeError);
    EXPECT_THROW((void)Tensor::from_data({}, {}), ShapeError);
    EXPECT_THROW(Tensor({2}, Buffer::zeros(3)), ShapeError);
}

TEST(Tensor, RejectsOversizedAllocation) {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)Tensor::zeros({kMax}), SizeError);
    EXPECT_THROW((void)Tensor::zeros({kMax, kMax}), SizeError);
}

TEST(Tensor, CheckedIndexing) {
    Tensor tensor = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    EXPECT_EQ(tensor.at({1, 2}), 6);
    tensor.at({0, 1}) = 20;
    EXPECT_EQ(std::as_const(tensor).at({0, 1}), 20);
    EXPECT_THROW((void)tensor.at({2, 0}), IndexError);
    EXPECT_THROW((void)tensor.at({0, 3}), IndexError);
    EXPECT_THROW((void)tensor.at({0}), IndexError);
    EXPECT_THROW((void)tensor.at({}), IndexError);
    EXPECT_EQ(Tensor::scalar(3).at({}), 3);
}

TEST(Tensor, ItemRequiresOneElement) {
    EXPECT_EQ(Tensor::scalar(4).item(), 4);
    EXPECT_EQ(Tensor::full({1, 1}, 5).item(), 5);
    EXPECT_THROW((void)Tensor::ones({2}).item(), ShapeError);
    EXPECT_THROW((void)Tensor().item(), ShapeError);
}

TEST(Tensor, CloneIsIndependent) {
    Tensor original = Tensor::from_data({2}, {1, 2});
    Tensor copy = original.clone();
    EXPECT_NE(copy.data().data(), original.data().data());
    copy.at({0}) = 10;
    original.at({1}) = 20;
    expect_tensor(original, {2}, {1, 20});
    expect_tensor(copy, {2}, {10, 2});
    EXPECT_EQ(Tensor().clone().numel(), 0U);
}

TEST(Tensor, MoveLeavesSourceEmptyAndReusable) {
    Tensor source = Tensor::from_data({2, 1}, {1, 2});
    const float* address = source.data().data();
    Tensor moved = std::move(source);
    EXPECT_EQ(moved.data().data(), address);
    // NOLINTBEGIN(bugprone-use-after-move): the moved-from state is specified.
    EXPECT_EQ(source.shape(), (Shape{0}));
    EXPECT_TRUE(source.data().empty());

    source = std::move(moved);
    expect_tensor(source, {2, 1}, {1, 2});
    EXPECT_EQ(moved.shape(), (Shape{0}));
    // NOLINTEND(bugprone-use-after-move)
}

TEST(Tensor, SelfMoveIsHarmless) {
    Tensor tensor = Tensor::from_data({2}, {1, 2});
    Tensor& alias = tensor;
    tensor = std::move(alias);
    expect_tensor(tensor, {2}, {1, 2});
}

TEST(Tensor, ReshapeKeepsStorage) {
    Tensor tensor = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    const float* address = tensor.data().data();
    tensor.reshape({3, 2});
    EXPECT_EQ(tensor.data().data(), address);
    EXPECT_EQ(tensor.at({2, 0}), 5);

    Tensor one = Tensor::scalar(1);
    one.reshape({1, 1});
    EXPECT_EQ(one.rank(), 2U);

    Tensor empty = Tensor::zeros({0, 3});
    empty.reshape({5, 0});
    EXPECT_EQ(empty.shape(), (Shape{5, 0}));
}

TEST(Tensor, FailedReshapeChangesNothing) {
    Tensor tensor = Tensor::from_data({2, 2}, {1, 2, 3, 4});
    EXPECT_THROW(tensor.reshape({3}), ShapeError);
    EXPECT_THROW(tensor.reshape({0}), ShapeError);
    expect_tensor(tensor, {2, 2}, {1, 2, 3, 4});
}

TEST(Tensor, ToString) {
    EXPECT_EQ(to_string(Tensor::scalar(1.5F)), "1.5");
    EXPECT_EQ(to_string(Tensor::from_data({2, 2}, {1, 2, 3, 4})), "[[1, 2], [3, 4]]");
    EXPECT_EQ(to_string(Tensor::zeros({2, 0})), "[[], []]");
    EXPECT_EQ(to_string(Tensor()), "[]");
}

}  // namespace
}  // namespace neuralcore
