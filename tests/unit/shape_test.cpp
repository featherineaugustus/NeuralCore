// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/core/shape.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "neuralcore/core/error.hpp"

namespace neuralcore {
namespace {

constexpr std::size_t kHuge = std::numeric_limits<std::size_t>::max();

std::vector<std::size_t> strides(const Shape& shape) {
    return {shape.strides().begin(), shape.strides().end()};
}

TEST(Shape, DefaultIsScalar) {
    const Shape shape;
    EXPECT_EQ(shape.rank(), 0U);
    EXPECT_EQ(shape.numel(), 1U);
    EXPECT_TRUE(shape.dims().empty());
    EXPECT_EQ(shape.to_string(), "[]");
    EXPECT_EQ(shape, (Shape{}));
}

TEST(Shape, ComputesRowMajorStrides) {
    const Shape shape{2, 3, 4};
    EXPECT_EQ(shape.numel(), 24U);
    EXPECT_EQ(strides(shape), (std::vector<std::size_t>{12, 4, 1}));
    EXPECT_EQ(shape.to_string(), "[2, 3, 4]");
}

TEST(Shape, ZeroExtentMeansEmpty) {
    const Shape shape{2, 0, 3};
    EXPECT_EQ(shape.numel(), 0U);
    EXPECT_EQ(strides(shape), (std::vector<std::size_t>{3, 3, 1}));
    EXPECT_EQ(Shape::empty(), (Shape{0}));
}

TEST(Shape, RejectsExcessiveRank) {
    EXPECT_EQ((Shape{1, 1, 1, 1, 1, 1, 1, 1}).rank(), Shape::kMaxRank);
    EXPECT_THROW((Shape{1, 1, 1, 1, 1, 1, 1, 1, 1}), ShapeError);
}

TEST(Shape, RejectsElementCountOverflow) {
    EXPECT_EQ((Shape{kHuge, 1}).numel(), kHuge);
    EXPECT_THROW((Shape{kHuge, 2}), SizeError);
    EXPECT_THROW((Shape{kHuge / 2 + 1, 2}), SizeError);
    // A zero extent must not hide overflow in the strides, wherever it appears.
    EXPECT_THROW((Shape{0, kHuge, 2}), SizeError);
    EXPECT_THROW((Shape{kHuge, 2, 0}), SizeError);
}

TEST(Shape, ChecksDimAxis) {
    const Shape shape{2, 3};
    EXPECT_EQ(shape.dim(1), 3U);
    EXPECT_THROW((void)shape.dim(2), IndexError);
    EXPECT_THROW((void)Shape().dim(0), IndexError);
}

TEST(Shape, NormalizesAxis) {
    const Shape shape{2, 3};
    EXPECT_EQ(shape.normalize_axis(1), 1U);
    EXPECT_EQ(shape.normalize_axis(-1), 1U);
    EXPECT_EQ(shape.normalize_axis(-2), 0U);
    EXPECT_THROW((void)shape.normalize_axis(2), IndexError);
    EXPECT_THROW((void)shape.normalize_axis(-3), IndexError);
    EXPECT_THROW((void)shape.normalize_axis(std::numeric_limits<std::int64_t>::min()), IndexError);
    EXPECT_THROW((void)Shape().normalize_axis(0), IndexError);
}

TEST(Shape, ComputesCheckedOffsets) {
    const Shape shape{2, 3};
    EXPECT_EQ(shape.offset(std::vector<std::size_t>{1, 2}), 5U);
    EXPECT_EQ(Shape().offset({}), 0U);
    EXPECT_THROW((void)shape.offset(std::vector<std::size_t>{2, 0}), IndexError);
    EXPECT_THROW((void)shape.offset(std::vector<std::size_t>{0, 3}), IndexError);
    EXPECT_THROW((void)shape.offset(std::vector<std::size_t>{1}), IndexError);
    EXPECT_THROW((void)shape.offset(std::vector<std::size_t>{0, 0, 0}), IndexError);
    EXPECT_THROW((void)Shape::empty().offset(std::vector<std::size_t>{0}), IndexError);
}

TEST(Shape, EqualityConsidersRank) {
    EXPECT_NE((Shape{2, 3}), (Shape{3, 2}));
    EXPECT_NE((Shape{2}), (Shape{2, 1}));
    EXPECT_NE(Shape(), (Shape{1}));
}

}  // namespace
}  // namespace neuralcore
