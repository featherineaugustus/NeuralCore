// SPDX-License-Identifier: Apache-2.0
#include "neuralcore/core/buffer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include "neuralcore/core/error.hpp"

namespace neuralcore {
namespace {

static_assert(!std::is_copy_constructible_v<Buffer> && !std::is_copy_assignable_v<Buffer>);
static_assert(std::is_nothrow_move_constructible_v<Buffer> &&
              std::is_nothrow_move_assignable_v<Buffer>);

TEST(Buffer, ZerosIsAlignedAndCleared) {
    const Buffer buffer = Buffer::zeros(17);
    ASSERT_EQ(buffer.size(), 17U);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(buffer.span().data()) % Buffer::kAlignment, 0U);
    EXPECT_TRUE(std::ranges::all_of(buffer.span(), [](float v) { return v == 0.0F; }));
}

TEST(Buffer, ZeroCountOwnsNothing) {
    const Buffer buffer = Buffer::zeros(0);
    EXPECT_EQ(buffer.size(), 0U);
    EXPECT_EQ(buffer.span().data(), nullptr);
}

TEST(Buffer, RejectsUnrepresentableByteSizes) {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)Buffer::zeros(kMax), SizeError);
    // count * 4 wraps around to 4 bytes here.
    EXPECT_THROW((void)Buffer::uninitialized(kMax / 4 + 2), SizeError);
    EXPECT_THROW((void)Buffer::uninitialized(kMax / 8 + 1), SizeError);
}

TEST(Buffer, MoveTransfersOwnership) {
    Buffer source = Buffer::zeros(4);
    source.span()[0] = 5.0F;
    const float* address = source.span().data();

    Buffer moved = std::move(source);
    EXPECT_EQ(moved.span().data(), address);
    EXPECT_EQ(source.size(), 0U);  // NOLINT(bugprone-use-after-move): specified as empty

    Buffer target = Buffer::zeros(2);
    target = std::move(moved);
    EXPECT_EQ(target.span().data(), address);
    EXPECT_EQ(target.span()[0], 5.0F);
    EXPECT_EQ(moved.size(), 0U);  // NOLINT(bugprone-use-after-move)
}

TEST(Buffer, SelfMoveIsHarmless) {
    Buffer buffer = Buffer::zeros(3);
    Buffer& alias = buffer;
    buffer = std::move(alias);
    EXPECT_EQ(buffer.size(), 3U);
}

}  // namespace
}  // namespace neuralcore
