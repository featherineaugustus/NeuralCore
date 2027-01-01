// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdexcept>

namespace neuralcore {

/// Incompatible or invalid shapes, e.g. matmul inner-dimension mismatch.
class ShapeError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

/// An element index or axis outside the valid range.
class IndexError : public std::out_of_range {
public:
    using std::out_of_range::out_of_range;
};

/// An element or byte count that cannot be represented or allocated as one object.
class SizeError : public std::length_error {
public:
    using std::length_error::length_error;
};

}  // namespace neuralcore
