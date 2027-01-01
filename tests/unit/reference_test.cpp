// SPDX-License-Identifier: Apache-2.0
// Compares operators with results computed by NumPy. scripts/generate_fixtures.py documents
// the fixture format and how the expected values are obtained.
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "test_util.hpp"

namespace neuralcore {
namespace {

using test::expect_tensor;

struct Case {
    std::string op;
    std::int64_t axis = 0;
    std::vector<Tensor> tensors;  // operands followed by the expected result
};

template <typename T>
T read(std::istream& in) {
    T value{};
    if (!(in >> value)) {
        throw std::runtime_error("malformed or truncated fixture file");
    }
    return value;
}

Tensor read_tensor(std::istream& in) {
    std::vector<std::size_t> dims(read<std::size_t>(in));
    for (auto& dim : dims) {
        dim = read<std::size_t>(in);
    }
    const Shape shape{std::span<const std::size_t>(dims)};
    std::vector<float> values(shape.numel());
    for (auto& value : values) {
        const auto token = read<std::string>(in);
        char* end = nullptr;
        value = std::strtof(token.c_str(), &end);
        if (end != token.c_str() + token.size()) {
            throw std::runtime_error("bad number in fixture file: " + token);
        }
    }
    return Tensor::from_data(shape, values);
}

std::vector<Case> load_cases() {
    const std::string path = std::string(NEURALCORE_FIXTURE_DIR) + "/ops.txt";
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::string comment;
    while (in.peek() == '#') {
        std::getline(in, comment);
    }
    std::vector<Case> cases(read<std::size_t>(in));
    for (auto& entry : cases) {
        entry.op = read<std::string>(in);
        entry.axis = read<std::int64_t>(in);
        const auto count = read<std::size_t>(in);
        for (std::size_t i = 0; i < count; ++i) {
            entry.tensors.push_back(read_tensor(in));
        }
    }
    return cases;
}

/// Checks |computed - exact| against the standard forward error bound for a k-term dot
/// product, elementwise: about k * eps * (|A| |B|), plus one rounding of the expected value.
void expect_matmul(const Tensor& a, const Tensor& b, const Tensor& expected) {
    const Tensor actual = matmul(a, b);
    ASSERT_EQ(actual.shape(), expected.shape());
    const std::size_t inner = a.shape().dim(1);
    constexpr double kUnitRoundoff = std::numeric_limits<float>::epsilon() / 2.0;
    for (std::size_t i = 0; i < actual.shape().dim(0); ++i) {
        for (std::size_t j = 0; j < actual.shape().dim(1); ++j) {
            double magnitude = 0.0;
            for (std::size_t k = 0; k < inner; ++k) {
                magnitude += std::abs(static_cast<double>(a.at({i, k})) * b.at({k, j}));
            }
            const double bound = 1.01 * static_cast<double>(inner + 1) * kUnitRoundoff * magnitude;
            EXPECT_TRUE(test::close(actual.at({i, j}), expected.at({i, j}), bound))
                << "element (" << i << ", " << j << "): got " << actual.at({i, j}) << ", expected "
                << expected.at({i, j}) << " within " << bound;
        }
    }
}

void check(const Case& c) {
    constexpr double kRtol = 1e-6;
    const Tensor& x = c.tensors.at(0);
    const Tensor& expected = c.tensors.back();
    const auto expect = [&](const Tensor& actual, double rtol = 0.0, double atol = 0.0) {
        expect_tensor(actual, expected.shape(), expected.data(), rtol, atol);
    };

    if (c.op == "add") {
        expect(add(x, c.tensors.at(1)));
    } else if (c.op == "sub") {
        expect(sub(x, c.tensors.at(1)));
    } else if (c.op == "mul") {
        expect(mul(x, c.tensors.at(1)));
    } else if (c.op == "div") {
        expect(div(x, c.tensors.at(1)));
    } else if (c.op == "matmul") {
        expect_matmul(x, c.tensors.at(1), expected);
    } else if (c.op == "transpose") {
        expect(transpose(x));
    } else if (c.op == "relu") {
        expect(relu(x));
    } else if (c.op == "sigmoid") {
        expect(sigmoid(x), kRtol);
    } else if (c.op == "gelu") {
        expect(gelu(x), kRtol);
    } else if (c.op == "gelu_tanh") {
        // The oracle's textbook formula itself cancels for negative x, hence the atol.
        expect(gelu(x, GeluMode::Tanh), kRtol, 1e-14);
    } else if (c.op == "softmax") {
        expect(softmax(x, c.axis), kRtol);
    } else if (c.op == "sum") {
        expect(sum(x, c.axis), kRtol);
    } else if (c.op == "mean") {
        expect(mean(x, c.axis), kRtol);
    } else if (c.op == "max") {
        expect(max(x, c.axis));
    } else {
        FAIL() << "unknown op " << c.op;
    }
}

TEST(Reference, MatchesNumPy) {
    const auto cases = load_cases();
    std::map<std::string, int> counts;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE("case " + std::to_string(i) + " (" + cases[i].op + ")");
        check(cases[i]);
        ++counts[cases[i].op];
    }
    // Guards against a fixture file that silently lost coverage.
    EXPECT_EQ(counts.size(), 14U);
}

}  // namespace
}  // namespace neuralcore
