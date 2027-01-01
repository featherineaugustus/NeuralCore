// SPDX-License-Identifier: Apache-2.0
// Ownership, broadcasting and error handling with the tensor API.
#include <exception>
#include <iostream>

#include "neuralcore/neuralcore.hpp"

namespace nc = neuralcore;

int main() {
    try {
        const auto x = nc::Tensor::from_data({2, 3}, {1, -2, 3, -4, 5, -6});

        // Tensors are move-only; copying element data is always explicit.
        nc::Tensor copy = x.clone();
        copy.reshape({3, 2});
        copy.at({0, 0}) = 100;
        std::cout << "x     = " << to_string(x) << '\n';
        std::cout << "copy  = " << to_string(copy) << '\n';

        // A [3] tensor broadcasts across both rows of a [2, 3] tensor.
        const auto offset = nc::Tensor::from_data({3}, {10, 20, 30});
        std::cout << "x + o = " << to_string(nc::add(x, offset)) << '\n';
        std::cout << "relu  = " << to_string(nc::relu(x)) << '\n';

        // Invalid operations throw before touching any data.
        try {
            static_cast<void>(nc::matmul(x, x));
        } catch (const nc::ShapeError& error) {
            std::cout << "error = " << error.what() << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "unexpected error: " << error.what() << '\n';
        return 1;
    }
}
