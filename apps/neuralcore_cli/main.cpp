// SPDX-License-Identifier: Apache-2.0
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "neuralcore/neuralcore.hpp"

namespace {

constexpr int kSuccess = 0;
constexpr int kFailure = 1;
constexpr int kUsageError = 2;

constexpr std::string_view kUsage =
    "Usage: neuralcore [--help | --version]\n"
    "       neuralcore demo tensor\n"
    "\n"
    "Commands:\n"
    "  demo tensor    Run tensor operations on fixed inputs and print the results\n"
    "\n"
    "Options:\n"
    "  -h, --help     Show this help\n"
    "  --version      Show the version\n";

void demo_tensor() {
    namespace nc = neuralcore;
    const auto a = nc::Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    const auto b = nc::Tensor::from_data({3, 2}, {7, 8, 9, 10, 11, 12});
    const auto logits = nc::Tensor::from_data({3}, {1000, 1001, 1002});

    std::cout << "a                = " << to_string(a) << '\n'
              << "b                = " << to_string(b) << '\n'
              << "matmul(a, b)     = " << to_string(nc::matmul(a, b)) << '\n'
              << "mean(a, axis=0)  = " << to_string(nc::mean(a, 0)) << '\n'
              << "logits           = " << to_string(logits) << '\n'
              << "softmax(logits)  = " << to_string(nc::softmax(logits, -1)) << '\n';
}

int run(const std::vector<std::string_view>& args) {
    if (args.size() == 1 && (args[0] == "--help" || args[0] == "-h")) {
        std::cout << kUsage;
        return kSuccess;
    }
    if (args.size() == 1 && args[0] == "--version") {
        std::cout << "neuralcore " << neuralcore::version() << '\n';
        return kSuccess;
    }
    if (args.size() == 2 && args[0] == "demo" && args[1] == "tensor") {
        demo_tensor();
        return kSuccess;
    }

    if (!args.empty()) {
        std::cerr << "error: unrecognized arguments:";
        for (const auto arg : args) {
            std::cerr << ' ' << arg;
        }
        std::cerr << "\n\n";
    }
    std::cerr << kUsage;
    return kUsageError;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const int status = run({argv + (argc > 0 ? 1 : 0), argv + argc});
        std::cout.flush();
        return std::cout ? status : kFailure;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return kFailure;
    }
}
