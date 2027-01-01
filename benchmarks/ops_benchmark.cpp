// SPDX-License-Identifier: Apache-2.0
// Single-threaded throughput of the scalar reference operators, including the allocation of
// each result. See docs/performance.md for how to run and report these.
#include <benchmark/benchmark.h>

#include <cstdint>
#include <random>

#include "neuralcore/neuralcore.hpp"

namespace nc = neuralcore;

namespace {

nc::Tensor random_tensor(const nc::Shape& shape) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    nc::Tensor tensor = nc::Tensor::zeros(shape);
    for (float& value : tensor.data()) {
        value = uniform(rng);
    }
    return tensor;
}

std::size_t arg(const benchmark::State& state, std::size_t index) {
    return static_cast<std::size_t>(state.range(index));
}

void BM_Matmul(benchmark::State& state) {
    const auto a = random_tensor({arg(state, 0), arg(state, 1)});
    const auto b = random_tensor({arg(state, 1), arg(state, 2)});
    for (auto _ : state) {
        auto result = nc::matmul(a, b);
        benchmark::DoNotOptimize(result.data().data());
        benchmark::ClobberMemory();
    }
    // One multiply and one add per (i, k, j) triple.
    const double flop = 2.0 * static_cast<double>(state.range(0)) *
                        static_cast<double>(state.range(1)) * static_cast<double>(state.range(2));
    state.counters["FLOP/s"] = benchmark::Counter(flop * static_cast<double>(state.iterations()),
                                                  benchmark::Counter::kIsRate);
}
BENCHMARK(BM_Matmul)
    ->ArgNames({"m", "k", "n"})
    ->Args({16, 16, 16})
    ->Args({64, 64, 64})
    ->Args({256, 256, 256})
    ->Args({512, 512, 512})
    ->Args({1, 1024, 1024})   // row vector times matrix
    ->Args({1024, 1024, 1});  // matrix times column vector

template <typename Op>
void run_unary(benchmark::State& state, const nc::Shape& shape, Op op) {
    const auto x = random_tensor(shape);
    for (auto _ : state) {
        auto result = op(x);
        benchmark::DoNotOptimize(result.data().data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(x.numel()));
}

void BM_Add(benchmark::State& state) {
    const auto other = random_tensor({arg(state, 0)});
    run_unary(state, {arg(state, 0)}, [&](const nc::Tensor& x) { return nc::add(x, other); });
}
BENCHMARK(BM_Add)->Arg(1 << 10)->Arg(1 << 20);

void BM_Sum(benchmark::State& state) {
    run_unary(state, {arg(state, 0)}, [](const nc::Tensor& x) { return nc::sum(x); });
}
BENCHMARK(BM_Sum)->Arg(1 << 10)->Arg(1 << 20);

void BM_Gelu(benchmark::State& state) {
    run_unary(state, {arg(state, 0)}, [](const nc::Tensor& x) { return nc::gelu(x); });
}
BENCHMARK(BM_Gelu)->Arg(1 << 10)->Arg(1 << 16);

void BM_Softmax(benchmark::State& state) {
    run_unary(state, {arg(state, 0), arg(state, 1)},
              [](const nc::Tensor& x) { return nc::softmax(x, -1); });
}
BENCHMARK(BM_Softmax)->ArgNames({"rows", "cols"})->Args({64, 64})->Args({1, 32000});

}  // namespace

BENCHMARK_MAIN();
