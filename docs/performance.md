# Performance

The kernels are single-threaded reference code, written for clarity. These numbers are the baseline
for the optimization work in Phase 5, not a claim of competitiveness. No comparison with another
runtime has been made.

## Running the benchmarks

```bash
cmake --preset release
cmake --build --preset release
python scripts/run_benchmarks.py build/release/neuralcore_benchmarks results.json
```

With Visual Studio generators the program is `build/release/Release/neuralcore_benchmarks.exe`. The
script runs 5 interleaved repetitions, removes the host name from the raw JSON and prints the table
below.

Times include allocating the result. Matmul counts `2 * m * k * n` floating-point operations.

## Baseline, v0.1.0

| | |
|---|---|
| CPU | Intel Core Ultra 9 275HX (24 cores; hybrid, no core pinning) |
| RAM | 64 GB |
| OS | Windows 11 Home |
| Compiler | MSVC 19.52, CMake Release (`/O2`), baseline x86-64 (SSE2) |
| Threads, dtype | 1, FP32 |
| Raw data | [v0.1.0-windows-msvc.json](../benchmarks/results/v0.1.0-windows-msvc.json) |

CV is the standard deviation divided by the mean.

| Matmul `m x k x n` | Median time | Median throughput | Time CV |
|---|---:|---:|---:|
| 16 x 16 x 16 | 0.88 us | 9.21 GFLOP/s | 5.2% |
| 64 x 64 x 64 | 39.81 us | 13.07 GFLOP/s | 3.2% |
| 256 x 256 x 256 | 3.00 ms | 11.08 GFLOP/s | 3.0% |
| 512 x 512 x 512 | 24.86 ms | 11.04 GFLOP/s | 4.7% |
| 1 x 1024 x 1024 | 196 us | 10.32 GFLOP/s | 1.3% |
| 1024 x 1024 x 1 | 2.01 ms | 1.03 GFLOP/s | 0.9% |

| Operator | Elements | Median time | Median throughput | Time CV |
|---|---:|---:|---:|---:|
| `add` | 1,024 | 0.24 us | 4,194 M/s | 11.2% |
| `add` | 1,048,576 | 1.08 ms | 954 M/s | 1.5% |
| `sum` | 1,024 | 0.44 us | 2,349 M/s | 1.8% |
| `sum` | 1,048,576 | 407 us | 2,504 M/s | 1.9% |
| `gelu` (exact) | 1,024 | 6.50 us | 157 M/s | 5.2% |
| `gelu` (exact) | 65,536 | 412 us | 163 M/s | 9.3% |
| `softmax` | 64 x 64 | 16.45 us | 251 M/s | 0.3% |
| `softmax` | 1 x 32,000 | 131 us | 240 M/s | 6.3% |

Matrix times column vector is about ten times slower than the other shapes. With `n = 1` the inner
loop has a single iteration, so every addition waits for the previous one and nothing can be
vectorized. Until Phase 5 addresses this, prefer the row-vector form `x * W` for single vectors.
