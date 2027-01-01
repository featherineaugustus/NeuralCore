# NeuralCore — Development Plan

> An educational, high-performance neural network and LLM inference engine built from scratch in modern C++.

## 1. Vision

Build a native C++ inference runtime that explains, implements, and benchmarks the operations that power modern neural networks. NeuralCore should eventually load a compatible open-weight transformer model and generate text locally, without PyTorch, TensorFlow, ONNX Runtime, llama.cpp, or another inference runtime executing its core computations.

The repository should be suitable for public GitHub release: reproducible builds, understandable source, comprehensive tests, honest benchmarks, useful documentation, and an open-source license.

**Repository:** `NeuralCore`  
**CLI executable:** `neuralcore`  
**Proposed license:** Apache-2.0  
**Initial platform:** Windows and Linux, CPU-first  
**Primary language:** C++20

### Goals

- Learn and demonstrate tensor storage, numerical kernels, model execution, memory management, concurrency, and profiling.
- Implement inference directly, beginning with small networks and progressing to a decoder-only transformer.
- Provide clean APIs and a practical CLI.
- Establish numerical correctness before optimizing speed.
- Benchmark supported features against appropriate reference implementations under identical conditions.
- Keep dependencies minimal, inspectable, and permissively licensed where possible.

### Non-goals for v1

- Training, autograd, distributed training, or a full PyTorch replacement.
- Supporting every model architecture or file format.
- Claiming production readiness or beating established runtimes before measurement.
- Writing every utility from scratch: testing, serialization support, and optional binding libraries are acceptable.
- Bundling proprietary model weights or proprietary datasets.

## 2. Target experience

Initial demonstration, after the MLP milestone:

```bash
neuralcore demo mlp
```

Later, after the transformer and compatible model loader milestones:

```bash
neuralcore inspect --model ./models/model.gguf
neuralcore generate --model ./models/model.gguf \
  --prompt "Explain quantum computing" \
  --max-tokens 64 --threads 8 --device cpu --seed 42
```

Eventually, optionally expose a Python API:

```python
import neuralcore

model = neuralcore.Model.load("model.gguf", device="cpu", threads=8)
print(model.generate("What is attention?", max_new_tokens=64))
```

These are proposed interfaces, not already implemented features. Publish only commands that actually work in each release.

## 3. Technology choices

| Component | Choice |
|---|---|
| Language | C++20, RAII, standard containers, std::span |
| Build | CMake, CMakePresets.json, CTest, optional Ninja |
| CPU | Portable scalar reference implementation; optional AVX2/FMA, then AVX-512 as justified |
| Parallelism | Persistent worker pool or carefully benchmarked standard C++ threading |
| GPU | Optional CUDA backend, introduced only after stable CPU inference |
| Test framework | GoogleTest |
| Benchmarks | Google Benchmark; separate end-to-end CLI benchmark |
| CLI | Small argument parser initially, or a documented lightweight dependency |
| Serialization | Native versioned toy fixture format, then SafeTensors and a supported GGUF subset |
| Tokenizer | Verified tokenizer implementation for the selected model family |
| Python | pybind11, optional Python packaging later |
| CI | GitHub Actions; GCC, Clang, MSVC; Debug/Release as appropriate |
| Quality | clang-format, clang-tidy; ASan/UBSan on supported compilers; TSan for concurrency |
| Documentation | Markdown, architecture diagrams, optional Doxygen |
| License | Apache-2.0 for original code, with third-party notices and separate model terms |

Use pinned dependency versions. Keep default CPU builds free of CUDA, Python, and architecture-specific requirements. Run portable kernels when the hardware lacks a supported SIMD feature. Compile architecture-specific kernels separately and perform runtime feature detection.

## 4. Proposed repository structure

```text
NeuralCore/
├── PLAN.md
├── README.md
├── LICENSE
├── NOTICE
├── CONTRIBUTING.md
├── SECURITY.md
├── CMakeLists.txt
├── CMakePresets.json
├── .gitignore
├── .clang-format
├── .github/
│   ├── workflows/ci.yml
│   └── ISSUE_TEMPLATE/
├── include/neuralcore/
│   ├── core/
│   │   ├── tensor.hpp
│   │   ├── dtype.hpp
│   │   ├── shape.hpp
│   │   └── buffer.hpp
│   ├── ops/
│   ├── nn/
│   ├── runtime/
│   ├── model/
│   └── tokenizer/
├── src/
│   ├── core/
│   ├── ops/
│   ├── nn/
│   ├── runtime/
│   ├── model/
│   ├── tokenizer/
│   └── backend/
│       ├── cpu/
│       └── cuda/
├── apps/neuralcore_cli/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── benchmarks/
├── examples/
├── scripts/
├── bindings/python/
├── docs/
│   ├── architecture.md
│   ├── tensor_layout.md
│   ├── numerical_correctness.md
│   ├── model_support.md
│   ├── performance.md
│   └── adr/
└── models/               # ignored; never commit downloaded weights
```

Start with the files actually required by Phase 0–1. Add directories when their features are implemented rather than creating empty scaffolding everywhere.

## 5. Technical architecture

```text
Application             CLI / Python bindings / optional HTTP server
                             |
Model execution         MLP / decoder-only transformer / generation
                             |
Neural network layers   Linear / normalization / attention / embeddings
                             |
Tensor operations       matmul / add / softmax / reductions / activation
                             |
Kernel dispatch         scalar / SIMD / threaded CPU / optional CUDA
                             |
Core                    tensor metadata / storage / dtype / device / allocator
```

### Tensor and storage

- Begin with contiguous row-major FP32 tensors.
- Tensor metadata: shape, strides, element count, dtype, and storage reference.
- Explicit ownership and lifetime semantics; use RAII and avoid raw owning pointers.
- Support checked allocation, overflow-safe shape arithmetic, checked indexing, explicit copy and reshape rules.
- Introduce non-owning views and transpose/stride support only after ownership and aliasing tests are solid.
- Define behavior for rank-0 tensors, empty dimensions, invalid shapes, broadcasting and non-contiguous inputs in documentation.
- Use exceptions with clear messages at public API boundaries. Avoid hidden copies and silent type conversions.
- Add allocation tracking and an arena/scratch allocator later if profiling shows a need.

### Kernels and operators

Provide a portable reference path first. Operator APIs should validate shape/dtype/device compatibility, then call the appropriate backend. Optimized implementations must match reference behavior within documented floating-point tolerances.

First public API should remain small:

```cpp
// Illustrative target API; signatures may evolve during implementation.
auto a = neuralcore::Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
auto b = neuralcore::Tensor::from_data({3, 2}, {7, 8, 9, 10, 11, 12});
auto c = neuralcore::matmul(a, b);
// c == [[58, 64], [139, 154]]
```

### Model execution

Use eager execution initially. Build reusable modules over tensor primitives, with explicit model configuration and parameter ownership. Avoid implementing a general graph compiler before it is justified by real workloads.

Introduce backend abstraction at the point when at least two implementations require it; do not over-engineer interfaces before having a working CPU engine.

## 6. Milestones

### Status

| Phase | Status |
|---|---|
| 0 - Bootstrap | Complete |
| 1 - Tensor fundamentals | Complete |
| 2 to 8 | Not started |

Phases 0 and 1 were validated on 2027-01-01. All 65 tests passed with MSVC 19.52 (Debug, Release,
ASan) on Windows 11, and with GCC 14 (Debug, Release, ASan+UBSan) and Clang 20 (Release, ASan+UBSan)
on Ubuntu 26.04 under WSL2. Broadcasting and transpose, optional in Phase 1, are included.
The [first hosted CI run](https://github.com/featherineaugustus/NeuralCore/actions/runs/53090388411)
also passed with GCC, Clang and MSVC in Debug, Release and sanitizer builds.
Measurements are in [docs/performance.md](docs/performance.md).

### Phase 0 — Bootstrap (v0.0.1)

- Initialize Git repository, if not already initialized.
- Create top-level CMake project and a library target, CLI target, and test target.
- Set C++20, platform-portable warnings, Debug and Release presets.
- Configure GoogleTest, CTest, formatting, CI and basic documentation.
- Add a CLI `--version` and `--help`.
- Ignore builds, IDE files, secrets, generated artifacts and model weights.
- Add tiny smoke test and publish exact build/test instructions.

**Gate:** clean build, CLI invocation and automated test pass. No fake runtime features in README.

### Phase 1 — Tensor fundamentals (v0.1.0)

Implement:

- FP32 buffer ownership with checked allocation.
- Shape, strides, rank, size, indexing, contiguous reshape.
- Factory functions: zeros, ones, from data.
- Elementwise add, subtract, multiply and divide.
- ReLU, sigmoid, GELU (document the approximation), and reductions: sum, mean, max.
- Numerically stable softmax along a defined axis.
- Reference matrix multiplication for compatible rank-2 tensors.
- Optional broadcasting and transpose when explicitly tested.

Tests:

- Exact known matrix products and elementwise cases.
- Scalar/empty behavior as documented, invalid shapes and out-of-bounds access.
- Ownership, copying and moving, reshape mismatch, oversized dimension rejection.
- Softmax on extreme inputs and non-finite behavior according to the documented contract.
- Seeded randomized comparison with a NumPy or equivalent *test-only* oracle.

**Gate:** reproducible scalar tensor operations, sanitizer-clean tests on supported CI, deterministic examples, basic FLOP/s benchmarks.

### Phase 2 — Neural network inference (v0.2.0)

Implement:

- Linear layer and bias addition.
- Sequential MLP with activations.
- Embedding lookup.
- LayerNorm and RMSNorm.
- Simple CPU inference on a fixed small model.
- Versioned synthetic parameter fixtures and an end-to-end example.

**Gate:** MLP logits agree with a trusted numerical reference on deterministic input; all layer parameters and output shapes are documented. A public demo actually runs.

### Phase 3 — Decoder-only transformer (v0.3.0)

Begin with a tiny, randomly initialized or deterministically generated toy model. Do not download a large language model yet.

Implement:

- Token embeddings and vocabulary projection.
- Causal scaled dot-product attention with a stable masked softmax.
- Multi-head attention; grouped-query attention only if needed by the target architecture.
- Rotary positional embeddings (RoPE).
- RMSNorm, gated MLP/SwiGLU, residual connections.
- Transformer block, repeated blocks and logits.
- Autoregressive greedy generation.
- Sampling: temperature, top-k, top-p and seeded RNG; define tie behavior.
- Separation of prefill and one-token decode.
- KV cache with correct per-layer, per-position and per-head layout.
- Maximum-context enforcement and controlled reset.

**Gate:** tiny-model logits match a test reference; cached decode matches non-cached decode; causal masking cannot leak future positions; deterministic greedy generation; numerical tests for RoPE, attention, sampling and cache boundaries.

### Phase 4 — Real model integration (v0.4.0)

Select **one** small openly licensed model family and explicitly document the exact revision, architecture, tokenizer, license and supported weight representations. A candidate is a small Llama-compatible decoder-only architecture, provided its license and actual configuration suit the project. Choose the specific checkpoint only after verifying upstream documentation and terms.

Implement:

- Model configuration and robust weight-name mapping.
- A validated SafeTensors loader for supported dtypes, or a narrowly scoped GGUF loader where appropriate.
- File bounds, overflow, tensor length, alignment, duplicate-key and unsupported-feature validation.
- Tokenizer matching the exact checkpoint (special tokens, normalization, merges or vocabulary rules).
- Model inspection CLI.
- Load and generate commands.
- Explicit unsupported architecture/dtype errors.

Development approach:

- Start with tiny generated local fixtures; test corrupted headers and truncated files.
- Implement one model format and one architecture before expanding.
- Compare tokens, logits and greedy output against the trusted upstream implementation.
- Treat model and tokenizer files as untrusted inputs. Fuzz parsers when feasible.
- Keep model downloads opt-in, documented and outside Git; respect redistribution terms and checksums.

**Gate:** local generation from the documented compatible checkpoint, independently reproduced; no claim of broader model compatibility.

### Phase 5 — CPU performance (v0.5.0)

Profile first. Keep optimized kernels optional and preserve the scalar reference.

- Cache-aware/tiled matmul and packing.
- SIMD kernels (AVX2/FMA where supported; SIMD tails and alignment handled correctly).
- Runtime kernel dispatch; portable fallback.
- Persistent thread pool, deterministic shutdown, bounded worker count.
- Parallelize sufficiently large matrix operations; avoid thread overhead on small tensors.
- Fuse safe adjacent operations where profiling demonstrates payoff.
- Optimize scratch allocations, intermediate buffers and KV cache memory access.
- Evaluate platform-specific targets only using actual available hardware.

**Gate:** measurable improvement on published workloads compared with NeuralCore's own scalar baseline, no correctness regression and no illegal instructions on unsupported CPUs.

### Phase 6 — Reduced precision and quantization (v0.6.0)

- First establish FP16/BF16 storage conversion and clearly specified accumulation precision.
- Implement a documented symmetric INT8 block format with per-block scale.
- Add INT4 packing/unpacking with explicit signedness and nibble layout.
- Support dequantization reference before fused quantized matmul.
- Add selected GGUF quantization layouts only when their exact specifications and tests have been implemented.
- Measure memory, error, throughput, and generation quality separately.
- Do not pretend arbitrary GGUF quantization types are supported.

**Gate:** block round-trip tests, reference comparisons, malformed weight rejection, measured memory savings, published numerical quality metrics.

### Phase 7 — CUDA backend (v0.7.0)

Optional, conditional on GPU hardware and development environment.

- Device memory ownership, transfers, streams and explicit synchronization/error handling.
- Basic CUDA elementwise/reduction kernels.
- GPU matmul, then attention and neural network layers.
- Mixed precision and quantized GPU kernels only after the FP32 path works.
- Compare CPU/GPU results and measure transfers independently.
- May use cuBLAS as an optional explicitly labeled performance baseline/backend; keep self-implemented CPU reference and document which GPU kernels are native.

**Gate:** CPU-only build remains functional; supported GPU build and tests pass on a real CUDA device. If no device is available, mark GPU validation pending rather than claiming it passed.

### Phase 8 — Ecosystem and v1.0

- Stable C++ public API and installation/export targets.
- pybind11 package and Python example.
- Streaming tokens and cancellation.
- Optional local OpenAI-compatible HTTP inference endpoint for a documented subset; validate requests and default to loopback, not public network exposure.
- Robust model-support matrix, error messages and troubleshooting.
- Polish documentation and release binaries when practical.
- Publish reproducible benchmarks and a roadmap for future contributors.

**Gate:** public user can follow README on a clean supported machine and run the documented demo without developer-specific paths, secret credentials or unavailable files.

## 7. Testing and acceptance strategy

| Area | Required verification |
|---|---|
| Core | Shape/stride/index/overflow checks; buffer lifetime; aliasing |
| Operators | Hand-calculated values, edge cases, randomized reference comparisons |
| Layers | Deterministic fixtures and parameter validation |
| Transformer | Attention mask, RoPE, cache equivalence, complete logits parity |
| Model formats | Real supported fixture plus corrupt/truncated/oversized inputs |
| Sampling | Greedy output, reproducibility, valid distributions, invalid settings |
| Backends | Scalar versus SIMD/threaded/GPU with explicit tolerances |
| Concurrency | Safe shutdown, repeated workloads, race detection where supported |
| Integration | CLI help, demo, model inspection, compatible end-to-end generation |
| Packaging | Fresh build/install on supported platforms and no absolute developer paths |

Use independent test oracles (Python/NumPy/PyTorch are permitted for generating and checking test fixtures but not executing the engine at runtime). Provide expected values and record fixture generation seeds/scripts. Document dtype-specific atol/rtol rather than using bitwise comparisons where accumulation order differs. Avoid brittle wall-clock performance assertions in shared CI.

Keep a consistent rule: a phase is not complete until its features build, tests pass, limitations are listed, and the README reflects reality.

## 8. Benchmark methodology

Report environment with every benchmark: CPU/GPU model, RAM, OS, compiler, build flags, thread count, dtype, model revision, input shape, context length and warmup. Distinguish planned comparisons from completed measurements.

### Kernel metrics

- Matmul GFLOP/s on multiple shapes, including inference-like matrix-vector cases.
- Softmax and reductions throughput.
- Memory allocation count and peak working memory where measurable.
- Single-threaded and multithreaded throughput.

### End-to-end metrics

- Model load time.
- Time to first token, including/excluding load and tokenization explicitly.
- Prefill tokens/s and decode tokens/s separately.
- Peak resident memory; GPU memory when applicable.
- Output parity and numeric error.
- Scaling by context length, model size and thread count.

Compare with PyTorch, ONNX Runtime or llama.cpp only on genuinely equivalent supported operations/models and comparable dtype, thread count, cache settings and hardware. Record median and variability over repeated runs. Include scripts and raw results. Avoid unsupported speed claims or fabricated numbers.

## 9. Public GitHub quality checklist

- Concise README with status, scope, build/test commands, current demo, supported features and limitations.
- Architecture diagram, explanation of tensor and inference internals, API examples and benchmark methodology.
- LICENSE and third-party notices; attribution and model-license documentation.
- No checkpoint binaries, private employer data/code, secrets, API keys, or internal project names.
- CI badge that reflects an actual workflow; no dummy badges or invented test counts.
- Issues organized by phase, feature, bug and performance.
- Meaningful commits, tagged releases, changelog and contributing guide.
- Clear comparison against real alternatives: educational scope, portable reference path, inspectable native implementation.
- Publish progressively; a small working engine is better than a large incomplete repository.

## 10. First development session

Create a local repository in an empty directory and copy this file as `PLAN.md`. If the repository already exists, keep it and inspect its existing content before making changes.

Suggested initial commands (assuming Git, CMake, compatible compiler and optionally Ninja are installed; adjust generator to your system):

```bash
git init
# Add PLAN.md to the repository root before starting Codex.
```

Codex should produce a `CMakeLists.txt` and presets that support the following documented pattern:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

For a multi-configuration generator such as Visual Studio, `--config Debug` selects the actual build configuration. The executable location depends on the generator and should be documented accurately.

### First Codex prompt

Copy this prompt into Codex from the repository root:

> Read PLAN.md completely. Build NeuralCore as a genuine open-source C++20 neural network inference engine, not a wrapper around an existing inference runtime. First inspect the repository and available compiler/build tools. Implement Phase 0 and Phase 1 only, with a CPU-first portable scalar backend. Establish a modular CMake project, public headers, native tensor storage and shape management, core elementwise functions, stable softmax, reductions, rank-2 matrix multiplication, a small runnable CLI demo, unit tests, benchmarks, a CI workflow, and honest documentation. Use RAII, checked allocation and clear error handling. Do not implement transformer inference, CUDA, GGUF loading, quantization, or Python bindings prematurely. Test known values, invalid inputs, ownership, numerical edge cases, and randomized reference fixtures where practical. Build and test the actual code using available tools, fix failures, review the implementation for correctness and memory safety, and report exact commands/results. Do not claim tests or benchmarks passed unless they actually ran. Update README.md and PLAN.md milestone status to match what was completed. Keep all code original or appropriately licensed, and do not use any private or downloaded model weights. Make a strong working foundation suitable for a public GitHub repository.

### Suggested follow-up prompt

> Review the completed Phase 0–1 implementation as a senior C++ and ML systems engineer. Identify correctness, undefined behavior, memory lifetime, integer overflow, numerical stability, API design, portability, CI and test coverage issues. Fix validated problems, add regression tests, run the full build and test suite, and provide a short report with remaining risks. Only proceed to Phase 2 if Phase 0–1 acceptance gates are satisfied.

## 11. Order of priorities

1. Working and understandable.
2. Correct and testable.
3. Portable and safe.
4. Fast where measurements justify optimization.
5. Extensible and well documented.
6. Polished for a public release.

Do not skip fundamentals just to reach LLM text generation quickly. The engineering work itself is the project's value.
