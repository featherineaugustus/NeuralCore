# Changelog

Versions follow [Semantic Versioning](https://semver.org). Before 1.0, minor versions may break the
API.

## 0.1.0 - Unreleased

First version, covering Phases 0 and 1 of [PLAN.md](PLAN.md).

### Added

- CMake build with presets, CTest, pinned GoogleTest and Google Benchmark, and a CI workflow.
- `Shape`, `Buffer` and `Tensor`, with checked size arithmetic, allocation and indexing.
- Elementwise arithmetic with broadcasting, activations, reductions, softmax, `matmul` and
  `transpose`.
- `neuralcore` CLI with `--help`, `--version` and `demo tensor`.
- Unit tests and seeded NumPy reference fixtures.
