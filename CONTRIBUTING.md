# Contributing

Bug reports, fixes and focused improvements are welcome. For new features, check the current phase
in [PLAN.md](PLAN.md) and open an issue first: later phases start only after earlier ones are
validated.

## Before opening a pull request

1. Build and test with warnings as errors:

   ```bash
   cmake --preset debug && cmake --build --preset debug && ctest --preset debug
   ```

   Use the `sanitize` preset as well if you touch memory or indexing. With MSVC, run it from a
   Developer PowerShell so that the AddressSanitizer runtime can be found.
2. Format with the version CI uses:

   ```bash
   pip install -r scripts/requirements-dev.txt
   git ls-files '*.cpp' '*.hpp' | xargs clang-format -i
   ```
3. Update the documentation and [CHANGELOG.md](CHANGELOG.md) when behavior changes.

## Expectations

- **Correctness first.** New operators need hand-checked values, edge cases (empty, scalar,
  non-finite, invalid shapes) and a NumPy comparison in `scripts/generate_fixtures.py`.
- **Document numerical contracts.** State accumulation precision and non-finite behavior in the
  header and in [docs/numerical_correctness.md](docs/numerical_correctness.md).
- **Measure performance claims.** Follow [docs/performance.md](docs/performance.md) and include raw
  results.
- **Keep the scalar reference.** Optimized kernels are additions, not replacements.
- **Original or compatibly licensed code only.** Never commit model weights.

Contributions are accepted under the [Apache-2.0 license](LICENSE).
