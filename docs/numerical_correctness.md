# Numerical correctness

## Operator contracts

Inputs and outputs are IEEE-754 binary32 (FP32).

| Operator | Evaluation | Non-finite and edge behavior |
|---|---|---|
| `add` `sub` `mul` `div` | One correctly rounded FP32 operation | IEEE-754; `1/0 = inf`, `0/0 = NaN` |
| `relu` | Exact | NaN propagates; `-0` becomes `+0` |
| `sigmoid` | FP64, rounded once | No overflow; `±inf` gives 1 or 0 |
| `gelu` | FP64, rounded once | `-inf` gives the limit 0 |
| `softmax` | FP64, rounded once | See below |
| `sum` `mean` | FP64 accumulation, rounded once | Empty `sum` is 0; empty `mean` throws |
| `max` | Exact | NaN propagates; empty `max` throws |
| `matmul` | FP32 accumulation in index order | `0 * inf` gives NaN; zeros are never skipped |

"Empty" means reducing over zero elements. Reducing `[2, 0]` along axis 0 is valid and gives an
empty `[0]` result.

### GELU

The default is exact: `x * Phi(x)`, computed as `0.5 * x * erfc(-x / sqrt(2))`. `GeluMode::Tanh` is
the approximation `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`, computed in an equivalent
logistic form. Both forms avoid the cancellation that the textbook formulas suffer for negative `x`.

### Softmax

The maximum of each slice is subtracted before exponentiation, so finite inputs of any magnitude
are safe. Within one slice:

- `-inf` gives probability 0 if the slice also has a finite value, as attention masking will need;
- any NaN or `+inf`, or a slice of only `-inf`, makes the whole slice NaN.

### Matmul

With unit roundoff `u = 2^-24` and inner extent `k`, each element satisfies the standard bound
`|computed - exact| <= k*u / (1 - k*u) * (|A| |B|)` in the absence of overflow and underflow.

## Floating-point environment

Fast-math flags are rejected at compile time in the operator sources. Multiply-add contraction is
disabled on GCC and Clang, so results do not depend on whether the target has FMA instructions.
`exp` and `erfc` come from the C++ standard library and may differ in the last bits across
platforms.

## How this is tested

- **Hand-checked values** cover each operator, its edge cases and its error paths.
- **NumPy comparison.** [`scripts/generate_fixtures.py`](../scripts/generate_fixtures.py) writes 56
  seeded cases to `tests/fixtures/ops.txt`. NumPy is not needed to run the tests.

| Operators | Tolerance against NumPy |
|---|---|
| Arithmetic, `relu`, `max`, `transpose` | Equal |
| `sigmoid`, `gelu`, `softmax`, `sum`, `mean` | Relative 1e-6 (tanh GELU adds 1e-14 absolute) |
| `matmul` | The error bound above, per element, plus rounding of the expected value |

- **Sanitizers.** The `sanitize` preset runs every test under AddressSanitizer, and under
  UndefinedBehaviorSanitizer on GCC and Clang.
