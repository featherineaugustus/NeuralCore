# Tensor layout

## Shape and strides

Tensors are contiguous and row-major: the last axis varies fastest. Strides count elements, not
bytes. For shape `[2, 3, 4]` the strides are `[12, 4, 1]`, and element `(i, j, k)` is at offset
`12i + 4j + k`.

| Case | Behavior |
|---|---|
| Scalar | Shape `[]`, rank 0, one element; index it with `at({})` or `item()` |
| Zero extent | Allowed anywhere; the tensor has no elements and allocates nothing |
| Rank above 8 | `ShapeError` |
| Product of the non-zero extents overflows `size_t` | `SizeError`, even if another extent is zero |
| Byte size above `PTRDIFF_MAX` | `SizeError` on allocation |

`[]`, `[1]` and `[1, 1]` are different shapes that all hold one element.

## Ownership

A `Tensor` uniquely owns its storage, aligned to 64 bytes. Tensors can be moved but not copied; use
`clone()` for a deep copy. A moved-from or default-constructed tensor has shape `[0]` and can be
assigned to. [ADR 1](adr/0001-tensor-ownership.md) explains the reasons.

`data()` returns a `std::span` that is valid until the tensor is destroyed, assigned to or moved
from. Access through the span is not bounds-checked; `at()` is.

`reshape()` works in place, keeps the storage and the element order, and requires the same element
count.

## Broadcasting

`add`, `sub`, `mul` and `div` follow NumPy's rules. Shapes are aligned at the last axis and missing
leading axes count as 1. Two extents are compatible if they are equal or one of them is 1.

| A | B | Result |
|---|---|---|
| `[2, 3]` | `[3]` | `[2, 3]` |
| `[2, 1]` | `[3]` | `[2, 3]` |
| `[2, 3]` | `[]` | `[2, 3]` |
| `[0]` | `[1]` | `[0]` |
| `[2, 3]` | `[2]` | `ShapeError` |

No other operator broadcasts.
