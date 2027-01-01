# Architecture

NeuralCore is a static library with a thin command-line program on top.

```text
apps/neuralcore_cli      examples/
          \                 /
           v               v
ops    elementwise   activation   reduction   linalg
                         |
                         v
core   Tensor  ->  Shape (dimensions, strides)
               ->  Buffer (aligned storage)
       DType, errors, version
```

Dependencies point downward only. Layers, models, tokenizers and other backends from
[PLAN.md](../PLAN.md) do not exist yet.

## Operators

Operators are free functions that take `const Tensor&` and return a new `Tensor`. Each one:

1. validates ranks, shapes and axes, and throws before allocating the result;
2. allocates the result;
3. runs a scalar loop over contiguous row-major data.

Operators never modify or alias their inputs, so passing the same tensor twice is safe. They have no
global state: concurrent calls that only read shared tensors are safe. Writing to a tensor while
another thread uses it is a data race.

There is no kernel dispatch layer. It will be introduced with the second kernel implementation, in
Phase 5, when real requirements can shape it.

## Errors

| Exception | Base class | Meaning |
|---|---|---|
| `ShapeError` | `std::invalid_argument` | Incompatible shapes or excessive rank |
| `IndexError` | `std::out_of_range` | Invalid element index or axis |
| `SizeError` | `std::length_error` | Element or byte count is not representable |
| `std::bad_alloc` | | The system could not provide the memory |

A failed operation leaves its operands unchanged.

## Decisions

- [ADR 1: Tensors are move-only and uniquely own their storage](adr/0001-tensor-ownership.md)
