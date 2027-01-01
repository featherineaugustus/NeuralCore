# ADR 1: Tensors are move-only and uniquely own their storage

Status: accepted

## Context

Copying a tensor could mean a deep copy, a cheap handle to shared storage (as in PyTorch), or a
compile error. Deep copies on assignment hide expensive work. Shared handles hide aliasing: writing
through one variable changes another.

## Decision

`Tensor` and `Buffer` are move-only. `Tensor::clone()` is the only way to copy element data.
`reshape()` changes metadata in place. Functions that would return a view into a temporary are
deleted.

## Consequences

- Copies are visible in the source, and two tensors never alias.
- No reference counting is needed.
- Tensors cannot be placed in a `std::initializer_list`-constructed container; use `push_back` or
  `emplace_back` with a move.
- Slices and transposed views are not possible yet. They will need a separate non-owning view type
  rather than a change to `Tensor`.
