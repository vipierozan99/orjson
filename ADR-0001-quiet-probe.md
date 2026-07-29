# ADR-0001 — Quiet Probe: detect the instance dict without raising

| | |
|---|---|
| **Status** | Proposed |
| **Date** | 2026-07-29 |
| **Scope** | orjson (upstream), `src/serialize/per_type/dataclass.rs` |
| **Verified against** | orjson 3.11.9, CPython 3.12.3, x86-64 |
| **Relates to** | ADR-0002 (Muster), ADR-0003 (Datum) — independent of both |

## Context

`DataclassGenericSerializer::serialize` decides between the fast and fallback
serializers by asking the object for its instance dict:

```rust
let dict = ffi!(PyObject_GetAttr(self.previous.ptr, DICT_STR));
let ob_type = unsafe { crate::ffi::PyObject_Type(self.previous.ptr) };
if dict.is_null() {
    cold_path!();
    ffi!(PyErr_Clear());
    DataclassFallbackSerializer::new(...)
} else if pydict_contains!(ob_type, SLOTS_STR) {
    DataclassFallbackSerializer::new(...)
} else {
    DataclassFastSerializer::new(dict, ...)
}
```

For a class using `__slots__` and no instance dict, `PyObject_GetAttr(obj,
"__dict__")` **raises `AttributeError`**, which orjson immediately clears. Every
slotted dataclass instance serialized therefore allocates, formats and discards
an exception object.

Measured cost, synthetic dataclasses of `int` fields, best of 5 × 100k
iterations:

| fields | non-slots (µs) | slots (µs) | ratio |
|---:|---:|---:|---:|
| 1 | 0.232 | 0.669 | 2.9 |
| 6 | 0.330 | 0.995 | 3.0 |
| 24 | 0.673 | 2.028 | 3.0 |
| 48 | 1.075 | 3.302 | 3.1 |

Decomposing: the marginal per-field difference is ~15–35 ns (the two extra
`PyObject_GetAttr` calls in the fallback), leaving a **fixed penalty of roughly
0.28–0.40 µs per object** that is present even at one field. The failing
`__dict__` probe measured in isolation at Python level is 0.33–0.55 µs; the
C-level figure is lower, but exception construction dominates either way and is
the same work.

> Absolute figures vary by up to ~1.7× between hosts and runs. The ratios are
> stable across every run recorded: slots costs ~3× non-slots regardless of field
> count. Treat the ratios as the claim and re-measure absolutes locally.

This fixed cost is pure overhead. It buys no information that a flag test would
not also provide.

## Decision

Replace the attribute-lookup probe with a type-flag / offset test, and reorder
so the slots check happens without ever touching `__dict__`:

```rust
let ob_type = Py_TYPE(self.previous.ptr);
let has_dict = (*ob_type).tp_dictoffset != 0
    || (*ob_type).tp_flags & Py_TPFLAGS_MANAGED_DICT != 0;   // 3.11+

if !has_dict || pydict_contains!(ob_type, SLOTS_STR) {
    DataclassFallbackSerializer::new(...)
} else {
    let dict = ffi!(PyObject_GetAttr(self.previous.ptr, DICT_STR));
    DataclassFastSerializer::new(dict, ...)
}
```

The `__dict__` lookup is now performed only on the branch that is about to
consume it, and cannot fail on that branch.

## Consequences

**Positive**

- Removes one raised-and-cleared `AttributeError` per slotted dataclass
  instance. Expected recovery: most of the ~0.40 µs fixed penalty.
- Also removes a redundant `PyObject_Type` call on the fallback branch.
- No new state, no cache, no invalidation surface. Roughly five lines.
- Behaviour-preserving: the fast/fallback routing decision is unchanged for
  every input.

**Negative**

- Reads `tp_dictoffset` and `tp_flags` from the raw `PyTypeObject`. orjson
  already does raw struct access here (`(*ob_type).tp_dict` in the existing
  slots guard), so this adds no new category of CPython-internals coupling, but
  it does add two more fields whose layout must hold across versions.
- `Py_TPFLAGS_MANAGED_DICT` is 3.11+; pre-3.11 needs the `tp_dictoffset != 0`
  branch alone. A version cfg is required.

**Neutral**

- No effect on non-slotted dataclasses beyond dropping the extra
  `PyObject_Type`.

## Rejected alternatives

- **`PyObject_GetAttrString` with error suppression** — same exception cost.
- **Probing `__dataclass_fields__` first and inferring** — more work, and does
  not answer the question being asked.
- **Leave it, since the fallback is `#[cold]`** — `#[cold]` affects codegen for
  the fallback body; it does nothing about the exception raised before the
  fallback is entered.

## Verification

`repro_orjson_slots.py`, sections *scaling* and *probe cost*. Acceptance: slots
serialization at one field drops materially toward the non-slots figure while
the per-field slope is unchanged (this ADR does not touch per-field cost — see
ADR-0002).

## References

- `1441bef` (2020-02-12) *Fast path for dataclass without slots* — introduced
  the probe; shipped in 2.3.0.
- `c89e6d5` (2024-04-30) *cargo update, profile, clippy, bloat misc* — added
  `#[cold]` / `#[inline(never)]` to the fallback, in a binary-size commit.
