# ADR-0002 — Muster: cache the field roster per type, keyed on `tp_version_tag`

| | |
|---|---|
| **Status** | Proposed |
| **Date** | 2026-07-29 |
| **Scope** | orjson (upstream), `src/serialize/per_type/dataclass.rs`, new `src/serialize/per_type/typecache.rs` |
| **Verified against** | orjson 3.11.9, CPython 3.12.3, x86-64 |
| **Depends on** | ADR-0001 (Quiet Probe) — not strictly required, but sequenced after it |
| **Enables** | ADR-0003 (Datum) |

## Context

`DataclassFallbackSerializer::serialize` recomputes, on every call, information
that is a property of the class rather than the instance:

1. `PyObject_GetAttr(ptr, "__dataclass_fields__")` — one attribute lookup per
   serialization.
2. Per field, `PyObject_GetAttr(field, "_field_type")` plus a pointer compare
   against `FIELD_TYPE`, to filter out `ClassVar` and `InitVar`.
3. Per field, the leading-underscore name check.

Only step 4 — `PyObject_GetAttr(ptr, attr)` to read the value — is genuinely
per-instance. Steps 1–3 are invariant for a given type until that type is
mutated.

Measured marginal cost of the fallback path is ~15–35 ns per field above the dict
path (host-dependent; the ratio is stable at ~3× overall), of which the
`_field_type` lookup is roughly half. That is avoidable per-object work on top of
the fixed cost addressed in ADR-0001, and it scales with field count.

The blocker has always been invalidation: a cached view of a class is wrong the
moment the class changes. CPython already publishes exactly this signal.
`tp_version_tag` is a `u32` on every heap type, zeroed by `PyType_Modified()`,
which walks `tp_subclasses`. Empirically (CPython 3.12.3, `tp_version_tag` at
offset 384, anchored against `tp_basicsize`@32, `tp_flags`@168, `tp_mro`@344):

| mutation | `Child.tp_version_tag` |
|---|---|
| `Child.harmless = 1` | 131450 → **0** |
| `Base.something = 2` (base, not leaf) | 131451 → **0** |
| `Base.a = property(...)` (shadows a slot field) | 131452 → **0** |

Zero is the conventional "unversioned or invalidated" value, so it is naturally
a cache miss. Tags are drawn from a monotonically increasing global counter.
This is the same mechanism the specialising interpreter's `LOAD_ATTR_*` inline
caches and the `_PyType_Lookup` method cache already depend on for correctness.

## Decision

Introduce a fixed-size, direct-mapped cache from concrete type to field roster,
validated by `tp_version_tag`.

```rust
struct FieldEntry {
    key: Box<[u8]>,      // field name, pre-escaped as JSON key bytes
    name: *mut PyObject, // interned name, for PyObject_GetAttr
}
struct TypeRoster {
    ty: *mut PyTypeObject,   // raw pointer; NO strong reference
    version: u32,
    fields: Box<[FieldEntry]>,
}
static CACHE: [Option<TypeRoster>; 1024];   // direct-mapped, overwrite on collide
```

Lookup, on the fallback path only:

```rust
let ty  = Py_TYPE(obj);
let ver = (*ty).tp_version_tag;
let ent = &CACHE[ptr_hash(ty) & MASK];
if ver != 0 && ent.version == ver && ent.ty == ty {
    serialize_from_roster(ent, obj)      // getattr per field, nothing else
} else {
    let roster = build_roster(ty);       // cold: the current code path
    install(&CACHE, roster);
    serialize_from_roster(&roster, obj)
}
```

`build_roster` performs today's work once: read `__dataclass_fields__`, keep
entries whose `_field_type is _FIELD`, drop leading-underscore names, pre-escape
each key. Value reads stay on `PyObject_GetAttr`.

**Deliberately out of scope:** descriptor classification and direct slot-offset
reads. Those are ADR-0003. This ADR changes *when* class-level work happens, not
*how* values are read.

## Consequences

**Positive**

- Eliminates the per-call `__dataclass_fields__` lookup and the per-field
  `_field_type` lookup — roughly half the fallback's per-field overhead.
- Pre-escaped keys remove per-call key escaping.
- Correctness surface is small: the roster is exactly what today's loop computes,
  cached. No change to value-read semantics, so no new failure modes around
  properties, unset slots, or descriptor precedence.
- Benefits every fallback user, not only slotted classes (the ABC-with-slots
  shape from `4c312a8` also routes here).
- Establishes the cache infrastructure ADR-0003 needs, at low risk.

**Negative**

- First per-type state in orjson, which currently holds only global interned
  typerefs. This is a genuine architectural change for a single-maintainer
  project.
- **Address reuse.** The cache must not hold a strong reference to the type — that
  would keep classes alive and leak. So the key is a raw pointer plus tag, and a
  freed type could be replaced at the same address. Mitigated by tags coming from
  a monotonic global counter, so a replacement type gets a distinct tag. This is
  the same argument CPython's method cache relies on, and it is the subtlest
  point in the design. It deserves an explicit comment in the source.
- **Free-threaded builds.** 3.13+ `--disable-gil` requires atomics or
  thread-local tables, and version-tag semantics involve per-type locking there.
  Not deferrable; this is a shipping configuration.
- Fixed memory cost for the table, plus one boxed roster per live cached type.

**Neutral**

- Types whose `tp_version_tag` is 0 (unversioned) simply never cache and take
  today's path. Worst case is current behaviour, never worse.

## Rejected alternatives

- **Cache keyed on type pointer alone, no version** — unsound under any class
  mutation.
- **Hold a strong reference to the type as the key** — sound, but keeps every
  serialized dataclass alive forever. Unacceptable.
- **`PyType_Watch` / type watchers (3.12+)** — the callback-based API is the
  "correct" modern answer and worth revisiting, but watcher slots are a scarce
  global resource (eight), and claiming one from a library is antisocial. The
  version tag needs no allocation of shared state.
- **LRU eviction** — direct-mapped with overwrite matches CPython's method cache
  and avoids bookkeeping on the hot path.
- **Forbid class mutation, e.g. require `frozen=True`** — `frozen` freezes
  *instances* (`__setattr__` raises `FrozenInstanceError`); the class object stays
  fully mutable. It provides no invalidation guarantee whatsoever.

## Verification

`repro_orjson_slots.py`, section *version tag*. Acceptance: per-field slope on
the fallback path drops toward the dict path's slope; roster contents match
`[f.name for f in dataclasses.fields(cls)]` filtered identically to today; a
mutation-during-serialization fuzz case produces the same output as `asdict()`.

## References

- CPython `Objects/typeobject.c`, `type_modified()` / `PyType_Modified()`.
- `4c312a8` (2021-10-01) *Fix serialization of dataclass inheriting from abc.ABC
  and using `__slots__`* — the other consumer of the fallback path.
