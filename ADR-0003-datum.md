# ADR-0003 — Datum: read slot fields at fixed offsets, per-field read strategies

| | |
|---|---|
| **Status** | Proposed |
| **Date** | 2026-07-29 |
| **Scope** | orjson (upstream), `src/serialize/per_type/dataclass.rs`, `typecache.rs` |
| **Verified against** | orjson 3.11.9, CPython 3.12.3, msgspec 0.21.1, x86-64 |
| **Depends on** | ADR-0002 (Muster) — requires the version-tag cache |

## Context

With the roster cached (ADR-0002), the remaining per-field cost on the fallback
path is `PyObject_GetAttr(obj, name)`: an MRO walk to find the descriptor, then
`member_descriptor.__get__`. For a `__slots__` field that descriptor resolves to
a fixed offset in the instance layout, so the whole dispatch is avoidable.

Verified on CPython 3.12.3: slots begin at `object.__basicsize__` (16) and step 8
bytes. Reading `*(PyObject **)((char *)obj + 16)` on a two-field slotted
dataclass returned the field value and matched `getattr` exactly.

Target performance, 6-field dataclass, best of 5 × 200k:

| approach | µs/op |
|---|---:|
| `msgspec.Struct` (`gc=False`) | 0.364 |
| `orjson` non-slots, dict fast path | 0.556 |
| `msgspec` encoder on a slotted dataclass | 0.744 |
| `orjson` slotted, current fallback | 1.314 |

> Absolute figures are host-dependent (a second run on the same machine came in
> ~1.7× faster across every row). The ordering and the ratios held: msgspec's
> `Struct` is ~3.6× orjson's slotted path in both runs.

Offset reads skip dict iteration and string-key hashing entirely, so the ceiling
is plausibly *below* the non-slots dict path — msgspec's `Struct` figure is the
reference point.

**The stronger motivation is correctness, not speed.** The `__dict__` fast path
is not equivalent to `dataclasses.fields()`, and that inequivalence is a
long-standing family of defects:

- **#605** — `field(default=..., init=False)` values live on the class, never
  enter the instance dict, and are silently omitted.
- **#83** — attributes that are not fields leak into the output (partly mitigated
  by the leading-underscore filter).
- **Unreported** — a slotted base with a non-slotted subclass silently drops the
  base's fields:

  ```python
  @dataclass(slots=True)
  class Base: a: int
  @dataclass                     # no slots -> instances get a __dict__
  class Child(Base): b: int

  asdict(Child(1, 2))            # {'a': 1, 'b': 2}
  orjson.dumps(Child(1, 2))      # b'{"b":2}'   <- 'a' silently dropped
  ```

  The guard added in `4c312a8` covers the mirror arrangement (leaf declares
  `__slots__`, base supplies the dict), because it tests `(*ob_type).tp_dict` —
  the concrete type's own dict, with no MRO walk. It cannot cover this one.
  Note `dataclass(slots=True)` did not exist when that fix was written; reaching
  this arrangement then required hand-writing `__slots__` on a base class.

Driving serialization off `__dataclass_fields__` with per-field read strategies
eliminates all three as a side effect. That reframes this from an optimisation to
a correctness fix that happens to be faster.

## Decision

Extend the cached roster with a per-field read strategy, resolved once at
roster-build time by a single `_PyType_Lookup` per field. **Never parse
`__slots__`.**

```rust
enum ReadStrategy {
    SlotOffset(usize),   // *(PyObject**)((char*)obj + off)
    InstanceDict,        // interned-name lookup in the instance dict
    Getattr,             // PyObject_GetAttr — properties, exotic descriptors
}
struct FieldEntry { key: Box<[u8]>, name: *mut PyObject, read: ReadStrategy }
```

Classification, for each field surviving the `_FIELD` filter:

| `_PyType_Lookup(ty, name)` returns | strategy | rationale |
|---|---|---|
| `member_descriptor` | `SlotOffset(d_member->offset)` | always a data descriptor; unconditionally beats the instance dict |
| null | `InstanceDict` | no class-level binding, so the value is in the dict |
| anything else | `Getattr` | property, plain class attribute, custom descriptor |

Two invariants that constrain the design:

**Only data descriptors get the fast path.** A non-data descriptor or plain class
attribute loses to the instance dict *if that particular instance's dict holds
the key* — which is per-instance and unresolvable at roster-build time. Hence
everything except `member_descriptor` falls to `Getattr`, preserving current
semantics exactly. Per-field granularity means one property does not deoptimise
its twenty siblings.

**A NULL slot must raise, not emit `null`.** An unset slot reads as NULL —
reachable via `object.__new__`, a conditional `__post_init__`, or unpickling
without `__setstate__`. Verified: `member_descriptor.__get__` raises
`AttributeError` there, and so does today's `PyObject_GetAttr` path. A NULL read
must reproduce that error. One branch per field; also the single most likely
omission, and the one that would turn a performance patch into a silent
data-corruption patch.

## Consequences

**Positive**

- Removes the MRO walk and descriptor call per slotted field. Expected to place
  slotted dataclasses at or ahead of the dict fast path.
- Fixes #605, #83, and the inheritance defect above, because the field set now
  comes from `__dataclass_fields__` rather than `__dict__`.
- Handles `__slots__` spread across an MRO with no special-casing:
  `_PyType_Lookup` performs the MRO walk and returns whichever descriptor wins.
  This is also what CPython instructs — since 3.11 a field name already present
  in a base's `__slots__` is omitted from the generated `__slots__`, and the docs
  say to use `fields()`, not `__slots__`, to obtain field names.
- Subclasses extending layout are a non-issue: the cache keys on `Py_TYPE(obj)`,
  so `Base` and `Child` hold independent rosters, and offsets are absolute within
  the concrete layout. Safe because CPython refuses to create the ambiguous case
   — conflicting non-empty `__slots__` across multiple bases is a `TypeError` at
  class creation ("multiple bases have instance lay-out conflict").
- The mixed slots/dict shapes become ordinary: some fields `SlotOffset`, others
  `InstanceDict`, in one pass.

**Negative**

- Reads `PyMemberDescrObject.d_member->offset`, a private struct. This is the
  deepest CPython-internals coupling in the proposal and the most likely thing to
  break across versions.
- Behaviour change: outputs that are currently wrong become right. For #605 and
  the inheritance case, consumers may be relying on the truncated payload.
  Semver-wise this is arguably breaking and should ship as such.
- The NULL-slot and descriptor-precedence rules are easy to get subtly wrong, and
  the failure mode is wrong data rather than a crash.
- Free-threaded builds: a slot could be reassigned concurrently between the NULL
  check and the incref. Needs the same care as CPython's own specialised
  `LOAD_ATTR_SLOT`.

**Neutral**

- Non-slotted dataclasses keep the existing dict fast path unless the
  correctness work (#605) requires routing them through the roster too — which,
  on reflection, it does. That decision belongs in a follow-up ADR; it converges
  the two paths into one and removes `DataclassFastSerializer` entirely.

## Rejected alternatives

- **Parse `__slots__` and compute offsets from declaration order** — breaks on
  inheritance, on CPython's 3.11 omission of already-inherited names, and on
  `__weakref__` / `__dict__` slots. `_PyType_Lookup` is both simpler and correct.
- **`obj.__getstate__()[1]`** (the C-level slots dict, 3.11+) — measured 1.005
  µs, slower than a hand-written `to_dict`, and fragile if a class defines its
  own `__getstate__`.
- **Require a msgspec-style metaclass** — msgspec avoids all of this by owning
  type creation and forbidding pathological shapes. orjson's contract is
  arbitrary user dataclasses; adopting that constraint would be a different
  library.
- **Do nothing and document the gap** — the status quo, and defensible for the
  performance half. Not defensible for the silent field drop.

## Verification

Differential fuzz harness comparing `orjson.dumps` against `json.dumps(asdict(x),
default=...)` across the shape matrix: `slots` × `frozen` × inheritance direction
(slotted base / slotted leaf / both / neither) × property shadowing a field ×
`InitVar` / `ClassVar` × unset slots × `weakref_slot` × `__dict__`-and-slots
hybrids × class mutated between two `dumps` calls. This harness is a hard
prerequisite; the offset work should not land without it.

`repro_orjson_slots.py` covers the inheritance defect, the offset reads and the
NULL-slot case as a starting point.

## References

- `1441bef` (2020-02-12) *Fast path for dataclass without slots* — origin of the
  `__dict__`/`fields()` inequivalence.
- `4c312a8` (2021-10-01) — the asymmetric slots guard.
- CPython `Objects/descrobject.c`, `PyMemberDescrObject`;
  `Python/specialize.c`, `LOAD_ATTR_SLOT`.
- `dataclasses` docs, `slots` parameter, 3.11 change note on inherited slots.
