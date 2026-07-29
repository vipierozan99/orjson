#!/usr/bin/env python3
"""
Reproduction / measurement script for ADR-0001 (Quiet Probe), ADR-0002 (Muster)
and ADR-0003 (Datum).

    pip install orjson msgspec
    python repro_orjson_slots.py

Sections:
  1. defect      -- slotted base + non-slotted subclass silently drops fields
  2. bench       -- serialization approaches, single object and 1000-object list
  3. scaling     -- separates the fixed per-object penalty from per-field cost
  4. probe       -- cost of the failing __dict__ attribute lookup
  5. version tag -- tp_version_tag invalidation, incl. propagation from bases
  6. offsets     -- direct slot reads, and the NULL (unset slot) case

Sections 5 and 6 read raw CPython structs via ctypes. They self-validate against
publicly exposed mirrors and skip themselves if validation fails.
"""

import ctypes
import json
import platform
import sys
import timeit
from dataclasses import asdict, dataclass, fields, make_dataclass
from datetime import datetime, timezone
from operator import attrgetter

import msgspec
import orjson

RULE = "-" * 72


def header(n, title):
    print(f"\n{RULE}\n{n}. {title}\n{RULE}")


print(f"python  {sys.version.split()[0]} ({platform.machine()})")
print(f"orjson  {orjson.__version__}")
print(f"msgspec {msgspec.__version__}")


# ---------------------------------------------------------------- 1. defect ---
header(1, "silent field drop: slotted base, non-slotted subclass")


@dataclass(slots=True)
class DBase:
    a: int


@dataclass  # no slots -> instances get a __dict__
class DChild(DBase):
    b: int


@dataclass(slots=True)  # both slotted: correct
class DChild2(DBase):
    b: int


c = DChild(a=1, b=2)
print(f"  asdict(DChild(1,2))        = {asdict(c)}")
print(f"  orjson.dumps(DChild(1,2))  = {orjson.dumps(c)}   <-- fixed by ADR-0003 (Datum)")
print(f"  instance __dict__          = {c.__dict__}")
print(f"  '__slots__' in DChild.__dict__ = {'__slots__' in DChild.__dict__}")
print(f"  '__slots__' in DBase.__dict__  = {'__slots__' in DBase.__dict__}")
print(f"  both slotted (control)     = {orjson.dumps(DChild2(a=1, b=2))}")
# Post-ADR-0003: 'a' is no longer dropped, so this now matches asdict() and
# the both-slotted control instead of diverging from them.
assert orjson.dumps(c) == orjson.dumps(DChild2(1, 2)), "defect still reproduced"
assert json.loads(orjson.dumps(c)) == asdict(c), "orjson output disagrees with asdict()"

# mirror arrangement, fixed upstream in 4c312a8 -- included as a control
import abc


class AbstractBase(abc.ABC):
    @abc.abstractmethod
    def key(self): ...


@dataclass(frozen=True)
class ConcreteAbc(AbstractBase):
    __slots__ = ("attr",)
    attr: float

    def key(self):
        return "k"


print(f"  ABC control (4c312a8)      = {orjson.dumps(ConcreteAbc(1.5))}")


# ----------------------------------------------------------------- 2. bench ---
header(2, "serialization approaches")


@dataclass(slots=True)
class RSlots:
    id: int
    patient_id: str
    score: float
    model_version: str
    created_at: datetime
    flags: list[str]


@dataclass
class RDict:
    id: int
    patient_id: str
    score: float
    model_version: str
    created_at: datetime
    flags: list[str]


class RStruct(msgspec.Struct, gc=False):
    id: int
    patient_id: str
    score: float
    model_version: str
    created_at: datetime
    flags: list[str]


ARGS = dict(
    id=42,
    patient_id="pt_01HX9Q",
    score=0.8137,
    model_version="vox-ml-2.4.1",
    created_at=datetime(2026, 7, 29, 8, 30, tzinfo=timezone.utc),
    flags=["elevated", "trend_up"],
)
s, d, st = RSlots(**ARGS), RDict(**ARGS), RStruct(**ARGS)
KEYS = tuple(f.name for f in fields(RSlots))
GET = attrgetter(*KEYS)
ENC = msgspec.json.Encoder()


def manual_to_dict(o):
    return {
        "id": o.id,
        "patient_id": o.patient_id,
        "score": o.score,
        "model_version": o.model_version,
        "created_at": o.created_at,
        "flags": o.flags,
    }


CASES = {
    "json.dumps(asdict(slots))": lambda: json.dumps(asdict(s), default=datetime.isoformat),
    "orjson.dumps(asdict(slots))": lambda: orjson.dumps(asdict(s)),
    "orjson.dumps(slots)  native": lambda: orjson.dumps(s),
    "orjson.dumps(nonslots)  native": lambda: orjson.dumps(d),
    "orjson.dumps(manual_to_dict)": lambda: orjson.dumps(manual_to_dict(s)),
    "orjson.dumps(zip(KEYS,GET(o)))": lambda: orjson.dumps(dict(zip(KEYS, GET(s)))),
    "orjson.dumps(__getstate__()[1])": lambda: orjson.dumps(s.__getstate__()[1]),
    "msgspec.encode(slots dataclass)": lambda: ENC.encode(s),
    "msgspec.encode(Struct)": lambda: ENC.encode(st),
}

ref = json.loads(orjson.dumps(s))
for name, fn in CASES.items():
    got = json.loads(fn())
    got["created_at"] = got["created_at"].replace("Z", "+00:00")  # both RFC 3339
    assert got == ref, f"{name} disagrees: {got}"

N = 200_000
rows = sorted((min(timeit.repeat(f, number=N, repeat=5)) / N * 1e6, n) for n, f in CASES.items())
base = dict((n, t) for t, n in rows)["json.dumps(asdict(slots))"]
print(f"  {'case':34s} {'us/op':>8s} {'vs stdlib':>10s}")
for t, n in rows:
    print(f"  {n:34s} {t:8.3f} {base / t:9.1f}x")

B_S = [RSlots(**ARGS) for _ in range(1000)]
B_D = [RDict(**ARGS) for _ in range(1000)]
B_T = [RStruct(**ARGS) for _ in range(1000)]
BATCH = {
    "orjson([asdict(o) for o in slots])": lambda: orjson.dumps([asdict(o) for o in B_S]),
    "orjson(slots_list)": lambda: orjson.dumps(B_S),
    "orjson([manual_to_dict(o) ..])": lambda: orjson.dumps([manual_to_dict(o) for o in B_S]),
    "orjson(nonslots_list)": lambda: orjson.dumps(B_D),
    "msgspec(slots_list)": lambda: ENC.encode(B_S),
    "msgspec(struct_list)": lambda: ENC.encode(B_T),
}
print(f"\n  1000-object payload:\n  {'case':36s} {'ms/op':>8s}")
for t, n in sorted((min(timeit.repeat(f, number=200, repeat=5)) / 200 * 1e3, n) for n, f in BATCH.items()):
    print(f"  {n:36s} {t:8.3f}")


# --------------------------------------------------------------- 3. scaling ---
header(3, "fixed vs per-field cost (ADR-0001 targets the fixed component)")
print(f"  {'fields':>6} {'nonslots us':>12} {'slots us':>10} {'ratio':>7} {'delta/field ns':>16}")
prev = None
for n in (1, 3, 6, 12, 24, 48):
    S = make_dataclass("S", [(f"f{i}", int) for i in range(n)], slots=True)
    D = make_dataclass("D", [(f"f{i}", int) for i in range(n)], slots=False)
    si, di = S(*range(n)), D(*range(n))
    M = 100_000
    ts = min(timeit.repeat(lambda: orjson.dumps(si), number=M, repeat=5)) / M * 1e6
    td = min(timeit.repeat(lambda: orjson.dumps(di), number=M, repeat=5)) / M * 1e6
    marg = "" if prev is None else f"{((ts - td) - prev) / (n - pn) * 1000:16.1f}"
    print(f"  {n:6d} {td:12.3f} {ts:10.3f} {ts / td:7.2f} {marg}")
    prev, pn = ts - td, n
print("  (ratio ~3x and stable; marginal delta converges to the two extra getattrs)")


# ----------------------------------------------------------------- 4. probe ---
header(4, "cost of the failing __dict__ lookup on a slotted instance")


@dataclass(slots=True)
class One:
    a: int


o1 = One(1)


def probe():
    try:
        o1.__dict__
    except AttributeError:
        pass


M = 200_000
print(f"  raise+clear AttributeError: {min(timeit.repeat(probe, number=M, repeat=5)) / M * 1e6:.3f} us")
print("  (Python-level, includes bytecode overhead; exception construction dominates)")


# ----------------------------------------------------- 5/6. ctypes internals ---
def u64(t, off):
    return ctypes.c_ulonglong.from_address(id(t) + off).value


def u32(t, off):
    return ctypes.c_uint.from_address(id(t) + off).value


def find_type_offsets():
    """Locate PyTypeObject fields by matching publicly exposed mirrors."""

    class A:
        pass

    class B:
        __slots__ = ("x", "y", "z")

    def match(pred):
        hits = [o for o in range(0, 800, 8) if pred(o)]
        return hits[0] if len(hits) == 1 else None

    basicsize = match(lambda o: u64(A, o) == A.__basicsize__ and u64(B, o) == B.__basicsize__)
    flags = match(lambda o: u64(A, o) == A.__flags__ and u64(B, o) == B.__flags__)
    mro = match(lambda o: u64(A, o) == id(A.__mro__) and u64(B, o) == id(B.__mro__))
    if None in (basicsize, flags, mro):
        return None
    # tp_mro, tp_cache, tp_subclasses, tp_weaklist, tp_del, tp_version_tag
    return {"basicsize": basicsize, "flags": flags, "mro": mro, "version_tag": mro + 40}


OFF = find_type_offsets()

header(5, "tp_version_tag invalidation (the ADR-0002 cache key)")
if OFF is None or sys.implementation.name != "cpython" or ctypes.sizeof(ctypes.c_void_p) != 8:
    print("  SKIPPED: could not validate struct offsets on this build")
else:
    print(f"  validated offsets: {OFF}")
    vtag = lambda t: u32(t, OFF["version_tag"])

    @dataclass(slots=True)
    class VBase:
        a: int

    @dataclass(slots=True)
    class VChild(VBase):
        b: int

    v = VChild(1, 2)
    v.a  # force _PyType_Lookup, which assigns a version tag
    if vtag(VChild) == 0:
        print("  SKIPPED: no version tag assigned on this build")
    else:

        def step(label, mutate):
            v.a
            before = vtag(VChild)
            mutate()
            after = vtag(VChild)
            print(f"  {label:38s} {before} -> {after}   invalidated={after != before}")

        step("VChild.harmless = 1", lambda: setattr(VChild, "harmless", 1))
        step("VBase.something = 2   (a BASE)", lambda: setattr(VBase, "something", 2))
        step("VBase.a = property(..)  (shadow)", lambda: setattr(VBase, "a", property(lambda s: 99)))
        print("  0 == unversioned/invalidated, so it is naturally a cache miss")

header(6, "direct slot reads and the NULL case (the ADR-0003 fast path)")
if OFF is None or sys.implementation.name != "cpython":
    print("  SKIPPED")
else:

    @dataclass(slots=True)
    class SS:
        p: str
        q: int

    ss = SS("hello", 7)
    print(f"  object.__basicsize__={object.__basicsize__}  SS.__basicsize__={SS.__basicsize__}")
    for i, name in enumerate(("p", "q")):
        off = object.__basicsize__ + 8 * i
        ptr = ctypes.c_void_p.from_address(id(ss) + off).value
        val = ctypes.cast(ptr, ctypes.py_object).value
        print(f"    offset {off:3d} -> {val!r:10} matches getattr: {val == getattr(ss, name)}")

    unset = object.__new__(SS)  # bypass __init__; slots never assigned
    raw = ctypes.c_void_p.from_address(id(unset) + object.__basicsize__).value
    print(f"  unset slot raw read     : {raw}  (NULL)")
    try:
        unset.p
        print("  UNEXPECTED: getattr did not raise")
    except AttributeError as e:
        print(f"  getattr on unset slot   : AttributeError({e})")
    print("  => a NULL read must reproduce AttributeError, not emit JSON null")

print(f"\n{RULE}\ndone\n{RULE}")
