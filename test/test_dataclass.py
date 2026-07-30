# SPDX-License-Identifier: MPL-2.0
# Copyright ijl (2019-2026)

import abc
import uuid
from dataclasses import InitVar, asdict, dataclass, field
from enum import Enum
from typing import ClassVar, Optional

import pytest

import orjson


class AnEnum(Enum):
    ONE = 1
    TWO = 2


@dataclass
class EmptyDataclass:
    pass


@dataclass
class EmptyDataclassSlots:
    __slots__ = ()


@dataclass
class Dataclass1:
    name: str
    number: int
    sub: Optional["Dataclass1"]


@dataclass
class Dataclass2:
    name: str | None = field(default="?")


@dataclass
class Dataclass3:
    a: str
    b: int
    c: dict
    d: bool
    e: float
    f: list
    g: tuple


@dataclass
class Dataclass4:
    a: str = field()
    b: int = field(metadata={"unrelated": False})
    c: float = 1.1


@dataclass
class Datasubclass(Dataclass1):
    additional: bool


@dataclass
class Slotsdataclass:
    __slots__ = ("_c", "a", "b", "d")
    a: str
    b: int
    _c: str
    d: InitVar[str]
    cls_var: ClassVar[str] = "cls"


@dataclass
class Defaultdataclass:
    a: uuid.UUID
    b: AnEnum


@dataclass
class UnsortedDataclass:
    c: int
    b: int
    a: int
    d: dict | None


@dataclass
class InitDataclass:
    a: InitVar[str]
    b: InitVar[str]
    cls_var: ClassVar[str] = "cls"
    ab: str = ""

    def __post_init__(self, a: str, b: str):
        self._other = 1
        self.ab = f"{a} {b}"


class AbstractBase(abc.ABC):
    @abc.abstractmethod
    def key(self):
        raise NotImplementedError


@dataclass(frozen=True)
class ConcreteAbc(AbstractBase):
    __slots__ = ("attr",)

    attr: float

    def key(self):
        return "dkjf"


class TestDataclass:
    def test_dataclass(self):
        """
        dumps() dataclass
        """
        obj = Dataclass1("a", 1, None)
        assert orjson.dumps(obj) == b'{"name":"a","number":1,"sub":null}'

    def test_dataclass_recursive(self):
        """
        dumps() dataclass recursive
        """
        obj = Dataclass1("a", 1, Dataclass1("b", 2, None))
        assert (
            orjson.dumps(obj)
            == b'{"name":"a","number":1,"sub":{"name":"b","number":2,"sub":null}}'
        )

    def test_dataclass_circular(self):
        """
        dumps() dataclass circular
        """
        obj1 = Dataclass1("a", 1, None)
        obj2 = Dataclass1("b", 2, obj1)
        obj1.sub = obj2
        with pytest.raises(orjson.JSONEncodeError):
            orjson.dumps(obj1)

    def test_dataclass_empty(self):
        """
        dumps() no attributes
        """
        assert orjson.dumps(EmptyDataclass()) == b"{}"

    def test_dataclass_empty_slots(self):
        """
        dumps() no attributes slots
        """
        assert orjson.dumps(EmptyDataclassSlots()) == b"{}"

    def test_dataclass_default_arg(self):
        """
        dumps() dataclass default arg
        """
        obj = Dataclass2()
        assert orjson.dumps(obj) == b'{"name":"?"}'

    def test_dataclass_types(self):
        """
        dumps() dataclass types
        """
        obj = Dataclass3("a", 1, {"a": "b"}, True, 1.1, [1, 2], (3, 4))
        assert (
            orjson.dumps(obj)
            == b'{"a":"a","b":1,"c":{"a":"b"},"d":true,"e":1.1,"f":[1,2],"g":[3,4]}'
        )

    def test_dataclass_metadata(self):
        """
        dumps() dataclass metadata
        """
        obj = Dataclass4("a", 1, 2.1)
        assert orjson.dumps(obj) == b'{"a":"a","b":1,"c":2.1}'

    def test_dataclass_classvar(self):
        """
        dumps() dataclass class variable
        """
        obj = Dataclass4("a", 1)
        assert orjson.dumps(obj) == b'{"a":"a","b":1,"c":1.1}'

    def test_dataclass_subclass(self):
        """
        dumps() dataclass subclass
        """
        obj = Datasubclass("a", 1, None, False)
        assert (
            orjson.dumps(obj)
            == b'{"name":"a","number":1,"sub":null,"additional":false}'
        )

    def test_dataclass_slots(self):
        """
        dumps() dataclass with __slots__ does not include under attributes, InitVar, or ClassVar
        """
        obj = Slotsdataclass("a", 1, "c", "d")
        assert "__dict__" not in dir(obj)
        assert orjson.dumps(obj) == b'{"a":"a","b":1}'

    def test_dataclass_default(self):
        """
        dumps() dataclass with default
        """

        def default(__obj):
            if isinstance(__obj, uuid.UUID):
                return str(__obj)
            elif isinstance(__obj, Enum):
                return __obj.value

        obj = Defaultdataclass(
            uuid.UUID("808989c0-00d5-48a8-b5c4-c804bf9032f2"),
            AnEnum.ONE,
        )
        assert (
            orjson.dumps(obj, default=default)
            == b'{"a":"808989c0-00d5-48a8-b5c4-c804bf9032f2","b":1}'
        )

    def test_dataclass_sort(self):
        """
        OPT_SORT_KEYS has no effect on dataclasses
        """
        obj = UnsortedDataclass(1, 2, 3, None)
        assert (
            orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)
            == b'{"c":1,"b":2,"a":3,"d":null}'
        )

    def test_dataclass_sort_sub(self):
        """
        dataclass fast path does not prevent OPT_SORT_KEYS from cascading
        """
        obj = UnsortedDataclass(1, 2, 3, {"f": 2, "e": 1})
        assert (
            orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)
            == b'{"c":1,"b":2,"a":3,"d":{"e":1,"f":2}}'
        )

    def test_dataclass_under(self):
        """
        dumps() does not include under attributes, InitVar, or ClassVar
        """
        obj = InitDataclass("zxc", "vbn")
        assert orjson.dumps(obj) == b'{"ab":"zxc vbn"}'

    def test_dataclass_option(self):
        """
        dumps() accepts deprecated OPT_SERIALIZE_DATACLASS
        """
        obj = Dataclass1("a", 1, None)
        assert (
            orjson.dumps(obj, option=orjson.OPT_SERIALIZE_DATACLASS)
            == b'{"name":"a","number":1,"sub":null}'
        )


class TestDataclassPassthrough:
    def test_dataclass_passthrough_raise(self):
        """
        dumps() dataclass passes to default with OPT_PASSTHROUGH_DATACLASS
        """
        obj = Dataclass1("a", 1, None)
        with pytest.raises(orjson.JSONEncodeError):
            orjson.dumps(obj, option=orjson.OPT_PASSTHROUGH_DATACLASS)
        with pytest.raises(orjson.JSONEncodeError):
            orjson.dumps(
                InitDataclass("zxc", "vbn"),
                option=orjson.OPT_PASSTHROUGH_DATACLASS,
            )

    def test_dataclass_passthrough_default(self):
        """
        dumps() dataclass passes to default with OPT_PASSTHROUGH_DATACLASS
        """
        obj = Dataclass1("a", 1, None)
        assert (
            orjson.dumps(obj, option=orjson.OPT_PASSTHROUGH_DATACLASS, default=asdict)
            == b'{"name":"a","number":1,"sub":null}'
        )

        def default(obj):
            if isinstance(obj, Dataclass1):
                return {"name": obj.name, "number": obj.number}
            raise TypeError

        assert (
            orjson.dumps(obj, option=orjson.OPT_PASSTHROUGH_DATACLASS, default=default)
            == b'{"name":"a","number":1}'
        )


class TestAbstractDataclass:
    def test_dataclass_abc(self):
        obj = ConcreteAbc(1.0)
        assert orjson.dumps(obj) == b'{"attr":1.0}'


@dataclass(slots=True)
class SlottedBase:
    a: int


@dataclass
class DictSubclass(SlottedBase):
    b: int


@dataclass(slots=True)
class SlottedSubclass(SlottedBase):
    b: int


@dataclass(slots=True)
class UnsetSlotDataclass:
    p: str
    q: int


class TestDataclassTypecache:
    """
    ADR-0001/0002/0003: quiet probe, cached field roster, per-field read
    strategies (slot offset / instance dict / getattr).
    """

    def test_dataclass_slotted_base_nonslotted_subclass(self):
        """
        A non-slotted dataclass subclassing a slotted dataclass base must
        not silently drop the base's fields (previously dropped because the
        instance's own __dict__, which only has "b", was used as the fast
        path with no awareness of the base's slotted field "a").
        """
        obj = DictSubclass(a=1, b=2)
        assert asdict(obj) == {"a": 1, "b": 2}
        assert orjson.dumps(obj) == b'{"a":1,"b":2}'

    def test_dataclass_slotted_base_slotted_subclass(self):
        """
        Control: both slotted, fields resolved across the MRO via
        _PyType_Lookup with no special-casing.
        """
        obj = SlottedSubclass(a=1, b=2)
        assert asdict(obj) == {"a": 1, "b": 2}
        assert orjson.dumps(obj) == b'{"a":1,"b":2}'

    def test_dataclass_unset_slot_raises(self):
        """
        An unset slot (e.g. via object.__new__, bypassing __init__) must
        raise, chaining the underlying AttributeError, rather than
        serializing as `null`.
        """
        obj = object.__new__(UnsetSlotDataclass)
        with pytest.raises(orjson.JSONEncodeError) as exc_info:
            orjson.dumps(obj)
        assert isinstance(exc_info.value.__cause__, AttributeError)

    def test_dataclass_roster_cache_repeated_calls(self):
        """
        The cached roster must produce identical output across repeated
        calls on the same type (exercises the cache-hit path, not just the
        first cold build).
        """
        obj = Slotsdataclass("a", 1, "c", "d")
        expected = orjson.dumps(obj)
        for _ in range(50):
            assert orjson.dumps(Slotsdataclass("a", 1, "c", "d")) == expected

    def test_dataclass_roster_invalidated_on_mutation(self):
        """
        tp_version_tag is the cache key: mutating the class (here, shadowing
        a slot field with a property) must invalidate the cached roster so
        the next dumps() reflects the new class shape rather than a stale
        SlotOffset read.
        """

        @dataclass(slots=True)
        class Mutable:
            a: int
            b: int

        obj = Mutable(1, 2)
        assert orjson.dumps(obj) == b'{"a":1,"b":2}'  # warm the cache

        Mutable.a = property(lambda self: 999)
        try:
            assert orjson.dumps(obj) == b'{"a":999,"b":2}'
        finally:
            del Mutable.a

    def test_dataclass_mixed_slots_and_dict_field_values(self):
        """
        Same shape as the inheritance-defect fixture, checked with distinct
        per-instance values to confirm both the slot-backed and dict-backed
        fields are read correctly (not just structurally present).
        """
        one = DictSubclass(a=10, b=20)
        two = DictSubclass(a=30, b=40)
        assert orjson.dumps(one) == b'{"a":10,"b":20}'
        assert orjson.dumps(two) == b'{"a":30,"b":40}'


@dataclass
class InitFalseDefault:
    a: int
    b: str = field(default="unset", init=False)


@dataclass
class LeaksExtraAttribute:
    a: int

    def __post_init__(self):
        self.extra = "leaked"


@dataclass
class OutOfOrderInit:
    a: int
    b: int
    c: int

    def __init__(self, a, b, c):
        # assigns out of declared field order
        self.c = c
        self.a = a
        self.b = b


class TestDataclassConvergedRoster:
    """
    Every dataclass (slotted or not) is now serialized from the same
    __dataclass_fields__-driven roster (ADR-0003's deferred convergence),
    rather than non-slotted dataclasses using a separate __dict__-iterating
    fast path. These are the correctness fixes that convergence enables.
    """

    def test_dataclass_init_false_default_not_dropped(self):
        """
        Regression for #605: a field(init=False) whose default lives on the
        class and is never assigned to the instance must still appear,
        matching asdict() -- the old __dict__-driven fast path silently
        omitted it for non-slotted dataclasses.
        """
        obj = InitFalseDefault(1)
        assert asdict(obj) == {"a": 1, "b": "unset"}
        assert orjson.dumps(obj) == b'{"a":1,"b":"unset"}'

    def test_dataclass_non_field_attribute_not_leaked(self):
        """
        Regression for #83: a non-underscore instance attribute that is not
        a declared dataclass field must not appear in the output, even for
        a non-slotted dataclass (the old fast path only filtered by leading
        underscore, not by field membership).
        """
        obj = LeaksExtraAttribute(1)
        assert obj.__dict__ == {"a": 1, "extra": "leaked"}
        assert orjson.dumps(obj) == b'{"a":1}'

    def test_dataclass_key_order_matches_declaration_not_init_order(self):
        """
        Output key order follows dataclasses.fields() declaration order,
        not instance __dict__ insertion order -- matching asdict() even
        when a hand-written __init__ assigns attributes out of order.
        """
        obj = OutOfOrderInit(1, 2, 3)
        assert obj.__dict__ == {"c": 3, "a": 1, "b": 2}
        assert list(asdict(obj).keys()) == ["a", "b", "c"]
        assert orjson.dumps(obj) == b'{"a":1,"b":2,"c":3}'
