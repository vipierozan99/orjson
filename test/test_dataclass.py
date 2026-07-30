# SPDX-License-Identifier: MPL-2.0
# Copyright ijl (2019-2026)

import abc
import dataclasses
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


@dataclass
class DictBase:
    pass  # no __slots__ -> instances (and subclass instances) get __dict__


@dataclass(slots=True)
class SlottedChildOfDictBase(DictBase):
    x: int


@dataclass
class ExplicitSlotsAndDict:
    # '__dict__' included in __slots__: 'a' is slot-backed, but the class
    # still gets an instance __dict__ for anything else -- no inheritance
    # involved, unlike the other mixed-shape fixtures.
    __slots__ = ("__dict__", "a")
    a: int
    b: int


@dataclass(slots=True)
class Level1Slotted:
    a: int


@dataclass
class Level2Dict(Level1Slotted):
    b: int


@dataclass(slots=True)
class Level3Slotted(Level2Dict):
    c: int


class TestDataclassMixedSlotsAndDict:
    """
    Every combination of __slots__ and instance __dict__ that dataclasses
    can actually produce: slotted base already covered elsewhere
    (SlottedBase/DictSubclass), these cover the remaining shapes.
    """

    def test_dataclass_dict_base_slotted_subclass(self):
        """
        Mirror of the slotted-base/non-slotted-subclass fixture: a
        non-slotted base still gives the subclass an instance __dict__
        even though the subclass itself declares __slots__ for its own
        field. The subclass's own field must still be slot-backed and
        read correctly alongside the inherited dict.
        """
        obj = SlottedChildOfDictBase(x=5)
        assert asdict(obj) == {"x": 5}
        assert orjson.dumps(obj) == b'{"x":5}'
        assert "__dict__" in dir(obj)  # inherited from DictBase

    def test_dataclass_explicit_dict_slot_same_class(self):
        """
        A single class (no inheritance) with '__dict__' explicitly listed
        in __slots__: one field is slot-backed (SlotOffset), the other has
        no class-level binding at all and is instance-dict-backed
        (InstanceDict), both resolved on the same, non-subclassed type.
        """
        obj = ExplicitSlotsAndDict(a=1, b=2)
        assert asdict(obj) == {"a": 1, "b": 2}
        assert orjson.dumps(obj) == b'{"a":1,"b":2}'
        assert obj.__dict__ == {"b": 2}

    def test_dataclass_three_level_alternating_slots_and_dict(self):
        """
        Slotted -> non-slotted -> slotted, three levels deep: exercises
        field resolution (_PyType_Lookup) across more than a two-level MRO,
        with the middle, dict-owning level's field read via InstanceDict
        and the two slotted levels' fields read via SlotOffset.
        """
        obj = Level3Slotted(a=1, b=2, c=3)
        assert asdict(obj) == {"a": 1, "b": 2, "c": 3}
        assert orjson.dumps(obj) == orjson.dumps(asdict(obj))
        assert orjson.dumps(obj) == b'{"a":1,"b":2,"c":3}'


@dataclass
class SometimesSetInPostInit:
    a: int
    b: str = field(default="class_default", init=False)

    def __post_init__(self):
        if self.a > 0:
            self.b = "instance_value"


class TestDataclassGetattrStrategy:
    """
    The Getattr read strategy (a field with a class-level binding that is
    not a member_descriptor) must dynamically prefer the instance's own
    value over the class default when both exist, and fall back to the
    class default when the instance never got one -- this is precisely why
    it cannot be resolved once at roster-build time.
    """

    def test_dataclass_getattr_instance_value_present(self):
        obj = SometimesSetInPostInit(1)
        assert obj.__dict__ == {"a": 1, "b": "instance_value"}
        assert orjson.dumps(obj) == b'{"a":1,"b":"instance_value"}'

    def test_dataclass_getattr_falls_back_to_class_default(self):
        obj = SometimesSetInPostInit(-1)
        assert obj.__dict__ == {"a": -1}
        assert orjson.dumps(obj) == b'{"a":-1,"b":"class_default"}'


@dataclass(slots=True)
class SlottedRecursive:
    name: str
    sub: Optional["SlottedRecursive"]


class TestDataclassSlottedRecursion:
    """
    Recursion-limit and circular-reference detection are implemented once,
    shared by every dataclass regardless of read strategy -- but slotted
    dataclasses read fields through raw pointer offsets, not attribute
    lookups, so a dedicated regression guards against a future change that
    reintroduces a separate fast path skipping this check for them.
    """

    def test_dataclass_slotted_recursive(self):
        obj = SlottedRecursive("a", SlottedRecursive("b", None))
        assert orjson.dumps(obj) == b'{"name":"a","sub":{"name":"b","sub":null}}'

    def test_dataclass_slotted_circular(self):
        obj1 = SlottedRecursive("a", None)
        obj2 = SlottedRecursive("b", obj1)
        obj1.sub = obj2
        with pytest.raises(orjson.JSONEncodeError):
            orjson.dumps(obj1)


class TestDataclassFieldNameSoundness:
    """
    FieldEntry::key precomputes the JSON key bytes unescaped, on the
    invariant that a Python identifier can never contain '"', '\\', or a
    control character. This locks that invariant in: dataclasses generates
    __init__ (and friends) by exec()-ing literal source text with the field
    name spliced in as a bare identifier, so a non-identifier name fails at
    class-creation time with a SyntaxError, not something reachable via a
    working dataclass instance -- confirmed here for both make_dataclass's
    explicit check and a raw __annotations__ forgery that bypasses it.
    """

    def test_make_dataclass_rejects_non_identifier_field_name(self):
        with pytest.raises(TypeError):
            dataclasses.make_dataclass(
                "X",
                [('bad"name', int)],
            )

    def test_forged_annotations_with_non_identifier_name_fails_at_creation(self):
        class Z:
            pass

        Z.__annotations__ = {'bad"name': int}
        with pytest.raises(SyntaxError):
            dataclasses.dataclass(Z)
