// SPDX-License-Identifier: MPL-2.0
// Copyright ijl (2018-2026)

use crate::ffi::PyStrRef;
use crate::serialize::error::SerializeError;
use crate::serialize::per_type::dict::ZeroDictSerializer;
use crate::serialize::per_type::typecache::{self, ReadStrategy};
use crate::serialize::serializer::PyObjectSerializer;
use crate::serialize::state::SerializerState;
use crate::typeref::{DICT_STR, SLOTS_STR, STR_TYPE};
use crate::util::isize_to_usize;

use serde::ser::{Serialize, SerializeMap, Serializer};

use core::ptr::NonNull;

// ADR-0001 (Quiet Probe): whether instances of `ob_type` carry a `__dict__`,
// read from the type's own layout rather than probed via attribute lookup.
// `Py_TPFLAGS_MANAGED_DICT` (3.11+) covers types whose dict is lazily
// materialized out-of-line, where `tp_dictoffset` alone is 0.
#[cfg(Py_3_11)]
#[inline(always)]
unsafe fn has_instance_dict(ob_type: *mut crate::ffi::PyTypeObject) -> bool {
    unsafe {
        (*ob_type).tp_dictoffset != 0
            || is_subclass_by_flag!(
                crate::ffi::PyType_GetFlags(ob_type),
                Py_TPFLAGS_MANAGED_DICT
            )
    }
}

#[cfg(not(Py_3_11))]
#[inline(always)]
unsafe fn has_instance_dict(ob_type: *mut crate::ffi::PyTypeObject) -> bool {
    unsafe { (*ob_type).tp_dictoffset != 0 }
}

// ADR-0003 (Datum): whether *any* type in `ob_type`'s MRO declares its own
// `__slots__`, not just `ob_type` itself. A single-level check (the type's
// own dict only) misses a non-slotted subclass of a slotted dataclass base
// -- such an instance still has an ordinary `__dict__` (inherited from the
// non-slotted leaf), so the single-level check would route it to the dict
// fast path, which silently drops every field the base declared as a slot.
// Routing it to the roster-backed fallback instead is what makes that fixed:
// `_PyType_Lookup` (in `typecache::classify`) walks the same MRO to resolve
// each field correctly regardless of which class in the hierarchy owns it.
unsafe fn mro_has_slots(ob_type: *mut crate::ffi::PyTypeObject) -> bool {
    unsafe {
        let mro = (*ob_type).tp_mro;
        let len = isize_to_usize(ffi!(Py_SIZE(mro)));
        for i in 0..len {
            let base = crate::ffi::PyTuple_GET_ITEM(mro, crate::util::usize_to_isize(i))
                .cast::<crate::ffi::PyTypeObject>();
            if pydict_contains!(base, SLOTS_STR) {
                return true;
            }
        }
        false
    }
}

unsafe fn fetch_field(
    ptr: *mut crate::ffi::PyObject,
    entry: &typecache::FieldEntry,
    instance_dict: &mut *mut crate::ffi::PyObject,
) -> Option<*mut crate::ffi::PyObject> {
    unsafe {
        match entry.read {
            ReadStrategy::SlotOffset(offset) => {
                // `byte_add` keeps the pointer typed as `*mut PyObject` (itself
                // pointer-aligned) until the final cast, so the cast is
                // same-alignment rather than widening from a byte pointer.
                let value = *ptr.byte_add(offset).cast::<*mut crate::ffi::PyObject>();
                if !value.is_null() {
                    return Some(value);
                }
                // ADR-0003: an unset slot must raise, not emit `null`. Reuse
                // `PyObject_GetAttr`'s own `AttributeError` rather than
                // constructing one, since a `member_descriptor` over a NULL
                // slot raises there too.
                cold_path!();
                let via_getattr = ffi!(PyObject_GetAttr(ptr, entry.name));
                if via_getattr.is_null() {
                    None
                } else {
                    ffi!(Py_DECREF(via_getattr));
                    Some(via_getattr)
                }
            }
            ReadStrategy::InstanceDict => {
                if instance_dict.is_null() {
                    *instance_dict = ffi!(PyObject_GetAttr(ptr, DICT_STR));
                    debug_assert!(!instance_dict.is_null());
                }
                let value = crate::ffi::PyDict_GetItemWithError(*instance_dict, entry.name);
                if !value.is_null() {
                    return Some(value);
                }
                cold_path!();
                ffi!(PyErr_Clear());
                let via_getattr = ffi!(PyObject_GetAttr(ptr, entry.name));
                if via_getattr.is_null() {
                    None
                } else {
                    ffi!(Py_DECREF(via_getattr));
                    Some(via_getattr)
                }
            }
            ReadStrategy::Getattr => {
                let value = ffi!(PyObject_GetAttr(ptr, entry.name));
                if value.is_null() {
                    None
                } else {
                    ffi!(Py_DECREF(value));
                    Some(value)
                }
            }
        }
    }
}

#[repr(transparent)]
pub(crate) struct DataclassGenericSerializer<'a> {
    previous: &'a PyObjectSerializer,
}

impl<'a> DataclassGenericSerializer<'a> {
    pub fn new(previous: &'a PyObjectSerializer) -> Self {
        Self { previous: previous }
    }
}

impl Serialize for DataclassGenericSerializer<'_> {
    #[inline(never)]
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if self.previous.state.recursion_limit() {
            err!(SerializeError::RecursionLimit)
        }
        // ADR-0001 (Quiet Probe): decide fast vs. fallback from the type's
        // dict offset/flags instead of probing `__dict__` via
        // `PyObject_GetAttr`, which raises and clears an `AttributeError` on
        // every slotted instance. The `__dict__` lookup below now happens
        // only on the branch that is about to consume it, and cannot fail.
        let ob_type = unsafe { crate::ffi::PyObject_Type(self.previous.ptr) };
        if !unsafe { has_instance_dict(ob_type) } || unsafe { mro_has_slots(ob_type) } {
            DataclassFallbackSerializer::new(
                self.previous.ptr,
                self.previous.state,
                self.previous.default,
            )
            .serialize(serializer)
        } else {
            let dict = ffi!(PyObject_GetAttr(self.previous.ptr, DICT_STR));
            let ret =
                DataclassFastSerializer::new(dict, self.previous.state, self.previous.default)
                    .serialize(serializer);
            ffi!(Py_DECREF(dict));
            ret
        }
    }
}

pub(crate) struct DataclassFastSerializer {
    ptr: *mut crate::ffi::PyObject,
    state: SerializerState,
    default: Option<NonNull<crate::ffi::PyObject>>,
}

impl DataclassFastSerializer {
    pub fn new(
        ptr: *mut crate::ffi::PyObject,
        state: SerializerState,
        default: Option<NonNull<crate::ffi::PyObject>>,
    ) -> Self {
        DataclassFastSerializer {
            ptr: ptr,
            state: state.copy_for_recursive_call(),
            default: default,
        }
    }
}

impl Serialize for DataclassFastSerializer {
    #[inline(never)]
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let len = isize_to_usize(ffi!(Py_SIZE(self.ptr)));
        if len == 0 {
            cold_path!();
            return ZeroDictSerializer::new().serialize(serializer);
        }
        let mut map = serializer.serialize_map(None).unwrap();

        let mut pos = 0;
        let mut next_key: *mut crate::ffi::PyObject = core::ptr::null_mut();
        let mut next_value: *mut crate::ffi::PyObject = core::ptr::null_mut();

        unsafe {
            crate::ffi::PyDict_Next(
                self.ptr,
                &raw mut pos,
                &raw mut next_key,
                &raw mut next_value,
            );
        }

        for _ in 0..len {
            let key = next_key;
            let value = next_value;

            unsafe {
                crate::ffi::PyDict_Next(
                    self.ptr,
                    &raw mut pos,
                    &raw mut next_key,
                    &raw mut next_value,
                );
            }

            let key_as_str = {
                let key_ob_type = unsafe { crate::ffi::PyObject_Type(key) };
                if !is_class_by_type!(key_ob_type, STR_TYPE) {
                    cold_path!();
                    err!(SerializeError::KeyMustBeStr)
                }
                match unsafe { PyStrRef::from_ptr_unchecked(key).as_str() } {
                    Some(uni) => uni,
                    None => err!(SerializeError::InvalidStr),
                }
            };
            if key_as_str.as_bytes()[0] == b'_' {
                cold_path!();
                continue;
            }
            let pyvalue = PyObjectSerializer::new(value, self.state, self.default);
            map.serialize_key(key_as_str).unwrap();
            map.serialize_value(&pyvalue)?;
        }
        map.end()
    }
}

pub(crate) struct DataclassFallbackSerializer {
    ptr: *mut crate::ffi::PyObject,
    state: SerializerState,
    default: Option<NonNull<crate::ffi::PyObject>>,
}

impl DataclassFallbackSerializer {
    pub fn new(
        ptr: *mut crate::ffi::PyObject,
        state: SerializerState,
        default: Option<NonNull<crate::ffi::PyObject>>,
    ) -> Self {
        DataclassFallbackSerializer {
            ptr: ptr,
            state: state.copy_for_recursive_call(),
            default: default,
        }
    }
}

impl Serialize for DataclassFallbackSerializer {
    #[cold]
    #[inline(never)]
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let ob_type = unsafe { crate::ffi::PyObject_Type(self.ptr) };
        typecache::with_roster(ob_type, |roster| {
            if roster.fields.is_empty() {
                cold_path!();
                return ZeroDictSerializer::new().serialize(serializer);
            }
            let mut map = serializer.serialize_map(None).unwrap();
            let mut instance_dict: *mut crate::ffi::PyObject = core::ptr::null_mut();

            for entry in roster.fields.iter() {
                let value = match unsafe { fetch_field(self.ptr, entry, &mut instance_dict) } {
                    Some(value) => value,
                    None => {
                        cold_path!();
                        if !instance_dict.is_null() {
                            ffi!(Py_DECREF(instance_dict));
                        }
                        err!(SerializeError::DataclassFieldUnset)
                    }
                };
                let key_as_str = match unsafe { PyStrRef::from_ptr_unchecked(entry.name).as_str() }
                {
                    Some(uni) => uni,
                    None => {
                        if !instance_dict.is_null() {
                            ffi!(Py_DECREF(instance_dict));
                        }
                        err!(SerializeError::InvalidStr)
                    }
                };
                let pyvalue = PyObjectSerializer::new(value, self.state, self.default);

                map.serialize_key(key_as_str).unwrap();
                if let Err(err) = map.serialize_value(&pyvalue) {
                    if !instance_dict.is_null() {
                        ffi!(Py_DECREF(instance_dict));
                    }
                    return Err(err);
                }
            }
            if !instance_dict.is_null() {
                ffi!(Py_DECREF(instance_dict));
            }
            map.end()
        })
    }
}
