// SPDX-License-Identifier: MPL-2.0
// Copyright ijl (2018-2026)

use crate::ffi::PyStrRef;
use crate::serialize::error::SerializeError;
use crate::serialize::per_type::dict::ZeroDictSerializer;
use crate::serialize::per_type::typecache::{self, ReadStrategy, Route};
use crate::serialize::serializer::PyObjectSerializer;
use crate::serialize::state::SerializerState;
use crate::typeref::{DICT_STR, STR_TYPE};
use crate::util::isize_to_usize;

use serde::ser::{Serialize, SerializeMap, Serializer};

use core::ptr::NonNull;

/// A pre-escaped, already-quoted JSON key token (ADR-0002's `FieldEntry::key`),
/// written to the output buffer verbatim.
#[repr(transparent)]
struct RawKey<'a>(&'a [u8]);

impl Serialize for RawKey<'_> {
    #[inline]
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_bytes(self.0)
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

/// Serializes a dataclass instance field-by-field from a cached roster
/// (ADR-0002/0003), used for the fallback route: no instance `__dict__`, or
/// `__slots__` declared somewhere in the MRO.
fn serialize_from_roster<S>(
    ptr: *mut crate::ffi::PyObject,
    fields: &[typecache::FieldEntry],
    state: SerializerState,
    default: Option<NonNull<crate::ffi::PyObject>>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    if fields.is_empty() {
        cold_path!();
        return ZeroDictSerializer::new().serialize(serializer);
    }
    let mut map = serializer.serialize_map(None).unwrap();
    let mut instance_dict: *mut crate::ffi::PyObject = core::ptr::null_mut();

    for entry in fields.iter() {
        let value = match unsafe { fetch_field(ptr, entry, &mut instance_dict) } {
            Some(value) => value,
            None => {
                cold_path!();
                if !instance_dict.is_null() {
                    ffi!(Py_DECREF(instance_dict));
                }
                err!(SerializeError::DataclassFieldUnset)
            }
        };
        let pyvalue = PyObjectSerializer::new(value, state, default);

        // ADR-0002: `entry.key` is the complete, pre-escaped JSON key token
        // (quotes included), computed once at roster-build time -- no
        // per-call attribute-name decode or escape scan.
        map.serialize_key(&RawKey(&entry.key)).unwrap();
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
        // ADR-0001/0002: the fast/fallback routing decision (previously
        // recomputed via tp_dictoffset/tp_flags + an MRO walk on every call)
        // is now cached alongside the roster, keyed on tp_version_tag, so
        // it costs a single cache lookup instead of two per-call
        // recomputations for every dataclass, slotted or not.
        let ob_type = unsafe { crate::ffi::PyObject_Type(self.previous.ptr) };
        typecache::with_route(ob_type, |route| match route {
            Route::Fast => {
                let dict = ffi!(PyObject_GetAttr(self.previous.ptr, DICT_STR));
                let ret = DataclassFastSerializer::new(
                    dict,
                    self.previous.state,
                    self.previous.default,
                )
                .serialize(serializer);
                ffi!(Py_DECREF(dict));
                ret
            }
            Route::Fallback(fields) => serialize_from_roster(
                self.previous.ptr,
                fields,
                self.previous.state.copy_for_recursive_call(),
                self.previous.default,
                serializer,
            ),
        })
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
