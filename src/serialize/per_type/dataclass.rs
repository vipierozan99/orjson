// SPDX-License-Identifier: MPL-2.0
// Copyright ijl (2018-2026)

use crate::serialize::error::SerializeError;
use crate::serialize::per_type::dict::ZeroDictSerializer;
use crate::serialize::per_type::typecache::{self, ReadStrategy};
use crate::serialize::serializer::PyObjectSerializer;
use crate::serialize::state::SerializerState;
use crate::typeref::DICT_STR;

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

/// Serializes a dataclass instance field-by-field from the cached roster
/// (ADR-0002/0003). Used for every dataclass, slotted or not: converging
/// the two paths (rather than keeping a separate `__dict__`-iterating fast
/// path for non-slotted dataclasses) is what fixes #605 and #83 for them
/// too, since the field set now always comes from `__dataclass_fields__`
/// rather than from whatever happens to be in the instance's `__dict__`.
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
        let ob_type = unsafe { crate::ffi::PyObject_Type(self.previous.ptr) };
        let state = self.previous.state.copy_for_recursive_call();
        // Non-free-threaded builds skip the callback indirection entirely:
        // the cache is a plain static array under the GIL, so there is
        // nothing a closure needs to keep alive on the caller's behalf.
        #[cfg(not(Py_GIL_DISABLED))]
        {
            let fields = typecache::fields_for(ob_type);
            serialize_from_roster(
                self.previous.ptr,
                fields,
                state,
                self.previous.default,
                serializer,
            )
        }
        #[cfg(Py_GIL_DISABLED)]
        {
            typecache::with_fields(ob_type, |fields| {
                serialize_from_roster(
                    self.previous.ptr,
                    fields,
                    state,
                    self.previous.default,
                    serializer,
                )
            })
        }
    }
}
