// SPDX-License-Identifier: MPL-2.0
// Copyright ijl (2026)

//! ADR-0001 (Quiet Probe) + ADR-0002 (Muster) + ADR-0003 (Datum).
//!
//! A per-type cache of the dataclass fast/fallback routing decision and (for
//! the fallback case) its field roster, keyed on the type's
//! `tp_version_tag` so it is invalidated for free whenever the class (or any
//! of its bases) is mutated: `PyType_Modified()` zeroes `tp_version_tag`,
//! and zero is treated as "unversioned/invalidated" and never matches a
//! cache entry.
//!
//! Folding the routing decision (does this type have an instance `__dict__`
//! anywhere in its MRO with no `__slots__` anywhere either) into the same
//! version-tag-keyed cache as the roster avoids recomputing it -- an MRO
//! walk with a dict lookup per level -- on every single `dumps()` call, for
//! every dataclass, slotted or not. There used to be two cache-shaped
//! lookups per object (the routing check, then the roster lookup); now
//! there is one.
//!
//! Each field additionally carries a [`ReadStrategy`], resolved once per
//! roster build by a single `_PyType_Lookup` per field (ADR-0003). This
//! replaces the per-call `__dataclass_fields__` walk, `_field_type` lookup
//! and generic `PyObject_GetAttr` with a cached plan: a direct slot read for
//! `__slots__`-declared fields, a direct instance-dict read for fields with
//! no class-level binding anywhere in the MRO, and `PyObject_GetAttr` only
//! for the remainder (properties, plain class attributes, custom
//! descriptors).

use crate::ffi::{PyMemberDescrObject, PyObject, PyTypeObject};
use crate::typeref::{DATACLASS_FIELDS_STR, FIELD_TYPE, FIELD_TYPE_STR, SLOTS_STR};
use crate::util::{isize_to_usize, usize_to_isize};

use core::ptr::null_mut;

pub(crate) enum ReadStrategy {
    /// `*(PyObject **)((char *)obj + offset)`. Only ever chosen for a
    /// `member_descriptor` of type code `Py_T_OBJECT_EX`, i.e. a plain
    /// `__slots__`-declared attribute -- always a data descriptor, so this
    /// unconditionally wins over the instance dict.
    SlotOffset(usize),
    /// No class-level binding for this name anywhere in the MRO
    /// (`_PyType_Lookup` returned NULL at roster-build time), so the value
    /// can only ever come from the instance dict.
    InstanceDict,
    /// A property, plain class attribute, or non-member descriptor. Losing
    /// to the instance dict is possible and per-instance, so this preserves
    /// today's semantics via the full attribute protocol.
    Getattr,
}

pub(crate) struct FieldEntry {
    /// Borrowed: the interned attribute name from `__dataclass_fields__`.
    /// Valid as long as the owning (still-live, version-matched) type is,
    /// since it is held alive by that type's own class dict.
    pub name: *mut PyObject,
    /// The complete JSON key token, quotes included, pre-escaped once at
    /// roster-build time (ADR-0002). Safe to precompute unescaped: a Python
    /// identifier can never contain `"`, `\`, or a control character, so no
    /// field name ever requires JSON escaping. Written to the output buffer
    /// verbatim, skipping both the per-call attribute-name decode and the
    /// escape scan every other string key pays.
    pub key: Box<[u8]>,
    pub read: ReadStrategy,
}

/// The cached fast/fallback routing decision for a concrete type.
pub(crate) enum Route {
    /// No `__slots__` anywhere in the MRO and an instance `__dict__`
    /// exists: serialize directly off that dict (`DataclassFastSerializer`).
    Fast,
    /// Missing an instance `__dict__`, or `__slots__` declared somewhere in
    /// the MRO (ADR-0001/0003): serialize field-by-field from the roster.
    Fallback(Box<[FieldEntry]>),
}

struct CacheEntry {
    ty: *mut PyTypeObject,
    version: u32,
    route: Route,
}

// SAFETY: entries are only ever read/written while holding the GIL, or (on
// free-threaded builds) the CACHE mutex below; the raw pointers are never
// dereferenced without first revalidating the type + version tag.
unsafe impl Send for CacheEntry {}

const CACHE_LEN: usize = 1024;
const CACHE_MASK: usize = CACHE_LEN - 1;

#[inline(always)]
fn cache_index(ty: *mut PyTypeObject) -> usize {
    // type objects are heap-allocated and pointer-aligned; shift off the low
    // bits so consecutive allocations do not all collide in one slot.
    ((ty as usize) >> 6) & CACHE_MASK
}

#[inline(always)]
fn fresh(slot: &Option<CacheEntry>, ty: *mut PyTypeObject, version: u32) -> bool {
    match slot {
        Some(entry) => version != 0 && entry.version == version && core::ptr::eq(entry.ty, ty),
        None => false,
    }
}

#[cfg(not(Py_GIL_DISABLED))]
static mut CACHE: [Option<CacheEntry>; CACHE_LEN] = [const { None }; CACHE_LEN];

#[cfg(Py_GIL_DISABLED)]
static CACHE: std::sync::Mutex<[Option<CacheEntry>; CACHE_LEN]> =
    std::sync::Mutex::new([const { None }; CACHE_LEN]);

/// Look up (building and installing if necessary) the routing decision for
/// `ty`, and hand it to `f`. `ty` must be a valid, live `PyTypeObject` for
/// the duration of this call (true of any concrete type of an object
/// currently being serialized).
#[cfg(not(Py_GIL_DISABLED))]
pub(crate) fn with_route<R>(ty: *mut PyTypeObject, f: impl FnOnce(&Route) -> R) -> R {
    unsafe {
        let version = (*ty).tp_version_tag;
        let idx = cache_index(ty);
        let slot = &raw mut CACHE[idx];
        if !fresh(&*slot, ty, version) {
            cold_path!();
            *slot = Some(build_route(ty));
        }
        f(&(*slot).as_ref().unwrap_unchecked().route)
    }
}

#[cfg(Py_GIL_DISABLED)]
pub(crate) fn with_route<R>(ty: *mut PyTypeObject, f: impl FnOnce(&Route) -> R) -> R {
    let version = unsafe { (*ty).tp_version_tag };
    let mut cache = CACHE.lock().unwrap();
    let idx = cache_index(ty);
    if !fresh(&cache[idx], ty, version) {
        cold_path!();
        cache[idx] = Some(unsafe { build_route(ty) });
    }
    f(&cache[idx].as_ref().unwrap().route)
}

// ADR-0001 (Quiet Probe): whether instances of `ob_type` carry a `__dict__`,
// read from the type's own layout rather than probed via attribute lookup.
// `Py_TPFLAGS_MANAGED_DICT` (3.11+) covers types whose dict is lazily
// materialized out-of-line, where `tp_dictoffset` alone is 0.
#[cfg(Py_3_11)]
#[inline(always)]
unsafe fn has_instance_dict(ob_type: *mut PyTypeObject) -> bool {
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
unsafe fn has_instance_dict(ob_type: *mut PyTypeObject) -> bool {
    unsafe { (*ob_type).tp_dictoffset != 0 }
}

// ADR-0003 (Datum): whether *any* type in `ob_type`'s MRO declares its own
// `__slots__`, not just `ob_type` itself. A single-level check (the type's
// own dict only) misses a non-slotted subclass of a slotted dataclass base
// -- such an instance still has an ordinary `__dict__` (inherited from the
// non-slotted leaf), so the single-level check would route it to the dict
// fast path, which silently drops every field the base declared as a slot.
// Routing it to the roster-backed fallback instead is what makes that fixed:
// `_PyType_Lookup` (in `classify`) walks the same MRO to resolve each field
// correctly regardless of which class in the hierarchy owns it.
unsafe fn mro_has_slots(ob_type: *mut PyTypeObject) -> bool {
    unsafe {
        let mro = (*ob_type).tp_mro;
        let len = isize_to_usize(ffi!(Py_SIZE(mro)));
        for i in 0..len {
            let base =
                crate::ffi::PyTuple_GET_ITEM(mro, usize_to_isize(i)).cast::<PyTypeObject>();
            if pydict_contains!(base, SLOTS_STR) {
                return true;
            }
        }
        false
    }
}

unsafe fn build_route(ty: *mut PyTypeObject) -> CacheEntry {
    unsafe {
        let version = (*ty).tp_version_tag;
        let route = if !has_instance_dict(ty) || mro_has_slots(ty) {
            Route::Fallback(collect_fields(ty))
        } else {
            Route::Fast
        };
        CacheEntry { ty, version, route }
    }
}

/// Classify how a dataclass field's value should be read, per ADR-0003.
/// Only a `member_descriptor` backed by an object slot (`Py_T_OBJECT_EX`,
/// what `__slots__` always generates) is eligible for `SlotOffset`; every
/// other outcome -- including a member descriptor of some other C-level
/// type code, which never happens for `__slots__` but could in principle
/// for a hand-written extension base -- keeps the safe, generic path.
unsafe fn classify(ty: *mut PyTypeObject, name: *mut PyObject) -> ReadStrategy {
    unsafe {
        let descr = crate::ffi::_PyType_Lookup(ty, name);
        if descr.is_null() {
            return ReadStrategy::InstanceDict;
        }
        if !core::ptr::eq(
            crate::ffi::PyObject_Type(descr),
            &raw mut crate::ffi::PyMemberDescr_Type,
        ) {
            return ReadStrategy::Getattr;
        }
        let member = (*descr.cast::<PyMemberDescrObject>())
            .d_member
            .cast::<crate::ffi::PyMemberDef>();
        if (*member).type_code == crate::ffi::Py_T_OBJECT_EX {
            ReadStrategy::SlotOffset(isize_to_usize((*member).offset))
        } else {
            ReadStrategy::Getattr
        }
    }
}

/// Read `__dataclass_fields__` once and build the cached field list: keep
/// entries whose `_field_type` is `_FIELD` (drops `ClassVar`/`InitVar`),
/// drop leading-underscore names, and classify the rest. This is exactly
/// today's per-call fallback work, performed once per (type, version).
unsafe fn collect_fields(ty: *mut PyTypeObject) -> Box<[FieldEntry]> {
    unsafe {
        let fields_dict = ffi!(PyObject_GetAttr(ty.cast::<PyObject>(), DATACLASS_FIELDS_STR));
        debug_assert!(!fields_dict.is_null());
        ffi!(Py_DECREF(fields_dict));
        let len = isize_to_usize(ffi!(Py_SIZE(fields_dict)));

        let mut entries: Vec<FieldEntry> = Vec::with_capacity(len);

        let mut pos = 0;
        let mut next_key: *mut PyObject = null_mut();
        let mut next_value: *mut PyObject = null_mut();
        crate::ffi::PyDict_Next(fields_dict, &raw mut pos, &raw mut next_key, &raw mut next_value);

        for _ in 0..len {
            let attr = next_key;
            let field = next_value;
            crate::ffi::PyDict_Next(
                fields_dict,
                &raw mut pos,
                &raw mut next_key,
                &raw mut next_value,
            );

            let field_type = ffi!(PyObject_GetAttr(field, FIELD_TYPE_STR));
            debug_assert!(!field_type.is_null());
            ffi!(Py_DECREF(field_type));
            if !core::ptr::eq(field_type.cast::<PyTypeObject>(), FIELD_TYPE) {
                continue;
            }

            let Some(key_as_str) = crate::ffi::PyStrRef::from_ptr_unchecked(attr).as_str() else {
                // Not reachable for a genuine dataclass field (identifiers
                // are always valid, surrogate-free unicode text); skip
                // rather than fail a roster build that cannot report errors.
                continue;
            };
            if key_as_str.as_bytes()[0] == b'_' {
                continue;
            }

            let mut key = Vec::with_capacity(key_as_str.len() + 2);
            key.push(b'"');
            key.extend_from_slice(key_as_str.as_bytes());
            key.push(b'"');

            entries.push(FieldEntry {
                name: attr,
                key: key.into_boxed_slice(),
                read: classify(ty, attr),
            });
        }

        entries.into_boxed_slice()
    }
}
