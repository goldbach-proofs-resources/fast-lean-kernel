//! Experimental C ABI bindings for embedding `fast-lean-kernel`.
//!
//! All kernel verification logic remains 100% safe Rust in `flk-ir`, `flk-kernel`,
//! `flk-builtins-audit`, and `flk-frontend`; `unsafe` in this crate is strictly confined
//! to validating C pointer/length pairs at the FFI boundary.
//!
//! **Panic policy**: `extern "C"` entrypoints abort the host process on unwind (and workspace
//! release builds additionally configure `panic = "abort"` with no `catch_unwind` across FFI).

#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

use core::ffi::c_char;
use core::mem::MaybeUninit;

use flk_builtins_audit::verify_builtins as audit_builtins;
use flk_frontend::parse::kproof::load_kproof_bytes;
use flk_frontend::parse::ndjson::check_ndjson_bytes_with_config;
use flk_frontend::snapshot::decode_snapshot_bytes;
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::KernelOutcome;
use flk_kernel::decl::{topo_sort_olean_arena, CheckConfig};
use flk_kernel::{check_arena_v2_consuming, CheckPolicy};

pub const FLK_STATUS_ACCEPTED: i32 = 0;
pub const FLK_STATUS_REJECTED: i32 = 1;
pub const FLK_STATUS_DECLINED: i32 = 2;
pub const FLK_STATUS_INVALID_ARG: i32 = -1;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

fn write_err(err_buf: Option<&mut [MaybeUninit<u8>]>, msg: &str) {
    let Some(buf) = err_buf else {
        return;
    };
    if buf.is_empty() {
        return;
    }
    let max_copy = buf.len() - 1;
    let mut n = msg.len().min(max_copy);
    while n > 0 && !msg.is_char_boundary(n) {
        n -= 1;
    }
    let src = &msg.as_bytes()[..n];
    for (dst, &byte) in buf[..n].iter_mut().zip(src.iter()) {
        dst.write(byte);
    }
    buf[n].write(0);
}

fn map_outcome(outcome: KernelOutcome, err_buf: Option<&mut [MaybeUninit<u8>]>) -> i32 {
    match outcome {
        KernelOutcome::Accepted => {
            write_err(err_buf, "");
            FLK_STATUS_ACCEPTED
        }
        KernelOutcome::Rejected(err) => {
            write_err(err_buf, &format!("{}: {}", err.code, err.detail));
            FLK_STATUS_REJECTED
        }
        KernelOutcome::Declined(reason) => {
            write_err(err_buf, &reason);
            FLK_STATUS_DECLINED
        }
    }
}

fn resolve_snapshot_threads(threads: u32) -> usize {
    if threads == 0 {
        std::thread::available_parallelism().map_or(1, usize::from)
    } else {
        threads as usize
    }
}

/// Return a NUL-terminated static UTF-8 version string (`CARGO_PKG_VERSION`).
#[no_mangle]
pub extern "C" fn flk_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Verify a `lean4export` v3.1.0 NDJSON buffer in memory.
///
/// Any panic across the `extern "C"` ABI boundary aborts the host process (Rust 1.81+ `extern "C"`
/// ABI semantics, in addition to release `panic = "abort"`).
///
/// # Safety
/// - `err_buf` / `err_buf_len` is checked first: when `err_buf` is non-null and
///   `err_buf_len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` without
///   touching `err_buf`. Otherwise, when `err_buf` is non-null and `err_buf_len > 0`, `err_buf`
///   must point to `err_buf_len` writable (possibly uninitialized) bytes within a single
///   allocated object, valid and not concurrently read or written by other threads for the
///   duration of the call, and must not overlap `data`.
/// - When `len == 0`, `data` may be null. When `len > 0`: if `data` is null or
///   `len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` (and writes a
///   diagnostic into `err_buf` when valid); otherwise `data` must point to `len` initialized,
///   readable bytes within a single allocated object, valid and not concurrently mutated for the
///   duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flk_verify_ndjson(
    data: *const u8,
    len: usize,
    strict_arena: bool,
    threads: u32,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    let err_slice = if err_buf.is_null() || err_buf_len == 0 {
        None
    } else if err_buf_len > isize::MAX as usize {
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_buf_len` writable (possibly
        // uninitialized) bytes and does not alias `data`.
        Some(unsafe {
            std::slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len)
        })
    };
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        write_err(
            err_slice,
            "INVALID_ARG: null data pointer with non-zero length",
        );
        return FLK_STATUS_INVALID_ARG;
    } else if len > isize::MAX as usize {
        write_err(err_slice, "INVALID_ARG: data length exceeds isize::MAX");
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let config = CheckConfig {
        num_threads: threads as usize,
        policy: if strict_arena {
            CheckPolicy::StrictArena
        } else {
            CheckPolicy::OleanLibrary
        },
        ..CheckConfig::default()
    };
    let (outcome, _) = check_ndjson_bytes_with_config(bytes, config);
    map_outcome(outcome, err_slice)
}

/// Verify a standalone `KPRF\x01` binary proof bundle in memory.
///
/// Any panic across the `extern "C"` ABI boundary aborts the host process (Rust 1.81+ `extern "C"`
/// ABI semantics, in addition to release `panic = "abort"`).
///
/// # Safety
/// - `err_buf` / `err_buf_len` is checked first: when `err_buf` is non-null and
///   `err_buf_len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` without
///   touching `err_buf`. Otherwise, when `err_buf` is non-null and `err_buf_len > 0`, `err_buf`
///   must point to `err_buf_len` writable (possibly uninitialized) bytes within a single
///   allocated object, valid and not concurrently read or written by other threads for the
///   duration of the call, and must not overlap `data`.
/// - When `len == 0`, `data` may be null. When `len > 0`: if `data` is null or
///   `len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` (and writes a
///   diagnostic into `err_buf` when valid); otherwise `data` must point to `len` initialized,
///   readable bytes within a single allocated object, valid and not concurrently mutated for the
///   duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flk_verify_kproof(
    data: *const u8,
    len: usize,
    verify_builtins: bool,
    threads: u32,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    let err_slice = if err_buf.is_null() || err_buf_len == 0 {
        None
    } else if err_buf_len > isize::MAX as usize {
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_buf_len` writable (possibly
        // uninitialized) bytes and does not alias `data`.
        Some(unsafe {
            std::slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len)
        })
    };
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        write_err(
            err_slice,
            "INVALID_ARG: null data pointer with non-zero length",
        );
        return FLK_STATUS_INVALID_ARG;
    } else if len > isize::MAX as usize {
        write_err(err_slice, "INVALID_ARG: data length exceeds isize::MAX");
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let mut arena = GlobalArena::new_uninterned();
    if let Err(err) = load_kproof_bytes(bytes, &mut arena) {
        return map_outcome(KernelOutcome::Rejected(err), err_slice);
    }
    if let Err(err) = topo_sort_olean_arena(&mut arena) {
        return map_outcome(KernelOutcome::Rejected(err), err_slice);
    }
    if verify_builtins {
        if let Err(err) = audit_builtins(&arena) {
            return map_outcome(KernelOutcome::Rejected(err), err_slice);
        }
    }
    let config = CheckConfig {
        num_threads: threads as usize,
        policy: CheckPolicy::StrictArena,
        ..CheckConfig::default()
    };
    let (outcome, _) = check_arena_v2_consuming(&mut arena, config);
    map_outcome(outcome, err_slice)
}

/// Verify keyless SHA-256 integrity and structural arena bounds of an in-memory
/// `FLKSNAP\x01` snapshot payload (does NOT re-typecheck declarations).
///
/// Any panic across the `extern "C"` ABI boundary aborts the host process (Rust 1.81+ `extern "C"`
/// ABI semantics, in addition to release `panic = "abort"`).
///
/// # Safety
/// - `err_buf` / `err_buf_len` is checked first: when `err_buf` is non-null and
///   `err_buf_len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` without
///   touching `err_buf`. Otherwise, when `err_buf` is non-null and `err_buf_len > 0`, `err_buf`
///   must point to `err_buf_len` writable (possibly uninitialized) bytes within a single
///   allocated object, valid and not concurrently read or written by other threads for the
///   duration of the call, and must not overlap `data`.
/// - When `len == 0`, `data` may be null. When `len > 0`: if `data` is null or
///   `len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` (and writes a
///   diagnostic into `err_buf` when valid); otherwise `data` must point to `len` initialized,
///   readable bytes within a single allocated object, valid and not concurrently mutated for the
///   duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flk_verify_snapshot(
    data: *const u8,
    len: usize,
    threads: u32,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    let err_slice = if err_buf.is_null() || err_buf_len == 0 {
        None
    } else if err_buf_len > isize::MAX as usize {
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_buf_len` writable (possibly
        // uninitialized) bytes and does not alias `data`.
        Some(unsafe {
            std::slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len)
        })
    };
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        write_err(
            err_slice,
            "INVALID_ARG: null data pointer with non-zero length",
        );
        return FLK_STATUS_INVALID_ARG;
    } else if len > isize::MAX as usize {
        write_err(err_slice, "INVALID_ARG: data length exceeds isize::MAX");
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    match decode_snapshot_bytes(bytes, resolve_snapshot_threads(threads)) {
        Ok(_) => {
            write_err(err_slice, "");
            FLK_STATUS_ACCEPTED
        }
        Err(err) => map_outcome(KernelOutcome::Rejected(err), err_slice),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn ffi_version_and_ndjson_kproof_snapshot_contracts() {
        // SAFETY: `flk_version` returns a static NUL-terminated UTF-8 string.
        let ver = unsafe { CStr::from_ptr(flk_version()) }
            .to_str()
            .expect("valid UTF-8 version");
        assert!(!ver.is_empty());

        // Pass genuinely uninitialized stack memory as `err_buf` without reborrowing
        // `uninit_buf` after creating `err_ptr` (avoids Stacked/Tree Borrows aliasing UB).
        const ERR_CAP: usize = 256;
        let mut uninit_buf = [MaybeUninit::<u8>::uninit(); ERR_CAP];
        let err_ptr = uninit_buf.as_mut_ptr().cast::<u8>();
        let null_rc = unsafe { flk_verify_ndjson(std::ptr::null(), 10, true, 1, err_ptr, ERR_CAP) };
        assert_eq!(null_rc, FLK_STATUS_INVALID_ARG);
        let err_cstr = unsafe { CStr::from_ptr(err_ptr.cast::<c_char>()) }
            .to_str()
            .expect("valid UTF-8 error");
        assert!(err_cstr.starts_with("INVALID_ARG"));

        let valid = b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n\
                      {\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n\
                      {\"ie\":0,\"sort\":0}\n\
                      {\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n";
        let ok_rc =
            unsafe { flk_verify_ndjson(valid.as_ptr(), valid.len(), true, 1, err_ptr, ERR_CAP) };
        assert_eq!(ok_rc, FLK_STATUS_ACCEPTED);
        assert!(unsafe { CStr::from_ptr(err_ptr.cast::<c_char>()) }
            .to_bytes()
            .is_empty());

        let bad_kp = b"GARBAGE";
        let kp_rc =
            unsafe { flk_verify_kproof(bad_kp.as_ptr(), bad_kp.len(), true, 1, err_ptr, ERR_CAP) };
        assert_eq!(kp_rc, FLK_STATUS_REJECTED);
        assert!(!unsafe { CStr::from_ptr(err_ptr.cast::<c_char>()) }
            .to_bytes()
            .is_empty());

        let snap_rc =
            unsafe { flk_verify_snapshot(bad_kp.as_ptr(), bad_kp.len(), 0, err_ptr, ERR_CAP) };
        assert_eq!(snap_rc, FLK_STATUS_REJECTED);
    }

    #[test]
    fn ffi_null_empty_zero_err_buf_and_isize_overflow_boundaries() {
        let bad_bytes = b"GARBAGE";
        let over_isize = (isize::MAX as usize) + 1;

        // 1. Non-null `err_buf` with `err_buf_len == 0` must remain completely untouched.
        let mut sentinel = [0xA5u8; 8];
        let s_ptr = sentinel.as_mut_ptr();
        assert_eq!(
            unsafe { flk_verify_ndjson(bad_bytes.as_ptr(), bad_bytes.len(), true, 1, s_ptr, 0) },
            FLK_STATUS_REJECTED
        );
        assert_eq!(
            unsafe { flk_verify_kproof(bad_bytes.as_ptr(), bad_bytes.len(), true, 1, s_ptr, 0) },
            FLK_STATUS_REJECTED
        );
        assert_eq!(
            unsafe { flk_verify_snapshot(bad_bytes.as_ptr(), bad_bytes.len(), 1, s_ptr, 0) },
            FLK_STATUS_REJECTED
        );
        assert_eq!(sentinel, [0xA5u8; 8], "err_buf_len == 0 must not write");

        // 2. Null `err_buf` with `err_buf_len == 0` and `err_buf_len > 0` must not dereference.
        for err_len in [0usize, 64] {
            assert_eq!(
                unsafe {
                    flk_verify_ndjson(
                        bad_bytes.as_ptr(),
                        bad_bytes.len(),
                        true,
                        1,
                        std::ptr::null_mut(),
                        err_len,
                    )
                },
                FLK_STATUS_REJECTED
            );
            assert_eq!(
                unsafe {
                    flk_verify_kproof(
                        bad_bytes.as_ptr(),
                        bad_bytes.len(),
                        true,
                        1,
                        std::ptr::null_mut(),
                        err_len,
                    )
                },
                FLK_STATUS_REJECTED
            );
            assert_eq!(
                unsafe {
                    flk_verify_snapshot(
                        bad_bytes.as_ptr(),
                        bad_bytes.len(),
                        1,
                        std::ptr::null_mut(),
                        err_len,
                    )
                },
                FLK_STATUS_REJECTED
            );
        }

        // 3. `data == null` with `len == 0` is treated as empty slice `&[]` and rejected cleanly.
        const ERR_CAP: usize = 128;
        let mut err = [MaybeUninit::<u8>::uninit(); ERR_CAP];
        let err_ptr = err.as_mut_ptr().cast::<u8>();
        let read_non_empty_utf8 = |ptr: *const u8| -> String {
            let s = unsafe { CStr::from_ptr(ptr.cast::<c_char>()) }
                .to_str()
                .expect("diagnostic must be valid UTF-8");
            assert!(!s.is_empty(), "diagnostic must be non-empty");
            s.to_string()
        };
        assert_eq!(
            unsafe { flk_verify_ndjson(std::ptr::null(), 0, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_REJECTED
        );
        let _ = read_non_empty_utf8(err_ptr);
        assert_eq!(
            unsafe { flk_verify_kproof(std::ptr::null(), 0, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_REJECTED
        );
        let _ = read_non_empty_utf8(err_ptr);
        assert_eq!(
            unsafe { flk_verify_snapshot(std::ptr::null(), 0, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_REJECTED
        );
        let _ = read_non_empty_utf8(err_ptr);

        // 3b. `data == null` with `len > 0` returns `FLK_STATUS_INVALID_ARG` across all 3 entrypoints.
        assert_eq!(
            unsafe { flk_verify_ndjson(std::ptr::null(), 10, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).starts_with("INVALID_ARG"));
        assert_eq!(
            unsafe { flk_verify_kproof(std::ptr::null(), 10, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).starts_with("INVALID_ARG"));
        assert_eq!(
            unsafe { flk_verify_snapshot(std::ptr::null(), 10, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).starts_with("INVALID_ARG"));

        // 4. `len > isize::MAX` returns `FLK_STATUS_INVALID_ARG` across all 3 entrypoints.
        assert_eq!(
            unsafe { flk_verify_ndjson(bad_bytes.as_ptr(), over_isize, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).contains("isize::MAX"));
        assert_eq!(
            unsafe { flk_verify_kproof(bad_bytes.as_ptr(), over_isize, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).contains("isize::MAX"));
        assert_eq!(
            unsafe { flk_verify_snapshot(bad_bytes.as_ptr(), over_isize, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).contains("isize::MAX"));

        // 5. `err_buf_len > isize::MAX` returns `FLK_STATUS_INVALID_ARG` and leaves `err_buf` untouched.
        let mut untouched = [0x5Au8; 8];
        let u_ptr = untouched.as_mut_ptr();
        assert_eq!(
            unsafe {
                flk_verify_ndjson(
                    bad_bytes.as_ptr(),
                    bad_bytes.len(),
                    true,
                    1,
                    u_ptr,
                    over_isize,
                )
            },
            FLK_STATUS_INVALID_ARG
        );
        assert_eq!(
            unsafe {
                flk_verify_kproof(
                    bad_bytes.as_ptr(),
                    bad_bytes.len(),
                    true,
                    1,
                    u_ptr,
                    over_isize,
                )
            },
            FLK_STATUS_INVALID_ARG
        );
        assert_eq!(
            unsafe {
                flk_verify_snapshot(bad_bytes.as_ptr(), bad_bytes.len(), 1, u_ptr, over_isize)
            },
            FLK_STATUS_INVALID_ARG
        );
        assert_eq!(
            untouched, [0x5Au8; 8],
            "err_buf_len > isize::MAX must leave err_buf untouched"
        );
    }

    #[test]
    fn write_err_truncates_on_utf8_scalar_boundaries() {
        // 2-byte ('α'), 3-byte ('→'), 3-byte ('ℕ'), 4-byte ('😀'), 1-byte ('!') = 13 UTF-8 bytes
        let msg = "α→ℕ😀!";
        let expected_by_cap: &[(usize, &str)] = &[
            (1, ""),
            (2, ""),
            (3, "α"),
            (4, "α"),
            (5, "α"),
            (6, "α→"),
            (7, "α→"),
            (8, "α→"),
            (9, "α→ℕ"),
            (10, "α→ℕ"),
            (11, "α→ℕ"),
            (12, "α→ℕ"),
            (13, "α→ℕ😀"),
            (14, "α→ℕ😀!"),
            (16, "α→ℕ😀!"),
        ];
        for &(cap, expected) in expected_by_cap {
            let mut raw = vec![MaybeUninit::<u8>::uninit(); cap];
            write_err(Some(&mut raw), msg);
            // SAFETY: `write_err` always writes a valid UTF-8 prefix followed by NUL.
            let cstr = unsafe { CStr::from_ptr(raw.as_ptr().cast::<c_char>()) };
            let text = cstr
                .to_str()
                .expect("truncated diagnostic must be valid UTF-8");
            assert_eq!(text, expected, "cap={cap}");
            assert!(text.len() < cap);
        }
    }

    #[test]
    fn ffi_verify_ndjson_e2e_err_buf_len_one_and_utf8_truncation() {
        // Real ill-typed NDJSON whose declaration name embeds 2-, 3-, and 4-byte UTF-8 scalars
        // ("α→ℕ😀"), producing a kernel diagnostic containing the multi-byte sequence.
        let bad_utf8_ndjson = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"α→ℕ😀\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"def\":{\"name\":1,\"levelParams\":[],\"type\":0,\"value\":0,\"hints\":\"opaque\",\"safety\":\"safe\",\"all\":[1]}}\n"
        )
        .as_bytes();

        // 1. Capture full diagnostic across the `extern "C"` boundary and verify 4-byte UTF-8 is present.
        let mut full_buf = [MaybeUninit::<u8>::uninit(); 512];
        let full_ptr = full_buf.as_mut_ptr().cast::<u8>();
        let rc = unsafe {
            flk_verify_ndjson(
                bad_utf8_ndjson.as_ptr(),
                bad_utf8_ndjson.len(),
                true,
                1,
                full_ptr,
                512,
            )
        };
        assert_eq!(rc, FLK_STATUS_REJECTED);
        let full_msg = unsafe { CStr::from_ptr(full_ptr.cast::<c_char>()) }
            .to_str()
            .expect("full diagnostic must be valid UTF-8")
            .to_string();
        let needle = "α→ℕ😀";
        let needle_start = full_msg
            .find(needle)
            .unwrap_or_else(|| panic!("expected {needle:?} in diagnostic, got {full_msg:?}"));

        // 2. `err_buf_len == 1` across `flk_verify_ndjson` writes ONLY `'\0'` and leaves trailing bytes untouched.
        let mut one_plus_guard = [0xA5u8; 2];
        let one_rc = unsafe {
            flk_verify_ndjson(
                bad_utf8_ndjson.as_ptr(),
                bad_utf8_ndjson.len(),
                true,
                1,
                one_plus_guard.as_mut_ptr(),
                1,
            )
        };
        assert_eq!(one_rc, FLK_STATUS_REJECTED);
        assert_eq!(one_plus_guard[0], 0, "err_buf_len == 1 must write NUL");
        assert_eq!(
            one_plus_guard[1], 0xA5,
            "err_buf_len == 1 must not overwrite past capacity"
        );

        // 3. Sweep `err_buf_len` through every interior byte of "α→ℕ😀" (including the 4-byte '😀').
        let sweep_start = needle_start.saturating_add(1);
        let sweep_end = needle_start + needle.len() + 2;
        for cap in sweep_start..=sweep_end {
            let mut raw = vec![MaybeUninit::<u8>::uninit(); cap];
            let ptr = raw.as_mut_ptr().cast::<u8>();
            let tr_rc = unsafe {
                flk_verify_ndjson(
                    bad_utf8_ndjson.as_ptr(),
                    bad_utf8_ndjson.len(),
                    true,
                    1,
                    ptr,
                    cap,
                )
            };
            assert_eq!(tr_rc, FLK_STATUS_REJECTED);
            let text = unsafe { CStr::from_ptr(ptr.cast::<c_char>()) }
                .to_str()
                .expect("truncated diagnostic across FFI must be valid UTF-8");
            assert!(
                full_msg.starts_with(text),
                "cap={cap}: {text:?} is not a prefix of {full_msg:?}"
            );
            assert!(text.len() < cap, "cap={cap}: missing NUL slack");
            // Ensure maximal valid scalar prefix was preserved (adding next char would not fit).
            if let Some(next_ch) = full_msg[text.len()..].chars().next() {
                assert!(
                    text.len() + next_ch.len_utf8() > cap - 1,
                    "cap={cap}: truncated too early before {next_ch:?}"
                );
            }
        }
    }
}
