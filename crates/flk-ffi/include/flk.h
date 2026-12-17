#ifndef FLK_FFI_H
#define FLK_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Experimental C ABI bindings for embedding fast-lean-kernel.
 *
 * Common preconditions across all verification entrypoints:
 * - data / len: when len > 0, data must be non-NULL, readable for len bytes,
 *   not concurrently mutated during the call, and len <= PTRDIFF_MAX (isize::MAX).
 * - err_buf / err_buf_len: optional caller output buffer (may be uninitialized,
 *   NULL, or len 0). When non-NULL and err_buf_len > 0, err_buf must be writable
 *   for err_buf_len bytes, err_buf_len <= PTRDIFF_MAX, and must NOT overlap data.
 *   On return, receives a NUL-terminated valid UTF-8 string (truncated on a UTF-8
 *   scalar boundary if needed; empty string on FLK_STATUS_ACCEPTED).
 * - Panic policy: release builds use `panic = "abort"` (no catch_unwind across FFI),
 *   so an internal Rust panic aborts the host process.
 */

/* Return codes shared by all verification entrypoints. */
#define FLK_STATUS_ACCEPTED     0
#define FLK_STATUS_REJECTED     1
#define FLK_STATUS_DECLINED     2
#define FLK_STATUS_INVALID_ARG -1

/* Return a NUL-terminated static UTF-8 version string (do not free). */
const char *flk_version(void);

/*
 * Verify a lean4export v3.1.0 NDJSON buffer in memory.
 * - strict_arena: true for strict Arena semantics, false for OleanLibrary policy.
 * - threads: worker thread count (0 = auto-detect cores, 1 = single-threaded).
 */
int32_t flk_verify_ndjson(
    const uint8_t *data,
    size_t len,
    bool strict_arena,
    uint32_t threads,
    uint8_t *err_buf,
    size_t err_buf_len
);

/*
 * Verify a standalone KPRF\x01 binary proof bundle in memory.
 * - verify_builtins: when true, runs canonical Lean 4 primitive pinning before checking.
 * - threads: worker thread count (0 = auto-detect cores, 1 = single-threaded).
 */
int32_t flk_verify_kproof(
    const uint8_t *data,
    size_t len,
    bool verify_builtins,
    uint32_t threads,
    uint8_t *err_buf,
    size_t err_buf_len
);

/*
 * Verify keyless SHA-256 Merkle/stripe integrity and structural arena bounds of an
 * in-memory FLKSNAP\x01 snapshot buffer (does NOT re-typecheck declarations).
 * - threads: worker thread count (0 = auto-detect cores, 1 = single-threaded).
 */
int32_t flk_verify_snapshot(
    const uint8_t *data,
    size_t len,
    uint32_t threads,
    uint8_t *err_buf,
    size_t err_buf_len
);

#ifdef __cplusplus
}
#endif

#endif /* FLK_FFI_H */
