//! Experimental pure zero-I/O Rust `rlib` verification entrypoints for `fast-lean-kernel`.
//!
//! Compiles cleanly on `wasm32-unknown-unknown` with `#![forbid(unsafe_code)]` and zero OS I/O.
//! Note: this crate is currently a pure-Rust `rlib` (no `cdylib`, `wasm-bindgen`, or `extern "C"`
//! exports); hosts calling from Rust/WASM link it directly as a library crate.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

use flk_builtins_audit::verify_builtins;
use flk_frontend::parse::kproof::load_kproof_bytes;
use flk_frontend::parse::ndjson::check_ndjson_bytes_with_config;
use flk_frontend::snapshot::decode_snapshot_bytes;
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::KernelOutcome;
use flk_kernel::decl::{topo_sort_olean_arena, CheckConfig};
use flk_kernel::{check_arena_v2_consuming, CheckPolicy};

/// Outcome classification matching the `fast-lean-kernel` CLI / Arena exit-code contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum VerifyStatus {
    Accepted = 0,
    Rejected = 1,
    Declined = 2,
}

/// Pure-Rust verification result suitable for WASM hosts and embedding runtimes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifyResult {
    pub status: VerifyStatus,
    pub message: String,
    pub total_decls: usize,
    pub safe_checked: usize,
}

impl VerifyResult {
    fn from_outcome(outcome: KernelOutcome, total_decls: usize, safe_checked: usize) -> Self {
        match outcome {
            KernelOutcome::Accepted => Self {
                status: VerifyStatus::Accepted,
                message: String::new(),
                total_decls,
                safe_checked,
            },
            KernelOutcome::Rejected(err) => Self {
                status: VerifyStatus::Rejected,
                message: format!("{}: {}", err.code, err.detail),
                total_decls,
                safe_checked,
            },
            KernelOutcome::Declined(reason) => Self {
                status: VerifyStatus::Declined,
                message: reason,
                total_decls,
                safe_checked,
            },
        }
    }
}

/// Verify a `lean4export` v3.1.0 NDJSON payload in memory.
pub fn verify_ndjson_bytes(bytes: &[u8], strict_arena: bool) -> VerifyResult {
    let config = CheckConfig {
        num_threads: 1,
        policy: if strict_arena {
            CheckPolicy::StrictArena
        } else {
            CheckPolicy::OleanLibrary
        },
        ..CheckConfig::default()
    };
    let (outcome, stats) = check_ndjson_bytes_with_config(bytes, config);
    VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked)
}

/// Verify a standalone `KPRF\x01` binary proof bundle in memory (optionally enforcing
/// `--verify-builtins` canonical primitive pinning).
pub fn verify_kproof_bytes(bytes: &[u8], check_builtins: bool) -> VerifyResult {
    let mut arena = GlobalArena::new_uninterned();
    if let Err(err) = load_kproof_bytes(bytes, &mut arena) {
        return VerifyResult::from_outcome(KernelOutcome::Rejected(err), 0, 0);
    }
    if let Err(err) = topo_sort_olean_arena(&mut arena) {
        return VerifyResult::from_outcome(KernelOutcome::Rejected(err), 0, 0);
    }
    if check_builtins {
        if let Err(err) = verify_builtins(&arena) {
            return VerifyResult::from_outcome(KernelOutcome::Rejected(err), 0, 0);
        }
    }
    let config = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        ..CheckConfig::default()
    };
    let (outcome, stats) = check_arena_v2_consuming(&mut arena, config);
    VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked)
}

/// Verify the keyless SHA-256 Merkle root, 16 MiB stripes, and structural bounds of an in-memory
/// `FLKSNAP\x01` snapshot payload.
///
/// Note: this checks snapshot integrity and arena bounds only and does **not** re-typecheck
/// declarations; accordingly `safe_checked` is always `0` while `total_decls` reports the number
/// of loaded declarations.
pub fn verify_snapshot_bytes(bytes: &[u8]) -> VerifyResult {
    match decode_snapshot_bytes(bytes, 1) {
        Ok(loaded) => VerifyResult {
            status: VerifyStatus::Accepted,
            message: String::new(),
            total_decls: loaded.arena.decls.len(),
            safe_checked: 0,
        },
        Err(err) => VerifyResult::from_outcome(KernelOutcome::Rejected(err), 0, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_verify_ndjson_accepts_minimal_and_rejects_malformed() {
        let valid = b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n\
                      {\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n\
                      {\"ie\":0,\"sort\":0}\n\
                      {\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n";
        let ok = verify_ndjson_bytes(valid, true);
        assert_eq!(ok.status, VerifyStatus::Accepted, "msg={}", ok.message);
        assert_eq!(ok.total_decls, 1);

        let bad = b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n\
                    {\"in\":1,\"str\":{\"pre\":0,\"str\":\"Bad\"}}\n\
                    {\"ie\":0,\"sort\":0}\n\
                    {\"def\":{\"name\":1,\"levelParams\":[],\"type\":0,\"value\":0,\"hints\":\"opaque\",\"safety\":\"safe\",\"all\":[1]}}\n";
        let rej = verify_ndjson_bytes(bad, true);
        assert_eq!(rej.status, VerifyStatus::Rejected);
        assert!(!rej.message.is_empty());
    }

    #[test]
    fn wasm_verify_kproof_and_snapshot_reject_corrupt_bytes_without_panicking() {
        let bad_kp = verify_kproof_bytes(b"NOT_A_KPROOF", true);
        assert_eq!(bad_kp.status, VerifyStatus::Rejected);

        let bad_snap = verify_snapshot_bytes(b"NOT_A_SNAPSHOT");
        assert_eq!(bad_snap.status, VerifyStatus::Rejected);
    }

    #[test]
    fn wasm_verify_snapshot_accepts_valid_snapshot_with_zero_safe_checked() {
        use flk_frontend::snapshot::{encode_snapshot_bytes, SnapshotSaveOptions};
        use flk_ir::types::{Decl, LevelId, NameId};

        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_q,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });

        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &["Wasm.Test".to_string()],
            provenance: &[],
            threads: 1,
        };
        let (snap_bytes, _meta) = encode_snapshot_bytes(&arena, &opts).expect("encode snapshot");
        let res = verify_snapshot_bytes(&snap_bytes);
        assert_eq!(res.status, VerifyStatus::Accepted, "msg={}", res.message);
        assert!(res.message.is_empty());
        assert_eq!(res.total_decls, 2);
        assert_eq!(
            res.safe_checked, 0,
            "verify_snapshot_bytes checks integrity/bounds only and must report safe_checked == 0"
        );
    }
}
