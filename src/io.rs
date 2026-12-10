//! Thin native-host file I/O adapter for NDJSON checking (`feature = "native-io"`).
//!
//! Keeps all filesystem paths and `std::fs` reads strictly outside `src/kernel/`,
//! while delegating bounded streaming regular-file parsing to `parse::ndjson`.

use crate::kernel::decl::{check_arena_with_config, CheckConfig, CheckStats};
use crate::types::{KernelError, KernelOutcome};
use std::path::Path;

pub fn check_file(path: &str) -> KernelOutcome {
    check_file_with_config(path, CheckConfig::default()).0
}

pub fn check_file_with_config(path: &str, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    let (parse_result, summary) = match crate::parse::ndjson::parse_ndjson_file_bounded(
        Path::new(path),
        crate::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES,
        false,
    ) {
        Ok(res) => res,
        Err(e) if e.code == "NDJSON_LIMIT" => {
            return (KernelOutcome::Rejected(e), CheckStats::default());
        }
        Err(e) => {
            return (
                KernelOutcome::Declined(format!("[{}] {}", e.code, e.detail)),
                CheckStats::default(),
            );
        }
    };
    match parse_result {
        Ok(_) if !summary.has_records => {
            let msg = if summary.bytes_read == 0 {
                "empty file"
            } else {
                "empty ndjson input"
            };
            (
                KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", msg)),
                CheckStats::default(),
            )
        }
        Ok(mut arena) => {
            arena.finalize_readonly();
            check_arena_with_config(&arena, config)
        }
        Err(e) if e.code == "UNIMPLEMENTED" => {
            (KernelOutcome::Declined(e.detail), CheckStats::default())
        }
        Err(e) => (KernelOutcome::Rejected(e), CheckStats::default()),
    }
}
