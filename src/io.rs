//! Thin native-host file I/O adapter for NDJSON checking (`feature = "native-io"`).
//!
//! Keeps all filesystem paths and `std::fs` reads strictly outside `src/kernel/`,
//! while delegating bounded `O_NOFOLLOW` regular-file reading to `parse::ndjson`.

use crate::kernel::decl::{check_ndjson_bytes_with_config, CheckConfig, CheckStats};
use crate::types::{KernelError, KernelOutcome};
use std::path::Path;

pub fn check_file(path: &str) -> KernelOutcome {
    check_file_with_config(path, CheckConfig::default()).0
}

pub fn check_file_with_config(path: &str, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    let bytes = match crate::parse::ndjson::read_ndjson_file_bounded(
        Path::new(path),
        crate::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES,
    ) {
        Ok(b) => b,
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
    if bytes.is_empty() {
        return (
            KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", "empty file")),
            CheckStats::default(),
        );
    }
    check_ndjson_bytes_with_config(&bytes, config)
}
