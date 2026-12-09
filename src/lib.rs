#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

pub mod types;
pub mod arena;
pub mod parse;
pub mod kernel;
pub mod sched;
#[cfg(feature = "native-io")]
pub mod io;
#[cfg(feature = "native-io")]
pub mod daemon;
pub mod receipt;
