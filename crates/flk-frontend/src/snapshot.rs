#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

//! Persistent binary `.flksnap` verified environment snapshots (`FLKSNAP\x01`).
//!
//! Integrity & trust-boundary guarantees:
//! - 100% safe Rust (`#![forbid(unsafe_code)]`), zero external serialization crates.
//! - **Unkeyed integrity only (not cryptographic authentication)**: the 16 MiB striped
//!   FIPS 180-4 SHA-256 digests and single-level header/TOC root detect accidental corruption,
//!   truncation, and mid-load mutation, but do **not** prevent an attacker with write access
//!   from forging a new snapshot and recomputing its unkeyed SHA-256 root. Cross-host trust
//!   requires external signing/HMAC or `--verify-snapshot-inputs` against trusted `.olean`/`.kproof`
//!   files.
//! - Single-pass streaming load + inline stripe SHA-256 verification eliminates same-length
//!   verify-then-read TOCTOU windows on disk.
//! - Bounds-checked, overflow-safe, OOM-capped decoding (`MIN_SNAPSHOT_STRIPE_SIZE` floor +
//!   `try_reserve_exact` against remaining byte lengths) + full post-load table index
//!   verification in `GlobalArena`.
//! - Optional input provenance re-hashing (`verify_snapshot_inputs`) fails closed on empty
//!   provenance and detects any drift or deletion of underlying `.olean` / `.olean.private` /
//!   `.olean.server` / `.kproof` files.

use crate::arena::intern::{DeclMeta, GlobalArena, InductiveBlockSpan, SnapshotArenaParts};
use crate::kernel::CheckPolicy;
use crate::receipt::Sha256;
use crate::types::{
    BinderInfo, ColdBinder, ConstructorInfo, Decl, DefinitionSafety, ExprHot, ExprId, ExprTag,
    InductiveInfo, KernelError, LevelId, LevelNode, NameId, NameNode, QuotKind, RecursorInfo,
    RecursorRule, ReducibilityHints,
};
use num_bigint::BigUint;
use std::fmt::Write as _;

#[cfg(feature = "native-io")]
use crate::parse::kproof::DEFAULT_MAX_KPROOF_FILE_BYTES;
#[cfg(feature = "native-io")]
use crate::parse::olean_loader::{
    open_regular_file_nofollow, open_regular_file_within_roots, LoadedInputDigest, OleanSearchPath,
    ResolveCache, DEFAULT_MAX_OLEAN_FILE_BYTES,
};
#[cfg(feature = "native-io")]
use crate::parse::olean_private::open_sibling;
#[cfg(feature = "native-io")]
use std::fs::{self, File};
#[cfg(feature = "native-io")]
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(feature = "native-io")]
use std::path::{Component, Path, PathBuf};
#[cfg(feature = "native-io")]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
#[cfg(feature = "native-io")]
use std::sync::Mutex;

pub const SNAPSHOT_MAGIC: &[u8; 8] = b"FLKSNAP\x01";
pub const SNAPSHOT_FORMAT_VERSION: u32 = 1;
pub const MIN_SNAPSHOT_STRIPE_SIZE: usize = 64 * 1024; // 64 KiB floor prevents stripe-table OOM
pub const SNAPSHOT_STRIPE_SIZE: usize = 16 * 1024 * 1024; // 16 MiB
pub const MAX_SNAPSHOT_STRIPE_SIZE: usize = 64 * 1024 * 1024;
pub const MAX_SNAPSHOT_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB
pub const MAX_SNAPSHOT_STRIPES: usize =
    (MAX_SNAPSHOT_BYTES / (MIN_SNAPSHOT_STRIPE_SIZE as u64)) as usize;
const _: () = assert!(MAX_SNAPSHOT_STRIPES > 0);
const HEADER_LEN: usize = 80;
const TOC_ENTRY_LEN: usize = 20;
const MERKLE_DOMAIN_TAG: &[u8] = b"FLKSNAP_V1_ROOT";

pub const SNAPSHOT_FLAG_UNINTERNED_EXPRS: u32 = 1 << 0;
pub const SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS: u32 = 1 << 1;
pub const SNAPSHOT_FLAG_PUBLIC_ONLY: u32 = 1 << 2;
const KNOWN_SNAPSHOT_FLAGS_MASK: u32 =
    SNAPSHOT_FLAG_UNINTERNED_EXPRS | SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS | SNAPSHOT_FLAG_PUBLIC_ONLY;

const SEC_METADATA: u32 = 1;
const SEC_NAMES: u32 = 2;
const SEC_LEVELS: u32 = 3;
const SEC_EXPRS: u32 = 4;
const SEC_COLD: u32 = 5;
const SEC_DECLS: u32 = 6;
const SEC_IND_BLOCKS: u32 = 7;
const SEC_EXTRA_THEOREMS: u32 = 8;
const NUM_SECTIONS: usize = 8;

/// SHA-256 integrity provenance of one `.olean`, sidecar, or `.kproof` file verified to build a snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SnapshotInputProvenance {
    pub module: String,
    pub kind: String,
    pub ext: String,
    pub bytes: u64,
    pub sha256: String,
}

#[cfg(feature = "native-io")]
impl From<&LoadedInputDigest> for SnapshotInputProvenance {
    fn from(d: &LoadedInputDigest) -> Self {
        Self {
            module: d.module.clone(),
            kind: d.kind.to_string(),
            ext: d.ext.to_string(),
            bytes: d.bytes,
            sha256: d.sha256.clone(),
        }
    }
}

/// Snapshot metadata covered by the snapshot's unkeyed SHA-256 integrity root digest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SnapshotMeta {
    pub policy: CheckPolicy,
    pub flags: u32,
    pub verified_decl_len: usize,
    pub modules: Vec<String>,
    pub provenance: Vec<SnapshotInputProvenance>,
    pub merkle_root_hex: String,
    pub stripe_count: usize,
    pub payload_bytes: u64,
}

/// Fully verified and reconstructed `.flksnap` snapshot.
#[derive(Debug)]
pub struct LoadedSnapshot {
    pub arena: GlobalArena,
    pub meta: SnapshotMeta,
}

/// Parameters controlling snapshot encoding.
#[derive(Clone, Debug)]
pub struct SnapshotSaveOptions<'a> {
    pub policy: CheckPolicy,
    pub flags: u32,
    pub modules: &'a [String],
    pub provenance: &'a [SnapshotInputProvenance],
    pub threads: usize,
}

fn corrupt(detail: impl Into<String>) -> KernelError {
    KernelError::new("SNAPSHOT_CORRUPT", detail)
}

fn digest_to_hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn policy_to_u32(policy: CheckPolicy) -> u32 {
    match policy {
        CheckPolicy::StrictArena => 0,
        CheckPolicy::OleanLibrary => 1,
    }
}

fn u32_to_policy(raw: u32) -> Result<CheckPolicy, KernelError> {
    match raw {
        0 => Ok(CheckPolicy::StrictArena),
        1 => Ok(CheckPolicy::OleanLibrary),
        _ => Err(corrupt(format!("unknown snapshot policy tag {raw}"))),
    }
}

/// Compute 16 MiB (or custom `stripe_size`) SHA-256 digests over `payload`.
/// Parallelized via `std::thread::scope` when `native-io` is enabled and `stripes > 1 && threads > 1`.
fn compute_stripe_digests(payload: &[u8], stripe_size: usize, threads: usize) -> Vec<[u8; 32]> {
    let stripe_count = payload.len().div_ceil(stripe_size).max(1);
    let hash_one = |idx: usize| -> [u8; 32] {
        let start = idx.saturating_mul(stripe_size).min(payload.len());
        let end = start.saturating_add(stripe_size).min(payload.len());
        let mut h = Sha256::new();
        h.update(&payload[start..end]);
        h.finalize()
    };

    #[cfg(feature = "native-io")]
    {
        let eff = threads.clamp(1, 64).min(stripe_count);
        if eff > 1 {
            let mut out = vec![[0u8; 32]; stripe_count];
            let next = AtomicUsize::new(0);
            let out_lock = Mutex::new(&mut out);
            let mut results: Vec<Vec<(usize, [u8; 32])>> = Vec::with_capacity(eff);
            std::thread::scope(|scope| {
                let mut joins = Vec::with_capacity(eff);
                for _ in 0..eff {
                    let next = &next;
                    joins.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= stripe_count {
                                break;
                            }
                            local.push((idx, hash_one(idx)));
                        }
                        local
                    }));
                }
                let mut panic_payload = None;
                for j in joins {
                    match j.join() {
                        Ok(part) => results.push(part),
                        Err(payload) => {
                            if panic_payload.is_none() {
                                panic_payload = Some(payload);
                            }
                        }
                    }
                }
                if let Some(payload) = panic_payload {
                    std::panic::resume_unwind(payload);
                }
            });
            let dst = out_lock.into_inner().expect("stripe lock");
            for part in results {
                for (idx, dig) in part {
                    dst[idx] = dig;
                }
            }
            return out;
        }
    }
    #[cfg(not(feature = "native-io"))]
    {
        let _ = threads;
    }

    let mut out = Vec::with_capacity(stripe_count);
    for idx in 0..stripe_count {
        out.push(hash_one(idx));
    }
    out
}

/// Single-level unkeyed SHA-256 integrity digest over header prefix, TOC, and stripe digests.
/// Detects accidental corruption/truncation (not cryptographic authentication against forgery).
fn compute_integrity_root(
    header_prefix: &[u8; 48],
    toc_bytes: &[u8],
    stripes: &[[u8; 32]],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(header_prefix);
    h.update(MERKLE_DOMAIN_TAG);
    h.update(toc_bytes);
    for d in stripes {
        h.update(d);
    }
    h.finalize()
}

// =============================================================================
// Little-Endian Streaming Sink Helpers (Memory & Direct File I/O)
// =============================================================================

trait SnapSink {
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), KernelError>;
    fn written(&self) -> u64;
}

#[cfg(feature = "native-io")]
struct CountingSink {
    written: u64,
}

#[cfg(feature = "native-io")]
impl SnapSink for CountingSink {
    #[inline]
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), KernelError> {
        self.written = self
            .written
            .checked_add(data.len() as u64)
            .ok_or_else(|| corrupt("snapshot payload length overflow"))?;
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        self.written
    }
}

struct VecSink {
    buf: Vec<u8>,
}

impl SnapSink for VecSink {
    #[inline]
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), KernelError> {
        self.buf.extend_from_slice(data);
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        self.buf.len() as u64
    }
}

#[cfg(feature = "native-io")]
struct StreamingStripeSink<'a> {
    out: BufWriter<&'a mut File>,
    batch_buf: Vec<u8>,
    batch_limit: usize,
    stripe_size: usize,
    threads: usize,
    stripes: Vec<[u8; 32]>,
    written: u64,
}

#[cfg(feature = "native-io")]
impl<'a> StreamingStripeSink<'a> {
    fn new(file: &'a mut File, stripe_size: usize, threads: usize) -> Self {
        // Cap batch buffer at <= 4 stripes (64 MiB default) to bound RAM while hashing in parallel.
        let batch_stripes = threads.clamp(1, 4);
        let batch_limit = stripe_size.saturating_mul(batch_stripes).max(stripe_size);
        Self {
            out: BufWriter::with_capacity(1024 * 1024, file),
            batch_buf: Vec::with_capacity(batch_limit.min(64 * 1024 * 1024)),
            batch_limit,
            stripe_size,
            threads,
            stripes: Vec::new(),
            written: 0,
        }
    }

    fn flush_batch(&mut self) -> Result<(), KernelError> {
        if self.batch_buf.is_empty() {
            return Ok(());
        }
        let digests = compute_stripe_digests(&self.batch_buf, self.stripe_size, self.threads);
        self.stripes.extend_from_slice(&digests);
        self.out.write_all(&self.batch_buf).map_err(|e| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed to write snapshot payload: {e}"),
            )
        })?;
        self.batch_buf.clear();
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<[u8; 32]>, KernelError> {
        self.flush_batch()?;
        if self.stripes.is_empty() {
            // Match `compute_stripe_digests(&[], ...)` which always emits 1 empty SHA-256 digest.
            self.stripes.push(Sha256::new().finalize());
        }
        self.out.flush().map_err(|e| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed to flush snapshot payload: {e}"),
            )
        })?;
        Ok(self.stripes)
    }
}

#[cfg(feature = "native-io")]
impl SnapSink for StreamingStripeSink<'_> {
    #[inline]
    fn write_bytes(&mut self, mut data: &[u8]) -> Result<(), KernelError> {
        self.written = self
            .written
            .checked_add(data.len() as u64)
            .ok_or_else(|| corrupt("snapshot payload length overflow"))?;
        while !data.is_empty() {
            let space = self.batch_limit - self.batch_buf.len();
            let take = data.len().min(space);
            self.batch_buf.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.batch_buf.len() == self.batch_limit {
                self.flush_batch()?;
            }
        }
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        self.written
    }
}

struct Writer<S: SnapSink> {
    sink: S,
}

impl Writer<VecSink> {
    fn with_capacity(cap: usize) -> Self {
        Self {
            sink: VecSink {
                buf: Vec::with_capacity(cap),
            },
        }
    }
}

impl<S: SnapSink> Writer<S> {
    #[cfg(feature = "native-io")]
    fn new(sink: S) -> Self {
        Self { sink }
    }

    #[inline]
    fn pos(&self) -> u64 {
        self.sink.written()
    }

    #[inline]
    fn push_u8(&mut self, v: u8) -> Result<(), KernelError> {
        self.sink.write_bytes(&[v])
    }

    #[inline]
    fn push_u16(&mut self, v: u16) -> Result<(), KernelError> {
        self.sink.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn push_u32(&mut self, v: u32) -> Result<(), KernelError> {
        self.sink.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn push_u64(&mut self, v: u64) -> Result<(), KernelError> {
        self.sink.write_bytes(&v.to_le_bytes())
    }

    fn push_bytes(&mut self, b: &[u8]) -> Result<(), KernelError> {
        let len = u32::try_from(b.len()).map_err(|_| corrupt("snapshot byte slice exceeds u32"))?;
        self.push_u32(len)?;
        self.sink.write_bytes(b)
    }

    fn push_str(&mut self, s: &str) -> Result<(), KernelError> {
        self.push_bytes(s.as_bytes())
    }

    fn push_name_slice(&mut self, names: &[NameId]) -> Result<(), KernelError> {
        let len = u32::try_from(names.len()).map_err(|_| corrupt("name slice exceeds u32"))?;
        self.push_u32(len)?;
        for &n in names {
            self.push_u32(n.0)?;
        }
        Ok(())
    }

    fn push_decl(&mut self, d: &Decl) -> Result<(), KernelError> {
        match d {
            Decl::Axiom {
                name,
                level_params,
                ty,
                is_unsafe,
            } => {
                self.push_u8(0)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u8(u8::from(*is_unsafe))?;
            }
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                hints,
                safety,
                all,
            } => {
                self.push_u8(1)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u32(val.0)?;
                match *hints {
                    ReducibilityHints::Opaque => self.push_u8(0)?,
                    ReducibilityHints::Abbrev => self.push_u8(1)?,
                    ReducibilityHints::Regular(h) => {
                        self.push_u8(2)?;
                        self.push_u32(h)?;
                    }
                }
                let s_tag = match *safety {
                    DefinitionSafety::Unsafe => 0,
                    DefinitionSafety::Safe => 1,
                    DefinitionSafety::Partial => 2,
                };
                self.push_u8(s_tag)?;
                self.push_name_slice(all)?;
            }
            Decl::Theorem {
                name,
                level_params,
                ty,
                val,
                all,
            } => {
                self.push_u8(2)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u32(val.0)?;
                self.push_name_slice(all)?;
            }
            Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                is_unsafe,
                all,
            } => {
                self.push_u8(3)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u32(val.0)?;
                self.push_u8(u8::from(*is_unsafe))?;
                self.push_name_slice(all)?;
            }
            Decl::Quot {
                name,
                level_params,
                ty,
                kind,
            } => {
                self.push_u8(4)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                let q_tag = match *kind {
                    QuotKind::Type => 0,
                    QuotKind::Ctor => 1,
                    QuotKind::Lift => 2,
                    QuotKind::Ind => 3,
                };
                self.push_u8(q_tag)?;
            }
            Decl::Inductive(info) => {
                self.push_u8(5)?;
                self.push_u32(info.name.0)?;
                self.push_name_slice(&info.level_params)?;
                self.push_u32(info.ty.0)?;
                self.push_u32(info.num_params)?;
                self.push_u32(info.num_indices)?;
                self.push_name_slice(&info.all)?;
                self.push_name_slice(&info.ctors)?;
                self.push_u32(info.num_nested)?;
                self.push_u8(u8::from(info.is_rec))?;
                self.push_u8(u8::from(info.is_unsafe))?;
                self.push_u8(u8::from(info.is_reflexive))?;
            }
            Decl::Constructor(info) => {
                self.push_u8(6)?;
                self.push_u32(info.name.0)?;
                self.push_name_slice(&info.level_params)?;
                self.push_u32(info.ty.0)?;
                self.push_u32(info.indep_ind.0)?;
                self.push_u32(info.cidx)?;
                self.push_u32(info.num_params)?;
                self.push_u32(info.num_fields)?;
                self.push_u8(u8::from(info.is_unsafe))?;
            }
            Decl::Recursor(info) => {
                self.push_u8(7)?;
                self.push_u32(info.name.0)?;
                self.push_name_slice(&info.level_params)?;
                self.push_u32(info.ty.0)?;
                self.push_name_slice(&info.all)?;
                self.push_u32(info.num_params)?;
                self.push_u32(info.num_indices)?;
                self.push_u32(info.num_motives)?;
                self.push_u32(info.num_minors)?;
                let nrules = u32::try_from(info.rules.len())
                    .map_err(|_| corrupt("recursor rules exceed u32"))?;
                self.push_u32(nrules)?;
                for r in info.rules.iter() {
                    self.push_u32(r.ctor.0)?;
                    self.push_u32(r.nfields)?;
                    self.push_u32(r.rhs.0)?;
                }
                self.push_u8(u8::from(info.k))?;
                self.push_u8(u8::from(info.is_unsafe))?;
            }
        }
        Ok(())
    }
}

// =============================================================================
// Bounds-Checked, OOM-Capped Reader Helpers (Memory & Streaming File)
// =============================================================================

trait SnapSource {
    fn remaining(&self) -> usize;
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), KernelError>;
    fn read_byte_vec(&mut self, len: usize) -> Result<Vec<u8>, KernelError>;
}

struct SliceSource<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceSource<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl SnapSource for SliceSource<'_> {
    #[inline]
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    #[inline]
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), KernelError> {
        let end = self
            .pos
            .checked_add(dst.len())
            .ok_or_else(|| corrupt("snapshot read offset overflow"))?;
        if end > self.data.len() {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        dst.copy_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(())
    }

    fn read_byte_vec(&mut self, len: usize) -> Result<Vec<u8>, KernelError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| corrupt("snapshot read offset overflow"))?;
        if end > self.data.len() {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        out.extend_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(out)
    }
}

/// Single-pass streaming payload reader that verifies every stripe's SHA-256 digest inline
/// as bytes are consumed, eliminating verify-then-read TOCTOU windows on disk.
#[cfg(feature = "native-io")]
struct VerifyingStripeReader {
    reader: BufReader<File>,
    recorded_stripes: Vec<[u8; 32]>,
    stripe_size: usize,
    payload_len: usize,
    bytes_read: usize,
    stripe_idx: usize,
    stripe_pos: usize,
    hasher: Sha256,
    full_hasher: Option<Sha256>,
}

#[cfg(feature = "native-io")]
impl VerifyingStripeReader {
    fn new(
        reader: BufReader<File>,
        recorded_stripes: Vec<[u8; 32]>,
        stripe_size: usize,
        payload_len: usize,
        full_hasher: Option<Sha256>,
    ) -> Self {
        Self {
            reader,
            recorded_stripes,
            stripe_size,
            payload_len,
            bytes_read: 0,
            stripe_idx: 0,
            stripe_pos: 0,
            hasher: Sha256::new(),
            full_hasher,
        }
    }

    fn read_exact_payload(&mut self, dst: &mut [u8]) -> Result<(), KernelError> {
        if dst.len() > self.payload_len.saturating_sub(self.bytes_read) {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        self.reader.read_exact(dst).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                corrupt("snapshot truncated during streaming verification")
            } else {
                KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed reading snapshot section: {e}"),
                )
            }
        })?;
        if let Some(fh) = &mut self.full_hasher {
            fh.update(dst);
        }
        let mut off = 0usize;
        while off < dst.len() {
            let room = self.stripe_size - self.stripe_pos;
            let take = (dst.len() - off).min(room);
            self.hasher.update(&dst[off..off + take]);
            off += take;
            self.stripe_pos += take;
            self.bytes_read += take;
            if self.stripe_pos == self.stripe_size || self.bytes_read == self.payload_len {
                let actual = std::mem::take(&mut self.hasher).finalize();
                let Some(expected) = self.recorded_stripes.get(self.stripe_idx) else {
                    return Err(corrupt("snapshot stripe index out of bounds"));
                };
                if actual != *expected {
                    return Err(corrupt(
                        "snapshot payload stripe SHA-256 verification failed (corrupted or tampered payload)",
                    ));
                }
                self.stripe_idx += 1;
                self.stripe_pos = 0;
            }
        }
        Ok(())
    }

    fn skip_and_hash(&mut self, mut len: usize) -> Result<(), KernelError> {
        let mut scratch = [0u8; 16 * 1024];
        while len > 0 {
            let chunk = len.min(scratch.len());
            self.read_exact_payload(&mut scratch[..chunk])?;
            len -= chunk;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Option<[u8; 32]>, KernelError> {
        if self.payload_len == 0 {
            let empty = Sha256::new().finalize();
            if self.recorded_stripes.len() != 1 || self.recorded_stripes[0] != empty {
                return Err(corrupt(
                    "snapshot payload stripe SHA-256 verification failed (corrupted or tampered payload)",
                ));
            }
            self.stripe_idx = 1;
        } else if self.bytes_read < self.payload_len {
            let rem = self.payload_len - self.bytes_read;
            self.skip_and_hash(rem)?;
        }
        if self.stripe_idx != self.recorded_stripes.len() {
            return Err(corrupt(
                "snapshot payload stripe count mismatch after streaming verification",
            ));
        }
        // Reject concurrent file growth / trailing bytes beyond header total length.
        let mut extra = [0u8; 1];
        loop {
            match self.reader.read(&mut extra) {
                Ok(0) => break,
                Ok(_) => {
                    return Err(corrupt(
                        "snapshot file grew or has trailing bytes during verification",
                    ));
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(KernelError::new(
                        "SNAPSHOT_IO",
                        format!("failed checking snapshot EOF: {e}"),
                    ));
                }
            }
        }
        Ok(self.full_hasher.map(|h| h.finalize()))
    }
}

#[cfg(feature = "native-io")]
struct VerifyingSectionSource<'a> {
    verifier: &'a mut VerifyingStripeReader,
    remaining: usize,
}

#[cfg(feature = "native-io")]
impl<'a> VerifyingSectionSource<'a> {
    fn new(verifier: &'a mut VerifyingStripeReader, len: usize) -> Self {
        Self {
            verifier,
            remaining: len,
        }
    }
}

#[cfg(feature = "native-io")]
impl SnapSource for VerifyingSectionSource<'_> {
    #[inline]
    fn remaining(&self) -> usize {
        self.remaining
    }

    #[inline]
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), KernelError> {
        if dst.len() > self.remaining {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        self.verifier.read_exact_payload(dst)?;
        self.remaining -= dst.len();
        Ok(())
    }

    fn read_byte_vec(&mut self, len: usize) -> Result<Vec<u8>, KernelError> {
        if len > self.remaining {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        out.resize(len, 0);
        self.read_exact_bytes(&mut out)?;
        Ok(out)
    }
}

struct Reader<S: SnapSource> {
    src: S,
    scratch: Vec<u8>,
}

impl<'a> Reader<SliceSource<'a>> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            src: SliceSource::new(data),
            scratch: Vec::new(),
        }
    }
}

impl<S: SnapSource> Reader<S> {
    #[cfg(feature = "native-io")]
    fn from_source(src: S) -> Self {
        Self {
            src,
            scratch: Vec::new(),
        }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.src.remaining()
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, KernelError> {
        let mut b = [0u8; 1];
        self.src.read_exact_bytes(&mut b)?;
        Ok(b[0])
    }

    fn read_bool(&mut self) -> Result<bool, KernelError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(corrupt(format!("invalid boolean byte {v} in snapshot"))),
        }
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, KernelError> {
        let mut b = [0u8; 2];
        self.src.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, KernelError> {
        let mut b = [0u8; 4];
        self.src.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, KernelError> {
        let mut b = [0u8; 8];
        self.src.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Cap vector pre-allocation by remaining bytes divided by minimum serialized element size.
    fn alloc_vec<T>(&self, count: usize, min_bytes_per_elem: usize) -> Result<Vec<T>, KernelError> {
        let min_total = count
            .checked_mul(min_bytes_per_elem)
            .ok_or_else(|| corrupt("snapshot element count overflow"))?;
        if min_total > self.remaining() {
            return Err(corrupt(
                "snapshot section truncated relative to declared count",
            ));
        }
        let mut v = Vec::new();
        v.try_reserve_exact(count)
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        Ok(v)
    }

    fn read_bytes_into_scratch(&mut self) -> Result<&[u8], KernelError> {
        let len = self.read_u32()? as usize;
        if len > self.remaining() {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        if self.scratch.capacity() < len {
            self.scratch.clear();
            self.scratch
                .try_reserve_exact(len)
                .map_err(|_| corrupt("snapshot allocation failed"))?;
        }
        self.scratch.resize(len, 0);
        self.src.read_exact_bytes(&mut self.scratch[..len])?;
        Ok(&self.scratch[..len])
    }

    fn read_string(&mut self) -> Result<String, KernelError> {
        let len = self.read_u32()? as usize;
        let raw = self.src.read_byte_vec(len)?;
        String::from_utf8(raw).map_err(|_| corrupt("invalid UTF-8 string in snapshot"))
    }

    fn read_boxed_str(&mut self) -> Result<Box<str>, KernelError> {
        Ok(self.read_string()?.into_boxed_str())
    }

    fn read_name_box_slice(&mut self) -> Result<Box<[NameId]>, KernelError> {
        let len = self.read_u32()? as usize;
        let mut out = self.alloc_vec(len, 4)?;
        for _ in 0..len {
            out.push(NameId(self.read_u32()?));
        }
        Ok(out.into_boxed_slice())
    }

    fn read_decl(&mut self) -> Result<Decl, KernelError> {
        match self.read_u8()? {
            0 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let is_unsafe = self.read_bool()?;
                Ok(Decl::Axiom {
                    name,
                    level_params,
                    ty,
                    is_unsafe,
                })
            }
            1 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let val = ExprId(self.read_u32()?);
                let hints = match self.read_u8()? {
                    0 => ReducibilityHints::Opaque,
                    1 => ReducibilityHints::Abbrev,
                    2 => ReducibilityHints::Regular(self.read_u32()?),
                    t => return Err(corrupt(format!("invalid ReducibilityHints tag {t}"))),
                };
                let safety = match self.read_u8()? {
                    0 => DefinitionSafety::Unsafe,
                    1 => DefinitionSafety::Safe,
                    2 => DefinitionSafety::Partial,
                    t => return Err(corrupt(format!("invalid DefinitionSafety tag {t}"))),
                };
                let all = self.read_name_box_slice()?;
                Ok(Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    all,
                })
            }
            2 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let val = ExprId(self.read_u32()?);
                let all = self.read_name_box_slice()?;
                Ok(Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                })
            }
            3 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let val = ExprId(self.read_u32()?);
                let is_unsafe = self.read_bool()?;
                let all = self.read_name_box_slice()?;
                Ok(Decl::Opaque {
                    name,
                    level_params,
                    ty,
                    val,
                    is_unsafe,
                    all,
                })
            }
            4 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let kind = match self.read_u8()? {
                    0 => QuotKind::Type,
                    1 => QuotKind::Ctor,
                    2 => QuotKind::Lift,
                    3 => QuotKind::Ind,
                    t => return Err(corrupt(format!("invalid QuotKind tag {t}"))),
                };
                Ok(Decl::Quot {
                    name,
                    level_params,
                    ty,
                    kind,
                })
            }
            5 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let num_params = self.read_u32()?;
                let num_indices = self.read_u32()?;
                let all = self.read_name_box_slice()?;
                let ctors = self.read_name_box_slice()?;
                let num_nested = self.read_u32()?;
                let is_rec = self.read_bool()?;
                let is_unsafe = self.read_bool()?;
                let is_reflexive = self.read_bool()?;
                Ok(Decl::Inductive(InductiveInfo {
                    name,
                    level_params,
                    ty,
                    num_params,
                    num_indices,
                    all,
                    ctors,
                    num_nested,
                    is_rec,
                    is_unsafe,
                    is_reflexive,
                }))
            }
            6 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let indep_ind = NameId(self.read_u32()?);
                let cidx = self.read_u32()?;
                let num_params = self.read_u32()?;
                let num_fields = self.read_u32()?;
                let is_unsafe = self.read_bool()?;
                Ok(Decl::Constructor(ConstructorInfo {
                    name,
                    level_params,
                    ty,
                    indep_ind,
                    cidx,
                    num_params,
                    num_fields,
                    is_unsafe,
                }))
            }
            7 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let all = self.read_name_box_slice()?;
                let num_params = self.read_u32()?;
                let num_indices = self.read_u32()?;
                let num_motives = self.read_u32()?;
                let num_minors = self.read_u32()?;
                let nrules = self.read_u32()? as usize;
                let mut rules = self.alloc_vec(nrules, 12)?;
                for _ in 0..nrules {
                    let ctor = NameId(self.read_u32()?);
                    let nfields = self.read_u32()?;
                    let rhs = ExprId(self.read_u32()?);
                    rules.push(RecursorRule { ctor, nfields, rhs });
                }
                let k = self.read_bool()?;
                let is_unsafe = self.read_bool()?;
                Ok(Decl::Recursor(RecursorInfo {
                    name,
                    level_params,
                    ty,
                    all,
                    num_params,
                    num_indices,
                    num_motives,
                    num_minors,
                    rules: rules.into_boxed_slice(),
                    k,
                    is_unsafe,
                }))
            }
            t => Err(corrupt(format!(
                "invalid Decl discriminant {t} in snapshot"
            ))),
        }
    }

    fn finish(&self) -> Result<(), KernelError> {
        if self.remaining() != 0 {
            return Err(corrupt(format!(
                "trailing {} bytes in snapshot section",
                self.remaining()
            )));
        }
        Ok(())
    }
}

fn tag_to_u8(tag: ExprTag) -> u8 {
    match tag {
        ExprTag::BVar => 0,
        ExprTag::Sort => 1,
        ExprTag::Const => 2,
        ExprTag::App => 3,
        ExprTag::Lam => 4,
        ExprTag::ForallE => 5,
        ExprTag::LetE => 6,
        ExprTag::LitNat => 7,
        ExprTag::LitStr => 8,
        ExprTag::Proj => 9,
        ExprTag::MData => 10,
        ExprTag::FVar => 11,
    }
}

fn u8_to_tag(raw: u8) -> Result<ExprTag, KernelError> {
    match raw {
        0 => Ok(ExprTag::BVar),
        1 => Ok(ExprTag::Sort),
        2 => Ok(ExprTag::Const),
        3 => Ok(ExprTag::App),
        4 => Ok(ExprTag::Lam),
        5 => Ok(ExprTag::ForallE),
        6 => Ok(ExprTag::LetE),
        7 => Ok(ExprTag::LitNat),
        8 => Ok(ExprTag::LitStr),
        9 => Ok(ExprTag::Proj),
        10 => Ok(ExprTag::MData),
        11 => Ok(ExprTag::FVar),
        _ => Err(corrupt(format!("invalid ExprTag byte {raw} in snapshot"))),
    }
}

fn binder_info_to_u8(info: BinderInfo) -> u8 {
    match info {
        BinderInfo::Default => 0,
        BinderInfo::Implicit => 1,
        BinderInfo::StrictImplicit => 2,
        BinderInfo::InstImplicit => 3,
    }
}

fn u8_to_binder_info(raw: u8) -> Result<BinderInfo, KernelError> {
    match raw {
        0 => Ok(BinderInfo::Default),
        1 => Ok(BinderInfo::Implicit),
        2 => Ok(BinderInfo::StrictImplicit),
        3 => Ok(BinderInfo::InstImplicit),
        _ => Err(corrupt(format!(
            "invalid BinderInfo byte {raw} in snapshot"
        ))),
    }
}

// =============================================================================
// Encode / Decode Core (Pure Memory, WASM32-Compatible)
// =============================================================================

/// Encode a verified `GlobalArena` and metadata into a `FLKSNAP\x01` byte buffer
/// protected by 16 MiB parallel-striped SHA-256 + header/TOC/stripe SHA-256 integrity root.
pub fn encode_snapshot_bytes(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
) -> Result<(Vec<u8>, SnapshotMeta), KernelError> {
    encode_snapshot_bytes_with_stripe_size(arena, opts, SNAPSHOT_STRIPE_SIZE)
}

fn write_snapshot_sections<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
) -> Result<Vec<(u32, u64, u64)>, KernelError> {
    let mut toc: Vec<(u32, u64, u64)> = Vec::with_capacity(NUM_SECTIONS);

    // Section 1: METADATA (modules + provenance)
    {
        let start = payload.pos();
        let mod_len =
            u32::try_from(opts.modules.len()).map_err(|_| corrupt("modules exceed u32"))?;
        payload.push_u32(mod_len)?;
        for m in opts.modules {
            payload.push_str(m)?;
        }
        let prov_len =
            u32::try_from(opts.provenance.len()).map_err(|_| corrupt("provenance exceeds u32"))?;
        payload.push_u32(prov_len)?;
        for p in opts.provenance {
            payload.push_str(&p.module)?;
            payload.push_str(&p.kind)?;
            payload.push_str(&p.ext)?;
            payload.push_u64(p.bytes)?;
            payload.push_str(&p.sha256)?;
        }
        toc.push((SEC_METADATA, start, payload.pos() - start));
    }

    // Section 2: NAMES
    {
        let start = payload.pos();
        let n = u32::try_from(arena.names.len()).map_err(|_| corrupt("names exceed u32"))?;
        payload.push_u32(n)?;
        for node in &arena.names {
            match node {
                NameNode::Anonymous => payload.push_u8(0)?,
                NameNode::Str { parent, s } => {
                    payload.push_u8(1)?;
                    payload.push_u32(parent.0)?;
                    payload.push_str(s)?;
                }
                NameNode::Num { parent, n } => {
                    payload.push_u8(2)?;
                    payload.push_u32(parent.0)?;
                    payload.push_u64(*n)?;
                }
            }
        }
        toc.push((SEC_NAMES, start, payload.pos() - start));
    }

    // Section 3: LEVELS
    {
        let start = payload.pos();
        let n = u32::try_from(arena.levels.len()).map_err(|_| corrupt("levels exceed u32"))?;
        payload.push_u32(n)?;
        for &lv in &arena.levels {
            match lv {
                LevelNode::Zero => payload.push_u8(0)?,
                LevelNode::Succ(u) => {
                    payload.push_u8(1)?;
                    payload.push_u32(u.0)?;
                }
                LevelNode::Max(u, v) => {
                    payload.push_u8(2)?;
                    payload.push_u32(u.0)?;
                    payload.push_u32(v.0)?;
                }
                LevelNode::IMax(u, v) => {
                    payload.push_u8(3)?;
                    payload.push_u32(u.0)?;
                    payload.push_u32(v.0)?;
                }
                LevelNode::Param(p) => {
                    payload.push_u8(4)?;
                    payload.push_u32(p.0)?;
                }
            }
        }
        toc.push((SEC_LEVELS, start, payload.pos() - start));
    }

    // Section 4: EXPRS (`expr_hot` + `expr_uses`)
    {
        let start = payload.pos();
        let n = u32::try_from(arena.expr_hot.len()).map_err(|_| corrupt("exprs exceed u32"))?;
        payload.push_u32(n)?;
        for &e in &arena.expr_hot {
            payload.push_u8(tag_to_u8(e.tag))?;
            payload.push_u8(e.flags)?;
            payload.push_u16(e.loose_bvar_range)?;
            payload.push_u32(e.a)?;
            payload.push_u32(e.b)?;
            payload.push_u32(e.c)?;
        }
        for &u in &arena.expr_uses {
            payload.push_u16(u)?;
        }
        toc.push((SEC_EXPRS, start, payload.pos() - start));
    }

    // Section 5: COLD_TABLES
    {
        let start = payload.pos();
        let nb = u32::try_from(arena.cold_binders.len())
            .map_err(|_| corrupt("cold_binders exceed u32"))?;
        payload.push_u32(nb)?;
        for &b in &arena.cold_binders {
            payload.push_u32(b.name.0)?;
            payload.push_u8(binder_info_to_u8(b.info))?;
        }

        let nl = u32::try_from(arena.cold_levels.len())
            .map_err(|_| corrupt("cold_levels exceed u32"))?;
        payload.push_u32(nl)?;
        for &lv in &arena.cold_levels {
            payload.push_u32(lv.0)?;
        }

        let nbig = u32::try_from(arena.cold_bignats.len())
            .map_err(|_| corrupt("cold_bignats exceed u32"))?;
        payload.push_u32(nbig)?;
        for big in &arena.cold_bignats {
            let bytes = big.to_bytes_be();
            payload.push_bytes(&bytes)?;
        }

        let ns = u32::try_from(arena.cold_strings.len())
            .map_err(|_| corrupt("cold_strings exceed u32"))?;
        payload.push_u32(ns)?;
        for s in &arena.cold_strings {
            payload.push_str(s)?;
        }
        toc.push((SEC_COLD, start, payload.pos() - start));
    }

    // Section 6: DECLS + DECL_META
    {
        let start = payload.pos();
        let nd = u32::try_from(arena.decls.len()).map_err(|_| corrupt("decls exceed u32"))?;
        payload.push_u32(nd)?;
        for (d, m) in arena.decls.iter().zip(arena.decl_meta.iter()) {
            payload.push_decl(d)?;
            payload.push_u16(m.lam_arity)?;
            payload.push_u64(m.used_args)?;
            payload.push_u32(m.body_head.0)?;
        }
        toc.push((SEC_DECLS, start, payload.pos() - start));
    }

    // Section 7: IND_BLOCKS
    {
        let start = payload.pos();
        let nb = u32::try_from(arena.inductive_blocks.len())
            .map_err(|_| corrupt("inductive_blocks exceed u32"))?;
        payload.push_u32(nb)?;
        for &span in &arena.inductive_blocks {
            payload.push_u32(span.types_start)?;
            payload.push_u32(span.types_end)?;
            payload.push_u32(span.ctors_start)?;
            payload.push_u32(span.ctors_end)?;
            payload.push_u32(span.recs_start)?;
            payload.push_u32(span.recs_end)?;
        }
        toc.push((SEC_IND_BLOCKS, start, payload.pos() - start));
    }

    // Section 8: EXTRA_THEOREMS
    {
        let start = payload.pos();
        let ne = u32::try_from(arena.extra_theorems.len())
            .map_err(|_| corrupt("extra_theorems exceed u32"))?;
        payload.push_u32(ne)?;
        for d in &arena.extra_theorems {
            payload.push_decl(d)?;
        }
        toc.push((SEC_EXTRA_THEOREMS, start, payload.pos() - start));
    }

    Ok(toc)
}

fn validate_encode_inputs(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    stripe_size: usize,
) -> Result<u32, KernelError> {
    if !(MIN_SNAPSHOT_STRIPE_SIZE..=MAX_SNAPSHOT_STRIPE_SIZE).contains(&stripe_size) {
        return Err(corrupt("invalid snapshot stripe size"));
    }
    if arena.expr_hot.len() != arena.expr_uses.len() {
        return Err(corrupt(
            "arena expr_hot/expr_uses mismatch during snapshot encode",
        ));
    }
    if arena.decls.len() != arena.decl_meta.len() {
        return Err(corrupt(
            "arena decls/decl_meta mismatch during snapshot encode",
        ));
    }
    let mut flags = opts.flags & KNOWN_SNAPSHOT_FLAGS_MASK;
    if arena.is_uninterned_exprs() {
        flags |= SNAPSHOT_FLAG_UNINTERNED_EXPRS;
    }
    Ok(flags)
}

struct EncodedHeader {
    toc_bytes: Vec<u8>,
    header_prefix: [u8; 48],
    merkle_root: [u8; 32],
}

fn build_toc_and_header(
    flags: u32,
    policy: CheckPolicy,
    stripe_size: usize,
    verified_decl_len: usize,
    payload_len: u64,
    toc: &[(u32, u64, u64)],
    stripes: &[[u8; 32]],
) -> Result<EncodedHeader, KernelError> {
    let stripe_count =
        u32::try_from(stripes.len()).map_err(|_| corrupt("stripe count exceeds u32"))?;
    let mut toc_bytes = Vec::with_capacity(toc.len() * TOC_ENTRY_LEN);
    for &(sec_id, off, len) in toc {
        toc_bytes.extend_from_slice(&sec_id.to_le_bytes());
        toc_bytes.extend_from_slice(&off.to_le_bytes());
        toc_bytes.extend_from_slice(&len.to_le_bytes());
    }
    let mut header_prefix = [0u8; 48];
    header_prefix[0..8].copy_from_slice(SNAPSHOT_MAGIC);
    header_prefix[8..12].copy_from_slice(&SNAPSHOT_FORMAT_VERSION.to_le_bytes());
    header_prefix[12..16].copy_from_slice(&flags.to_le_bytes());
    header_prefix[16..20].copy_from_slice(&policy_to_u32(policy).to_le_bytes());
    header_prefix[20..24].copy_from_slice(&(stripe_size as u32).to_le_bytes());
    header_prefix[24..32].copy_from_slice(&(verified_decl_len as u64).to_le_bytes());
    header_prefix[32..40].copy_from_slice(&payload_len.to_le_bytes());
    header_prefix[40..44].copy_from_slice(&(toc.len() as u32).to_le_bytes());
    header_prefix[44..48].copy_from_slice(&stripe_count.to_le_bytes());

    let merkle_root = compute_integrity_root(&header_prefix, &toc_bytes, stripes);
    Ok(EncodedHeader {
        toc_bytes,
        header_prefix,
        merkle_root,
    })
}

fn encode_snapshot_bytes_with_stripe_size(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    stripe_size: usize,
) -> Result<(Vec<u8>, SnapshotMeta), KernelError> {
    let flags = validate_encode_inputs(arena, opts, stripe_size)?;
    let est_payload = arena
        .expr_hot
        .len()
        .saturating_mul(18)
        .saturating_add(arena.decls.len().saturating_mul(64))
        .saturating_add(4096);
    let mut payload = Writer::with_capacity(est_payload);
    let toc = write_snapshot_sections(&mut payload, arena, opts)?;

    let payload_bytes = payload.sink.buf;
    let payload_len = payload_bytes.len() as u64;
    let stripes = compute_stripe_digests(&payload_bytes, stripe_size, opts.threads);
    let EncodedHeader {
        toc_bytes,
        header_prefix,
        merkle_root,
    } = build_toc_and_header(
        flags,
        opts.policy,
        stripe_size,
        arena.decls.len(),
        payload_len,
        &toc,
        &stripes,
    )?;

    let total_size = HEADER_LEN + toc_bytes.len() + stripes.len() * 32 + payload_bytes.len();
    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(&header_prefix);
    out.extend_from_slice(&merkle_root);
    out.extend_from_slice(&toc_bytes);
    for d in &stripes {
        out.extend_from_slice(d);
    }
    out.extend_from_slice(&payload_bytes);

    let meta = SnapshotMeta {
        policy: opts.policy,
        flags,
        verified_decl_len: arena.decls.len(),
        modules: opts.modules.to_vec(),
        provenance: opts.provenance.to_vec(),
        merkle_root_hex: digest_to_hex(&merkle_root),
        stripe_count: stripes.len(),
        payload_bytes: payload_len,
    };
    Ok((out, meta))
}

struct ParsedHeader {
    flags: u32,
    policy: CheckPolicy,
    stripe_size: usize,
    verified_decl_len: u64,
    payload_len_u64: u64,
    payload_len: usize,
    toc_count: usize,
    stripe_count: usize,
    toc_start: usize,
    stripes_start: usize,
    payload_start: usize,
    expected_total: u64,
    header_prefix: [u8; 48],
    recorded_root: [u8; 32],
}

fn parse_snapshot_header(
    hdr: &[u8; HEADER_LEN],
    total_len: u64,
) -> Result<ParsedHeader, KernelError> {
    if total_len > MAX_SNAPSHOT_BYTES {
        return Err(corrupt("snapshot exceeds maximum allowed byte size"));
    }
    if &hdr[0..8] != SNAPSHOT_MAGIC {
        return Err(corrupt("invalid snapshot magic (expected FLKSNAP\\x01)"));
    }
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if version != SNAPSHOT_FORMAT_VERSION {
        return Err(corrupt(format!(
            "unsupported snapshot format version {version} (expected {SNAPSHOT_FORMAT_VERSION})"
        )));
    }
    let flags = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    if (flags & !KNOWN_SNAPSHOT_FLAGS_MASK) != 0 {
        return Err(corrupt(format!("unknown snapshot flags 0x{flags:x}")));
    }
    let policy = u32_to_policy(u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]))?;
    let stripe_size = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
    if !(MIN_SNAPSHOT_STRIPE_SIZE..=MAX_SNAPSHOT_STRIPE_SIZE).contains(&stripe_size) {
        return Err(corrupt(format!(
            "invalid snapshot stripe size {stripe_size} (must be in {MIN_SNAPSHOT_STRIPE_SIZE}..={MAX_SNAPSHOT_STRIPE_SIZE})"
        )));
    }
    let verified_decl_len = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    let payload_len_u64 = u64::from_le_bytes([
        hdr[32], hdr[33], hdr[34], hdr[35], hdr[36], hdr[37], hdr[38], hdr[39],
    ]);
    let toc_count = u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]) as usize;
    let stripe_count = u32::from_le_bytes([hdr[44], hdr[45], hdr[46], hdr[47]]) as usize;

    if toc_count == 0 || toc_count > 32 {
        return Err(corrupt(format!("invalid snapshot TOC count {toc_count}")));
    }
    let payload_len = usize::try_from(payload_len_u64)
        .map_err(|_| corrupt("snapshot payload length overflow"))?;
    let expected_stripes = payload_len.div_ceil(stripe_size).max(1);
    if expected_stripes > MAX_SNAPSHOT_STRIPES {
        return Err(corrupt(format!(
            "snapshot stripe count {expected_stripes} exceeds maximum {MAX_SNAPSHOT_STRIPES}"
        )));
    }
    if stripe_count != expected_stripes {
        return Err(corrupt(format!(
            "snapshot stripe count {stripe_count} does not match expected {expected_stripes}"
        )));
    }
    let toc_bytes_len = toc_count
        .checked_mul(TOC_ENTRY_LEN)
        .ok_or_else(|| corrupt("snapshot TOC size overflow"))?;
    let stripes_bytes_len = stripe_count
        .checked_mul(32)
        .ok_or_else(|| corrupt("snapshot stripe table overflow"))?;
    let toc_start = HEADER_LEN;
    let stripes_start = toc_start
        .checked_add(toc_bytes_len)
        .ok_or_else(|| corrupt("snapshot offset overflow"))?;
    let payload_start = stripes_start
        .checked_add(stripes_bytes_len)
        .ok_or_else(|| corrupt("snapshot offset overflow"))?;
    let expected_total = (payload_start as u64)
        .checked_add(payload_len_u64)
        .ok_or_else(|| corrupt("snapshot total size overflow"))?;
    if total_len != expected_total {
        return Err(corrupt(format!(
            "snapshot byte length {total_len} does not match header total {expected_total}"
        )));
    }
    let mut header_prefix = [0u8; 48];
    header_prefix.copy_from_slice(&hdr[0..48]);
    let mut recorded_root = [0u8; 32];
    recorded_root.copy_from_slice(&hdr[48..80]);

    Ok(ParsedHeader {
        flags,
        policy,
        stripe_size,
        verified_decl_len,
        payload_len_u64,
        payload_len,
        toc_count,
        stripe_count,
        toc_start,
        stripes_start,
        payload_start,
        expected_total,
        header_prefix,
        recorded_root,
    })
}

fn parse_toc_spans(
    toc_slice: &[u8],
    toc_count: usize,
    payload_len: usize,
) -> Result<[Option<(usize, usize)>; NUM_SECTIONS + 1], KernelError> {
    let mut sec_spans: [Option<(usize, usize)>; NUM_SECTIONS + 1] = [None; NUM_SECTIONS + 1];
    let mut toc_reader = Reader::new(toc_slice);
    for _ in 0..toc_count {
        let sec_id = toc_reader.read_u32()? as usize;
        let off_u64 = toc_reader.read_u64()?;
        let len_u64 = toc_reader.read_u64()?;
        if sec_id == 0 || sec_id > NUM_SECTIONS {
            return Err(corrupt(format!("unknown snapshot section id {sec_id}")));
        }
        if sec_spans[sec_id].is_some() {
            return Err(corrupt(format!("duplicate snapshot section id {sec_id}")));
        }
        let off = usize::try_from(off_u64).map_err(|_| corrupt("section offset overflow"))?;
        let len = usize::try_from(len_u64).map_err(|_| corrupt("section length overflow"))?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| corrupt("section end overflow"))?;
        if end > payload_len {
            return Err(corrupt(format!("snapshot section {sec_id} out of bounds")));
        }
        sec_spans[sec_id] = Some((off, len));
    }
    Ok(sec_spans)
}

fn decode_sec_metadata<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<(Vec<String>, Vec<SnapshotInputProvenance>), KernelError> {
    let nm = r.read_u32()? as usize;
    let mut modules = r.alloc_vec(nm, 4)?;
    for _ in 0..nm {
        modules.push(r.read_string()?);
    }
    let np = r.read_u32()? as usize;
    let mut provenance = r.alloc_vec(np, 24)?;
    for _ in 0..np {
        let module = r.read_string()?;
        let kind = r.read_string()?;
        let ext = r.read_string()?;
        let p_bytes = r.read_u64()?;
        let sha256 = r.read_string()?;
        provenance.push(SnapshotInputProvenance {
            module,
            kind,
            ext,
            bytes: p_bytes,
            sha256,
        });
    }
    r.finish()?;
    Ok((modules, provenance))
}

fn decode_sec_names<S: SnapSource>(r: &mut Reader<S>) -> Result<Vec<NameNode>, KernelError> {
    let n = r.read_u32()? as usize;
    let mut out = r.alloc_vec(n, 1)?;
    for _ in 0..n {
        match r.read_u8()? {
            0 => out.push(NameNode::Anonymous),
            1 => {
                let parent = NameId(r.read_u32()?);
                let s = r.read_boxed_str()?;
                out.push(NameNode::Str { parent, s });
            }
            2 => {
                let parent = NameId(r.read_u32()?);
                let num = r.read_u64()?;
                out.push(NameNode::Num { parent, n: num });
            }
            t => return Err(corrupt(format!("invalid NameNode tag {t}"))),
        }
    }
    r.finish()?;
    Ok(out)
}

fn decode_sec_levels<S: SnapSource>(r: &mut Reader<S>) -> Result<Vec<LevelNode>, KernelError> {
    let n = r.read_u32()? as usize;
    let mut out = r.alloc_vec(n, 1)?;
    for _ in 0..n {
        match r.read_u8()? {
            0 => out.push(LevelNode::Zero),
            1 => out.push(LevelNode::Succ(LevelId(r.read_u32()?))),
            2 => {
                let a = LevelId(r.read_u32()?);
                let b = LevelId(r.read_u32()?);
                out.push(LevelNode::Max(a, b));
            }
            3 => {
                let a = LevelId(r.read_u32()?);
                let b = LevelId(r.read_u32()?);
                out.push(LevelNode::IMax(a, b));
            }
            4 => out.push(LevelNode::Param(NameId(r.read_u32()?))),
            t => return Err(corrupt(format!("invalid LevelNode tag {t}"))),
        }
    }
    r.finish()?;
    Ok(out)
}

fn decode_sec_exprs<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<(Vec<ExprHot>, Vec<u16>), KernelError> {
    let n = r.read_u32()? as usize;
    let mut hot = r.alloc_vec(n, 18)?;
    let mut uses = r.alloc_vec(n, 18)?;
    for _ in 0..n {
        let tag = u8_to_tag(r.read_u8()?)?;
        let eflags = r.read_u8()?;
        let loose_bvar_range = r.read_u16()?;
        let a = r.read_u32()?;
        let b = r.read_u32()?;
        let c = r.read_u32()?;
        hot.push(ExprHot {
            tag,
            flags: eflags,
            loose_bvar_range,
            a,
            b,
            c,
        });
    }
    for _ in 0..n {
        uses.push(r.read_u16()?);
    }
    r.finish()?;
    Ok((hot, uses))
}

struct DecodedColdTables {
    binders: Vec<ColdBinder>,
    levels: Vec<LevelId>,
    bignats: Vec<BigUint>,
    strings: Vec<Box<str>>,
}

fn decode_sec_cold<S: SnapSource>(r: &mut Reader<S>) -> Result<DecodedColdTables, KernelError> {
    let nb = r.read_u32()? as usize;
    let mut binders = r.alloc_vec(nb, 5)?;
    for _ in 0..nb {
        let name = NameId(r.read_u32()?);
        let info = u8_to_binder_info(r.read_u8()?)?;
        binders.push(ColdBinder { name, info });
    }

    let nl = r.read_u32()? as usize;
    let mut clevels = r.alloc_vec(nl, 4)?;
    for _ in 0..nl {
        clevels.push(LevelId(r.read_u32()?));
    }

    let nbig = r.read_u32()? as usize;
    let mut bignats = r.alloc_vec(nbig, 4)?;
    for _ in 0..nbig {
        let raw = r.read_bytes_into_scratch()?;
        bignats.push(BigUint::from_bytes_be(raw));
    }

    let ns = r.read_u32()? as usize;
    let mut strings = r.alloc_vec(ns, 4)?;
    for _ in 0..ns {
        strings.push(r.read_boxed_str()?);
    }
    r.finish()?;
    Ok(DecodedColdTables {
        binders,
        levels: clevels,
        bignats,
        strings,
    })
}

fn decode_sec_decls<S: SnapSource>(
    r: &mut Reader<S>,
    verified_decl_len: u64,
) -> Result<(Vec<Decl>, Vec<DeclMeta>), KernelError> {
    let nd = r.read_u32()? as usize;
    let mut ds = r.alloc_vec(nd, 16)?;
    let mut ms = r.alloc_vec(nd, 16)?;
    for _ in 0..nd {
        let d = r.read_decl()?;
        let lam_arity = r.read_u16()?;
        let used_args = r.read_u64()?;
        let body_head = NameId(r.read_u32()?);
        ds.push(d);
        ms.push(DeclMeta {
            lam_arity,
            used_args,
            body_head,
        });
    }
    r.finish()?;
    if ds.len() as u64 != verified_decl_len {
        return Err(corrupt(format!(
            "snapshot decl count {} does not match header verified_decl_len {verified_decl_len}",
            ds.len()
        )));
    }
    Ok((ds, ms))
}

fn decode_sec_ind_blocks<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<Vec<InductiveBlockSpan>, KernelError> {
    let nb = r.read_u32()? as usize;
    let mut out = r.alloc_vec(nb, 24)?;
    for _ in 0..nb {
        out.push(InductiveBlockSpan {
            types_start: r.read_u32()?,
            types_end: r.read_u32()?,
            ctors_start: r.read_u32()?,
            ctors_end: r.read_u32()?,
            recs_start: r.read_u32()?,
            recs_end: r.read_u32()?,
        });
    }
    r.finish()?;
    Ok(out)
}

fn decode_sec_extra_theorems<S: SnapSource>(r: &mut Reader<S>) -> Result<Vec<Decl>, KernelError> {
    let ne = r.read_u32()? as usize;
    let mut out = r.alloc_vec(ne, 12)?;
    for _ in 0..ne {
        out.push(r.read_decl()?);
    }
    r.finish()?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn assemble_loaded_snapshot(
    hdr: &ParsedHeader,
    modules: Vec<String>,
    provenance: Vec<SnapshotInputProvenance>,
    names: Vec<NameNode>,
    levels: Vec<LevelNode>,
    expr_hot: Vec<ExprHot>,
    expr_uses: Vec<u16>,
    cold_binders: Vec<ColdBinder>,
    cold_levels: Vec<LevelId>,
    cold_bignats: Vec<BigUint>,
    cold_strings: Vec<Box<str>>,
    decls: Vec<Decl>,
    decl_meta: Vec<DeclMeta>,
    inductive_blocks: Vec<InductiveBlockSpan>,
    extra_theorems: Vec<Decl>,
) -> Result<LoadedSnapshot, KernelError> {
    let arena = GlobalArena::from_snapshot_parts(SnapshotArenaParts {
        names,
        levels,
        expr_hot,
        expr_uses,
        cold_binders,
        cold_levels,
        cold_bignats,
        cold_strings,
        decls,
        decl_meta,
        inductive_blocks,
        extra_theorems,
        uninterned_exprs: (hdr.flags & SNAPSHOT_FLAG_UNINTERNED_EXPRS) != 0,
    })?;
    let meta = SnapshotMeta {
        policy: hdr.policy,
        flags: hdr.flags,
        verified_decl_len: arena.decls.len(),
        modules,
        provenance,
        merkle_root_hex: digest_to_hex(&hdr.recorded_root),
        stripe_count: hdr.stripe_count,
        payload_bytes: hdr.payload_len_u64,
    };
    Ok(LoadedSnapshot { arena, meta })
}

/// Verify the unkeyed SHA-256 integrity root and all striped SHA-256 digests, then
/// bounds-check and reconstruct a `GlobalArena` from a `FLKSNAP\x01` buffer.
///
/// Note: `.flksnap` provides unkeyed integrity against corruption/truncation, not cryptographic
/// authentication against a maliciously re-hashed snapshot.
pub fn decode_snapshot_bytes(bytes: &[u8], threads: usize) -> Result<LoadedSnapshot, KernelError> {
    if bytes.len() < HEADER_LEN {
        return Err(corrupt("snapshot truncated before header"));
    }
    let mut hdr_bytes = [0u8; HEADER_LEN];
    hdr_bytes.copy_from_slice(&bytes[..HEADER_LEN]);
    let hdr = parse_snapshot_header(&hdr_bytes, bytes.len() as u64)?;

    // 1. Verify header + TOC + stripe digest table against unkeyed integrity root FIRST.
    let toc_slice = &bytes[hdr.toc_start..hdr.stripes_start];
    let stripes_slice = &bytes[hdr.stripes_start..hdr.payload_start];
    let mut recorded_stripes = Vec::new();
    recorded_stripes
        .try_reserve_exact(hdr.stripe_count)
        .map_err(|_| corrupt("snapshot stripe table allocation failed"))?;
    for &d in stripes_slice.as_chunks::<32>().0 {
        recorded_stripes.push(d);
    }

    let actual_root = compute_integrity_root(&hdr.header_prefix, toc_slice, &recorded_stripes);
    if actual_root != hdr.recorded_root {
        return Err(corrupt(
            "snapshot integrity root verification failed (corrupted or modified header/TOC/stripes)",
        ));
    }

    // 2. Verify all 16 MiB payload stripes in parallel BEFORE deserializing any section!
    let payload_slice = &bytes[hdr.payload_start..hdr.expected_total as usize];
    let actual_stripes = compute_stripe_digests(payload_slice, hdr.stripe_size, threads);
    if actual_stripes != recorded_stripes {
        return Err(corrupt(
            "snapshot payload stripe SHA-256 verification failed (corrupted or tampered payload)",
        ));
    }

    // 3. Parse and validate TOC section spans.
    let sec_spans = parse_toc_spans(toc_slice, hdr.toc_count, hdr.payload_len)?;
    let section = |id: usize| -> Result<&[u8], KernelError> {
        let (off, len) = sec_spans[id]
            .ok_or_else(|| corrupt(format!("missing required snapshot section {id}")))?;
        Ok(&payload_slice[off..off + len])
    };

    let (modules, provenance) =
        decode_sec_metadata(&mut Reader::new(section(SEC_METADATA as usize)?))?;
    let names = decode_sec_names(&mut Reader::new(section(SEC_NAMES as usize)?))?;
    let levels = decode_sec_levels(&mut Reader::new(section(SEC_LEVELS as usize)?))?;
    let (expr_hot, expr_uses) = decode_sec_exprs(&mut Reader::new(section(SEC_EXPRS as usize)?))?;
    let cold = decode_sec_cold(&mut Reader::new(section(SEC_COLD as usize)?))?;
    let (cold_binders, cold_levels, cold_bignats, cold_strings) =
        (cold.binders, cold.levels, cold.bignats, cold.strings);
    let (decls, decl_meta) = decode_sec_decls(
        &mut Reader::new(section(SEC_DECLS as usize)?),
        hdr.verified_decl_len,
    )?;
    let inductive_blocks =
        decode_sec_ind_blocks(&mut Reader::new(section(SEC_IND_BLOCKS as usize)?))?;
    let extra_theorems =
        decode_sec_extra_theorems(&mut Reader::new(section(SEC_EXTRA_THEOREMS as usize)?))?;

    assemble_loaded_snapshot(
        &hdr,
        modules,
        provenance,
        names,
        levels,
        expr_hot,
        expr_uses,
        cold_binders,
        cold_levels,
        cold_bignats,
        cold_strings,
        decls,
        decl_meta,
        inductive_blocks,
        extra_theorems,
    )
}

// =============================================================================
// Native Streaming File I/O & Input Provenance Verification
// =============================================================================

#[cfg(feature = "native-io")]
fn create_atomic_temp_file(path: &Path) -> Result<(PathBuf, File), KernelError> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !parent.is_dir() {
        return Err(KernelError::new(
            "SNAPSHOT_IO",
            format!(
                "output parent directory does not exist: {}",
                parent.display()
            ),
        ));
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("invalid snapshot output path: {}", path.display()),
            )
        })?;
    loop {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => return Ok((tmp_path, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    format!(
                        "failed to create temporary snapshot {}: {e}",
                        tmp_path.display()
                    ),
                ));
            }
        }
    }
}

/// Atomically save a verified `GlobalArena` to a `.flksnap` file on disk using bounded
/// streaming I/O (<= 64 MiB temporary stripe buffer, avoiding the 3x full-payload RAM spike).
#[cfg(feature = "native-io")]
pub fn save_snapshot_file(
    path: &Path,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
) -> Result<SnapshotMeta, KernelError> {
    save_snapshot_file_with_stripe_size(path, arena, opts, SNAPSHOT_STRIPE_SIZE)
}

#[cfg(feature = "native-io")]
fn save_snapshot_file_with_stripe_size(
    path: &Path,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    stripe_size: usize,
) -> Result<SnapshotMeta, KernelError> {
    let flags = validate_encode_inputs(arena, opts, stripe_size)?;

    // Pass 1: Zero-allocation exact size & TOC measurement.
    let mut counter = Writer::new(CountingSink { written: 0 });
    let expected_toc = write_snapshot_sections(&mut counter, arena, opts)?;
    let payload_len = counter.pos();
    let payload_len_usize =
        usize::try_from(payload_len).map_err(|_| corrupt("snapshot payload length overflow"))?;
    let expected_stripes = payload_len_usize.div_ceil(stripe_size).max(1);
    let toc_bytes_len = expected_toc.len() * TOC_ENTRY_LEN;
    let prefix_len = HEADER_LEN + toc_bytes_len + expected_stripes * 32;
    let total_size = (prefix_len as u64)
        .checked_add(payload_len)
        .ok_or_else(|| corrupt("snapshot total size overflow"))?;
    if total_size > MAX_SNAPSHOT_BYTES {
        return Err(corrupt("snapshot exceeds maximum allowed byte size"));
    }

    let (tmp_path, mut file) = create_atomic_temp_file(path)?;
    let write_res: Result<SnapshotMeta, KernelError> = (|| {
        // Reserve header + TOC + stripe-digest prefix; stream payload directly starting at `prefix_len`.
        file.seek(SeekFrom::Start(prefix_len as u64)).map_err(|e| {
            KernelError::new("SNAPSHOT_IO", format!("failed to seek snapshot file: {e}"))
        })?;
        let (toc, actual_payload_len, stripes) = {
            let mut streaming = Writer::new(StreamingStripeSink::new(
                &mut file,
                stripe_size,
                opts.threads,
            ));
            let toc = write_snapshot_sections(&mut streaming, arena, opts)?;
            let actual_payload_len = streaming.pos();
            let stripes = streaming.sink.finish()?;
            (toc, actual_payload_len, stripes)
        };
        if actual_payload_len != payload_len
            || stripes.len() != expected_stripes
            || toc != expected_toc
        {
            return Err(corrupt("snapshot streaming length mismatch"));
        }

        let EncodedHeader {
            toc_bytes,
            header_prefix,
            merkle_root,
        } = build_toc_and_header(
            flags,
            opts.policy,
            stripe_size,
            arena.decls.len(),
            payload_len,
            &toc,
            &stripes,
        )?;
        file.seek(SeekFrom::Start(0)).map_err(|e| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed to rewind snapshot header: {e}"),
            )
        })?;
        {
            let mut hdr_out = BufWriter::with_capacity(prefix_len.min(256 * 1024), &mut file);
            hdr_out.write_all(&header_prefix).map_err(|e| {
                KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed to write snapshot header: {e}"),
                )
            })?;
            hdr_out.write_all(&merkle_root).map_err(|e| {
                KernelError::new("SNAPSHOT_IO", format!("failed to write snapshot root: {e}"))
            })?;
            hdr_out.write_all(&toc_bytes).map_err(|e| {
                KernelError::new("SNAPSHOT_IO", format!("failed to write snapshot TOC: {e}"))
            })?;
            for d in &stripes {
                hdr_out.write_all(d).map_err(|e| {
                    KernelError::new(
                        "SNAPSHOT_IO",
                        format!("failed to write snapshot stripes: {e}"),
                    )
                })?;
            }
            hdr_out.flush().map_err(|e| {
                KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed to flush snapshot header: {e}"),
                )
            })?;
        }
        file.sync_all().map_err(|e| {
            KernelError::new("SNAPSHOT_IO", format!("failed to sync snapshot file: {e}"))
        })?;

        Ok(SnapshotMeta {
            policy: opts.policy,
            flags,
            verified_decl_len: arena.decls.len(),
            modules: opts.modules.to_vec(),
            provenance: opts.provenance.to_vec(),
            merkle_root_hex: digest_to_hex(&merkle_root),
            stripe_count: stripes.len(),
            payload_bytes: payload_len,
        })
    })();
    drop(file);
    let meta = match write_res {
        Ok(m) => m,
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
    };
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(KernelError::new(
            "SNAPSHOT_IO",
            format!(
                "failed to rename temporary snapshot {} -> {}: {e}",
                tmp_path.display(),
                path.display()
            ),
        ));
    }
    Ok(meta)
}

/// Safely open and single-pass stream-verify/reconstruct a `.flksnap` snapshot file on disk.
///
/// Every payload byte is read once through `VerifyingStripeReader`, hashing inline against the
/// recorded per-stripe SHA-256 digests to eliminate verify-then-read TOCTOU overwrite windows
/// without buffering a redundant full-file copy in RAM.
#[cfg(feature = "native-io")]
pub fn load_snapshot_file(path: &Path, threads: usize) -> Result<LoadedSnapshot, KernelError> {
    let _ = threads;
    let (loaded, _bytes, _sha) = load_snapshot_file_inner(path, false)?;
    Ok(loaded)
}

/// Like [`load_snapshot_file`], additionally returning the exact `(file_bytes, file_sha256_hex)`
/// computed over the exact bytes streamed in the same single pass (zero second read / zero TOCTOU).
#[cfg(feature = "native-io")]
pub fn load_snapshot_file_with_digest(
    path: &Path,
    threads: usize,
) -> Result<(LoadedSnapshot, u64, String), KernelError> {
    let _ = threads;
    let (loaded, bytes, sha_opt) = load_snapshot_file_inner(path, true)?;
    let sha = sha_opt.expect("full digest requested");
    Ok((loaded, bytes, sha))
}

#[cfg(feature = "native-io")]
fn load_snapshot_file_inner(
    path: &Path,
    compute_full_digest: bool,
) -> Result<(LoadedSnapshot, u64, Option<String>), KernelError> {
    let (mut file, file_meta) = open_regular_file_nofollow(path, "SNAPSHOT_IO")?;
    let total_len = file_meta.len();
    if total_len > MAX_SNAPSHOT_BYTES {
        return Err(corrupt("snapshot exceeds maximum allowed byte size"));
    }
    if total_len < HEADER_LEN as u64 {
        return Err(corrupt("snapshot truncated before header"));
    }
    let mut hdr_bytes = [0u8; HEADER_LEN];
    file.read_exact(&mut hdr_bytes).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            corrupt("snapshot truncated before header")
        } else {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed reading snapshot header: {e}"),
            )
        }
    })?;
    let hdr = parse_snapshot_header(&hdr_bytes, total_len)?;

    let prefix_meta_len = hdr.payload_start - HEADER_LEN;
    let mut prefix_meta = Vec::new();
    prefix_meta
        .try_reserve_exact(prefix_meta_len)
        .map_err(|_| corrupt("snapshot TOC/stripe allocation failed"))?;
    prefix_meta.resize(prefix_meta_len, 0);
    file.read_exact(&mut prefix_meta).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            corrupt("snapshot truncated before TOC/stripes")
        } else {
            KernelError::new("SNAPSHOT_IO", format!("failed reading snapshot TOC: {e}"))
        }
    })?;
    let toc_len = hdr.stripes_start - hdr.toc_start;
    let toc_slice = &prefix_meta[..toc_len];
    let stripes_slice = &prefix_meta[toc_len..];
    let mut recorded_stripes = Vec::new();
    recorded_stripes
        .try_reserve_exact(hdr.stripe_count)
        .map_err(|_| corrupt("snapshot stripe table allocation failed"))?;
    for &d in stripes_slice.as_chunks::<32>().0 {
        recorded_stripes.push(d);
    }

    // 1. Verify header + TOC + stripe digest table against unkeyed integrity root FIRST.
    let actual_root = compute_integrity_root(&hdr.header_prefix, toc_slice, &recorded_stripes);
    if actual_root != hdr.recorded_root {
        return Err(corrupt(
            "snapshot integrity root verification failed (corrupted or modified header/TOC/stripes)",
        ));
    }

    // 2. Parse TOC spans and enforce non-overlapping ascending order so every payload byte can be
    //    decoded and stripe-hashed in a single forward pass with zero seeks and zero TOCTOU.
    let sec_spans = parse_toc_spans(toc_slice, hdr.toc_count, hdr.payload_len)?;
    let mut ordered: [(usize, usize, u32); NUM_SECTIONS] = [(0, 0, 0); NUM_SECTIONS];
    for id in 1..=NUM_SECTIONS {
        let (off, len) = sec_spans[id]
            .ok_or_else(|| corrupt(format!("missing required snapshot section {id}")))?;
        ordered[id - 1] = (off, len, id as u32);
    }
    ordered.sort_by_key(|&(off, _, id)| (off, id));
    let mut prev_end = 0usize;
    for &(off, len, id) in &ordered {
        if off < prev_end {
            return Err(corrupt(format!(
                "overlapping snapshot TOC span for section {id}"
            )));
        }
        prev_end = off + len;
    }

    let full_hasher = compute_full_digest.then(|| {
        let mut h = Sha256::new();
        h.update(&hdr_bytes);
        h.update(&prefix_meta);
        h
    });

    // 3. Single-pass streaming decode + inline per-stripe SHA-256 verification.
    let br = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut verifier = VerifyingStripeReader::new(
        br,
        recorded_stripes,
        hdr.stripe_size,
        hdr.payload_len,
        full_hasher,
    );

    let mut modules_and_prov: Option<(Vec<String>, Vec<SnapshotInputProvenance>)> = None;
    let mut names: Option<Vec<NameNode>> = None;
    let mut levels: Option<Vec<LevelNode>> = None;
    let mut exprs: Option<(Vec<ExprHot>, Vec<u16>)> = None;
    let mut cold_opt: Option<DecodedColdTables> = None;
    let mut decls_opt: Option<(Vec<Decl>, Vec<DeclMeta>)> = None;
    let mut inductive_blocks: Option<Vec<InductiveBlockSpan>> = None;
    let mut extra_theorems: Option<Vec<Decl>> = None;

    for &(off, len, sec_id) in &ordered {
        if off > verifier.bytes_read {
            let gap = off - verifier.bytes_read;
            verifier.skip_and_hash(gap)?;
        }
        match sec_id {
            SEC_METADATA => {
                modules_and_prov = Some(decode_sec_metadata(&mut Reader::from_source(
                    VerifyingSectionSource::new(&mut verifier, len),
                ))?);
            }
            SEC_NAMES => {
                names = Some(decode_sec_names(&mut Reader::from_source(
                    VerifyingSectionSource::new(&mut verifier, len),
                ))?);
            }
            SEC_LEVELS => {
                levels = Some(decode_sec_levels(&mut Reader::from_source(
                    VerifyingSectionSource::new(&mut verifier, len),
                ))?);
            }
            SEC_EXPRS => {
                exprs = Some(decode_sec_exprs(&mut Reader::from_source(
                    VerifyingSectionSource::new(&mut verifier, len),
                ))?);
            }
            SEC_COLD => {
                cold_opt = Some(decode_sec_cold(&mut Reader::from_source(
                    VerifyingSectionSource::new(&mut verifier, len),
                ))?);
            }
            SEC_DECLS => {
                decls_opt = Some(decode_sec_decls(
                    &mut Reader::from_source(VerifyingSectionSource::new(&mut verifier, len)),
                    hdr.verified_decl_len,
                )?);
            }
            SEC_IND_BLOCKS => {
                inductive_blocks = Some(decode_sec_ind_blocks(&mut Reader::from_source(
                    VerifyingSectionSource::new(&mut verifier, len),
                ))?);
            }
            SEC_EXTRA_THEOREMS => {
                extra_theorems = Some(decode_sec_extra_theorems(&mut Reader::from_source(
                    VerifyingSectionSource::new(&mut verifier, len),
                ))?);
            }
            _ => unreachable!("validated section id 1..=NUM_SECTIONS"),
        }
    }

    // Complete stripe hashing through payload end and reject any concurrent trailing bytes.
    let full_sha = verifier.finish()?.map(|dig| digest_to_hex(&dig));

    let (modules, provenance) = modules_and_prov.expect("SEC_METADATA decoded");
    let names = names.expect("SEC_NAMES decoded");
    let levels = levels.expect("SEC_LEVELS decoded");
    let (expr_hot, expr_uses) = exprs.expect("SEC_EXPRS decoded");
    let cold = cold_opt.expect("SEC_COLD decoded");
    let (decls, decl_meta) = decls_opt.expect("SEC_DECLS decoded");
    let inductive_blocks = inductive_blocks.expect("SEC_IND_BLOCKS decoded");
    let extra_theorems = extra_theorems.expect("SEC_EXTRA_THEOREMS decoded");

    let loaded = assemble_loaded_snapshot(
        &hdr,
        modules,
        provenance,
        names,
        levels,
        expr_hot,
        expr_uses,
        cold.binders,
        cold.levels,
        cold.bignats,
        cold.strings,
        decls,
        decl_meta,
        inductive_blocks,
        extra_theorems,
    )?;
    Ok((loaded, total_len, full_sha))
}

#[cfg(feature = "native-io")]
fn stream_verify_file_hash(
    mut file: File,
    expected_bytes: u64,
    expected_sha256: &str,
    module: &str,
    ext: &str,
    max_file_bytes: u64,
    buf: &mut [u8],
) -> Result<(), KernelError> {
    let meta = file.metadata().map_err(|e| {
        KernelError::new(
            "SNAPSHOT_INPUT_MISSING",
            format!("failed stat on {module}.{ext}: {e}"),
        )
    })?;
    if !meta.is_file() {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_MISSING",
            format!("snapshot input {module} ({ext}) is not a regular file"),
        ));
    }
    let file_len = meta.len();
    if file_len > max_file_bytes {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!("snapshot input {module} ({ext}) exceeds size limit"),
        ));
    }
    if file_len != expected_bytes {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!(
                "snapshot input {module} ({ext}) size mismatch (expected {expected_bytes} bytes)"
            ),
        ));
    }
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    loop {
        match file.read(buf) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n as u64);
                if total > expected_bytes {
                    return Err(KernelError::new(
                        "SNAPSHOT_INPUT_DRIFT",
                        format!(
                            "snapshot input {module} ({ext}) grew during verification (> {expected_bytes} bytes)"
                        ),
                    ));
                }
                hasher.update(&buf[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "SNAPSHOT_INPUT_MISSING",
                    format!("failed reading snapshot input {module} ({ext}): {e}"),
                ));
            }
        }
    }
    if total != expected_bytes {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!(
                "snapshot input {module} ({ext}) size mismatch (expected {expected_bytes} bytes)"
            ),
        ));
    }
    let actual_sha = digest_to_hex(&hasher.finalize());
    if actual_sha != expected_sha256 {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!("snapshot input {module} ({ext}) SHA-256 digest mismatch"),
        ));
    }
    Ok(())
}

#[cfg(all(feature = "native-io", windows))]
fn windows_prefixes_equal(a: std::path::Prefix<'_>, b: std::path::Prefix<'_>) -> bool {
    use std::path::Prefix;
    match (a, b) {
        (
            Prefix::Disk(d1) | Prefix::VerbatimDisk(d1),
            Prefix::Disk(d2) | Prefix::VerbatimDisk(d2),
        ) => d1.eq_ignore_ascii_case(&d2),
        (
            Prefix::UNC(s1, sh1) | Prefix::VerbatimUNC(s1, sh1),
            Prefix::UNC(s2, sh2) | Prefix::VerbatimUNC(s2, sh2),
        ) => {
            s1.to_string_lossy()
                .eq_ignore_ascii_case(&s2.to_string_lossy())
                && sh1
                    .to_string_lossy()
                    .eq_ignore_ascii_case(&sh2.to_string_lossy())
        }
        _ => a == b,
    }
}

#[cfg(feature = "native-io")]
fn canonical_path_within_root(canon_path: &Path, canon_root: &Path) -> bool {
    #[cfg(windows)]
    {
        let mut p_it = canon_path.components();
        let mut r_it = canon_root.components();
        for r_comp in r_it.by_ref() {
            let Some(p_comp) = p_it.next() else {
                return false;
            };
            let matched = match (p_comp, r_comp) {
                (Component::Prefix(p1), Component::Prefix(p2)) => {
                    windows_prefixes_equal(p1.kind(), p2.kind())
                }
                _ => p_comp == r_comp,
            };
            if !matched {
                return false;
            }
        }
        p_it.next().is_some()
    }
    #[cfg(not(windows))]
    {
        canon_path.starts_with(canon_root) && canon_path != canon_root
    }
}

#[cfg(feature = "native-io")]
fn open_confined_kproof_provenance(
    raw: &str,
    canonical_roots: &[PathBuf],
) -> Result<File, KernelError> {
    let unconfined = || {
        KernelError::new(
            "SNAPSHOT_INPUT_UNCONFINED",
            "snapshot .kproof provenance input is missing or outside allowed --kproof-root",
        )
    };
    if canonical_roots.is_empty() || raw.is_empty() || raw.as_bytes().contains(&0) {
        return Err(unconfined());
    }
    let req_path = Path::new(raw);
    let mut has_prefix_or_root = false;
    for comp in req_path.components() {
        match comp {
            Component::ParentDir => return Err(unconfined()),
            Component::Prefix(_) | Component::RootDir => has_prefix_or_root = true,
            Component::CurDir | Component::Normal(_) => {}
        }
    }
    let in_any_root = |resolved: &Path| {
        canonical_roots
            .iter()
            .any(|root| canonical_path_within_root(resolved, root))
    };
    if req_path.is_absolute() {
        let (_resolved, file, _meta) =
            open_regular_file_within_roots(req_path, in_any_root, "SNAPSHOT_INPUT_UNCONFINED")
                .map_err(|_| unconfined())?;
        return Ok(file);
    }
    if has_prefix_or_root {
        return Err(unconfined());
    }
    for root in canonical_roots {
        let candidate = root.join(req_path);
        if let Ok((_resolved, file, _meta)) = open_regular_file_within_roots(
            &candidate,
            |resolved| canonical_path_within_root(resolved, root),
            "SNAPSHOT_INPUT_UNCONFINED",
        ) {
            return Ok(file);
        }
    }
    Err(unconfined())
}

/// Re-hash every `.olean` / `.olean.private` / `.olean.server` file recorded in snapshot
/// provenance against the active `OleanSearchPath`. Any `.kproof` provenance record fails
/// closed because no trusted `--kproof-root` confinement directory was supplied (use
/// `verify_snapshot_inputs_with_roots` to verify snapshots containing `.kproof` provenance).
#[cfg(feature = "native-io")]
pub fn verify_snapshot_inputs(
    provenance: &[SnapshotInputProvenance],
    search: &OleanSearchPath,
    threads: usize,
) -> Result<usize, KernelError> {
    verify_snapshot_inputs_with_roots(provenance, search, &[], threads)
}

/// Re-hash every `.olean` / `.olean.private` / `.olean.server` / `.kproof` file recorded in
/// snapshot provenance against the active `OleanSearchPath` and explicit trusted `kproof_roots`
/// using a shared `ResolveCache` and bounded 64 KiB streaming SHA-256 buffers, failing closed on
/// empty provenance, unconfined `.kproof` paths, mismatched `(kind, ext)` tags, missing files,
/// or digest/size drift.
#[cfg(feature = "native-io")]
pub fn verify_snapshot_inputs_with_roots(
    provenance: &[SnapshotInputProvenance],
    search: &OleanSearchPath,
    kproof_roots: &[PathBuf],
    threads: usize,
) -> Result<usize, KernelError> {
    if provenance.is_empty() {
        return Err(KernelError::new(
            "SNAPSHOT_PROVENANCE_EMPTY",
            "snapshot contains no input provenance records to verify",
        ));
    }

    let mut canonical_kproof_roots = Vec::with_capacity(kproof_roots.len());
    for root in kproof_roots {
        let canon = fs::canonicalize(root).map_err(|e| {
            KernelError::new(
                "SNAPSHOT_INPUT_UNCONFINED",
                format!("invalid --kproof-root {}: {e}", root.display()),
            )
        })?;
        if !canon.is_dir() {
            return Err(KernelError::new(
                "SNAPSHOT_INPUT_UNCONFINED",
                format!("--kproof-root is not a directory: {}", root.display()),
            ));
        }
        canonical_kproof_roots.push(canon);
    }

    let resolve_cache = ResolveCache::new(search);
    let check_one = |p: &SnapshotInputProvenance, buf: &mut [u8]| -> Result<(), KernelError> {
        match (p.kind.as_str(), p.ext.as_str()) {
            ("kproof", "kproof") => {
                let file = open_confined_kproof_provenance(&p.module, &canonical_kproof_roots)?;
                stream_verify_file_hash(
                    file,
                    p.bytes,
                    &p.sha256,
                    "<kproof>",
                    "kproof",
                    DEFAULT_MAX_KPROOF_FILE_BYTES,
                    buf,
                )
            }
            ("olean", "olean") => {
                let (_root, _public_path, pub_file, _pub_len) =
                    resolve_cache.resolve_and_open(&p.module).map_err(|e| {
                        KernelError::new(
                            "SNAPSHOT_INPUT_MISSING",
                            format!(
                                "snapshot input module {} ({}) not found on search path: {e}",
                                p.module, p.ext
                            ),
                        )
                    })?;
                stream_verify_file_hash(
                    pub_file,
                    p.bytes,
                    &p.sha256,
                    &p.module,
                    &p.ext,
                    DEFAULT_MAX_OLEAN_FILE_BYTES,
                    buf,
                )
            }
            ("olean_private", "olean.private") | ("olean_server", "olean.server") => {
                let (_root, public_path, pub_file, _pub_len) =
                    resolve_cache.resolve_and_open(&p.module).map_err(|e| {
                        KernelError::new(
                            "SNAPSHOT_INPUT_MISSING",
                            format!(
                                "snapshot input module {} ({}) not found on search path: {e}",
                                p.module, p.ext
                            ),
                        )
                    })?;
                drop(pub_file);
                let Some((file, _)) = open_sibling(&public_path, &p.ext).map_err(|e| {
                    KernelError::new(
                        "SNAPSHOT_INPUT_MISSING",
                        format!("failed opening {} for {}: {e}", p.ext, p.module),
                    )
                })?
                else {
                    return Err(KernelError::new(
                        "SNAPSHOT_INPUT_MISSING",
                        format!(
                            "snapshot input sidecar {}.{} missing on disk",
                            p.module, p.ext
                        ),
                    ));
                };
                stream_verify_file_hash(
                    file,
                    p.bytes,
                    &p.sha256,
                    &p.module,
                    &p.ext,
                    DEFAULT_MAX_OLEAN_FILE_BYTES,
                    buf,
                )
            }
            (kind, ext) => Err(KernelError::new(
                "SNAPSHOT_INPUT_DRIFT",
                format!("unsupported snapshot provenance ({kind:?}, {ext:?})"),
            )),
        }
    };

    let eff = threads.clamp(1, 64).min(provenance.len());
    if eff <= 1 {
        let mut buf = vec![0u8; 64 * 1024];
        for p in provenance {
            check_one(p, &mut buf)?;
        }
        return Ok(provenance.len());
    }

    let next = AtomicUsize::new(0);
    let first_err: Mutex<Option<(usize, KernelError)>> = Mutex::new(None);
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(eff);
        for _ in 0..eff {
            let next = &next;
            let first_err = &first_err;
            let check_one = &check_one;
            joins.push(scope.spawn(move || {
                let mut buf = vec![0u8; 64 * 1024];
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= provenance.len() {
                        break;
                    }
                    if first_err.lock().expect("err lock").is_some() {
                        break;
                    }
                    if let Err(err) = check_one(&provenance[idx], &mut buf) {
                        let mut guard = first_err.lock().expect("err lock");
                        if guard.as_ref().is_none_or(|(prev, _)| idx < *prev) {
                            *guard = Some((idx, err));
                        }
                        break;
                    }
                }
            }));
        }
        let mut panic_payload = None;
        for j in joins {
            if let Err(payload) = j.join() {
                if panic_payload.is_none() {
                    panic_payload = Some(payload);
                }
            }
        }
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
    });
    if let Some((_, err)) = first_err.into_inner().expect("err lock") {
        return Err(err);
    }
    Ok(provenance.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::decl::CheckConfig;
    use crate::kernel::{check_arena_v2, V2Session};
    #[cfg(feature = "native-io")]
    use crate::receipt::sha256_hex;
    use crate::types::{FVarId, KernelOutcome};

    fn sample_rich_arena(uninterned: bool) -> GlobalArena {
        let mut a = if uninterned {
            GlobalArena::new_uninterned()
        } else {
            GlobalArena::new()
        };
        let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
        let n_num = a.intern_name_num(u_name, 7);
        let u_lv = a.intern_level(LevelNode::Param(u_name));
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let max_lv = a.intern_level(LevelNode::Max(u_lv, l1));
        let _imax_lv = a.intern_level(LevelNode::IMax(l1, u_lv));

        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let type0 = a.push_uninterned_sort(l1);
        let sort_max = a.push_uninterned_sort(max_lv);
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.push_uninterned_const(p_name, &[]);
        let b0 = a.push_uninterned_bvar(0);
        let lam_id = a.push_uninterned_lam(u_name, p_const, b0, BinderInfo::Implicit);
        let pi_id = a.push_uninterned_forall(n_num, p_const, p_const, BinderInfo::InstImplicit);
        let _let_e = a.push_uninterned_let(NameId::ANONYMOUS, type0, prop, b0, true);
        let _nat_small = a.push_uninterned_nat_u64(123_456_789);
        let _nat_big = a.push_uninterned_nat_big(&BigUint::from(1u128 << 100));
        let _str_lit = a.push_uninterned_str("hello-flksnap");
        let _mdata = a.push_uninterned_mdata(p_const);
        let _proj = a.push_uninterned_proj(p_name, 0, p_const);
        let _fvar = a.push_uninterned_fvar(FVarId(3));

        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let def_name = a.intern_name_str(NameId::ANONYMOUS, "my_id");
        a.push_decl(Decl::Definition {
            name: def_name,
            level_params: Box::new([]),
            ty: pi_id,
            val: lam_id,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([def_name]),
        });
        let thm_name = a.intern_name_str(NameId::ANONYMOUS, "my_thm");
        a.push_decl(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: pi_id,
            val: lam_id,
            all: Box::new([thm_name]),
        });
        let opq_name = a.intern_name_str(NameId::ANONYMOUS, "my_opq");
        a.push_decl(Decl::Opaque {
            name: opq_name,
            level_params: Box::new([]),
            ty: pi_id,
            val: lam_id,
            is_unsafe: false,
            all: Box::new([opq_name]),
        });
        let poly_name = a.intern_name_str(NameId::ANONYMOUS, "poly_ax");
        a.push_decl(Decl::Axiom {
            name: poly_name,
            level_params: Box::new([u_name]),
            ty: sort_max,
            is_unsafe: false,
        });
        a.extra_theorems.push(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: pi_id,
            val: lam_id,
            all: Box::new([thm_name]),
        });
        a
    }

    #[test]
    fn snapshot_roundtrip_all_tables_and_v2_session_restore() {
        for uninterned in [false, true] {
            let arena = sample_rich_arena(uninterned);
            let modules = vec!["Test.Base".to_string()];
            let provenance = vec![SnapshotInputProvenance {
                module: "Test.Base".to_string(),
                kind: "olean".to_string(),
                ext: "olean".to_string(),
                bytes: 1234,
                sha256: "a".repeat(64),
            }];
            let opts = SnapshotSaveOptions {
                policy: CheckPolicy::OleanLibrary,
                flags: SNAPSHOT_FLAG_PUBLIC_ONLY,
                modules: &modules,
                provenance: &provenance,
                threads: 2,
            };
            let (bytes, save_meta) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let loaded = decode_snapshot_bytes(&bytes, 2).unwrap();

            assert_eq!(loaded.meta, save_meta);
            assert_eq!(loaded.arena.names, arena.names);
            assert_eq!(loaded.arena.levels, arena.levels);
            assert_eq!(loaded.arena.expr_hot, arena.expr_hot);
            assert_eq!(loaded.arena.expr_uses, arena.expr_uses);
            assert_eq!(loaded.arena.cold_binders, arena.cold_binders);
            assert_eq!(loaded.arena.cold_levels, arena.cold_levels);
            assert_eq!(loaded.arena.cold_bignats, arena.cold_bignats);
            assert_eq!(loaded.arena.cold_strings, arena.cold_strings);
            assert_eq!(loaded.arena.decl_meta, arena.decl_meta);
            assert_eq!(loaded.arena.decl_by_name, arena.decl_by_name);
            assert_eq!(loaded.arena.inductive_blocks, arena.inductive_blocks);
            assert_eq!(
                loaded.arena.extra_theorems.len(),
                arena.extra_theorems.len()
            );
            assert_eq!(loaded.arena.is_uninterned_exprs(), uninterned);

            // Re-verifying the restored arena and restoring a V2Session both succeed!
            let (out, _) = check_arena_v2(
                &loaded.arena,
                CheckConfig {
                    num_threads: 1,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");

            let (session_res, _) = V2Session::from_verified_snapshot(
                &loaded.arena,
                CheckConfig {
                    num_threads: 1,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
            );
            let session = session_res.expect("verified snapshot session restores cleanly");
            assert_eq!(session.verified_decl_len(), loaded.arena.decls.len());
        }
    }

    #[test]
    fn snapshot_rejects_single_bit_tamper_truncation_and_bad_version() {
        let arena = sample_rich_arena(true);
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &[],
            provenance: &[],
            threads: 1,
        };
        let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();

        // 1. Flip 1 bit in magic/header/TOC/stripe table/payload -> EVERY one rejected!
        let probe_positions = [
            0,                                             // magic
            16,                                            // policy in header
            50,                                            // merkle root
            HEADER_LEN + 2,                                // TOC
            HEADER_LEN + NUM_SECTIONS * TOC_ENTRY_LEN + 5, // stripe table
            bytes.len() - 1,                               // last byte of payload
            bytes.len() / 2,                               // middle of payload
        ];
        for pos in probe_positions {
            let mut tampered = bytes.clone();
            tampered[pos] ^= 0x01;
            let err = decode_snapshot_bytes(&tampered, 2).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT", "pos={pos}: {err}");
        }

        // 2. Truncation and trailing bytes rejected.
        let err_trunc = decode_snapshot_bytes(&bytes[..bytes.len() - 1], 1).unwrap_err();
        assert_eq!(err_trunc.code, "SNAPSHOT_CORRUPT");
        let mut extended = bytes.clone();
        extended.push(0);
        let err_ext = decode_snapshot_bytes(&extended, 1).unwrap_err();
        assert_eq!(err_ext.code, "SNAPSHOT_CORRUPT");

        // 3. Version mismatch rejected.
        let mut bad_ver = bytes;
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        let err_ver = decode_snapshot_bytes(&bad_ver, 1).unwrap_err();
        assert_eq!(err_ver.code, "SNAPSHOT_CORRUPT");
    }

    fn sample_multi_stripe_arena() -> GlobalArena {
        let mut arena = sample_rich_arena(true);
        // Add ~256 KiB of string literals so `MIN_SNAPSHOT_STRIPE_SIZE` (64 KiB) spans >= 4 stripes.
        let pad = "a".repeat(4096);
        for i in 0..64 {
            arena.intern_str(&format!("{i:04}-{pad}"));
        }
        arena
    }

    #[test]
    fn snapshot_multi_stripe_parallel_sha256_matches_single_thread() {
        let arena = sample_multi_stripe_arena();
        let opts_1t = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: 0,
            modules: &["Multi.Stripe".to_string()],
            provenance: &[],
            threads: 1,
        };
        let opts_4t = SnapshotSaveOptions {
            threads: 4,
            ..opts_1t.clone()
        };
        // Exercise multiple stripes at `MIN_SNAPSHOT_STRIPE_SIZE` (64 KiB).
        let (b1, m1) =
            encode_snapshot_bytes_with_stripe_size(&arena, &opts_1t, MIN_SNAPSHOT_STRIPE_SIZE)
                .unwrap();
        let (b4, m4) =
            encode_snapshot_bytes_with_stripe_size(&arena, &opts_4t, MIN_SNAPSHOT_STRIPE_SIZE)
                .unwrap();
        assert!(
            m1.stripe_count >= 4,
            "expected multiple stripes, got {}",
            m1.stripe_count
        );
        assert_eq!(b1, b4);
        assert_eq!(m1, m4);

        let loaded = decode_snapshot_bytes(&b4, 4).unwrap();
        assert_eq!(loaded.meta.merkle_root_hex, m1.merkle_root_hex);
        assert_eq!(loaded.arena.decls.len(), arena.decls.len());
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn snapshot_file_save_load_and_verify_inputs_detects_drift() {
        let tmp = std::env::temp_dir().join(format!(
            "flk_snap_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let olean_path = tmp.join("SnapMod.olean");
        let priv_path = tmp.join("SnapMod.olean.private");
        let snap_path = tmp.join("base.flksnap");

        let pub_bytes = b"dummy-olean-public-content";
        let priv_bytes = b"dummy-olean-private-content";
        std::fs::write(&olean_path, pub_bytes).unwrap();
        std::fs::write(&priv_path, priv_bytes).unwrap();

        let provenance = vec![
            SnapshotInputProvenance {
                module: "SnapMod".to_string(),
                kind: "olean".to_string(),
                ext: "olean".to_string(),
                bytes: pub_bytes.len() as u64,
                sha256: sha256_hex(pub_bytes),
            },
            SnapshotInputProvenance {
                module: "SnapMod".to_string(),
                kind: "olean_private".to_string(),
                ext: "olean.private".to_string(),
                bytes: priv_bytes.len() as u64,
                sha256: sha256_hex(priv_bytes),
            },
        ];
        let arena = sample_rich_arena(true);
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: 0,
            modules: &["SnapMod".to_string()],
            provenance: &provenance,
            threads: 2,
        };
        let saved = save_snapshot_file(&snap_path, &arena, &opts).unwrap();
        let loaded = load_snapshot_file(&snap_path, 2).unwrap();
        assert_eq!(loaded.meta, saved);

        let search = OleanSearchPath::new([&tmp]);
        assert_eq!(
            verify_snapshot_inputs(&loaded.meta.provenance, &search, 2).unwrap(),
            2
        );

        // Mutate 1 byte in `.olean.private` -> MUST reject with SNAPSHOT_INPUT_DRIFT!
        let mut drifted = priv_bytes.to_vec();
        drifted[0] ^= 0xFF;
        std::fs::write(&priv_path, &drifted).unwrap();
        let err_drift = verify_snapshot_inputs(&loaded.meta.provenance, &search, 2).unwrap_err();
        assert_eq!(err_drift.code, "SNAPSHOT_INPUT_DRIFT", "{err_drift}");

        // Delete `.olean.private` -> MUST reject with SNAPSHOT_INPUT_MISSING!
        std::fs::remove_file(&priv_path).unwrap();
        let err_missing = verify_snapshot_inputs(&loaded.meta.provenance, &search, 2).unwrap_err();
        assert_eq!(err_missing.code, "SNAPSHOT_INPUT_MISSING", "{err_missing}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue320_snapshot_rejects_resigned_semantic_cache_forgeries_duplicate_decls_and_bad_ind_blocks(
    ) {
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &["RedTeam.Snap".to_string()],
            provenance: &[],
            threads: 1,
        };

        // 1. Tampered `expr_uses` (clear free-bvar bit on BVar(0)) re-hashed with valid integrity root.
        {
            let mut arena = sample_rich_arena(true);
            let b0_idx = arena
                .expr_hot
                .iter()
                .position(|e| e.tag == ExprTag::BVar)
                .unwrap();
            arena.expr_uses[b0_idx] = 0;
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("expr_uses"), "{err}");
        }

        // 2. Tampered `loose_bvar_range` (forge open term as closed) re-hashed with valid integrity root.
        {
            let mut arena = sample_rich_arena(true);
            let b0_idx = arena
                .expr_hot
                .iter()
                .position(|e| e.tag == ExprTag::BVar)
                .unwrap();
            arena.expr_hot[b0_idx].loose_bvar_range = 0;
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("loose_bvar_range"), "{err}");
        }

        // 3. Tampered `ExprHot::flags` (strip HAS_LEVEL_PARAM or HAS_FVAR) re-hashed with valid integrity root.
        {
            let mut arena = sample_rich_arena(true);
            let sort_param_idx = arena
                .expr_hot
                .iter()
                .position(|e| e.tag == ExprTag::Sort && e.flags != 0)
                .unwrap();
            arena.expr_hot[sort_param_idx].flags = 0;
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("flags"), "{err}");
        }

        // 4. Tampered `decl_meta` (forge nonzero `used_args = 1` on `my_id`).
        {
            let mut arena = sample_rich_arena(true);
            let def_idx = arena
                .decls
                .iter()
                .position(|d| matches!(d, Decl::Definition { .. }))
                .unwrap();
            arena.decl_meta[def_idx].used_args = 1;
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("decl_meta"), "{err}");
        }

        // 5. Duplicate declaration name inside `decls`.
        {
            let mut arena = sample_rich_arena(true);
            let dup = arena.decls[0].clone();
            arena.push_decl(dup);
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("duplicate declaration name"), "{err}");
        }

        // 6. Malformed `inductive_blocks` span covering an Axiom instead of Decl::Inductive.
        {
            let mut arena = sample_rich_arena(true);
            arena.inductive_blocks.push(InductiveBlockSpan {
                types_start: 0,
                types_end: 1,
                ctors_start: 1,
                ctors_end: 1,
                recs_start: 1,
                recs_end: 1,
            });
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("non-Inductive"), "{err}");
        }

        // 7. Non-theorem entry smuggled into `extra_theorems`.
        {
            let mut arena = sample_rich_arena(true);
            let ax = arena.decls[0].clone();
            arena.extra_theorems.push(ax);
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("non-theorem"), "{err}");
        }
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn streaming_save_load_bit_for_bit_parity_and_tamper_rejection() {
        let arena = sample_multi_stripe_arena();
        let mods = vec!["Streaming.Test".to_string()];
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: SNAPSHOT_FLAG_UNINTERNED_EXPRS,
            modules: &mods,
            provenance: &[],
            threads: 4,
        };
        // Use `MIN_SNAPSHOT_STRIPE_SIZE` (64 KiB) to exercise multi-stripe streaming & verification.
        let (expected_bytes, expected_meta) =
            encode_snapshot_bytes_with_stripe_size(&arena, &opts, MIN_SNAPSHOT_STRIPE_SIZE)
                .unwrap();
        assert!(expected_meta.stripe_count >= 4);

        let dir = std::env::temp_dir().join(format!("flk_snap_stream_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("parity.flksnap");
        let saved_meta =
            save_snapshot_file_with_stripe_size(&path, &arena, &opts, MIN_SNAPSHOT_STRIPE_SIZE)
                .unwrap();
        assert_eq!(saved_meta, expected_meta);

        let disk_bytes = fs::read(&path).unwrap();
        assert_eq!(
            disk_bytes, expected_bytes,
            "streaming save_snapshot_file must match encode_snapshot_bytes bit-for-bit"
        );

        for threads in [1usize, 4] {
            let (loaded, file_bytes, file_sha) =
                load_snapshot_file_with_digest(&path, threads).unwrap();
            assert_eq!(loaded.meta, expected_meta);
            assert_eq!(file_bytes, disk_bytes.len() as u64);
            assert_eq!(file_sha, sha256_hex(&disk_bytes));
            assert_eq!(loaded.arena.decls.len(), arena.decls.len());
            assert_eq!(loaded.arena.expr_hot.len(), arena.expr_hot.len());
            assert_eq!(loaded.arena.expr_uses, arena.expr_uses);
        }

        // Flip 1 bit in the payload and ensure single-pass streaming load rejects with SHA-256 error.
        let mut tampered = disk_bytes;
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        let bad_path = dir.join("tampered.flksnap");
        fs::write(&bad_path, &tampered).unwrap();
        for threads in [1usize, 4] {
            let err = load_snapshot_file(&bad_path, threads).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("SHA-256"), "{err}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ind201_tiny_stripe_size_one_rejected_before_stripe_table_allocation() {
        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..8].copy_from_slice(SNAPSHOT_MAGIC);
        hdr[8..12].copy_from_slice(&SNAPSHOT_FORMAT_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
        hdr[16..20].copy_from_slice(&0u32.to_le_bytes());
        // Crafted `stripe_size = 1` over a 100 MiB payload would demand 3.2 GiB stripe table!
        hdr[20..24].copy_from_slice(&1u32.to_le_bytes());
        hdr[24..32].copy_from_slice(&0u64.to_le_bytes());
        let payload_len = 100u64 * 1024 * 1024;
        hdr[32..40].copy_from_slice(&payload_len.to_le_bytes());
        hdr[40..44].copy_from_slice(&(NUM_SECTIONS as u32).to_le_bytes());
        hdr[44..48].copy_from_slice(&(payload_len as u32).to_le_bytes());
        let total = (HEADER_LEN as u64)
            + (NUM_SECTIONS as u64) * (TOC_ENTRY_LEN as u64)
            + payload_len * 32
            + payload_len;
        let err = parse_snapshot_header(&hdr, total)
            .err()
            .expect("stripe_size=1 must fail");
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("stripe size"), "{err}");
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn ind201_verify_snapshot_inputs_rejects_empty_provenance_and_verifies_kproof() {
        assert_eq!(MAX_SNAPSHOT_STRIPES, 131_072);
        let tmp = std::env::temp_dir().join(format!(
            "flk_ind201_prov_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let trusted_root = tmp.join("trusted_kp");
        let outside_dir = tmp.join("outside_secret");
        fs::create_dir_all(&trusted_root).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        let search = OleanSearchPath::new([&tmp]);

        // 1. Empty provenance MUST fail closed instead of returning Ok(0).
        let empty_err = verify_snapshot_inputs(&[], &search, 2).unwrap_err();
        assert_eq!(empty_err.code, "SNAPSHOT_PROVENANCE_EMPTY");

        // 2. `.kproof` provenance fails closed without explicit trusted roots.
        let kp_path = trusted_root.join("delta.kproof");
        let kp_bytes = b"KPRF\x01dummy-kproof-payload";
        fs::write(&kp_path, kp_bytes).unwrap();
        let prov = vec![SnapshotInputProvenance {
            module: kp_path.to_string_lossy().into_owned(),
            kind: "kproof".to_string(),
            ext: "kproof".to_string(),
            bytes: kp_bytes.len() as u64,
            sha256: sha256_hex(kp_bytes),
        }];
        let unconfined_err = verify_snapshot_inputs(&prov, &search, 2).unwrap_err();
        assert_eq!(unconfined_err.code, "SNAPSHOT_INPUT_UNCONFINED");

        // 3. Untrusted / escaping `.kproof` paths & `..` & mismatched `kind` fail closed without oracle leak.
        let secret_path = outside_dir.join("host_secret.txt");
        let secret_bytes = b"top-secret-host-bytes-12345";
        fs::write(&secret_path, secret_bytes).unwrap();
        let secret_sha = sha256_hex(secret_bytes);
        let outside_prov = vec![SnapshotInputProvenance {
            module: secret_path.to_string_lossy().into_owned(),
            kind: "kproof".to_string(),
            ext: "kproof".to_string(),
            bytes: 1,
            sha256: "0".repeat(64),
        }];
        let outside_err = verify_snapshot_inputs_with_roots(
            &outside_prov,
            &search,
            std::slice::from_ref(&trusted_root),
            2,
        )
        .unwrap_err();
        assert_eq!(outside_err.code, "SNAPSHOT_INPUT_UNCONFINED");
        assert!(!outside_err.detail.contains(&secret_sha));
        assert!(!outside_err.detail.contains(&secret_bytes.len().to_string()));

        let dotdot_prov = vec![SnapshotInputProvenance {
            module: "../outside_secret/host_secret.txt".to_string(),
            kind: "kproof".to_string(),
            ext: "kproof".to_string(),
            bytes: secret_bytes.len() as u64,
            sha256: secret_sha.clone(),
        }];
        let dotdot_err = verify_snapshot_inputs_with_roots(
            &dotdot_prov,
            &search,
            std::slice::from_ref(&trusted_root),
            2,
        )
        .unwrap_err();
        assert_eq!(dotdot_err.code, "SNAPSHOT_INPUT_UNCONFINED");

        let bad_kind_prov = vec![SnapshotInputProvenance {
            module: kp_path.to_string_lossy().into_owned(),
            kind: "olean".to_string(),
            ext: "kproof".to_string(),
            bytes: kp_bytes.len() as u64,
            sha256: sha256_hex(kp_bytes),
        }];
        let bad_kind_err = verify_snapshot_inputs_with_roots(
            &bad_kind_prov,
            &search,
            std::slice::from_ref(&trusted_root),
            2,
        )
        .unwrap_err();
        assert_eq!(bad_kind_err.code, "SNAPSHOT_INPUT_DRIFT");

        // 4. Confined `.kproof` provenance verifies cleanly and catches drift without echoing actual SHA-256.
        assert_eq!(
            verify_snapshot_inputs_with_roots(
                &prov,
                &search,
                std::slice::from_ref(&trusted_root),
                2
            )
            .unwrap(),
            1
        );

        let mut drifted = kp_bytes.to_vec();
        drifted[0] ^= 0xFF;
        let drifted_sha = sha256_hex(&drifted);
        fs::write(&kp_path, &drifted).unwrap();
        let drift_err = verify_snapshot_inputs_with_roots(
            &prov,
            &search,
            std::slice::from_ref(&trusted_root),
            2,
        )
        .unwrap_err();
        assert_eq!(drift_err.code, "SNAPSHOT_INPUT_DRIFT");
        assert!(
            !drift_err.detail.contains(&drifted_sha),
            "drift error must not act as a SHA-256 oracle: {drift_err}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
