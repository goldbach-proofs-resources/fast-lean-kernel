//! Load the public and private constant tables of each module as one environment.
use super::{
    equiv::compare_common_decls,
    olean::{load_olean_into_arena, lower_private_parts},
    olean_fast::{discover, load_and_merge_ranges, postorder, Buffered, DecodedShard, Remap},
    olean_loader::{
        metadata_with_private, open_regular_nonblock, LoadOptions, ModuleClosureSummary,
        OleanSearchPath, ResolveCache,
    },
};
use crate::{arena::intern::GlobalArena, types::*};
use rustc_hash::FxHashMap;
use std::{
    fs::{self, File},
    io::{self, BufReader, Cursor, Read},
    ops::Deref,
    path::Path,
    sync::Mutex,
    thread,
    time::{Instant, SystemTime},
};

type Result<T> = std::result::Result<T, KernelError>;
fn invalid(detail: &str) -> KernelError {
    KernelError::new("olean_format", detail)
}
fn io_error(e: io::Error) -> KernelError {
    KernelError::new("olean_io", e.to_string())
}
fn changed_since_discovery(detail: impl Into<String>) -> KernelError {
    KernelError::new("olean_changed_since_discovery", detail.into())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct FileIdentity {
    pub(super) len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
    #[cfg(windows)]
    last_write_time: u64,
    #[cfg(windows)]
    creation_time: u64,
}

impl FileIdentity {
    fn from_metadata(meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        #[cfg(windows)]
        use std::os::windows::fs::MetadataExt;

        Self {
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            dev: meta.dev(),
            #[cfg(unix)]
            ino: meta.ino(),
            #[cfg(unix)]
            ctime: meta.ctime(),
            #[cfg(unix)]
            ctime_nsec: meta.ctime_nsec(),
            #[cfg(windows)]
            last_write_time: meta.last_write_time(),
            #[cfg(windows)]
            creation_time: meta.creation_time(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct SidecarFingerprint {
    identity: FileIdentity,
    header_prefix: [u8; 96],
    header_len: u8,
}

#[derive(Clone, Debug, Default)]
struct SidecarExpectation {
    private: Option<SidecarFingerprint>,
    server: Option<SidecarFingerprint>,
}

impl SidecarExpectation {
    fn has_private(&self) -> bool {
        self.private.is_some()
    }
    fn sidecar_bytes(&self) -> u64 {
        self.private
            .as_ref()
            .map_or(0, |s| s.identity.len)
            .saturating_add(self.server.as_ref().map_or(0, |s| s.identity.len))
    }
}

#[derive(Debug)]
pub struct PrivateClosureSummary {
    pub base: ModuleClosureSummary,
    pub private_files_loaded: usize,
    /// Public axioms upgraded within their own module, before cross-module re-exports.
    pub upgraded_stubs: usize,
}
impl Deref for PrivateClosureSummary {
    type Target = ModuleClosureSummary;
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

// A missing optional part is normal. A dangling link, escaping symlink, or non-regular file is an error.
pub(super) fn open_sibling(public: &Path, extension: &str) -> Result<Option<(File, FileIdentity)>> {
    let path = public.with_extension(extension);
    // Linux O_PATH pins the referent without opening special files for I/O.
    // procfs gives its resolved location and lets us read that same inode even
    // if the directory entry changes between validation and opening for read.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        use std::path::PathBuf;
        const O_PATH: i32 = 0o10000000;
        match fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_PATH)
            .open(&path)
        {
            Ok(handle) => {
                let fd = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
                if let Ok(resolved) = fs::read_link(&fd) {
                    if resolved.parent() != public.parent() {
                        return Err(KernelError::new(
                            "olean_path_escape",
                            path.display().to_string(),
                        ));
                    }
                    let meta = handle.metadata().map_err(io_error)?;
                    if !meta.is_file() {
                        return Err(KernelError::new(
                            "olean_io",
                            "sidecar is not a regular file",
                        ));
                    }
                    let file = File::open(fd).map_err(io_error)?;
                    let opened_meta = file.metadata().map_err(io_error)?;
                    if !opened_meta.is_file() {
                        return Err(KernelError::new(
                            "olean_io",
                            "sidecar is not a regular file",
                        ));
                    }
                    return Ok(Some((file, FileIdentity::from_metadata(&opened_meta))));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_error(e)),
        }
    }
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_error(e)),
        Ok(_) => {}
    }
    let resolved = fs::canonicalize(&path).map_err(io_error)?;
    if resolved.parent() != public.parent() {
        return Err(KernelError::new(
            "olean_path_escape",
            path.display().to_string(),
        ));
    }
    let (file, meta) = open_regular_nonblock(&resolved)?;
    Ok(Some((file, FileIdentity::from_metadata(&meta))))
}

fn capture_fingerprint(
    file: File,
    identity: FileIdentity,
) -> Result<(BufReader<File>, SidecarFingerprint)> {
    let mut reader = BufReader::new(file);
    let prefix_len = usize::try_from(identity.len).unwrap_or(96).min(96);
    let mut header_prefix = [0u8; 96];
    if prefix_len > 0 {
        reader
            .read_exact(&mut header_prefix[..prefix_len])
            .map_err(|e| {
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    changed_since_discovery("sidecar shrank during discovery")
                } else {
                    io_error(e)
                }
            })?;
        reader
            .seek_relative(-(prefix_len as i64))
            .map_err(io_error)?;
    }
    Ok((
        reader,
        SidecarFingerprint {
            identity,
            header_prefix,
            header_len: prefix_len as u8,
        },
    ))
}

fn read_expected_sibling(
    public: &Path,
    extension: &str,
    expected: Option<&SidecarFingerprint>,
) -> Result<Option<Vec<u8>>> {
    let opened = open_sibling(public, extension)?;
    let (mut file, actual_id, exp) = match (opened, expected) {
        (None, None) => return Ok(None),
        (None, Some(_)) => {
            return Err(changed_since_discovery(format!(
                "{extension} sidecar disappeared after discovery"
            )));
        }
        (Some(_), None) => {
            return Err(changed_since_discovery(format!(
                "{extension} sidecar appeared after discovery"
            )));
        }
        (Some((file, actual_id)), Some(exp)) => (file, actual_id, exp),
    };
    if actual_id != exp.identity {
        return Err(changed_since_discovery(format!(
            "{extension} sidecar metadata changed after discovery"
        )));
    }
    let len = usize::try_from(actual_id.len).map_err(|_| invalid("sidecar length overflow"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| invalid("sidecar too large"))?;
    bytes.resize(len, 0);
    file.read_exact(&mut bytes).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            changed_since_discovery(format!("{extension} sidecar shrank during read"))
        } else {
            io_error(e)
        }
    })?;
    if file.read(&mut [0]).map_err(io_error)? != 0 {
        return Err(changed_since_discovery(format!(
            "{extension} sidecar grew during read"
        )));
    }
    let prefix_len = usize::from(exp.header_len);
    if bytes.len() < prefix_len || bytes[..prefix_len] != exp.header_prefix[..prefix_len] {
        return Err(changed_since_discovery(format!(
            "{extension} sidecar header changed after discovery"
        )));
    }
    Ok(Some(bytes))
}

pub(super) fn stub_signature(d: &Decl) -> Option<(ExprId, &[NameId], bool)> {
    let (level_params, ty, is_unsafe) = match d {
        Decl::Theorem {
            level_params, ty, ..
        } => (level_params, ty, false),
        Decl::Definition {
            level_params,
            ty,
            safety,
            ..
        } => (level_params, ty, *safety != DefinitionSafety::Safe),
        Decl::Opaque {
            level_params,
            ty,
            is_unsafe,
            ..
        } => (level_params, ty, *is_unsafe),
        _ => return None,
    };
    Some((*ty, level_params, is_unsafe))
}

pub(super) fn reconcile(public: &mut GlobalArena, mut private: GlobalArena) -> Result<usize> {
    let map = Remap::new(&private, public);
    let mut upgrades = Vec::new();
    // Compare each candidate's own signature in its own arena. Restore bodies only
    // after all common declarations and block memberships have passed.
    for (index, d) in private.decls.iter_mut().enumerate() {
        if public
            .get_decl_id(map.name(d.name()))
            .is_some_and(|id| matches!(public.get_decl(id), Decl::Axiom { .. }))
        {
            if let Some((ty, params, is_unsafe)) = stub_signature(d) {
                let stub = Decl::Axiom {
                    name: d.name(),
                    ty,
                    level_params: params.into(),
                    is_unsafe,
                };
                upgrades.push((index, std::mem::replace(d, stub)))
            }
        }
    }
    compare_common_decls(public, &private)
        .map_err(|e| KernelError::new("olean_private_conflict", e.to_string()))?;
    let count = upgrades.len();
    for (i, full) in upgrades {
        private.decls[i] = full
    }
    if public
        .num_decls()
        .checked_add(private.num_decls())
        .is_none_or(|v| v > u32::MAX as usize)
    {
        return Err(invalid("too many declarations"));
    }
    let mut boundaries = Vec::with_capacity(private.num_decls() + 1);
    for mut d in private.decls {
        boundaries.push(public.num_decls() as u32);
        let existing = public.get_decl_id(map.name(d.name()));
        if let Some(id) = existing {
            if !matches!(public.get_decl(id), Decl::Axiom { .. })
                || !matches!(
                    d,
                    Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. }
                )
            {
                continue;
            }
        }
        map.decl(&mut d);
        public.push_decl(d);
        if let Some(id) = existing {
            // push_decl computes the definition metadata and retains the first name index.
            public.decls.swap_remove(id.0 as usize);
            public.decl_meta.swap_remove(id.0 as usize);
        }
    }
    boundaries.push(public.num_decls() as u32);
    for mut s in private.inductive_blocks {
        if boundaries[s.types_start as usize] == boundaries[s.recs_end as usize] {
            continue;
        }
        for edge in [
            &mut s.types_start,
            &mut s.types_end,
            &mut s.ctors_start,
            &mut s.ctors_end,
            &mut s.recs_start,
            &mut s.recs_end,
        ] {
            *edge = boundaries[*edge as usize]
        }
        public.inductive_blocks.push(s);
    }
    Ok(count)
}

fn load_parts(file: Buffered, expected: &SidecarExpectation) -> Result<DecodedShard> {
    let private = read_expected_sibling(&file.path, "olean.private", expected.private.as_ref())?;
    let server = read_expected_sibling(&file.path, "olean.server", expected.server.as_ref())?;
    if private.is_some() || server.is_some() {
        let current = if let Some(priv_bytes) = private.as_deref() {
            metadata_with_private(
                &file.bytes,
                Some((Cursor::new(priv_bytes), priv_bytes.len() as u64)),
                || Ok(server.as_deref().map(|b| (Cursor::new(b), b.len() as u64))),
            )
        } else if let Some(srv_bytes) = server.as_deref() {
            metadata_with_private(
                &file.bytes,
                Some((Cursor::new(srv_bytes), srv_bytes.len() as u64)),
                || Ok(None),
            )
        } else {
            unreachable!()
        }
        .map_err(|_| changed_since_discovery("sidecar corrupted between discovery and load"))?;
        if current != file.meta {
            return Err(changed_since_discovery(
                "sidecar metadata changed between discovery and load",
            ));
        }
    }
    if let Some(private) = private {
        let (arena, constants, upgrades) =
            lower_private_parts(&file.bytes, server.as_deref(), &private)?;
        Ok(DecodedShard {
            arena,
            constants,
            upgrades,
            has_private: true,
            bytes: (file.bytes.len() as u64)
                .saturating_add(private.len() as u64)
                .saturating_add(server.as_ref().map_or(0, |v| v.len() as u64)),
        })
    } else if let Some(server) = server {
        let (arena, constants, upgrades) = lower_private_parts(&file.bytes, None, &server)?;
        Ok(DecodedShard {
            arena,
            constants,
            upgrades,
            has_private: false,
            bytes: (file.bytes.len() as u64).saturating_add(server.len() as u64),
        })
    } else {
        let mut arena = GlobalArena::new();
        let stats = load_olean_into_arena(&file.bytes, &mut arena)?;
        Ok(DecodedShard {
            arena,
            constants: stats.constants,
            upgrades: 0,
            has_private: false,
            bytes: file.bytes.len() as u64,
        })
    }
}

fn available_prealloc_budget() -> u64 {
    #[cfg(target_os = "linux")]
    if let Ok(info) = fs::read_to_string("/proc/meminfo") {
        let mut mem_available_kb: Option<u64> = None;
        let mut mem_total_kb: Option<u64> = None;
        for line in info.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                mem_available_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok());
            } else if let Some(rest) = line.strip_prefix("MemTotal:") {
                mem_total_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok());
            }
        }
        if let Some(kb) = mem_available_kb.or_else(|| mem_total_kb.map(|t| t / 2)) {
            return kb.saturating_mul(1024) / 3;
        }
    }
    2u64 << 30
}

fn estimate_closure_capacities(
    module_count: usize,
    with_private_bytes: u64,
    public_only_bytes: u64,
    mem_budget_bytes: u64,
) -> (usize, usize, usize, usize) {
    if module_count == 0 {
        return (0, 0, 0, 0);
    }
    // Keep table capacities well within `InternTable::with_capacity`'s
    // `(n * 10 / 7 + 1).next_power_of_two()` and `u32` arena index bounds.
    const MAX_TABLE_CAP: usize = if usize::BITS >= 64 { 1 << 29 } else { 1 << 24 };

    let total_bytes = with_private_bytes.saturating_add(public_only_bytes);
    let has_private = with_private_bytes > 0;
    let mods = module_count as u64;

    let raw_names = (with_private_bytes / 650)
        .saturating_add(public_only_bytes / 512)
        .max(mods.saturating_mul(if has_private { 16 } else { 8 }));
    let raw_levels = if total_bytes < 4096 && module_count < 32 {
        mods.saturating_mul(2).max(16)
    } else {
        (with_private_bytes / 32_768)
            .saturating_add(public_only_bytes / 65_536)
            .max(mods.saturating_mul(2))
            .max(64)
    };
    let raw_exprs = (with_private_bytes / 56)
        .saturating_add(public_only_bytes / 72)
        .max(mods.saturating_mul(4));
    let raw_decls = (with_private_bytes / 4800)
        .saturating_add(public_only_bytes / 1600)
        .max(mods.saturating_mul(if has_private { 32 } else { 16 }));

    let mut names = raw_names.min(MAX_TABLE_CAP as u64) as usize;
    let mut levels = raw_levels.min(MAX_TABLE_CAP as u64) as usize;
    let mut exprs = raw_exprs.min(MAX_TABLE_CAP as u64) as usize;
    let mut decls = raw_decls.min(MAX_TABLE_CAP as u64) as usize;

    // Worst-case bytes reserved inside `GlobalArena::with_capacity`:
    // names ~36B/item, levels ~28B/item, exprs ~31B/item, decls ~128B/item.
    let est_bytes =
        (names as u128) * 36 + (levels as u128) * 28 + (exprs as u128) * 31 + (decls as u128) * 128;
    let budget = mem_budget_bytes as u128;
    if est_bytes > budget {
        if budget == 0 {
            return (0, 0, 0, 0);
        }
        names = ((names as u128 * budget) / est_bytes) as usize;
        levels = ((levels as u128 * budget) / est_bytes) as usize;
        exprs = ((exprs as u128 * budget) / est_bytes) as usize;
        decls = ((decls as u128 * budget) / est_bytes) as usize;
    }
    (names, levels, exprs, decls)
}

/// Decode each module's related regions on one worker and merge modules in public import order.
/// Zero workers selects available parallelism. Errors discard the entire staged closure.
pub fn load_module_closure_with_private(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
    num_threads: usize,
) -> Result<(GlobalArena, PrivateClosureSummary)> {
    load_module_closure_with_private_hooked(search, entries, options, num_threads, || {})
}

fn load_module_closure_with_private_hooked(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
    num_threads: usize,
    after_discovery: impl FnOnce(),
) -> Result<(GlobalArena, PrivateClosureSummary)> {
    let start = Instant::now();
    let threads = if num_threads == 0 {
        thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        num_threads
    };
    struct PrivateJob {
        file: Buffered,
        expected: SidecarExpectation,
        total_bytes: u64,
    }

    let cache = ResolveCache::new(search);
    let sidecar_stats = Mutex::new(FxHashMap::<String, SidecarExpectation>::default());
    let mut files = discover(entries, threads, |name| {
        let (path, bytes) = cache.resolve_and_read(name)?;
        let priv_sidecar = match open_sibling(&path, "olean.private")? {
            Some((f, id)) => Some(capture_fingerprint(f, id)?),
            None => None,
        };
        let srv_sidecar = match open_sibling(&path, "olean.server")? {
            Some((f, id)) => Some(capture_fingerprint(f, id)?),
            None => None,
        };
        let expectation = SidecarExpectation {
            private: priv_sidecar.as_ref().map(|(_, fp)| fp.clone()),
            server: srv_sidecar.as_ref().map(|(_, fp)| fp.clone()),
        };
        let meta = if let Some((priv_r, priv_fp)) = priv_sidecar {
            let mut srv_slot = srv_sidecar.map(|(r, fp)| (r, fp.identity.len));
            metadata_with_private(
                &bytes,
                Some((priv_r, priv_fp.identity.len)),
                || Ok(srv_slot.take()),
            )?
        } else if let Some((srv_r, srv_fp)) = srv_sidecar {
            metadata_with_private(&bytes, Some((srv_r, srv_fp.identity.len)), || Ok(None))?
        } else {
            metadata_with_private::<BufReader<File>>(&bytes, None, || Ok(None))?
        };
        sidecar_stats
            .lock()
            .expect("sidecar stats")
            .insert(name.to_owned(), expectation);
        Ok(Buffered { path, bytes, meta })
    });
    let load_order = postorder(&files, entries, options)?;
    after_discovery();
    let loading = Instant::now();
    let mut sidecar_stats = sidecar_stats.into_inner().expect("sidecar stats");
    let mut with_private_bytes = 0u64;
    let mut public_only_bytes = 0u64;
    let mut jobs = Vec::with_capacity(load_order.len());
    for name in &load_order {
        let file = files.remove(name).expect("discovered module")?;
        let expected = sidecar_stats.remove(name).unwrap_or_default();
        let mod_bytes = (file.bytes.len() as u64).saturating_add(expected.sidecar_bytes());
        if expected.has_private() {
            with_private_bytes = with_private_bytes.saturating_add(mod_bytes);
        } else {
            public_only_bytes = public_only_bytes.saturating_add(mod_bytes);
        }
        jobs.push(PrivateJob {
            file,
            expected,
            total_bytes: mod_bytes,
        });
    }
    drop(files);

    let module_count = load_order.len();
    let prealloc_budget = available_prealloc_budget();
    let merged = load_and_merge_ranges(
        &load_order,
        jobs,
        threads,
        |job| job.total_bytes.min(usize::MAX as u64).max(4096) as usize,
        |_idx, job| load_parts(job.file, &job.expected),
        |_has_private| {
            estimate_closure_capacities(
                module_count,
                with_private_bytes,
                public_only_bytes,
                prealloc_budget,
            )
        },
    )?;

    let end = Instant::now();
    let base = ModuleClosureSummary {
        modules: load_order.len(),
        load_order,
        total_bytes: merged.total_bytes,
        constants: merged.constants,
        unique_constants: merged.arena.num_decls(),
        expr_nodes: merged.arena.num_exprs(),
        discovery_time: loading - start,
        loading_time: end - loading,
        elapsed: end - start,
    };
    Ok((
        merged.arena,
        PrivateClosureSummary {
            base,
            upgraded_stubs: merged.upgrades,
            private_files_loaded: merged.private_files,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    fn views() -> (GlobalArena, GlobalArena) {
        let mut p = GlobalArena::new();
        let mut f = GlobalArena::new();
        f.intern_bvar(7);
        for i in 0..3 {
            let pname = p.intern_name_num(NameId::ANONYMOUS, i);
            let fname = f.intern_name_num(NameId::ANONYMOUS, i);
            let pty = p.intern_sort(LevelId::ZERO);
            let fty = f.intern_sort(LevelId::ZERO);
            let val = f.intern_bvar(0);
            let val = f.intern_lam(fname, fty, val, BinderInfo::Default);
            p.push_decl(Decl::Axiom {
                name: pname,
                level_params: Box::default(),
                ty: pty,
                is_unsafe: false,
            });
            let full = match i {
                0 => Decl::Theorem {
                    name: fname,
                    level_params: Box::default(),
                    ty: fty,
                    val,
                    all: vec![fname].into(),
                },
                1 => Decl::Definition {
                    name: fname,
                    level_params: Box::default(),
                    ty: fty,
                    val,
                    hints: ReducibilityHints::Abbrev,
                    safety: DefinitionSafety::Safe,
                    all: vec![fname].into(),
                },
                _ => Decl::Opaque {
                    name: fname,
                    level_params: Box::default(),
                    ty: fty,
                    val,
                    all: vec![fname].into(),
                    is_unsafe: false,
                },
            };
            f.push_decl(full);
        }
        let name = f.intern_name_str(NameId::ANONYMOUS, "privateInductive");
        let ctor = f.intern_name_str(name, "mk");
        let ty = f.intern_sort(LevelId::ZERO);
        f.push_inductive_block(
            vec![InductiveInfo {
                name,
                level_params: Box::default(),
                ty,
                num_params: 0,
                num_indices: 0,
                all: vec![name].into(),
                ctors: vec![ctor].into(),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ctor,
                level_params: Box::default(),
                ty,
                indep_ind: name,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![],
        );
        (p, f)
    }
    #[test]
    fn upgrades_keep_ids_metadata_and_new_block_members() {
        let (mut p, f) = views();
        let meta = f.get_decl_meta(DeclId(1));
        assert_eq!(reconcile(&mut p, f).unwrap(), 3);
        assert!(matches!(p.get_decl(DeclId(0)), Decl::Theorem { .. }));
        assert!(matches!(p.get_decl(DeclId(1)), Decl::Definition { .. }));
        assert!(matches!(p.get_decl(DeclId(2)), Decl::Opaque { .. }));
        assert_eq!(p.get_decl_meta(DeclId(1)), meta);
        let s = p.inductive_blocks[0];
        assert_eq!(
            (s.types_start, s.types_end, s.ctors_end, s.recs_end),
            (3, 4, 5, 5)
        );
        assert_eq!(p.decl_meta.len(), p.num_decls());
        for (i, d) in p.decls.iter().enumerate() {
            assert_eq!(p.get_decl_id(d.name()), Some(DeclId(i as u32)))
        }
    }
    #[test]
    fn incompatible_signatures_and_full_definitions_are_rejected() {
        for field in ["type", "level_params", "value"] {
            let (mut p, mut f) = views();
            if field == "value" {
                let (_, baseline) = views();
                reconcile(&mut p, baseline).unwrap();
            }
            let other = f.intern_bvar(99);
            let u = f.intern_name_str(NameId::ANONYMOUS, "u");
            let Decl::Definition {
                ty,
                level_params,
                val,
                ..
            } = &mut f.decls[1]
            else {
                unreachable!()
            };
            match field {
                "type" => *ty = other,
                "level_params" => *level_params = vec![u].into(),
                _ => *val = other,
            }
            let e = reconcile(&mut p, f).unwrap_err();
            assert_eq!(e.code, "olean_private_conflict");
            assert!(e.detail.contains(field), "{e}");
        }
    }

    struct OleanTestWriter {
        base: u64,
        bytes: Vec<u8>,
    }

    impl OleanTestWriter {
        fn new(base: u64) -> Self {
            let mut bytes = vec![0; 96];
            bytes[..6].copy_from_slice(b"olean\x02");
            bytes[7..13].copy_from_slice(b"4.36.0");
            bytes[40..80].fill(b'a');
            bytes[80..88].copy_from_slice(&base.to_le_bytes());
            Self { base, bytes }
        }
        fn at(&self) -> u64 {
            self.base + self.bytes.len() as u64
        }
        fn object(&mut self, tag: u8, other: u8, size: u16, words: &[u64], tail: &[u8]) -> u64 {
            let addr = self.at();
            self.bytes.extend([0; 4]);
            self.bytes.extend(size.to_le_bytes());
            self.bytes.extend([other, tag]);
            for w in words {
                self.bytes.extend(w.to_le_bytes());
            }
            self.bytes.extend(tail);
            self.bytes.resize(self.bytes.len().next_multiple_of(8), 0);
            addr
        }
        fn ctor(&mut self, tag: u8, fields: &[u64], tail: &[u8]) -> u64 {
            self.object(
                tag,
                fields.len() as u8,
                (8 + 8 * fields.len() + tail.len()).next_multiple_of(8) as u16,
                fields,
                tail,
            )
        }
        fn array(&mut self, fields: &[u64]) -> u64 {
            let n = fields.len() as u64;
            let mut words = vec![n, n];
            words.extend(fields);
            self.object(246, 0, 1, &words, &[])
        }
        fn name(&mut self, s: &str) -> u64 {
            let mut p = 1;
            for comp in s.split('.') {
                let mut text = comp.as_bytes().to_vec();
                text.push(0);
                let n = text.len() as u64;
                let string = self.object(249, 0, 1, &[n, n, comp.chars().count() as u64], &text);
                p = self.ctor(1, &[p, string], &[0; 8]);
            }
            p
        }
        fn axiom_decl(&mut self, name_str: &str) -> (u64, u64) {
            let name = self.name(name_str);
            let prop = self.ctor(3, &[1], &[0; 8]);
            let common = self.ctor(0, &[name, 1, prop], &[]);
            let val = self.ctor(0, &[common], &[0]);
            let info = self.ctor(0, &[val], &[]);
            (name, info)
        }
        fn thm_decl(&mut self, name_str: &str) -> (u64, u64) {
            let name = self.name(name_str);
            let prop = self.ctor(3, &[1], &[0; 8]);
            let common = self.ctor(0, &[name, 1, prop], &[]);
            let all = self.ctor(1, &[name, 1], &[]);
            let b0 = self.ctor(0, &[1], &[0; 8]);
            let val = self.ctor(0, &[common, b0, all], &[]);
            let info = self.ctor(2, &[val], &[]);
            (name, info)
        }
        fn finish(mut self, imports: &[(&str, bool)], entries: &[(u64, u64)]) -> Vec<u8> {
            let imp_objs: Vec<_> = imports
                .iter()
                .map(|&(s, exported)| {
                    let n = self.name(s);
                    self.ctor(0, &[n], &[0, u8::from(exported), 0])
                })
                .collect();
            let imports = self.array(&imp_objs);
            let names: Vec<_> = entries.iter().map(|&(n, _)| n).collect();
            let infos: Vec<_> = entries.iter().map(|&(_, c)| c).collect();
            let names = self.array(&names);
            let infos = self.array(&infos);
            let empty = self.array(&[]);
            let root = self.ctor(0, &[imports, names, infos, empty, empty], &[1]);
            self.bytes[88..96].copy_from_slice(&root.to_le_bytes());
            self.bytes
        }
    }

    struct ScratchDir(PathBuf);
    impl ScratchDir {
        fn new() -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let p = std::env::temp_dir().join(format!(
                    "flk-priv-unit-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                match fs::create_dir(&p) {
                    Ok(()) => return Self(p),
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("{e}"),
                }
            }
        }
    }
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_mod(root: &Path, module: &str, ext: &str, bytes: &[u8]) {
        let mut path = root.to_owned();
        for seg in module.split('.') {
            path.push(seg);
        }
        path.set_extension(ext);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn mixed_public_and_private_imports_discovery_dedup_and_cycles() {
        let dir = ScratchDir::new();
        let search = OleanSearchPath::new([&dir.0]);

        // Leaf & DeepPriv have no sidecars (absent .olean.private must not fail).
        let mut w = OleanTestWriter::new(0x10000);
        let d = w.axiom_decl("leaf_d");
        write_mod(&dir.0, "Leaf", "olean", &w.finish(&[], &[d]));

        let mut w = OleanTestWriter::new(0x10000);
        let d = w.axiom_decl("deep_priv_d");
        write_mod(&dir.0, "DeepPriv", "olean", &w.finish(&[], &[d]));

        let mut w = OleanTestWriter::new(0x10000);
        let d = w.axiom_decl("shared_d");
        write_mod(
            &dir.0,
            "Shared",
            "olean",
            &w.finish(&[("Leaf", true)], &[d]),
        );

        let mut w = OleanTestWriter::new(0x10000);
        let d = w.axiom_decl("pub_left_d");
        write_mod(
            &dir.0,
            "PubLeft",
            "olean",
            &w.finish(&[("Leaf", true)], &[d]),
        );

        // PrivDep has no public imports, but `.olean.private` imports DeepPriv and Leaf.
        let mut w = OleanTestWriter::new(0x10000);
        let d = w.axiom_decl("priv_dep_pub");
        write_mod(&dir.0, "PrivDep", "olean", &w.finish(&[], &[d]));
        let mut pw = OleanTestWriter::new(0x40000);
        let pd1 = pw.thm_decl("priv_dep_pub");
        let pd2 = pw.axiom_decl("priv_dep_only");
        write_mod(
            &dir.0,
            "PrivDep",
            "olean.private",
            &pw.finish(&[("DeepPriv", false), ("Leaf", false)], &[pd1, pd2]),
        );

        // Root publicly imports PubLeft and Shared (with duplicate), and privately imports PrivDep + Shared.
        let mut w = OleanTestWriter::new(0x10000);
        let d = w.axiom_decl("root_pub");
        write_mod(
            &dir.0,
            "Root",
            "olean",
            &w.finish(
                &[("PubLeft", true), ("Shared", true), ("PubLeft", true)],
                &[d],
            ),
        );
        let mut pw = OleanTestWriter::new(0x40000);
        let rp = pw.thm_decl("root_pub");
        let ro = pw.axiom_decl("root_priv_only");
        write_mod(
            &dir.0,
            "Root",
            "olean.private",
            &pw.finish(
                &[("Shared", false), ("PrivDep", false), ("PubLeft", true)],
                &[rp, ro],
            ),
        );

        let expected_order = ["Leaf", "PubLeft", "Shared", "DeepPriv", "PrivDep", "Root"];
        for threads in [1, 2, 4] {
            let (arena, sum) = load_module_closure_with_private(
                &search,
                &["Root"],
                LoadOptions::default(),
                threads,
            )
            .unwrap();
            assert_eq!(sum.load_order, expected_order);
            assert_eq!(sum.modules, 6);
            assert_eq!(sum.private_files_loaded, 2);
            assert_eq!(sum.upgraded_stubs, 2);
            assert_eq!(arena.num_decls(), 8);
            for decl_name in ["deep_priv_d", "priv_dep_only", "root_priv_only", "leaf_d"] {
                let nid = arena.lookup_name_path(&[decl_name]).unwrap();
                assert!(arena.get_decl_id(nid).is_some(), "missing {decl_name}");
            }
        }

        // Cycle introduced strictly through `.olean.private` must be detected cleanly.
        let mut pw_cycle = OleanTestWriter::new(0x40000);
        let pd1 = pw_cycle.thm_decl("priv_dep_pub");
        write_mod(
            &dir.0,
            "PrivDep",
            "olean.private",
            &pw_cycle.finish(&[("DeepPriv", false), ("Root", false)], &[pd1]),
        );
        let err = load_module_closure_with_private(&search, &["Root"], LoadOptions::default(), 2)
            .unwrap_err();
        assert_eq!(err.code, "olean_import_cycle", "{err}");
        assert_eq!(err.detail, "Root -> PrivDep -> Root");

        // Missing module imported only via `.olean.private` must report clear context.
        let mut pw_missing = OleanTestWriter::new(0x40000);
        let pd1 = pw_missing.thm_decl("priv_dep_pub");
        write_mod(
            &dir.0,
            "PrivDep",
            "olean.private",
            &pw_missing.finish(&[("DeepPriv", false), ("AbsentPriv", false)], &[pd1]),
        );
        let err = load_module_closure_with_private(&search, &["Root"], LoadOptions::default(), 2)
            .unwrap_err();
        assert_eq!(err.code, "olean_missing_module", "{err}");
        assert!(err.detail.contains("PrivDep imports AbsentPriv"), "{err}");
    }

    #[test]
    fn capacity_estimation_scales_beyond_old_caps_and_prevents_oom() {
        assert_eq!(estimate_closure_capacities(0, 0, 0, 1 << 30), (0, 0, 0, 0));

        // Tiny closure stays small and safe.
        let tiny = estimate_closure_capacities(2, 600, 0, 1 << 30);
        assert!(
            tiny.0 <= 64 && tiny.1 <= 64 && tiny.2 <= 64 && tiny.3 <= 64,
            "{tiny:?}"
        );

        // Large closure scales dynamically past legacy 8192 decls/levels and 64<<20 exprs caps.
        let large = estimate_closure_capacities(12_000, 6_000_000_000, 0, 64 << 30);
        assert!(large.0 > (8 << 20), "names={}", large.0);
        assert!(large.1 > 8192, "levels={}", large.1);
        assert!(large.2 > (64 << 20), "exprs={}", large.2);
        assert!(large.3 > 8192, "decls={}", large.3);

        // Many small modules still scale decls/levels beyond 8192.
        let many_small = estimate_closure_capacities(16_384, 16_000_000, 0, 4 << 30);
        assert!(many_small.1 > 8192 && many_small.3 > 8192, "{many_small:?}");

        // Adversarial / tight-RAM inputs never overflow and honor the OOM budget.
        let budget = 1u64 << 20;
        let capped = estimate_closure_capacities(100_000, u64::MAX, u64::MAX, budget);
        let est_bytes = (capped.0 as u128) * 36
            + (capped.1 as u128) * 28
            + (capped.2 as u128) * 31
            + (capped.3 as u128) * 128;
        assert!(est_bytes <= budget as u128, "est_bytes={est_bytes}");
        let arena = GlobalArena::with_capacity(capped.0, capped.1, capped.2, capped.3);
        assert_eq!(arena.num_decls(), 0);
        assert_eq!(
            estimate_closure_capacities(10, 1_000_000, 0, 0),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn issue269_private_sidecar_toctou_fails_with_olean_changed_since_discovery() {
        let setup = || {
            let dir = ScratchDir::new();
            let mut dep = OleanTestWriter::new(0x10000);
            let dd = dep.axiom_decl("dep_d");
            write_mod(&dir.0, "Dep", "olean", &dep.finish(&[], &[dd]));

            let mut w = OleanTestWriter::new(0x10000);
            let d = w.axiom_decl("mod_thm");
            write_mod(&dir.0, "M", "olean", &w.finish(&[("Dep", true)], &[d]));

            let mut pw = OleanTestWriter::new(0x40000);
            let t = pw.thm_decl("mod_thm");
            let priv_bytes = pw.finish(&[("Dep", false)], &[t]);
            write_mod(&dir.0, "M", "olean.private", &priv_bytes);
            (dir, priv_bytes)
        };

        // 1. Deleting `.olean.private` between discovery and load_parts MUST fail with
        //    `olean_changed_since_discovery` (NEVER silently downgrade to public Axiom stub!).
        for threads in [1usize, 2] {
            let (dir, _) = setup();
            let search = OleanSearchPath::new([&dir.0]);
            let priv_path = dir.0.join("M.olean.private");
            let err = load_module_closure_with_private_hooked(
                &search,
                &["M"],
                LoadOptions::default(),
                threads,
                || {
                    fs::remove_file(&priv_path).unwrap();
                },
            )
            .expect_err("deleted .olean.private must not silently downgrade");
            assert_eq!(err.code, "olean_changed_since_discovery", "{err}");
        }

        // 2. Same-size tampering of `.olean.private` (header/toolchain byte changed) MUST fail
        //    with `olean_changed_since_discovery`.
        {
            let (dir, priv_bytes) = setup();
            let search = OleanSearchPath::new([&dir.0]);
            let priv_path = dir.0.join("M.olean.private");
            let mut tampered = priv_bytes.clone();
            assert_eq!(tampered[12], b'0');
            tampered[12] = b'9';
            let err = load_module_closure_with_private_hooked(
                &search,
                &["M"],
                LoadOptions::default(),
                2,
                || {
                    fs::write(&priv_path, &tampered).unwrap();
                },
            )
            .expect_err("same-size tampered .olean.private must fail");
            assert_eq!(err.code, "olean_changed_since_discovery", "{err}");
        }

        // 3. Size-changing tampering of `.olean.private` MUST fail with `olean_changed_since_discovery`.
        {
            let (dir, priv_bytes) = setup();
            let search = OleanSearchPath::new([&dir.0]);
            let priv_path = dir.0.join("M.olean.private");
            let mut longer = priv_bytes.clone();
            longer.extend_from_slice(&[0u8; 16]);
            let err = load_module_closure_with_private_hooked(
                &search,
                &["M"],
                LoadOptions::default(),
                1,
                || {
                    fs::write(&priv_path, &longer).unwrap();
                },
            )
            .expect_err("resized .olean.private must fail");
            assert_eq!(err.code, "olean_changed_since_discovery", "{err}");
        }

        // 4. Newly appearing `.olean.private` after discovery MUST fail with `olean_changed_since_discovery`.
        {
            let (dir, priv_bytes) = setup();
            let priv_path = dir.0.join("M.olean.private");
            fs::remove_file(&priv_path).unwrap();
            let search = OleanSearchPath::new([&dir.0]);
            let err = load_module_closure_with_private_hooked(
                &search,
                &["M"],
                LoadOptions::default(),
                1,
                || {
                    fs::write(&priv_path, &priv_bytes).unwrap();
                },
            )
            .expect_err("newly appearing .olean.private must fail");
            assert_eq!(err.code, "olean_changed_since_discovery", "{err}");
        }
    }
}
