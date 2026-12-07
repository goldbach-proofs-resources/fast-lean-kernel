//! Load the public and private constant tables of each module as one environment.
use super::{
    equiv::compare_common_decls,
    olean::{load_olean_into_arena, lower_private_parts},
    olean_fast::{discover, load_and_merge_ranges, postorder, Buffered, DecodedShard, Remap},
    olean_loader::{
        metadata, LoadOptions, ModuleClosureSummary, OleanSearchPath, ResolveCache,
    },
};
use crate::{arena::intern::GlobalArena, types::*};
use std::{
    fs,
    io::{self, Cursor},
    ops::Deref,
    path::{Path, PathBuf},
    thread,
    time::Instant,
};

type Result<T> = std::result::Result<T, KernelError>;
fn invalid(detail: &str) -> KernelError {
    KernelError::new("olean_format", detail)
}
fn io_error(e: io::Error) -> KernelError {
    KernelError::new("olean_io", e.to_string())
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

// A missing optional part is normal. A dangling link or an unreadable part is an error.
fn sibling(public: &Path, extension: &str) -> Result<Option<Vec<u8>>> {
    let path = public.with_extension(extension);
    // Linux O_PATH pins the referent without opening special files for I/O.
    // procfs gives its resolved location and lets us read that same inode even
    // if the directory entry changes between validation and opening for read.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::{
            io::Read,
            os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
        };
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
                    let len = usize::try_from(meta.len())
                        .map_err(|_| invalid("sidecar length overflow"))?;
                    let mut bytes = Vec::new();
                    bytes
                        .try_reserve_exact(len)
                        .map_err(|_| invalid("sidecar too large"))?;
                    bytes.resize(len, 0);
                    let mut file = fs::File::open(fd).map_err(io_error)?;
                    file.read_exact(&mut bytes).map_err(io_error)?;
                    if file.read(&mut [0]).map_err(io_error)? != 0 {
                        return Err(KernelError::new("olean_io", "sidecar grew during read"));
                    }
                    return Ok(Some(bytes));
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
    if !fs::metadata(&resolved).map_err(io_error)?.is_file() {
        return Err(KernelError::new(
            "olean_io",
            format!("{} is not a regular file", path.display()),
        ));
    }
    fs::read(resolved).map(Some).map_err(io_error)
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

fn load_parts(file: Buffered) -> Result<DecodedShard> {
    if let Some(private) = sibling(&file.path, "olean.private")? {
        let server = sibling(&file.path, "olean.server")?;
        let (arena, constants, upgrades) =
            lower_private_parts(&file.bytes, server.as_deref(), &private)?;
        Ok(DecodedShard {
            arena,
            constants,
            upgrades,
            has_private: true,
            bytes: (file.bytes.len() + private.len() + server.as_ref().map_or(0, Vec::len)) as u64,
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

/// Decode each module's related regions on one worker and merge modules in public import order.
/// Zero workers selects available parallelism. Errors discard the entire staged closure.
pub fn load_module_closure_with_private(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
    num_threads: usize,
) -> Result<(GlobalArena, PrivateClosureSummary)> {
    let start = Instant::now();
    let threads = if num_threads == 0 {
        thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        num_threads
    };
    let cache = ResolveCache::new(search);
    let mut files = discover(entries, threads, |name| {
        let (path, bytes) = cache.resolve_and_read(name)?;
        let meta = metadata(Cursor::new(&bytes), bytes.len() as u64)?;
        Ok(Buffered { path, bytes, meta })
    });
    let load_order = postorder(&files, entries, options)?;
    let loading = Instant::now();
    let mut public_bytes = 0usize;
    let mut jobs = Vec::with_capacity(load_order.len());
    for name in &load_order {
        let file = files.remove(name).expect("discovered module")?;
        public_bytes = public_bytes.saturating_add(file.bytes.len());
        jobs.push(file);
    }
    drop(files);

    let merged = load_and_merge_ranges(
        &load_order,
        jobs,
        threads,
        |file| file.bytes.len().max(4096),
        |_idx, file| load_parts(file),
        |has_private| {
            if has_private {
                let exprs_cap = (public_bytes / 20 + public_bytes.min(100_000_000) / 50)
                    .min(64 << 20);
                (
                    (public_bytes / 180).min(8 << 20),
                    load_order.len().clamp(64, 8192),
                    exprs_cap,
                    (public_bytes / 1700).min(2 << 20),
                )
            } else {
                (
                    (public_bytes / 512).min(4 << 20),
                    load_order.len().clamp(64, 4096),
                    (public_bytes / 48).min(16 << 20),
                    (public_bytes / 1600).min(2 << 20),
                )
            }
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
}
