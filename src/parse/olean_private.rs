//! Load the public and private constant tables of each module as one environment.
use super::{
    equiv::compare_common_decls,
    olean::{load_olean_into_arena, lower_private_parts},
    olean_fast::{discover, merge, postorder, Buffered, Remap},
    olean_loader::{context, metadata, LoadOptions, ModuleClosureSummary, OleanSearchPath},
};
use crate::{arena::intern::GlobalArena, types::*};
use std::{
    collections::HashMap,
    fs,
    io::{self, Cursor},
    ops::Deref,
    path::{Path, PathBuf},
    sync::Mutex,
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

struct Shard {
    arena: GlobalArena,
    bytes: u64,
    constants: usize,
    upgrades: usize,
    has_private: bool,
}
fn load_parts(file: Buffered, path: &Path) -> Result<Shard> {
    if let Some(private) = sibling(path, "olean.private")? {
        let server = sibling(path, "olean.server")?;
        let (arena, constants, upgrades) =
            lower_private_parts(&file.bytes, server.as_deref(), &private)?;
        Ok(Shard {
            arena,
            constants,
            upgrades,
            has_private: true,
            bytes: (file.bytes.len() + private.len() + server.as_ref().map_or(0, Vec::len)) as u64,
        })
    } else {
        let mut arena = GlobalArena::new();
        let stats = load_olean_into_arena(&file.bytes, &mut arena)?;
        Ok(Shard {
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
    let paths = Mutex::new(HashMap::<String, PathBuf>::new());
    let mut files = discover(entries, threads, |name| {
        let path = search.resolve(name)?;
        let bytes = fs::read(&path).map_err(io_error)?;
        let meta = metadata(Cursor::new(&bytes), bytes.len() as u64)?;
        paths
            .lock()
            .expect("loader paths")
            .insert(name.to_owned(), path);
        Ok(Buffered { bytes, meta })
    });
    let paths = paths.into_inner().expect("loader paths");
    let load_order = postorder(&files, entries, options)?;
    let loading = Instant::now();
    let public_bytes = files
        .values()
        .filter_map(|f| f.as_ref().ok())
        .map(|f| f.bytes.len())
        .sum::<usize>();
    // Seed the interning table once instead of repeatedly rebuilding it on the
    // ordered merge thread. Cap the speculative reservation for sparse inputs.
    let estimate = (public_bytes / 14).min(8 << 20);
    let mut arena = if load_order.len() > 1 {
        Some(GlobalArena::with_capacity(
            public_bytes / 1024,
            0,
            estimate,
            public_bytes / 2048,
        ))
    } else {
        None
    };
    let mut total_bytes = 0u64;
    let mut private_files_loaded = 0;
    let mut upgraded_stubs = 0;
    let mut constants = 0;
    let jobs = load_order
        .iter()
        .map(|name| {
            Ok((
                name,
                files.remove(name).expect("discovered module")?,
                &paths[name],
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let read = |(name, file, path): (&String, Buffered, &PathBuf)| {
        load_parts(file, path).map_err(|e| context(name, e))
    };
    let mut install = |name: &str, shard: Shard| -> Result<()> {
        total_bytes = total_bytes
            .checked_add(shard.bytes)
            .ok_or_else(|| invalid("closure size overflow"))?;
        private_files_loaded += usize::from(shard.has_private);
        upgraded_stubs += shard.upgrades;
        constants += shard.constants;
        match &mut arena {
            Some(dst) => merge(dst, shard.arena).map_err(|e| context(name, e))?,
            None => arena = Some(shard.arena),
        }
        Ok(())
    };
    if threads <= 1 || jobs.len() <= 1 {
        for job in jobs {
            install(job.0, read(job)?)?;
        }
    } else {
        use std::{
            collections::VecDeque,
            sync::mpsc::{sync_channel, SyncSender},
        };
        let workers = (threads - 1).min(jobs.len());
        let window = workers.saturating_mul(3).min(jobs.len());
        let (submit, work) = sync_channel::<(_, SyncSender<Result<Shard>>)>(window);
        let work = Mutex::new(work);
        thread::scope(|scope| -> Result<()> {
            let worker = || loop {
                let job = work.lock().expect("decode queue").recv();
                let Ok((job, tx)) = job else { break };
                if tx.send(read(job)).is_err() {
                    break;
                }
            };
            let mut spawned = 0;
            for _ in 0..workers {
                if thread::Builder::new().spawn_scoped(scope, worker).is_err() {
                    break;
                }
                spawned += 1;
            }
            // Own the sender here so errors and normal completion both wake idle workers.
            let submit = submit;
            if spawned == 0 {
                for job in jobs {
                    install(job.0, read(job)?)?
                }
            } else {
                let mut jobs = jobs.into_iter();
                let mut pending = VecDeque::with_capacity(window);
                loop {
                    while pending.len() < window {
                        let Some(job) = jobs.next() else { break };
                        let (tx, rx) = sync_channel(1);
                        pending.push_back((job.0, rx));
                        submit
                            .send((job, tx))
                            .map_err(|_| invalid("decoder exited"))?;
                    }
                    let Some((name, rx)) = pending.pop_front() else {
                        break;
                    };
                    let result = match rx.try_recv() {
                        Ok(done) => done,
                        Err(_) => {
                            // If the next ordered result is still decoding, let the
                            // merge thread help with one already-submitted module.
                            let stolen = work.try_lock().ok().and_then(|q| q.try_recv().ok());
                            if let Some((job, tx)) = stolen {
                                let _ = tx.send(read(job));
                            }
                            rx.recv().expect("decoder exited")
                        }
                    };
                    install(name, result?)?;
                }
            }
            Ok(())
        })?;
    }
    let arena = arena.unwrap_or_else(GlobalArena::new);
    let end = Instant::now();
    let base = ModuleClosureSummary {
        modules: load_order.len(),
        load_order,
        total_bytes,
        constants,
        unique_constants: arena.num_decls(),
        expr_nodes: arena.num_exprs(),
        discovery_time: loading - start,
        loading_time: end - loading,
        elapsed: end - start,
    };
    Ok((
        arena,
        PrivateClosureSummary {
            base,
            upgraded_stubs,
            private_files_loaded,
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
