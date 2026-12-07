//! Load the public and private constant tables of each module as one environment.
use super::{
    equiv::compare_common_decls,
    olean::{decode, load_olean_into_arena, Object, OleanHeader},
    olean_fast::{discover, merge, parallel_map, postorder, Buffered, Remap},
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

struct Segment {
    first: u64,
    end: u64,
    output: u64,
}
fn relocate(ptr: u64, segments: &[Segment]) -> Result<u64> {
    if ptr & 1 != 0 {
        return Ok(ptr);
    }
    for seg in segments {
        if (seg.first..seg.end).contains(&ptr) {
            return Ok(seg.output + (ptr - seg.first));
        }
    }
    Err(invalid("pointer outside loaded compact regions"))
}
fn word(data: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        data.get(at..)
            .and_then(|s| s.first_chunk().copied())
            .ok_or_else(|| invalid("truncated region word"))?,
    ))
}
fn put(data: &mut [u8], at: usize, v: u64) {
    data[at..at + 8].copy_from_slice(&v.to_le_bytes())
}

// Lean's later compact regions can refer to objects in any earlier part, including
// server data. Pack the segments without address gaps; only pointer slots and MPZ's
// internal limb pointer need relocation. The ordinary validated reader then checks
// object boundaries, cycles, ModuleData layout and each typed declaration.
fn private_image(public: &[u8], server: Option<&[u8]>, private: &[u8]) -> Result<Vec<u8>> {
    let (first, header_len) = OleanHeader::read(public)?;
    let body = header_len + 8;
    let mut out = public.to_vec();
    let mut regions = vec![Segment {
        first: first.base_addr + body as u64,
        end: first.base_addr + public.len() as u64,
        output: first.base_addr + body as u64,
    }];
    for part in server.into_iter().chain([private]) {
        let (h, len) = OleanHeader::read(part)?;
        if (h.format_version, h.flags, h.lean_version, h.git_hash)
            != (
                first.format_version,
                first.flags,
                first.lean_version,
                first.git_hash,
            )
        {
            return Err(KernelError::new(
                "olean_toolchain_mismatch",
                "incompatible compact-region headers in one module",
            ));
        }
        let root = word(part, len)?;
        let start = len + 8;
        let begin = h.base_addr + start as u64;
        let end = h.base_addr + part.len() as u64;
        if regions.iter().any(|s| begin < s.end && s.first < end) {
            return Err(invalid("overlapping compact regions"));
        }
        let out_start = out.len();
        let output = first
            .base_addr
            .checked_add(out_start as u64)
            .ok_or_else(|| invalid("packed address overflow"))?;
        output
            .checked_add((part.len() - start) as u64)
            .ok_or_else(|| invalid("packed address overflow"))?;
        regions.push(Segment {
            first: begin,
            end,
            output,
        });
        out.extend_from_slice(&part[start..]);
        let mut at = start;
        while at < part.len() {
            let (obj, used) = decode(&part[at..], h.base_addr + at as u64, h)?;
            let pos = out_start + (at - start);
            let fields = match obj {
                Object::Ctor { fields, .. }
                | Object::Thunk(fields)
                | Object::RuntimeRef(fields) => Some((8, fields)),
                Object::Array(fields) => Some((24, fields)),
                Object::Mpz { .. } => {
                    put(&mut out, pos + 16, output + (at - start) as u64 + 24);
                    None
                }
                _ => None,
            };
            if let Some((offset, fields)) = fields {
                for (i, p) in fields.iter().enumerate() {
                    put(&mut out, pos + offset + 8 * i, relocate(p, &regions)?)
                }
            }
            at = at
                .checked_add(used)
                .and_then(|v| v.checked_add(7))
                .ok_or_else(|| invalid("region size overflow"))?
                & !7;
        }
        if at != part.len() {
            return Err(invalid("truncated region padding"));
        }
        put(&mut out, header_len, relocate(root, &regions)?);
    }
    Ok(out)
}

fn signature(d: &Decl) -> Option<Decl> {
    let (name, level_params, ty, is_unsafe) = match d {
        Decl::Theorem {
            name,
            level_params,
            ty,
            ..
        } => (name, level_params, ty, false),
        Decl::Definition {
            name,
            level_params,
            ty,
            safety,
            ..
        } => (name, level_params, ty, *safety != DefinitionSafety::Safe),
        Decl::Opaque {
            name,
            level_params,
            ty,
            is_unsafe,
            ..
        } => (name, level_params, ty, *is_unsafe),
        _ => return None,
    };
    Some(Decl::Axiom {
        name: *name,
        level_params: level_params.clone(),
        ty: *ty,
        is_unsafe,
    })
}

fn reconcile(public: &mut GlobalArena, mut private: GlobalArena) -> Result<usize> {
    let map = Remap::new(&private, public);
    let mut upgrades = Vec::new();
    // Compare each candidate's own signature in its own arena. Restore bodies only
    // after all common declarations and block memberships have passed.
    for (index, d) in private.decls.iter_mut().enumerate() {
        if public
            .get_decl_id(map.name(d.name()))
            .is_some_and(|id| matches!(public.get_decl(id), Decl::Axiom { .. }))
        {
            if let Some(stub) = signature(d) {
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
    let mut arena = GlobalArena::new();
    load_olean_into_arena(&file.bytes, &mut arena)?;
    let mut shard = Shard {
        constants: arena.num_decls(),
        arena,
        bytes: file.bytes.len() as u64,
        upgrades: 0,
        has_private: false,
    };
    if let Some(private) = sibling(path, "olean.private")? {
        let server = sibling(path, "olean.server")?;
        let image = private_image(&file.bytes, server.as_deref(), &private)?;
        let meta = metadata(Cursor::new(&image), image.len() as u64)?;
        if file.meta.imports != meta.imports {
            return Err(invalid("public and private import lists differ"));
        }
        let mut full = GlobalArena::new();
        load_olean_into_arena(&image, &mut full)?;
        shard.constants += full.num_decls();
        shard.bytes += (private.len() + server.as_ref().map_or(0, Vec::len)) as u64;
        shard.upgrades = reconcile(&mut shard.arena, full)?;
        shard.has_private = true;
    }
    Ok(shard)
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
    let mut arena = None;
    let (mut total_bytes, mut private_files_loaded, mut upgraded_stubs, mut constants) =
        (0u64, 0, 0, 0);
    for batch in load_order.chunks(threads.saturating_mul(2)) {
        let jobs = batch
            .iter()
            .map(|name| {
                Ok((
                    files.remove(name).expect("discovered module")?,
                    &paths[name],
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let shards = parallel_map(jobs, threads, |(file, path)| load_parts(file, path));
        for (name, shard) in batch.iter().zip(shards) {
            let shard = shard.map_err(|e| context(name, e))?;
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
        }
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
