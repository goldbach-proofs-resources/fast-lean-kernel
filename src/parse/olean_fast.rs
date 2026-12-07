//! Single-read public module loading with parallel typed decoding and ordered interning.
use super::{
    olean::load_olean_into_arena,
    olean_loader::{
        context, merge_reexports, metadata, LoadOptions, Metadata, ModuleClosureSummary,
        OleanSearchPath,
    },
};
use crate::{arena::intern::GlobalArena, types::*};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::Cursor,
    sync::Mutex,
    thread,
    time::Instant,
};

type Result<T> = std::result::Result<T, KernelError>;

// Only job acquisition is serialized. Reading, validation and decoding run outside the lock.
pub(super) fn parallel_map<T: Send, U: Send>(
    items: Vec<T>,
    threads: usize,
    work: impl Fn(T) -> U + Sync,
) -> Vec<U> {
    let workers = threads.min(items.len());
    if workers <= 1 {
        return items.into_iter().map(work).collect();
    }
    let queue = Mutex::new(items.into_iter().enumerate());
    let consume = || {
        let mut produced = Vec::new();
        loop {
            let job = queue.lock().expect("loader queue").next();
            let Some((i, item)) = job else { break };
            produced.push((i, work(item)));
        }
        produced
    };
    thread::scope(|scope| {
        let mut peers = Vec::new();
        for _ in 1..workers {
            match thread::Builder::new().spawn_scoped(scope, consume) {
                Ok(peer) => peers.push(peer),
                Err(_) => break,
            }
        }
        let mut result = consume();
        for p in peers {
            result.extend(p.join().expect("module worker panicked"));
        }
        result.sort_unstable_by_key(|(i, _)| *i);
        result.into_iter().map(|(_, v)| v).collect()
    })
}
pub(super) struct Buffered {
    pub(super) bytes: Vec<u8>,
    pub(super) meta: Metadata,
}
fn read(search: &OleanSearchPath, name: &str) -> Result<Buffered> {
    let bytes =
        fs::read(search.resolve(name)?).map_err(|e| KernelError::new("olean_io", e.to_string()))?;
    let meta = metadata(Cursor::new(bytes.as_slice()), bytes.len() as u64)?;
    Ok(Buffered { bytes, meta })
}

type Files = HashMap<String, Result<Buffered>>;
// Discovery can complete out of order. Keep errors with the module so that
// the DFS below reports the same dependency chain as the serial reader.
pub(super) fn discover(
    entries: &[impl AsRef<str>],
    threads: usize,
    read: impl Fn(&str) -> Result<Buffered> + Sync,
) -> Files {
    let mut scheduled = HashSet::new();
    let mut frontier = Vec::new();
    for entry in entries {
        let name = entry.as_ref();
        if scheduled.insert(name.to_owned()) {
            frontier.push(name.to_owned())
        }
    }
    let mut files = HashMap::new();
    while !frontier.is_empty() {
        let batch = parallel_map(std::mem::take(&mut frontier), threads, |name| {
            let f = read(&name);
            (name, f)
        });
        for (name, file) in batch {
            if let Ok(f) = &file {
                for imp in &f.meta.imports {
                    if scheduled.insert(imp.clone()) {
                        frontier.push(imp.clone());
                    }
                }
            }
            files.insert(name, file);
        }
    }
    files
}
enum Visit<'a> {
    Enter(&'a str),
    Leave(&'a str),
}
pub(super) fn postorder<'a>(
    files: &'a Files,
    entries: &'a [impl AsRef<str>],
    options: LoadOptions,
) -> Result<Vec<String>> {
    let mut todo: Vec<_> = entries
        .iter()
        .rev()
        .map(|e| Visit::Enter(e.as_ref()))
        .collect();
    let mut path = Vec::<&str>::new();
    let mut active = HashSet::new();
    let mut finished = HashSet::new();
    let mut order = Vec::new();
    let mut identity = None;
    while let Some(visit) = todo.pop() {
        match visit {
            Visit::Leave(n) => {
                active.remove(n);
                path.pop();
                finished.insert(n);
                order.push(n.to_owned());
            }
            Visit::Enter(n) => {
                if finished.contains(n) {
                    continue;
                }
                if !active.insert(n) {
                    let cycle = path
                        .iter()
                        .copied()
                        .skip_while(|&p| p != n)
                        .chain(std::iter::once(n))
                        .collect::<Vec<_>>()
                        .join(" -> ");
                    return Err(KernelError::new("olean_import_cycle", cycle));
                }
                let file = files[n].as_ref().map_err(|e| {
                    if let Some(parent) = path.last() {
                        context(&format!("{parent} imports {n}"), e.clone())
                    } else {
                        context(n, e.clone())
                    }
                })?;
                if options.strict_toolchain {
                    let (first, expected) = *identity.get_or_insert((n, &file.meta.toolchain));
                    if expected != &file.meta.toolchain {
                        return Err(KernelError::new(
                            "olean_toolchain_mismatch",
                            format!("{first} {expected:?} and {n} {:?}", file.meta.toolchain),
                        ));
                    }
                }
                path.push(n);
                todo.push(Visit::Leave(n));
                todo.extend(file.meta.imports.iter().rev().map(|i| Visit::Enter(i)));
            }
        }
    }
    Ok(order)
}

// A worker's arena contains only validated, child-first interned nodes. Replaying
// that insertion order gives the same handles and first-seen binder annotations
// as interning the source directly into the shared arena.
pub(super) struct Remap {
    names: Vec<NameId>,
    levels: Vec<LevelId>,
    exprs: Vec<ExprId>,
}
impl Remap {
    pub(super) fn new(src: &GlobalArena, dst: &mut GlobalArena) -> Self {
        let mut m = Self {
            names: Vec::with_capacity(src.num_names()),
            levels: Vec::with_capacity(src.num_levels()),
            exprs: Vec::with_capacity(src.num_exprs()),
        };
        for n in &src.names {
            let id = match n {
                NameNode::Anonymous => NameId::ANONYMOUS,
                NameNode::Num { parent, n } => dst.intern_name_num(m.name(*parent), *n),
                NameNode::Str { parent, s } => dst.intern_name_str(m.name(*parent), s),
            };
            m.names.push(id)
        }
        for &l in &src.levels {
            let remapped = match l {
                LevelNode::Zero => LevelNode::Zero,
                LevelNode::Succ(u) => LevelNode::Succ(m.level(u)),
                LevelNode::Max(u, v) => LevelNode::Max(m.level(u), m.level(v)),
                LevelNode::IMax(u, v) => LevelNode::IMax(m.level(u), m.level(v)),
                LevelNode::Param(n) => LevelNode::Param(m.name(n)),
            };
            m.levels.push(dst.intern_level(remapped))
        }
        let mut levels = Vec::new();
        for (i, &e) in src.expr_hot.iter().enumerate() {
            let expr = |x| m.exprs[x as usize];
            let id = ExprId(i as u32);
            let out = match e.tag {
                ExprTag::BVar => dst.intern_bvar(e.a),
                ExprTag::Sort => dst.intern_sort(m.level(LevelId(e.a))),
                ExprTag::Const => {
                    levels.clear();
                    levels.extend(src.get_const_levels_from_hot(e).iter().map(|u| m.level(*u)));
                    dst.intern_const(m.name(NameId(e.a)), &levels)
                }
                ExprTag::App => dst.intern_app(expr(e.a), expr(e.b)),
                ExprTag::Lam | ExprTag::ForallE => {
                    let b = src.get_binder(e.c);
                    let n = m.name(b.name);
                    if e.tag == ExprTag::Lam {
                        dst.intern_lam(n, expr(e.a), expr(e.b), b.info)
                    } else {
                        dst.intern_forall(n, expr(e.a), expr(e.b), b.info)
                    }
                }
                ExprTag::LetE => dst.intern_let(
                    NameId::ANONYMOUS,
                    expr(e.a),
                    expr(e.b),
                    expr(e.c),
                    e.flags & expr_flags::NON_DEP_LET != 0,
                ),
                ExprTag::LitNat => match src.get_lit_nat_u64(id) {
                    Some(n) => dst.intern_nat_u64(n),
                    None => {
                        dst.intern_nat_big(src.get_lit_bignat(id).expect("validated big literal"))
                    }
                },
                ExprTag::LitStr => dst.intern_str(src.get_lit_str(id)),
                ExprTag::MData => dst.intern_mdata(expr(e.a)),
                ExprTag::Proj => dst.intern_proj(m.name(NameId(e.a)), e.b, expr(e.c)),
                ExprTag::FVar => dst.intern_fvar(FVarId(e.a)),
            };
            m.exprs.push(out)
        }
        m
    }
    pub(super) fn name(&self, n: NameId) -> NameId {
        self.names[n.0 as usize]
    }
    fn level(&self, u: LevelId) -> LevelId {
        self.levels[u.0 as usize]
    }
    fn expr(&self, e: ExprId) -> ExprId {
        self.exprs[e.0 as usize]
    }
    fn names(&self, list: &mut [NameId]) {
        for n in list {
            *n = self.name(*n)
        }
    }
    fn common(&self, name: &mut NameId, params: &mut [NameId], ty: &mut ExprId) {
        *name = self.name(*name);
        self.names(params);
        *ty = self.expr(*ty)
    }
    pub(super) fn decl(&self, d: &mut Decl) {
        match d {
            Decl::Axiom {
                name,
                level_params,
                ty,
                ..
            }
            | Decl::Quot {
                name,
                level_params,
                ty,
                ..
            } => self.common(name, level_params, ty),
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            }
            | Decl::Theorem {
                name,
                level_params,
                ty,
                val,
                all,
            }
            | Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            } => {
                self.common(name, level_params, ty);
                *val = self.expr(*val);
                self.names(all);
            }
            Decl::Inductive(i) => {
                self.common(&mut i.name, &mut i.level_params, &mut i.ty);
                self.names(&mut i.all);
                self.names(&mut i.ctors);
            }
            Decl::Constructor(c) => {
                self.common(&mut c.name, &mut c.level_params, &mut c.ty);
                c.indep_ind = self.name(c.indep_ind);
            }
            Decl::Recursor(r) => {
                self.common(&mut r.name, &mut r.level_params, &mut r.ty);
                self.names(&mut r.all);
                for rule in &mut r.rules {
                    rule.ctor = self.name(rule.ctor);
                    rule.rhs = self.expr(rule.rhs);
                }
            }
        }
    }
}
pub(super) fn merge(dst: &mut GlobalArena, src: GlobalArena) -> Result<()> {
    let start = dst.num_decls();
    if start
        .checked_add(src.num_decls())
        .is_none_or(|end| end > u32::MAX as usize)
    {
        return Err(KernelError::new(
            "olean_format",
            "too many declarations for global arena",
        ));
    }
    let first_block = dst.inductive_blocks.len();
    let map = Remap::new(&src, dst);
    // DeclMeta contains only binder arity and argument-use bits. Interning
    // preserves the expression DAG, so these worker-computed values move intact.
    dst.decl_meta.extend(src.decl_meta);
    dst.decls.reserve(src.decls.len());
    for mut d in src.decls {
        map.decl(&mut d);
        let id = DeclId(dst.decls.len() as u32);
        dst.decl_by_name.entry(d.name()).or_insert(id);
        dst.decls.push(d);
    }
    for mut span in src.inductive_blocks {
        for edge in [
            &mut span.types_start,
            &mut span.types_end,
            &mut span.ctors_start,
            &mut span.ctors_end,
            &mut span.recs_start,
            &mut span.recs_end,
        ] {
            *edge += start as u32
        }
        dst.inductive_blocks.push(span);
    }
    merge_reexports(dst, start, first_block)
}
/// Read each reachable file once. Zero threads selects the host's available parallelism.
/// No partially decoded environment escapes if any dependency fails.
pub fn load_module_closure_parallel(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
    num_threads: usize,
) -> Result<(GlobalArena, ModuleClosureSummary)> {
    let start = Instant::now();
    let threads = if num_threads == 0 {
        thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        num_threads
    };
    let mut files = discover(entries, threads, |n| read(search, n));
    let load_order = postorder(&files, entries, options)?;
    let loading = Instant::now();
    let mut arena = GlobalArena::new();
    let mut total_bytes = 0u64;
    let mut constants = 0;
    // Bound decoded shards in flight, releasing each file buffer after decoding.
    for batch in load_order.chunks(threads.saturating_mul(2)) {
        let mut jobs = Vec::with_capacity(batch.len());
        for name in batch {
            let file = files.remove(name).expect("discovered module")?;
            total_bytes = total_bytes
                .checked_add(file.bytes.len() as u64)
                .ok_or_else(|| KernelError::new("olean_format", "closure size overflow"))?;
            jobs.push(file.bytes);
        }
        let shards = parallel_map(jobs, threads, |bytes| {
            let mut local = GlobalArena::new();
            load_olean_into_arena(&bytes, &mut local)?;
            Ok(local)
        });
        for (name, result) in batch.iter().zip(shards) {
            let local = result.map_err(|e| context(name, e))?;
            constants += local.num_decls();
            if arena.num_names() == 1
                && arena.num_exprs() == 0
                && arena.num_levels() == 1
                && arena.num_decls() == 0
            {
                arena = local
            } else {
                merge(&mut arena, local).map_err(|e| context(name, e))?
            }
        }
    }
    let end = Instant::now();
    let summary = ModuleClosureSummary {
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
    Ok((arena, summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_imports_schedule_one_read_per_logical_module() {
        // Empty v2 metadata; supply the graph separately to count reader invocations.
        let base = 0x8000u64;
        let mut b = vec![0; 176];
        b[..6].copy_from_slice(b"olean\x02");
        b[80..88].copy_from_slice(&base.to_le_bytes());
        b[88..96].copy_from_slice(&(base + 120).to_le_bytes());
        b[100] = 1;
        b[103] = 246;
        b[124] = 56;
        b[126] = 5;
        b[128..136].copy_from_slice(&(base + 96).to_le_bytes());
        let calls = Mutex::new(HashMap::new());
        let files = discover(&["Root", "Root"], 4, |name| {
            *calls.lock().unwrap().entry(name.to_string()).or_insert(0) += 1;
            let mut meta = metadata(Cursor::new(&b), b.len() as u64)?;
            let deps: &[&str] = match name {
                "Root" => &["A", "B", "A"],
                "A" | "B" => &["Leaf"],
                _ => &[],
            };
            meta.imports = deps.iter().map(|s| s.to_string()).collect();
            Ok(Buffered {
                bytes: b.clone(),
                meta,
            })
        });
        assert_eq!(files.len(), 4);
        assert!(calls
            .into_inner()
            .unwrap()
            .values()
            .all(|&count| count == 1));
        assert_eq!(
            postorder(&files, &["Root"], LoadOptions::default()).unwrap(),
            ["Leaf", "A", "B", "Root"]
        );
    }
}
