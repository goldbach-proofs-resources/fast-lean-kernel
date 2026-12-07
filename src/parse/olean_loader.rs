//! Discover public .olean module imports with positioned reads, then load their closure.
use super::olean::load_olean_into_arena;
use crate::arena::intern::GlobalArena;
use crate::types::{Decl, DeclId, ExprId, ExprTag, KernelError, LevelId, NameId};
use rustc_hash::FxHashMap;
use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, KernelError>;

fn format_error(reason: &str) -> KernelError {
    KernelError::new("olean_format", reason)
}
fn io_error(e: io::Error) -> KernelError {
    KernelError::new("olean_io", e.to_string())
}
pub(super) fn context(module: &str, err: KernelError) -> KernelError {
    KernelError::new(err.code, format!("{module}: {}", err.detail))
}
fn check_component(part: &str) -> Result<()> {
    // Apply the same logical-name rules on Unix and Windows, including drive/ADS
    // syntax and Windows device names (which are devices even with an extension).
    let device = part.eq_ignore_ascii_case("con")
        || part.eq_ignore_ascii_case("aux")
        || part.eq_ignore_ascii_case("nul")
        || part.eq_ignore_ascii_case("prn")
        || part.eq_ignore_ascii_case("conin$")
        || part.eq_ignore_ascii_case("conout$")
        || part
            .get(..3)
            .is_some_and(|p| p.eq_ignore_ascii_case("com") || p.eq_ignore_ascii_case("lpt"))
            && matches!(
                part.get(3..),
                Some("1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³")
            );
    if part.is_empty()
        || part.ends_with(' ')
        || device
        || part
            .chars()
            .any(|c| c.is_control() || "./\\:<>|\"?*".contains(c))
    {
        return Err(KernelError::new(
            "olean_module_name",
            format!("invalid module component {part:?}"),
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct OleanSearchPath {
    roots: Vec<PathBuf>,
}
impl OleanSearchPath {
    pub fn new(roots: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        Self {
            roots: roots.into_iter().map(Into::into).collect(),
        }
    }
    /// LEAN_PATH uses the platform path-list delimiter. The caller can supply
    /// the toolchain's lib/lean directory as a fallback after these roots.
    pub fn from_lean_path() -> Self {
        Self::from_path_list(&env::var_os("LEAN_PATH").unwrap_or_default())
    }
    fn from_path_list(value: &std::ffi::OsStr) -> Self {
        Self::new(env::split_paths(value).filter(|p| !p.as_os_str().is_empty()))
    }
    pub fn push(&mut self, root: impl Into<PathBuf>) {
        self.roots.push(root.into())
    }
    pub fn resolve(&self, module: &str) -> Result<PathBuf> {
        let (parent_rel, leaf) = split_module_path(module)?;
        let relative = if parent_rel.as_os_str().is_empty() {
            PathBuf::from(&leaf)
        } else {
            parent_rel.join(&leaf)
        };
        for root in &self.roots {
            if let Some(path) = resolve_candidate_fallback(root, &relative)? {
                return Ok(path);
            }
        }
        Err(KernelError::new(
            "olean_missing_module",
            format!("cannot find module {module} on the search path"),
        ))
    }
}

fn split_module_path(module: &str) -> Result<(PathBuf, String)> {
    let mut parts = module.split('.').peekable();
    let mut parent = PathBuf::new();
    let mut leaf = String::new();
    while let Some(part) = parts.next() {
        check_component(part)?;
        if parts.peek().is_some() {
            parent.push(part);
        } else {
            leaf.reserve(part.len() + 6);
            leaf.push_str(part);
            leaf.push_str(".olean");
        }
    }
    Ok((parent, leaf))
}

fn resolve_candidate_fallback(root: &Path, relative: &Path) -> Result<Option<PathBuf>> {
    let candidate = root.join(relative);
    let path = match fs::canonicalize(&candidate) {
        Ok(p) => p,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(context(&candidate.display().to_string(), io_error(e))),
    };
    let canonical_root = fs::canonicalize(root).map_err(io_error)?;
    if !path.starts_with(&canonical_root) {
        return Err(KernelError::new(
            "olean_path_escape",
            format!(
                "{} resolves outside {}",
                candidate.display(),
                canonical_root.display()
            ),
        ));
    }
    if !fs::metadata(&path).map_err(io_error)?.is_file() {
        return Err(KernelError::new(
            "olean_io",
            format!("{} is not a regular file", path.display()),
        ));
    }
    Ok(Some(path))
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn read_pinned_fd(fd: &Path, file_len: u64) -> Result<Vec<u8>> {
    let len = usize::try_from(file_len).map_err(|_| format_error("module length overflow"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| format_error("module too large"))?;
    bytes.resize(len, 0);
    let mut file = File::open(fd).map_err(io_error)?;
    file.read_exact(&mut bytes).map_err(io_error)?;
    if file.read(&mut [0]).map_err(io_error)? != 0 {
        return Err(KernelError::new("olean_io", "module grew during read"));
    }
    Ok(bytes)
}

enum RootState {
    Canonical(PathBuf),
    Missing,
    Fallback,
}

#[derive(Clone)]
enum DirState {
    /// Verified canonical directory strictly contained within its canonical root.
    Inside(PathBuf),
    /// Directory does not exist under this search root.
    Missing,
    /// Escaping symlink, non-directory, or I/O error: defer to exact fallback canonicalize.
    Fallback,
}

/// Per-closure directory canonicalization cache.
///
/// Caches validated parent directories inside each search root while still strictly
/// validating every leaf file (using Linux `O_PATH` + `/proc/self/fd` when available,
/// or per-leaf `symlink_metadata` + `canonicalize` fallback) so symlink escapes and
/// directory-swap races are never bypassed.
pub(super) struct ResolveCache<'a> {
    search: &'a OleanSearchPath,
    roots: Vec<RootState>,
    dirs: Vec<RwLock<FxHashMap<PathBuf, DirState>>>,
}

impl<'a> ResolveCache<'a> {
    pub(super) fn new(search: &'a OleanSearchPath) -> Self {
        let mut roots = Vec::with_capacity(search.roots.len());
        let mut dirs = Vec::with_capacity(search.roots.len());
        for root in &search.roots {
            let state = match fs::canonicalize(root) {
                Ok(p) if fs::metadata(&p).is_ok_and(|m| m.is_dir()) => RootState::Canonical(p),
                Err(e) if e.kind() == io::ErrorKind::NotFound => RootState::Missing,
                _ => RootState::Fallback,
            };
            roots.push(state);
            dirs.push(RwLock::new(FxHashMap::default()));
        }
        Self {
            search,
            roots,
            dirs,
        }
    }

    fn cached_parent(&self, root_idx: usize, canonical_root: &Path, parent_rel: &Path) -> DirState {
        if parent_rel.as_os_str().is_empty() {
            return DirState::Inside(canonical_root.to_path_buf());
        }
        if let Some(hit) = self.dirs[root_idx]
            .read()
            .expect("directory cache")
            .get(parent_rel)
            .cloned()
        {
            return hit;
        }
        let base_dir = match parent_rel.parent() {
            Some(grandparent) if !grandparent.as_os_str().is_empty() => {
                match self.cached_parent(root_idx, canonical_root, grandparent) {
                    DirState::Inside(dir) => dir,
                    state @ (DirState::Missing | DirState::Fallback) => {
                        self.dirs[root_idx]
                            .write()
                            .expect("directory cache")
                            .entry(parent_rel.to_path_buf())
                            .or_insert_with(|| state.clone());
                        return state;
                    }
                }
            }
            _ => canonical_root.to_path_buf(),
        };
        let Some(component) = parent_rel.file_name() else {
            return DirState::Fallback;
        };
        let dir_candidate = base_dir.join(component);
        let state = match fs::canonicalize(&dir_candidate) {
            Ok(canonical_dir)
                if canonical_dir.starts_with(canonical_root)
                    && fs::metadata(&canonical_dir).is_ok_and(|m| m.is_dir()) =>
            {
                DirState::Inside(canonical_dir)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => DirState::Missing,
            _ => DirState::Fallback,
        };
        self.dirs[root_idx]
            .write()
            .expect("directory cache")
            .entry(parent_rel.to_path_buf())
            .or_insert_with(|| state.clone());
        state
    }

    pub(super) fn resolve(&self, module: &str) -> Result<PathBuf> {
        self.resolve_impl(module, false).map(|(path, _)| path)
    }

    pub(super) fn resolve_and_read(&self, module: &str) -> Result<(PathBuf, Vec<u8>)> {
        self.resolve_impl(module, true)
    }

    fn resolve_impl(&self, module: &str, read_bytes: bool) -> Result<(PathBuf, Vec<u8>)> {
        let (parent_rel, leaf) = split_module_path(module)?;
        for (root_idx, root) in self.search.roots.iter().enumerate() {
            let canonical_root = match &self.roots[root_idx] {
                RootState::Missing => continue,
                RootState::Fallback => {
                    let relative = if parent_rel.as_os_str().is_empty() {
                        PathBuf::from(&leaf)
                    } else {
                        parent_rel.join(&leaf)
                    };
                    if let Some(path) = resolve_candidate_fallback(root, &relative)? {
                        let bytes = if read_bytes {
                            fs::read(&path).map_err(io_error)?
                        } else {
                            Vec::new()
                        };
                        return Ok((path, bytes));
                    }
                    continue;
                }
                RootState::Canonical(p) => p,
            };
            let canonical_dir = match self.cached_parent(root_idx, canonical_root, &parent_rel) {
                DirState::Missing => continue,
                DirState::Fallback => {
                    let relative = parent_rel.join(&leaf);
                    if let Some(path) = resolve_candidate_fallback(root, &relative)? {
                        let bytes = if read_bytes {
                            fs::read(&path).map_err(io_error)?
                        } else {
                            Vec::new()
                        };
                        return Ok((path, bytes));
                    }
                    continue;
                }
                DirState::Inside(dir) => dir,
            };
            let leaf_path = canonical_dir.join(&leaf);
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
                const O_PATH: i32 = 0o10000000;
                match fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(O_PATH)
                    .open(&leaf_path)
                {
                    Ok(handle) => {
                        let fd = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
                        if let Ok(resolved) = fs::read_link(&fd) {
                            if !resolved.starts_with(canonical_root) {
                                let candidate = root.join(&parent_rel).join(&leaf);
                                return Err(KernelError::new(
                                    "olean_path_escape",
                                    format!(
                                        "{} resolves outside {}",
                                        candidate.display(),
                                        canonical_root.display()
                                    ),
                                ));
                            }
                            let meta = handle.metadata().map_err(io_error)?;
                            if !meta.is_file() {
                                return Err(KernelError::new(
                                    "olean_io",
                                    format!("{} is not a regular file", resolved.display()),
                                ));
                            }
                            let bytes = if read_bytes {
                                read_pinned_fd(&fd, meta.len())?
                            } else {
                                Vec::new()
                            };
                            return Ok((resolved, bytes));
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        let candidate = root.join(&parent_rel).join(&leaf);
                        return Err(context(&candidate.display().to_string(), io_error(e)));
                    }
                }
            }
            let meta = match fs::symlink_metadata(&leaf_path) {
                Ok(m) => m,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => {
                    let candidate = root.join(&parent_rel).join(&leaf);
                    return Err(context(&candidate.display().to_string(), io_error(e)));
                }
            };
            let resolved = if meta.file_type().is_symlink() {
                let relative = if parent_rel.as_os_str().is_empty() {
                    PathBuf::from(&leaf)
                } else {
                    parent_rel.join(&leaf)
                };
                match resolve_candidate_fallback(root, &relative)? {
                    Some(p) => p,
                    None => continue,
                }
            } else {
                if !meta.file_type().is_file() {
                    return Err(KernelError::new(
                        "olean_io",
                        format!("{} is not a regular file", leaf_path.display()),
                    ));
                }
                #[cfg(unix)]
                {
                    leaf_path
                }
                #[cfg(not(unix))]
                {
                    let p = fs::canonicalize(&leaf_path).map_err(io_error)?;
                    if !p.starts_with(canonical_root) {
                        let candidate = root.join(&parent_rel).join(&leaf);
                        return Err(KernelError::new(
                            "olean_path_escape",
                            format!(
                                "{} resolves outside {}",
                                candidate.display(),
                                canonical_root.display()
                            ),
                        ));
                    }
                    p
                }
            };
            let bytes = if read_bytes {
                fs::read(&resolved).map_err(io_error)?
            } else {
                Vec::new()
            };
            return Ok((resolved, bytes));
        }
        Err(KernelError::new(
            "olean_missing_module",
            format!("cannot find module {module} on the search path"),
        ))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub strict_toolchain: bool,
}
impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            strict_toolchain: true,
        }
    }
}

#[derive(Debug)]
pub struct ModuleClosureSummary {
    pub modules: usize,
    pub load_order: Vec<String>,
    pub total_bytes: u64,
    /// Constant entries in the module files, before re-export reconciliation.
    pub constants: usize,
    /// Distinct declaration names installed in the returned arena.
    pub unique_constants: usize,
    pub expr_nodes: usize,
    pub discovery_time: Duration,
    pub loading_time: Duration,
    pub elapsed: Duration,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Toolchain {
    version: Option<String>,
    git_hash: String,
}
#[derive(Debug, Eq, PartialEq)]
pub(super) struct Metadata {
    pub(super) toolchain: Toolchain,
    pub(super) imports: Vec<String>,
}

fn header_text(bytes: &[u8]) -> Result<String> {
    let end = bytes.iter().position(|&v| v == 0).unwrap_or(bytes.len());
    if bytes[end..].iter().any(|&v| v != 0) {
        return Err(format_error("invalid header padding"));
    }
    std::str::from_utf8(&bytes[..end])
        .map(str::to_owned)
        .map_err(|_| format_error("invalid header text"))
}

// Only follow the root's imports field during discovery. The single-module
// reader later verifies object boundaries and the entire graph on the same snapshot.
struct ImportReader<R> {
    input: R,
    len: u64,
    pos: u64,
    base: u64,
    first: u64,
    budget: u64,
}
impl<R: Read + Seek> ImportReader<R> {
    fn range(&mut self, at: u64, size: u64) -> Result<()> {
        if at.checked_add(size).is_none_or(|end| end > self.len) {
            return Err(format_error("truncated import metadata"));
        }
        if let (Ok(to), Ok(from)) = (i64::try_from(at), i64::try_from(self.pos)) {
            self.input.seek_relative(to - from).map_err(io_error)?;
        } else {
            self.input.seek(SeekFrom::Start(at)).map_err(io_error)?;
        }
        self.pos = at;
        Ok(())
    }
    fn fixed<const N: usize>(&mut self, at: u64) -> Result<[u8; N]> {
        self.range(at, N as u64)?;
        let mut b = [0; N];
        self.input.read_exact(&mut b).map_err(io_error)?;
        self.pos += N as u64;
        Ok(b)
    }
    fn word(&mut self, at: u64) -> Result<u64> {
        Ok(u64::from_le_bytes(self.fixed(at)?))
    }
    fn offset(&self, p: u64) -> Result<u64> {
        p.checked_sub(self.base)
            .filter(|&v| v >= self.first && v % 8 == 0 && v < self.len)
            .ok_or_else(|| format_error("import pointer outside compact region"))
    }
    fn head(&mut self, p: u64, tag: u8, fields: u8) -> Result<u64> {
        let at = self.offset(p)?;
        let h = self.fixed::<8>(at)?;
        if h[..4] != [0; 4] || h[7] != tag || h[6] != fields {
            return Err(format_error("unexpected import object layout"));
        }
        if tag <= 243 && u16::from_le_bytes([h[4], h[5]]) < 8 + u16::from(fields) * 8 {
            return Err(format_error("undersized constructor"));
        }
        Ok(at)
    }
    fn charge(&mut self, n: u64) -> Result<usize> {
        self.budget = self
            .budget
            .checked_sub(n)
            .ok_or_else(|| format_error("expanded imports exceed metadata budget"))?;
        usize::try_from(n).map_err(|_| format_error("metadata size overflow"))
    }
    fn name(&mut self, mut p: u64) -> Result<String> {
        let mut segments = Vec::new();
        let mut seen = HashSet::new();
        while p != 1 {
            if !seen.insert(p) {
                return Err(format_error("cyclic import name"));
            }
            self.charge(8)?;
            let at = self.head(p, 1, 2)?;
            p = self.word(at + 8)?;
            let str_ptr = self.word(at + 16)?;
            let at = self.head(str_ptr, 249, 0)?;
            let n = self.word(at + 8)?;
            if n == 0 || self.word(at + 16)? != n {
                return Err(format_error("invalid import string size"));
            }
            self.range(at + 32, n)?;
            let mut data = vec![0; self.charge(n)?];
            self.input.read_exact(&mut data).map_err(io_error)?;
            self.pos += n;
            if data.pop() != Some(0) {
                return Err(format_error("unterminated import name"));
            }
            let s = String::from_utf8(data)
                .map_err(|_| format_error("invalid UTF-8 in import name"))?;
            check_component(&s)?;
            segments.push(s);
        }
        if segments.is_empty() {
            return Err(format_error("anonymous module import"));
        }
        segments.reverse();
        Ok(segments.join("."))
    }
    fn metadata(mut self) -> Result<Metadata> {
        let prefix = self.fixed::<6>(0)?;
        if &prefix[..5] != b"olean" {
            return Err(format_error("bad magic"));
        }
        let (header, toolchain) = match prefix[5] {
            1 => (
                56,
                Toolchain {
                    version: None,
                    git_hash: header_text(&self.fixed::<42>(6)?)?,
                },
            ),
            2 => (
                88,
                Toolchain {
                    version: Some(header_text(&self.fixed::<33>(7)?)?),
                    git_hash: header_text(&self.fixed::<40>(40)?)?,
                },
            ),
            _ => return Err(format_error("unsupported header version")),
        };
        self.base = self.word(header - 8)?;
        self.first = header + 8;
        if self.base == 0
            || !self.base.is_multiple_of(8)
            || self.base.checked_add(self.len).is_none()
        {
            return Err(format_error("invalid compact region base"));
        }
        let root_ptr = self.word(header)?;
        let root = self.head(root_ptr, 0, 5)?;
        let array_ptr = self.word(root + 8)?;
        let array = self.head(array_ptr, 246, 0)?;
        let n = self.word(array + 8)?;
        if self.word(array + 16)? != n {
            return Err(format_error("invalid import array size"));
        }
        let bytes = n
            .checked_mul(8)
            .ok_or_else(|| format_error("import array overflow"))?;
        self.range(array + 24, bytes)?;
        let mut imports = Vec::new();
        for i in 0..n {
            let ptr = self.word(array + 24 + 8 * i)?;
            let at = self.head(ptr, 0, 1)?;
            let name = self.word(at + 8)?;
            imports.push(self.name(name)?);
        }
        Ok(Metadata { toolchain, imports })
    }
}
pub(super) fn metadata(input: impl Read + Seek, len: u64) -> Result<Metadata> {
    ImportReader {
        input,
        len,
        pos: 0,
        base: 0,
        first: 0,
        budget: len.saturating_mul(8),
    }
    .metadata()
}
struct Module {
    name: String,
    path: PathBuf,
    meta: Metadata,
}
fn discover(name: &str, cache: &ResolveCache<'_>) -> Result<Module> {
    let path = cache.resolve(name)?;
    let file = File::open(&path).map_err(io_error)?;
    let len = file.metadata().map_err(io_error)?.len();
    Ok(Module {
        name: name.to_owned(),
        path,
        meta: metadata(BufReader::new(file), len)?,
    })
}

fn plan(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
) -> Result<Vec<Module>> {
    let cache = ResolveCache::new(search);
    let mut entries = entries.iter();
    let mut order = Vec::new();
    let mut active = HashSet::new();
    let mut finished = HashSet::new();
    let mut stack = Vec::<(Module, usize)>::new();
    let mut identity: Option<(String, Toolchain)> = None;
    loop {
        let name = if let Some((module, next)) = stack.last_mut() {
            if let Some(child) = module.meta.imports.get(*next) {
                *next += 1;
                child.as_str()
            } else {
                let (module, _) = stack.pop().expect("active frame");
                active.remove(&module.name);
                finished.insert(module.name.clone());
                order.push(module);
                continue;
            }
        } else if let Some(entry) = entries.next() {
            entry.as_ref()
        } else {
            break;
        };
        if finished.contains(name) {
            continue;
        }
        let name = name.to_owned();
        if !active.insert(name.clone()) {
            let cycle = stack
                .iter()
                .map(|(m, _)| m.name.as_str())
                .skip_while(|&m| m != name)
                .chain(std::iter::once(name.as_str()))
                .collect::<Vec<_>>()
                .join(" -> ");
            return Err(KernelError::new("olean_import_cycle", cycle));
        }
        let module = discover(&name, &cache).map_err(|e| match stack.last() {
            Some((parent, _)) => context(&format!("{} imports {name}", parent.name), e),
            None => context(&name, e),
        })?;
        if options.strict_toolchain {
            let (first, toolchain) =
                identity.get_or_insert_with(|| (name.clone(), module.meta.toolchain.clone()));
            if *toolchain != module.meta.toolchain {
                return Err(KernelError::new(
                    "olean_toolchain_mismatch",
                    format!(
                        "{first} {toolchain:?} and {name} {:?}",
                        module.meta.toolchain
                    ),
                ));
            }
        }
        stack.push((module, 0));
    }
    Ok(order)
}

/// Load each reachable module once into one fresh arena. Returning the arena by
/// ownership keeps a failed batch from publishing a partially loaded environment.
pub fn load_module_closure(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
) -> Result<(GlobalArena, ModuleClosureSummary)> {
    let start = Instant::now();
    let order = plan(search, entries, options)?;
    let loading = Instant::now();
    let mut arena = GlobalArena::new();
    let mut total_bytes = 0u64;
    let mut constants = 0;
    let mut load_order = Vec::with_capacity(order.len());
    let load_cache = ResolveCache::new(search);
    for module in order {
        let name = &module.name;
        let (path, b) = load_cache
            .resolve_and_read(name)
            .map_err(|e| if e.code == "olean_io" { context(name, e) } else { e })?;
        if path != module.path {
            return Err(KernelError::new("olean_module_changed", name));
        }
        if metadata(Cursor::new(b.as_slice()), b.len() as u64).map_err(|e| context(name, e))?
            != module.meta
        {
            return Err(KernelError::new("olean_module_changed", name));
        }
        let before = arena.num_decls();
        let first_block = arena.inductive_blocks.len();
        let added = load_olean_into_arena(&b, &mut arena).map_err(|e| context(name, e))?;
        constants += added.constants;
        merge_reexports(&mut arena, before, first_block).map_err(|e| context(name, e))?;
        total_bytes = total_bytes
            .checked_add(b.len() as u64)
            .ok_or_else(|| format_error("closure size overflow"))?;
        load_order.push(module.name);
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

fn decl_type(d: &Decl) -> ExprId {
    match d {
        Decl::Axiom { ty, .. }
        | Decl::Definition { ty, .. }
        | Decl::Theorem { ty, .. }
        | Decl::Opaque { ty, .. }
        | Decl::Quot { ty, .. } => *ty,
        Decl::Inductive(v) => v.ty,
        Decl::Constructor(v) => v.ty,
        Decl::Recursor(v) => v.ty,
    }
}
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(super) enum PropCheck {
    IsProp,
    NotProp,
    UnknownHead,
}

#[derive(Copy, Clone, Debug)]
pub(super) struct DeferredPropCheck {
    pub(super) name: NameId,
    pub(super) ty: ExprId,
    pub(super) module: usize,
}

// Lean.Environment.subsumesInfo checks axioms with isPropCheap. A repeated
// safe header for a hidden definition is not by itself evidence of proof irrelevance.
pub(super) fn check_prop_cheap(a: &GlobalArena, ty: ExprId, before: usize) -> PropCheck {
    let mut head = a.get_expr(ty);
    while head.tag == ExprTag::ForallE {
        head = a.get_expr(ExprId(head.b));
    }
    let mut argc = 0;
    while head.tag == ExprTag::App {
        argc += 1;
        head = a.get_expr(ExprId(head.a));
    }
    if head.tag != ExprTag::Const {
        return PropCheck::NotProp;
    }
    let Some(id) = a.get_decl_id(NameId(head.a)) else {
        return PropCheck::UnknownHead;
    };
    if id.0 as usize >= before {
        return PropCheck::UnknownHead;
    }
    let mut pred = a.get_expr(decl_type(a.get_decl(id)));
    for _ in 0..argc {
        if pred.tag != ExprTag::ForallE {
            return PropCheck::NotProp;
        }
        pred = a.get_expr(ExprId(pred.b));
    }
    if pred.tag == ExprTag::Sort && LevelId(pred.a) == LevelId::ZERO {
        PropCheck::IsProp
    } else {
        PropCheck::NotProp
    }
}

fn is_prop_cheap(a: &GlobalArena, ty: ExprId, before: usize) -> bool {
    check_prop_cheap(a, ty, before) == PropCheck::IsProp
}

fn origin_of(origins: &[(u32, usize)], idx: usize) -> usize {
    let pos = origins.partition_point(|&(start, _)| (start as usize) <= idx);
    debug_assert!(pos > 0);
    origins[pos - 1].1
}
fn subsumes(a: &GlobalArena, first: &Decl, second: &Decl, before: usize) -> bool {
    if decl_type(first) != decl_type(second) {
        return false;
    }
    match (first, second) {
        (
            Decl::Theorem {
                level_params: p,
                all,
                ..
            },
            Decl::Theorem {
                level_params: q,
                all: others,
                ..
            },
        ) => p == q && all == others,
        (
            Decl::Theorem {
                level_params: p,
                all,
                ..
            },
            Decl::Axiom {
                name,
                level_params: q,
                is_unsafe: false,
                ..
            },
        ) => p == q && all.as_ref() == [*name],
        (
            Decl::Axiom {
                level_params: p,
                is_unsafe: x,
                ty,
                ..
            },
            Decl::Axiom {
                level_params: q,
                is_unsafe: y,
                ..
            },
        ) => p == q && x == y && is_prop_cheap(a, *ty, before),
        _ => false,
    }
}
// Compact only the newly appended suffix. Moving a canonical theorem into the
// previous slot preserves DeclIds already referenced by earlier modules.
pub(super) fn merge_reexports(a: &mut GlobalArena, start: usize, first_block: usize) -> Result<()> {
    let end = a.num_decls();
    if (start..end).all(|i| a.get_decl_id(a.decls[i].name()) == Some(DeclId(i as u32))) {
        return Ok(());
    }
    let mut boundaries = Vec::with_capacity(end - start + 1);
    let mut write = start;
    for read in start..end {
        boundaries.push(write as u32);
        let name = a.decls[read].name();
        let first = a
            .get_decl_id(name)
            .ok_or_else(|| format_error("missing declaration index"))?
            .0 as usize;
        if first == read {
            a.decls.swap(read, write);
            a.decl_meta.swap(read, write);
            a.decl_by_name.insert(name, DeclId(write as u32));
            write += 1;
        } else if subsumes(a, &a.decls[read], &a.decls[first], read) {
            a.decls.swap(first, read);
            a.decl_meta.swap(first, read);
        } else if !subsumes(a, &a.decls[first], &a.decls[read], read) {
            return Err(KernelError::new(
                "olean_duplicate_constant",
                a.format_name(name),
            ));
        }
    }
    boundaries.push(write as u32);
    a.decls.truncate(write);
    a.decl_meta.truncate(write);
    for span in &mut a.inductive_blocks[first_block..] {
        for edge in [
            &mut span.types_start,
            &mut span.types_end,
            &mut span.ctors_start,
            &mut span.ctors_end,
            &mut span.recs_start,
            &mut span.recs_end,
        ] {
            *edge = boundaries[*edge as usize - start];
        }
    }
    Ok(())
}

/// Associative re-export reconciliation for contiguous sub-range merges.
///
/// Matches `merge_reexports` identically while preserving exact originating module
/// indices and deferring `isPropCheap` checks whose head predicate has not yet appeared
/// in a non-prefix sub-range `[l..r)` with `l > 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn merge_reexports_range(
    a: &mut GlobalArena,
    start: usize,
    first_block: usize,
    dst_is_global_prefix: bool,
    dst_origins: &mut Vec<(u32, usize)>,
    src_origins: &[(u32, usize)],
    deferred: &mut Vec<DeferredPropCheck>,
    upgraded_from_axiom: &mut Vec<DeferredPropCheck>,
) -> std::result::Result<(), (usize, KernelError)> {
    let end = a.num_decls();
    if (start..end).all(|i| a.get_decl_id(a.decls[i].name()) == Some(DeclId(i as u32))) {
        dst_origins.reserve(src_origins.len());
        for &(off, module) in src_origins {
            dst_origins.push((off + start as u32, module));
        }
        return Ok(());
    }
    let mut boundaries = Vec::with_capacity(end - start + 1);
    let mut write = start;
    for read in start..end {
        boundaries.push(write as u32);
        let name = a.decls[read].name();
        let read_mod = origin_of(src_origins, read - start);
        let first = a
            .get_decl_id(name)
            .ok_or_else(|| (read_mod, format_error("missing declaration index")))?
            .0 as usize;
        if first == read {
            a.decls.swap(read, write);
            a.decl_meta.swap(read, write);
            a.decl_by_name.insert(name, DeclId(write as u32));
            write += 1;
        } else if subsumes(a, &a.decls[read], &a.decls[first], read) {
            if !dst_is_global_prefix
                && matches!(a.decls[first], Decl::Axiom { .. })
                && matches!(a.decls[read], Decl::Theorem { .. })
            {
                let first_mod = if first < start {
                    origin_of(dst_origins, first)
                } else {
                    origin_of(src_origins, first - start)
                };
                upgraded_from_axiom.push(DeferredPropCheck {
                    name,
                    ty: decl_type(&a.decls[first]),
                    module: first_mod,
                });
            }
            a.decls.swap(first, read);
            a.decl_meta.swap(first, read);
        } else if !subsumes(a, &a.decls[first], &a.decls[read], read) {
            let defer_axiom = !dst_is_global_prefix
                && decl_type(&a.decls[first]) == decl_type(&a.decls[read])
                && matches!(
                    (&a.decls[first], &a.decls[read]),
                    (
                        Decl::Axiom {
                            level_params: p,
                            is_unsafe: x,
                            ty,
                            ..
                        },
                        Decl::Axiom {
                            level_params: q,
                            is_unsafe: y,
                            ..
                        },
                    ) if p == q
                        && x == y
                        && check_prop_cheap(a, *ty, read) == PropCheck::UnknownHead
                );
            if defer_axiom {
                deferred.push(DeferredPropCheck {
                    name,
                    ty: decl_type(&a.decls[read]),
                    module: read_mod,
                });
            } else {
                return Err((
                    read_mod,
                    KernelError::new("olean_duplicate_constant", a.format_name(name)),
                ));
            }
        }
    }
    boundaries.push(write as u32);
    a.decls.truncate(write);
    a.decl_meta.truncate(write);
    for span in &mut a.inductive_blocks[first_block..] {
        for edge in [
            &mut span.types_start,
            &mut span.types_end,
            &mut span.ctors_start,
            &mut span.ctors_end,
            &mut span.recs_start,
            &mut span.recs_end,
        ] {
            *edge = boundaries[*edge as usize - start];
        }
    }
    let src_len = (end - start) as u32;
    for (idx, &(off, module)) in src_origins.iter().enumerate() {
        let next_off = src_origins
            .get(idx + 1)
            .map_or(src_len, |&(next, _)| next);
        let new_start = boundaries[off as usize];
        let new_end = boundaries[next_off as usize];
        if new_start < new_end {
            dst_origins.push((new_start, module));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn platform_search_list_preserves_root_order() {
        let roots = [PathBuf::from("project libs"), PathBuf::from("toolchain")];
        let value = env::join_paths(&roots).unwrap();
        assert_eq!(OleanSearchPath::from_path_list(&value).roots, roots);
    }
    #[test]
    fn proof_reexports_upgrade_axioms_and_preserve_ids() {
        let mut a = GlobalArena::new();
        let p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let th = a.intern_name_str(NameId::ANONYMOUS, "h");
        let other = a.intern_name_str(NameId::ANONYMOUS, "other");
        let sort = a.intern_sort(LevelId::ZERO);
        let pred = a.intern_const(p, &[]);
        let axiom = |name, ty| Decl::Axiom {
            name,
            ty,
            level_params: Box::default(),
            is_unsafe: false,
        };
        a.push_decl(axiom(p, sort));
        a.push_decl(axiom(th, pred));
        a.push_decl(axiom(th, pred));
        a.push_decl(axiom(other, sort));
        merge_reexports(&mut a, 2, 0).unwrap();
        assert_eq!(a.get_decl_id(other), Some(DeclId(2)));
        a.push_decl(Decl::Theorem {
            name: th,
            ty: pred,
            val: pred,
            level_params: Box::default(),
            all: vec![th].into(),
        });
        merge_reexports(&mut a, 3, 0).unwrap();
        a.push_decl(axiom(th, pred));
        merge_reexports(&mut a, 3, 0).unwrap();
        assert!(matches!(a.get_decl(DeclId(1)), Decl::Theorem { .. }));
        assert_eq!(a.num_decls(), 3);
        assert_eq!(a.decl_meta.len(), 3);
        a.push_decl(axiom(th, sort));
        assert_eq!(
            merge_reexports(&mut a, 3, 0).unwrap_err().code,
            "olean_duplicate_constant"
        );
    }
    #[test]
    fn discovery_reads_only_header_and_import_branch() {
        // Only the prefix, root and empty imports array are backed by bytes.
        // All other root fields point into a large unavailable declaration section.
        let base = 0x8000u64;
        let mut b = vec![0u8; 176];
        b[..6].copy_from_slice(b"olean\x02");
        b[80..88].copy_from_slice(&base.to_le_bytes());
        b[88..96].copy_from_slice(&(base + 120).to_le_bytes());
        b[96 + 4] = 1;
        b[96 + 7] = 246;
        b[120 + 4] = 56;
        b[120 + 6] = 5;
        b[128..136].copy_from_slice(&(base + 96).to_le_bytes());
        for field in b[136..168].as_chunks_mut::<8>().0 {
            field.copy_from_slice(&(base + 4096).to_le_bytes())
        }
        assert!(metadata(Cursor::new(b), 1 << 30)
            .unwrap()
            .imports
            .is_empty());
    }
}
