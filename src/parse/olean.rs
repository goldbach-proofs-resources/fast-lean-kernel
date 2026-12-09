//! Reader for Lean's little-endian, 64-bit compact-region module format.
use crate::arena::intern::GlobalArena;
use crate::types::*;
use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::sync::Arc;

type Result<T> = std::result::Result<T, KernelError>;
fn invalid(reason: &str) -> KernelError {
    KernelError::new("olean_format", reason)
}
fn fixed<const N: usize>(bytes: &[u8], off: usize) -> Result<[u8; N]> {
    bytes
        .get(off..)
        .and_then(|s| s.first_chunk().copied())
        .ok_or_else(|| invalid("truncated object"))
}
fn word(b: &[u8], off: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(fixed(b, off)?))
}
fn size(b: &[u8], off: usize) -> Result<usize> {
    usize::try_from(word(b, off)?).map_err(|_| invalid("size overflow"))
}
fn text_field(b: &[u8]) -> Result<&str> {
    let n = b.iter().position(|v| *v == 0).unwrap_or(b.len());
    if b[n..].iter().any(|v| *v != 0) || !b[..n].iter().all(|v| v.is_ascii_graphic()) {
        return Err(invalid("invalid header text"));
    }
    std::str::from_utf8(&b[..n]).map_err(|_| invalid("invalid header text"))
}
#[derive(Debug, Clone, Copy)]
pub struct OleanHeader<'a> {
    pub format_version: u8,
    pub flags: u8,
    pub lean_version: Option<&'a str>,
    pub git_hash: &'a str,
    pub base_addr: u64,
}
impl<'a> OleanHeader<'a> {
    pub(super) fn read(b: &'a [u8]) -> Result<(Self, usize)> {
        if b.get(..5) != Some(b"olean") {
            return Err(invalid("bad magic"));
        }
        let (len, flags, lean_version, git_hash) = match b.get(5) {
            Some(1) if b.len() >= 56 => (56, 0, None, text_field(&b[6..48])?),
            Some(2) if b.len() >= 88 && b[6] & !1 == 0 => (
                88,
                b[6],
                Some(text_field(&b[7..40])?),
                text_field(&b[40..80])?,
            ),
            _ => return Err(invalid("unsupported or truncated header")),
        };
        if !git_hash.is_empty()
            && (git_hash.len() != 40 || !git_hash.bytes().all(|v| v.is_ascii_hexdigit()))
        {
            return Err(invalid("invalid git hash"));
        }
        let base_addr = word(b, len - 8)?;
        if base_addr == 0 || base_addr % 8 != 0 || base_addr.checked_add(b.len() as u64).is_none() {
            return Err(invalid("invalid base address"));
        }
        Ok((
            Self {
                format_version: b[5],
                flags,
                lean_version,
                git_hash,
                base_addr,
            },
            len,
        ))
    }
}

// Consecutive little-endian fields are borrowed even when the input slice is unaligned.
#[derive(Clone, Copy, Debug)]
pub struct Fields<'a>(&'a [u8]);
impl<'a> Fields<'a> {
    pub fn iter(self) -> impl ExactSizeIterator<Item = u64> + 'a {
        self.0
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
    }
    fn at(self, i: usize) -> Result<u64> {
        word(
            self.0,
            i.checked_mul(8).ok_or_else(|| invalid("field overflow"))?,
        )
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Object<'a> {
    Scalar(u64),
    Ctor {
        tag: u8,
        fields: Fields<'a>,
        scalars: &'a [u8],
    },
    Array(Fields<'a>),
    String(&'a str),
    Mpz {
        negative: bool,
        limbs: &'a [u8],
    },
    ScalarArray(&'a [u8]),
    Thunk(Fields<'a>),
    RuntimeRef(Fields<'a>),
}
impl<'a> Object<'a> {
    fn fields(self) -> Fields<'a> {
        match self {
            Self::Ctor { fields, .. }
            | Self::Array(fields)
            | Self::Thunk(fields)
            | Self::RuntimeRef(fields) => fields,
            _ => Fields(&[]),
        }
    }
}
fn payload(b: &[u8], start: usize, count: usize, width: usize) -> Result<(&[u8], usize)> {
    let end = count
        .checked_mul(width)
        .and_then(|n| start.checked_add(n))
        .ok_or_else(|| invalid("object size overflow"))?;
    Ok((
        b.get(start..end)
            .ok_or_else(|| invalid("truncated payload"))?,
        end,
    ))
}
pub(super) fn decode<'a>(
    b: &'a [u8],
    addr: u64,
    h: OleanHeader<'_>,
) -> Result<(Object<'a>, usize)> {
    let head = fixed::<8>(b, 0)?;
    if head[..4] != [0; 4] {
        return Err(invalid("unexpected reference count"));
    }
    let sz = u16::from_le_bytes([head[4], head[5]]) as usize;
    let other = head[6] as usize;
    let tag = head[7];
    match tag {
        t if t <= 243 || (t == 244 && h.format_version == 1) => {
            let (f, end) = payload(b, 8, other, 8)?;
            let sc = b.get(end..sz).ok_or_else(|| invalid("invalid ctor size"))?;
            Ok((
                Object::Ctor {
                    tag,
                    fields: Fields(f),
                    scalars: sc,
                },
                sz,
            ))
        }
        246 | 248 | 249 => {
            let n = size(b, 8)?;
            if sz != 1 || size(b, 16)? != n {
                return Err(invalid("invalid compact container"));
            }
            match tag {
                246 => {
                    let (p, e) = payload(b, 24, n, 8)?;
                    Ok((Object::Array(Fields(p)), e))
                }
                248 if other != 0 => {
                    let (p, e) = payload(b, 24, n, other)?;
                    Ok((Object::ScalarArray(p), e))
                }
                249 => {
                    let (p, e) = payload(b, 32, n, 1)?;
                    let s = std::str::from_utf8(
                        p.strip_suffix(&[0])
                            .ok_or_else(|| invalid("missing string terminator"))?,
                    )
                    .map_err(|_| invalid("invalid UTF-8"))?;
                    if s.chars().count() != size(b, 24)? {
                        return Err(invalid("invalid string length"));
                    }
                    Ok((Object::String(s), e))
                }
                _ => Err(invalid("zero element width")),
            }
        }
        250 => {
            let count = i32::from_le_bytes(fixed(b, 12)?);
            let gmp = h.flags & 1 != 0
                || (h.format_version == 1 && sz == 24 + count.unsigned_abs() as usize * 8);
            let (n, width, negative) = if gmp {
                if u32::from_le_bytes(fixed(b, 8)?) != count.unsigned_abs() {
                    return Err(invalid("invalid GMP limb count"));
                }
                (count.unsigned_abs() as usize, 8, count < 0)
            } else {
                (
                    u32::from_le_bytes(fixed(b, 12)?) as usize,
                    4,
                    fixed::<1>(b, 8)?[0] != 0,
                )
            };
            let (p, e) = payload(b, 24, n, width)?;
            if addr.checked_add(24) != Some(word(b, 16)?) || sz != e {
                return Err(invalid("invalid MPZ storage"));
            }
            Ok((Object::Mpz { negative, limbs: p }, e))
        }
        244 | 251..=253 => {
            let expected = if matches!(tag, 251 | 252) { 24 } else { 16 };
            if sz != expected || (expected == 24 && word(b, 16)? != 0) {
                return Err(invalid("invalid runtime reference"));
            }
            let (f, _) = payload(b, 8, 1, 8)?;
            Ok((
                if tag == 251 {
                    Object::Thunk(Fields(f))
                } else {
                    Object::RuntimeRef(Fields(f))
                },
                sz,
            ))
        }
        _ => Err(invalid("unsupported runtime tag")),
    }
}

#[derive(Debug)]
struct Segment<'a> {
    header: OleanHeader<'a>,
    bytes: &'a [u8],
    // Zero for payload/padding, 1 pending, 2 active, 3 fully validated.
    state: Vec<u8>,
}
impl<'a> Segment<'a> {
    #[inline]
    fn index(&self, p: u64) -> Option<usize> {
        let off = p.wrapping_sub(self.header.base_addr);
        (off < self.bytes.len() as u64 && off & 7 == 0).then_some((off / 8) as usize)
    }
    fn object(&self, i: usize) -> Result<Object<'a>> {
        Ok(decode(
            &self.bytes[i * 8..],
            self.header.base_addr + (i * 8) as u64,
            self.header,
        )?
        .0)
    }
}

#[derive(Debug, Default)]
struct Regions<'a> {
    parts: Vec<Segment<'a>>,
}
impl<'a> Regions<'a> {
    #[inline]
    fn object(&self, p: u64) -> Result<Object<'a>> {
        if p & 1 != 0 {
            return Ok(Object::Scalar(p >> 1));
        }
        for seg in &self.parts {
            if let Some(i) = seg.index(p) {
                if seg.state[i] != 3 {
                    break;
                }
                return seg.object(i);
            }
        }
        Err(invalid(
            "pointer does not address an aligned object in a loaded region",
        ))
    }
    fn push(&mut self, bytes: &'a [u8]) -> Result<u64> {
        let (header, h) = OleanHeader::read(bytes)?;
        if let Some(first) = self.parts.first().map(|s| s.header) {
            if (
                first.format_version,
                first.flags,
                first.lean_version,
                first.git_hash,
            ) != (
                header.format_version,
                header.flags,
                header.lean_version,
                header.git_hash,
            ) {
                return Err(KernelError::new(
                    "olean_toolchain_mismatch",
                    "incompatible compact-region headers in one module",
                ));
            }
        }
        if self.parts.iter().any(|s| {
            header.base_addr < s.header.base_addr + s.bytes.len() as u64
                && s.header.base_addr < header.base_addr + bytes.len() as u64
        }) {
            return Err(invalid("overlapping compact regions"));
        }
        let root = word(bytes, h)?;
        let mut seg = Segment {
            header,
            bytes,
            state: vec![0; bytes.len().div_ceil(8)],
        };
        let mut at = h + 8;
        let mut pending = Vec::new();
        while at < bytes.len() {
            let (obj, n) = decode(&bytes[at..], header.base_addr + at as u64, header)?;
            // Compaction normally emits children first. Finish these nodes in one
            // pass; only forward edges need the explicit DFS below.
            let mut ready = true;
            for p in obj.fields().iter().filter(|p| p & 1 == 0) {
                if let Some(j) = seg.index(p) {
                    ready &= seg.state[j] == 3
                } else if !self
                    .parts
                    .iter()
                    .any(|s| s.index(p).is_some_and(|j| s.state[j] == 3))
                {
                    return Err(invalid("pointer outside validated compact regions"));
                }
            }
            seg.state[at / 8] = if ready {
                3
            } else {
                pending.push(at / 8);
                1
            };
            at = at
                .checked_add(n)
                .and_then(|v| v.checked_add(7))
                .ok_or_else(|| invalid("size overflow"))?
                & !7;
        }
        if at != bytes.len() {
            return Err(invalid("truncated object padding"));
        }
        let mut stack = Vec::new();
        for i in pending {
            if seg.state[i] == 3 {
                continue;
            }
            seg.state[i] = 2;
            stack.push((i, seg.object(i)?.fields().iter()));
            while let Some((i, children)) = stack.last_mut() {
                let Some(p) = children.next() else {
                    seg.state[*i] = 3;
                    stack.pop();
                    continue;
                };
                if p & 1 != 0 {
                    continue;
                }
                let Some(j) = seg.index(p) else { continue }; // earlier segments checked in scan
                match seg.state[j] {
                    3 => {}
                    1 => {
                        seg.state[j] = 2;
                        stack.push((j, seg.object(j)?.fields().iter()))
                    }
                    2 => return Err(invalid("cycle in compact region")),
                    _ => return Err(invalid("pointer does not address an object")),
                }
            }
        }
        self.parts.push(seg);
        self.object(root)?;
        Ok(root)
    }
}
#[derive(Debug)]
pub struct OleanModule<'a> {
    pub header: OleanHeader<'a>,
    pub imports: Fields<'a>,
    pub const_names: Fields<'a>,
    pub constants: Fields<'a>,
    pub extra_const_names: Fields<'a>,
    regions: Arc<Regions<'a>>,
    budget: usize,
    import_flags: usize,
}
impl<'a> OleanModule<'a> {
    pub fn object(&self, p: u64) -> Result<Object<'a>> {
        self.regions.object(p)
    }
    fn ctor(&self, p: u64) -> Result<(u8, Fields<'a>, &'a [u8])> {
        match self.object(p)? {
            Object::Ctor {
                tag,
                fields,
                scalars,
            } => Ok((tag, fields, scalars)),
            _ => Err(invalid("expected constructor")),
        }
    }
    fn record(&self, p: u64, tag: u8, n: usize) -> Result<(Fields<'a>, &'a [u8])> {
        let (t, f, s) = self.ctor(p)?;
        if t != tag || f.iter().len() != n {
            return Err(invalid("unexpected record layout"));
        }
        Ok((f, s))
    }
    fn array(&self, p: u64) -> Result<Fields<'a>> {
        match self.object(p)? {
            Object::Array(f) => Ok(f),
            _ => Err(invalid("expected array")),
        }
    }
    fn string(&self, p: u64) -> Result<&'a str> {
        match self.object(p)? {
            Object::String(s) => Ok(s),
            _ => Err(invalid("expected string")),
        }
    }
    fn nat(&self, p: u64) -> Result<u64> {
        match self.object(p)? {
            Object::Scalar(v) => Ok(v),
            Object::Mpz {
                negative: false,
                limbs,
            } => BigUint::from_bytes_le(limbs)
                .to_u64()
                .ok_or_else(|| invalid("natural exceeds u64")),
            _ => Err(invalid("expected natural")),
        }
    }
    fn small(&self, p: u64) -> Result<u32> {
        self.nat(p)?
            .try_into()
            .map_err(|_| invalid("natural exceeds u32"))
    }
}
pub fn parse_olean_bytes(bytes: &[u8]) -> Result<OleanModule<'_>> {
    let mut regions = Regions::default();
    let root = regions.push(bytes)?;
    module_view(Arc::new(regions), root, bytes.len())
}
fn module_view<'a>(regions: Arc<Regions<'a>>, root: u64, len: usize) -> Result<OleanModule<'a>> {
    let empty = Fields(&[]);
    let mut m = OleanModule {
        header: regions.parts[0].header,
        regions,
        budget: len.saturating_mul(16),
        import_flags: 0,
        imports: empty,
        const_names: empty,
        constants: empty,
        extra_const_names: empty,
    };
    let (f, s) = m.record(root, 0, 5)?;
    // ModuleData gained the isModule scalar with Lean's module system.
    let import_flags = if s.is_empty() {
        1
    } else {
        flag(s, 0)?;
        3
    };
    m.import_flags = import_flags;
    m.imports = m.array(f.at(0)?)?;
    m.const_names = m.array(f.at(1)?)?;
    m.constants = m.array(f.at(2)?)?;
    m.extra_const_names = m.array(f.at(3)?)?;
    m.array(f.at(4)?)?;
    if m.const_names.iter().len() != m.constants.iter().len() {
        return Err(invalid("constant array length mismatch"));
    }
    Ok(m)
}
fn byte(s: &[u8], i: usize) -> Result<u8> {
    s.get(i)
        .copied()
        .ok_or_else(|| invalid("missing scalar field"))
}
fn flag(s: &[u8], i: usize) -> Result<bool> {
    match byte(s, i)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(invalid("invalid boolean")),
    }
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
enum Role {
    Name,
    Level,
    Expr,
}
use Role::{Expr, Level, Name};
// Serialized addresses are aligned and dense inside each segment. The common
// case stores one typed handle at its word offset. Preserve arbitrary u32 IDs
// and valid objects interpreted in more than one role in the overflow map.
struct TypedIds {
    segments: Vec<(u64, Vec<u32>)>,
    overflow: HashMap<(Role, u64), u32>,
}
impl TypedIds {
    fn new(m: &OleanModule<'_>) -> Self {
        Self {
            segments: m
                .regions
                .parts
                .iter()
                .map(|s| (s.header.base_addr, vec![0; s.state.len()]))
                .collect(),
            overflow: HashMap::default(),
        }
    }
    #[inline]
    fn get(&self, role: Role, ptr: u64) -> Option<u32> {
        if ptr & 7 != 0 {
            return (ptr == 1 && role != Expr).then_some(0);
        }
        for (base, slots) in &self.segments {
            let i = ptr.wrapping_sub(*base) / 8;
            if i < slots.len() as u64 {
                let slot = slots[i as usize];
                if slot == 0 {
                    return None;
                }
                if slot & 3 == role as u32 + 1 {
                    return Some(slot >> 2);
                }
                return self.overflow.get(&(role, ptr)).copied();
            }
        }
        None
    }
    fn insert(&mut self, role: Role, ptr: u64, id: u32) {
        for (base, slots) in &mut self.segments {
            let i = ptr.wrapping_sub(*base) / 8;
            if i < slots.len() as u64 {
                let slot = &mut slots[i as usize];
                if *slot == 0 && id <= u32::MAX >> 2 {
                    *slot = (id << 2) | (role as u32 + 1);
                } else {
                    // A nonzero slot with tag zero designates overflow only.
                    if *slot == 0 {
                        *slot = 4
                    }
                    self.overflow.insert((role, ptr), id);
                }
                return;
            }
        }
        unreachable!("only validated constructor pointers are memoized")
    }
}
struct Lower<'a, 'b> {
    m: &'b OleanModule<'a>,
    arena: &'b mut GlobalArena,
    ids: TypedIds,
    // Shared tails in compact lists expand into owned slices in the arena.
    remaining: usize,
}
impl Lower<'_, '_> {
    fn charge(&mut self, n: usize) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(n)
            .ok_or_else(|| invalid("expanded module exceeds loading budget"))?;
        Ok(())
    }
    fn list(&mut self, mut p: u64) -> Result<Vec<u64>> {
        let mut result = Vec::new();
        while p != 1 {
            self.charge(8)?;
            let (f, _) = self.m.record(p, 1, 2)?;
            result.push(f.at(0)?);
            p = f.at(1)?
        }
        Ok(result)
    }
    fn id(&self, r: Role, p: u64) -> Result<u32> {
        self.ids
            .get(r, p)
            .ok_or_else(|| invalid("typed child missing"))
    }
    fn ensure(&mut self, role: Role, ptr: u64) -> Result<u32> {
        if let Some(id) = self.ids.get(role, ptr) {
            return Ok(id);
        }
        let mut stack = vec![(role, ptr, false)];
        while let Some((r, p, finish)) = stack.pop() {
            if self.ids.get(r, p).is_some() {
                continue;
            }
            let (t, f, s) = self.m.ctor(p)?;
            let roles: &[Option<Role>] = match (r, t) {
                (Name, 1 | 2) => &[Some(Name), None],
                (Level, 0) => &[],
                (Level, 1) => &[Some(Level)],
                (Level, 2 | 3) => &[Some(Level), Some(Level)],
                (Level, 4) => &[Some(Name)],
                (Expr, 0 | 9) => &[None],
                (Expr, 3) => &[Some(Level)],
                (Expr, 4) => &[Some(Name), None],
                (Expr, 5) => &[Some(Expr), Some(Expr)],
                (Expr, 6 | 7) => &[Some(Name), Some(Expr), Some(Expr)],
                (Expr, 8) => &[Some(Name), Some(Expr), Some(Expr), Some(Expr)],
                (Expr, 10) => &[None, Some(Expr)],
                (Expr, 11) => &[Some(Name), None, Some(Expr)],
                _ => {
                    return Err(invalid(
                        "unsupported name, universe or expression constructor",
                    ))
                }
            };
            if f.iter().len() != roles.len() {
                return Err(invalid("invalid typed constructor arity"));
            }
            if !finish {
                stack.push((r, p, true));
                for (field, k) in f.iter().zip(roles) {
                    if let Some(k) = k {
                        stack.push((*k, field, false))
                    }
                }
                if r == Expr && t == 4 {
                    for item in self.list(f.at(1)?)? {
                        stack.push((Level, item, false))
                    }
                }
                continue;
            }
            let name = |i| self.id(Name, f.at(i)?).map(NameId);
            let level = |i| self.id(Level, f.at(i)?).map(LevelId);
            let expr = |i| self.id(Expr, f.at(i)?).map(ExprId);
            let id = match (r, t) {
                (Name, 1) => {
                    let parent = name(0)?;
                    let st = self.m.string(f.at(1)?)?;
                    self.charge(st.len())?;
                    self.arena.intern_name_str(parent, st).0
                }
                (Name, 2) => {
                    self.arena
                        .intern_name_num(name(0)?, self.m.nat(f.at(1)?)?)
                        .0
                }
                (Level, 0) => 0,
                (Level, 1) => self.arena.intern_level(LevelNode::Succ(level(0)?)).0,
                (Level, 2) => {
                    self.arena
                        .intern_level(LevelNode::Max(level(0)?, level(1)?))
                        .0
                }
                (Level, 3) => {
                    self.arena
                        .intern_level(LevelNode::IMax(level(0)?, level(1)?))
                        .0
                }
                (Level, 4) => self.arena.intern_level(LevelNode::Param(name(0)?)).0,
                (Expr, 0) => self.arena.intern_bvar(self.m.small(f.at(0)?)?).0,
                (Expr, 3) => self.arena.intern_sort(level(0)?).0,
                (Expr, 4) => {
                    let n = name(0)?;
                    let levels = self
                        .list(f.at(1)?)?
                        .into_iter()
                        .map(|q| self.id(Level, q).map(LevelId))
                        .collect::<Result<Vec<_>>>()?;
                    self.arena.intern_const(n, &levels).0
                }
                (Expr, 5) => self.arena.intern_app(expr(0)?, expr(1)?).0,
                (Expr, 6 | 7) => {
                    let info = match byte(s, 8)? {
                        0 => BinderInfo::Default,
                        1 => BinderInfo::Implicit,
                        2 => BinderInfo::StrictImplicit,
                        3 => BinderInfo::InstImplicit,
                        _ => return Err(invalid("invalid binder info")),
                    };
                    let (n, ty, body) = (name(0)?, expr(1)?, expr(2)?);
                    if t == 6 {
                        self.arena.intern_lam(n, ty, body, info).0
                    } else {
                        self.arena.intern_forall(n, ty, body, info).0
                    }
                }
                (Expr, 8) => {
                    self.arena
                        .intern_let(name(0)?, expr(1)?, expr(2)?, expr(3)?, flag(s, 8)?)
                        .0
                }
                (Expr, 9) => {
                    let (lt, lf, _) = self.m.ctor(f.at(0)?)?;
                    if lf.iter().len() != 1 {
                        return Err(invalid("invalid literal layout"));
                    }
                    let val = lf.at(0)?;
                    match (lt, self.m.object(val)?) {
                        (0, Object::Scalar(v)) => self.arena.intern_nat_u64(v).0,
                        (
                            0,
                            Object::Mpz {
                                negative: false,
                                limbs,
                            },
                        ) => {
                            self.charge(limbs.len())?;
                            self.arena.intern_nat_big(&BigUint::from_bytes_le(limbs)).0
                        }
                        (1, Object::String(st)) => {
                            self.charge(st.len())?;
                            self.arena.intern_str(st).0
                        }
                        _ => return Err(invalid("invalid literal")),
                    }
                }
                (Expr, 10) => self.arena.intern_mdata(expr(1)?).0,
                (Expr, 11) => {
                    self.arena
                        .intern_proj(name(0)?, self.m.small(f.at(1)?)?, expr(2)?)
                        .0
                }
                _ => return Err(invalid("unexpected constructor")),
            };
            self.ids.insert(r, p, id);
        }
        self.id(role, ptr)
    }
    fn name(&mut self, p: u64) -> Result<NameId> {
        self.ensure(Name, p).map(NameId)
    }
    fn expr(&mut self, p: u64) -> Result<ExprId> {
        self.ensure(Expr, p).map(ExprId)
    }
    fn names(&mut self, p: u64) -> Result<Box<[NameId]>> {
        self.list(p)?.into_iter().map(|v| self.name(v)).collect()
    }
    fn decl(&mut self, p: u64) -> Result<Decl> {
        let (t, outer, _) = self.m.ctor(p)?;
        let arity = *[1, 4, 3, 3, 1, 6, 5, 7]
            .get(t as usize)
            .ok_or_else(|| invalid("invalid ConstantInfo tag"))?;
        if outer.iter().len() != 1 {
            return Err(invalid("invalid ConstantInfo wrapper"));
        }
        let (f, s) = self.m.record(outer.at(0)?, 0, arity)?;
        let (common, _) = self.m.record(f.at(0)?, 0, 3)?;
        let name = self.name(common.at(0)?)?;
        let level_params = self.names(common.at(1)?)?;
        let ty = self.expr(common.at(2)?)?;
        let nat = |i| self.m.small(f.at(i)?);
        Ok(match t {
            0 => Decl::Axiom {
                name,
                level_params,
                ty,
                is_unsafe: flag(s, 0)?,
            },
            1 => {
                let safety = match byte(s, 0)? {
                    0 => DefinitionSafety::Unsafe,
                    1 => DefinitionSafety::Safe,
                    2 => DefinitionSafety::Partial,
                    _ => return Err(invalid("invalid definition safety")),
                };
                let hints = match f.at(2)? {
                    1 => ReducibilityHints::Opaque,
                    3 => ReducibilityHints::Abbrev,
                    p => {
                        let (_, s) = self.m.record(p, 2, 0)?;
                        ReducibilityHints::Regular(u32::from_le_bytes(fixed(s, 0)?))
                    }
                };
                Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val: self.expr(f.at(1)?)?,
                    hints,
                    safety,
                    all: self.names(f.at(3)?)?,
                }
            }
            2 => Decl::Theorem {
                name,
                level_params,
                ty,
                val: self.expr(f.at(1)?)?,
                all: self.names(f.at(2)?)?,
            },
            3 => Decl::Opaque {
                name,
                level_params,
                ty,
                val: self.expr(f.at(1)?)?,
                all: self.names(f.at(2)?)?,
                is_unsafe: flag(s, 0)?,
            },
            4 => Decl::Quot {
                name,
                level_params,
                ty,
                kind: match byte(s, 0)? {
                    0 => QuotKind::Type,
                    1 => QuotKind::Ctor,
                    2 => QuotKind::Lift,
                    3 => QuotKind::Ind,
                    _ => return Err(invalid("invalid quotient kind")),
                },
            },
            5 => {
                let (num_params, num_indices, num_nested) = (nat(1)?, nat(2)?, nat(5)?);
                Decl::Inductive(InductiveInfo {
                    name,
                    level_params,
                    ty,
                    num_params,
                    num_indices,
                    all: self.names(f.at(3)?)?,
                    ctors: self.names(f.at(4)?)?,
                    num_nested,
                    is_rec: flag(s, 0)?,
                    is_unsafe: flag(s, 1)?,
                    is_reflexive: flag(s, 2)?,
                })
            }
            6 => {
                let (cidx, num_params, num_fields) = (nat(2)?, nat(3)?, nat(4)?);
                Decl::Constructor(ConstructorInfo {
                    name,
                    level_params,
                    ty,
                    indep_ind: self.name(f.at(1)?)?,
                    cidx,
                    num_params,
                    num_fields,
                    is_unsafe: flag(s, 0)?,
                })
            }
            7 => {
                let (num_params, num_indices, num_motives, num_minors) =
                    (nat(2)?, nat(3)?, nat(4)?, nat(5)?);
                let mut rules = Vec::new();
                for rule in self.list(f.at(6)?)? {
                    let (r, _) = self.m.record(rule, 0, 3)?;
                    rules.push(RecursorRule {
                        ctor: self.name(r.at(0)?)?,
                        nfields: self.m.small(r.at(1)?)?,
                        rhs: self.expr(r.at(2)?)?,
                    })
                }
                Decl::Recursor(RecursorInfo {
                    name,
                    level_params,
                    ty,
                    all: self.names(f.at(1)?)?,
                    num_params,
                    num_indices,
                    num_motives,
                    num_minors,
                    rules: rules.into(),
                    k: flag(s, 0)?,
                    is_unsafe: flag(s, 1)?,
                })
            }
            _ => return Err(invalid("invalid ConstantInfo tag")),
        })
    }
}
#[derive(Default)]
struct Block {
    types: Vec<InductiveInfo>,
    ctors: Vec<ConstructorInfo>,
    recs: Vec<RecursorInfo>,
}
#[derive(Debug)]
pub struct OleanSummary {
    pub constants: usize,
    pub expr_nodes: usize,
    pub imports: usize,
}
pub fn load_olean_into_arena(bytes: &[u8], arena: &mut GlobalArena) -> Result<OleanSummary> {
    let m = parse_olean_bytes(bytes)?;
    if arena.num_names() == 1
        && arena.num_levels() == 1
        && arena.num_exprs() == 0
        && arena.num_decls() == 0
    {
        // Validate in isolation so failed imports leave all arena tables intact,
        // while preserving the caller's logical `arena_id`.
        let mut staged = GlobalArena::new();
        staged.copy_arena_id_from(arena);
        let summary = lower_module(&m, &mut staged)?;
        staged.format_version = arena.format_version.take();
        *arena = staged;
        return Ok(summary);
    }
    // Lower once directly into `arena` under a checkpoint so failed imports roll back
    // atomically without decoding the module twice.
    let ckpt = arena.checkpoint();
    match lower_module(&m, arena) {
        Ok(summary) => Ok(summary),
        Err(err) => {
            arena.rollback(ckpt);
            Err(err)
        }
    }
}
fn lower_module(m: &OleanModule<'_>, arena: &mut GlobalArena) -> Result<OleanSummary> {
    let before = arena.num_exprs();
    let mut l = Lower {
        m,
        arena,
        ids: TypedIds::new(m),
        remaining: m.budget,
    };
    read_header(&mut l, m)?;
    let decls = decode_table(&mut l, m)?;
    append_table(arena, decls)?;
    Ok(OleanSummary {
        constants: m.constants.iter().len(),
        expr_nodes: arena.num_exprs() - before,
        imports: m.imports.iter().len(),
    })
}
fn read_header(l: &mut Lower<'_, '_>, m: &OleanModule<'_>) -> Result<Vec<NameId>> {
    let mut imports = Vec::new();
    for import in m.imports.iter() {
        let (f, s) = m.record(import, 0, 1)?;
        imports.push(l.name(f.at(0)?)?);
        for i in 0..m.import_flags {
            flag(s, i)?;
        }
    }
    for n in m.extra_const_names.iter() {
        l.name(n)?;
    }
    Ok(imports)
}
fn decode_table(l: &mut Lower<'_, '_>, m: &OleanModule<'_>) -> Result<Vec<Decl>> {
    let mut decls = Vec::new();
    let mut seen = HashSet::default();

    for (n, c) in m.const_names.iter().zip(m.constants.iter()) {
        let d = l.decl(c)?;
        if l.name(n)? != d.name() || !seen.insert(d.name()) {
            return Err(invalid("duplicate or mismatched module constant name"));
        }
        decls.push(d);
    }
    Ok(decls)
}
fn append_table(arena: &mut GlobalArena, decls: Vec<Decl>) -> Result<()> {
    let mut owners = HashMap::default();
    for d in &decls {
        if let Decl::Inductive(i) = d {
            let first = *i
                .all
                .first()
                .ok_or_else(|| invalid("empty mutual inductive group"))?;
            if !i.all.contains(&i.name) {
                return Err(invalid("missing mutual inductive member"));
            }
            owners.insert(i.name, first);
        }
    }
    // Lean persists a name-indexed map. A constructor can precede its parent.
    let mut order = Vec::new();
    let mut blocks = HashMap::<NameId, Block>::default();
    for d in decls {
        let member = match &d {
            Decl::Inductive(i) => i.name,
            Decl::Constructor(c) => c.indep_ind,
            Decl::Recursor(r) => *r
                .all
                .first()
                .ok_or_else(|| invalid("empty recursor group"))?,
            _ => {
                order.push(Ok(d));
                continue;
            }
        };
        let key = *owners
            .get(&member)
            .ok_or_else(|| invalid("missing inductive owner"))?;
        let block = blocks.entry(key).or_insert_with(|| {
            order.push(Err(key));
            Block::default()
        });
        match d {
            Decl::Inductive(i) => block.types.push(i),
            Decl::Constructor(c) => block.ctors.push(c),
            Decl::Recursor(r) => block.recs.push(r),
            _ => {}
        }
    }
    for item in order {
        match item {
            Ok(d) => {
                arena.push_decl(d);
            }
            Err(key) => {
                if let Some(mut b) = blocks.remove(&key) {
                    let members = b.types.first().map(|i| i.all.as_ref()).unwrap_or_default();
                    let rank: HashMap<_, _> =
                        members.iter().enumerate().map(|(n, k)| (*k, n)).collect();
                    b.types.sort_by_key(|i| rank.get(&i.name).copied());
                    b.ctors
                        .sort_by_key(|c| (rank.get(&c.indep_ind).copied(), c.cidx));
                    arena.push_inductive_block(b.types, b.ctors, b.recs);
                }
            }
        }
    }
    Ok(())
}

/// Borrow both ModuleData roots, sharing the typed pointer cache and local arena.
pub(super) fn lower_private_parts(
    public: &[u8],
    server: Option<&[u8]>,
    private: &[u8],
) -> Result<(GlobalArena, usize, usize)> {
    let mut regions = Regions::default();
    let public_root = regions.push(public)?;
    let server_root = if let Some(bytes) = server {
        Some((regions.push(bytes)?, bytes.len()))
    } else {
        None
    };
    let root = regions.push(private)?;
    let prefix = if regions.parts[0].header.format_version == 1 {
        64
    } else {
        96
    };
    let len = regions.parts.iter().skip(1).fold(public.len(), |n, s| {
        n.saturating_add(s.bytes.len() - prefix)
    });
    let regions = Arc::new(regions);
    let public_mod = module_view(regions.clone(), public_root, public.len())?;
    let private_mod = module_view(regions.clone(), root, len)?;
    if let Some((srv_root, srv_bytes_len)) = server_root {
        let srv_len = public
            .len()
            .saturating_add(srv_bytes_len.saturating_sub(prefix));
        let server_mod = module_view(regions, srv_root, srv_len)?;
        validate_server_layer(&public_mod, &server_mod, &private_mod)?;
    }
    let constants = public_mod.constants.iter().len() + private_mod.constants.iter().len();
    let mut arena = GlobalArena::new();
    if let Some(upgrades) = lower_shared(&public_mod, &private_mod, &mut arena)? {
        return Ok((arena, constants, upgrades));
    }
    // Distinct wire objects may encode equivalent declarations, public and private
    // import lists may differ (`private import`), or a block may be one-sided.
    // Preserve the multi-region (`public + server + private`) semantic comparator.
    drop(arena);
    let mut arena = GlobalArena::new();
    lower_module(&public_mod, &mut arena)?;
    let mut other = GlobalArena::new();
    lower_module(&private_mod, &mut other)?;
    let upgrades = super::olean_private::reconcile(&mut arena, other)?;
    Ok((arena, constants, upgrades))
}

/// Compare two declarations already interned into the SAME `GlobalArena` (modulo alpha-equivalence
/// and `MData` wrappers), avoiding O(N * file_size) per-constant arena reallocation.
fn compare_decls_in_same_arena(arena: &GlobalArena, lhs: &Decl, rhs: &Decl) -> Result<()> {
    let conflict = |field: &str| {
        KernelError::new(
            "olean_server_conflict",
            format!(
                "{} / {field}: server/private declaration mismatch",
                arena.format_name(lhs.name())
            ),
        )
    };
    let same_expr =
        |a: ExprId, b: ExprId| a == b || super::equiv::expr_alpha_equiv(arena, a, arena, b);

    match (lhs, rhs) {
        (
            Decl::Axiom {
                level_params: lp1,
                ty: ty1,
                is_unsafe: u1,
                ..
            },
            Decl::Axiom {
                level_params: lp2,
                ty: ty2,
                is_unsafe: u2,
                ..
            },
        ) => {
            if lp1 != lp2 {
                return Err(conflict("level_params"));
            }
            if !same_expr(*ty1, *ty2) {
                return Err(conflict("type"));
            }
            if u1 != u2 {
                return Err(conflict("is_unsafe"));
            }
            Ok(())
        }
        (
            Decl::Definition {
                level_params: lp1,
                ty: ty1,
                val: v1,
                hints: h1,
                safety: s1,
                all: all1,
                ..
            },
            Decl::Definition {
                level_params: lp2,
                ty: ty2,
                val: v2,
                hints: h2,
                safety: s2,
                all: all2,
                ..
            },
        ) => {
            if lp1 != lp2 {
                return Err(conflict("level_params"));
            }
            if !same_expr(*ty1, *ty2) {
                return Err(conflict("type"));
            }
            if h1 != h2 {
                return Err(conflict("hints"));
            }
            if s1 != s2 {
                return Err(conflict("safety"));
            }
            if all1 != all2 {
                return Err(conflict("all"));
            }
            if !same_expr(*v1, *v2) {
                return Err(conflict("value"));
            }
            Ok(())
        }
        (
            Decl::Theorem {
                level_params: lp1,
                ty: ty1,
                val: v1,
                all: all1,
                ..
            },
            Decl::Theorem {
                level_params: lp2,
                ty: ty2,
                val: v2,
                all: all2,
                ..
            },
        ) => {
            if lp1 != lp2 {
                return Err(conflict("level_params"));
            }
            if !same_expr(*ty1, *ty2) {
                return Err(conflict("type"));
            }
            if all1 != all2 {
                return Err(conflict("all"));
            }
            if !same_expr(*v1, *v2) {
                return Err(conflict("value"));
            }
            Ok(())
        }
        (
            Decl::Opaque {
                level_params: lp1,
                ty: ty1,
                val: v1,
                is_unsafe: u1,
                all: all1,
                ..
            },
            Decl::Opaque {
                level_params: lp2,
                ty: ty2,
                val: v2,
                is_unsafe: u2,
                all: all2,
                ..
            },
        ) => {
            if lp1 != lp2 {
                return Err(conflict("level_params"));
            }
            if !same_expr(*ty1, *ty2) {
                return Err(conflict("type"));
            }
            if u1 != u2 {
                return Err(conflict("is_unsafe"));
            }
            if all1 != all2 {
                return Err(conflict("all"));
            }
            if !same_expr(*v1, *v2) {
                return Err(conflict("value"));
            }
            Ok(())
        }
        (
            Decl::Quot {
                level_params: lp1,
                ty: ty1,
                kind: k1,
                ..
            },
            Decl::Quot {
                level_params: lp2,
                ty: ty2,
                kind: k2,
                ..
            },
        ) => {
            if lp1 != lp2 {
                return Err(conflict("level_params"));
            }
            if !same_expr(*ty1, *ty2) {
                return Err(conflict("type"));
            }
            if k1 != k2 {
                return Err(conflict("quot.kind"));
            }
            Ok(())
        }
        (Decl::Inductive(a), Decl::Inductive(b)) => {
            if a.level_params != b.level_params {
                return Err(conflict("level_params"));
            }
            if !same_expr(a.ty, b.ty) {
                return Err(conflict("type"));
            }
            if a.num_params != b.num_params {
                return Err(conflict("num_params"));
            }
            if a.num_indices != b.num_indices {
                return Err(conflict("num_indices"));
            }
            if a.num_nested != b.num_nested {
                return Err(conflict("num_nested"));
            }
            if a.all != b.all {
                return Err(conflict("all"));
            }
            if a.ctors != b.ctors {
                return Err(conflict("ctors"));
            }
            if a.is_rec != b.is_rec {
                return Err(conflict("is_rec"));
            }
            if a.is_unsafe != b.is_unsafe {
                return Err(conflict("is_unsafe"));
            }
            if a.is_reflexive != b.is_reflexive {
                return Err(conflict("is_reflexive"));
            }
            Ok(())
        }
        (Decl::Constructor(a), Decl::Constructor(b)) => {
            if a.level_params != b.level_params {
                return Err(conflict("level_params"));
            }
            if !same_expr(a.ty, b.ty) {
                return Err(conflict("type"));
            }
            if a.indep_ind != b.indep_ind {
                return Err(conflict("indep_ind"));
            }
            if a.cidx != b.cidx {
                return Err(conflict("cidx"));
            }
            if a.num_params != b.num_params {
                return Err(conflict("num_params"));
            }
            if a.num_fields != b.num_fields {
                return Err(conflict("num_fields"));
            }
            if a.is_unsafe != b.is_unsafe {
                return Err(conflict("is_unsafe"));
            }
            Ok(())
        }
        (Decl::Recursor(a), Decl::Recursor(b)) => {
            if a.level_params != b.level_params {
                return Err(conflict("level_params"));
            }
            if !same_expr(a.ty, b.ty) {
                return Err(conflict("type"));
            }
            if a.all != b.all {
                return Err(conflict("all"));
            }
            if a.num_params != b.num_params {
                return Err(conflict("num_params"));
            }
            if a.num_indices != b.num_indices {
                return Err(conflict("num_indices"));
            }
            if a.num_motives != b.num_motives {
                return Err(conflict("num_motives"));
            }
            if a.num_minors != b.num_minors {
                return Err(conflict("num_minors"));
            }
            if a.k != b.k {
                return Err(conflict("is_k"));
            }
            if a.is_unsafe != b.is_unsafe {
                return Err(conflict("is_unsafe"));
            }
            if a.rules.len() != b.rules.len() {
                return Err(conflict("rules.len"));
            }
            for (x, y) in a.rules.iter().zip(&b.rules) {
                if x.ctor != y.ctor {
                    return Err(conflict("rules.ctor"));
                }
                if x.nfields != y.nfields {
                    return Err(conflict("rules.nfields"));
                }
                if !same_expr(x.rhs, y.rhs) {
                    return Err(conflict("rules.rhs"));
                }
            }
            Ok(())
        }
        _ => Err(conflict("kind")),
    }
}

/// Explicitly verify `.olean.server`'s `ModuleData` root against `.olean` and `.olean.private`:
/// every server import and constant must be accounted for in `.olean.private` (either wire-identical,
/// a public stub upgraded in `.olean.private`, or a compatible stub/identical declaration), preventing
/// silent omission or smuggling via the intermediate `.olean.server` layer.
fn validate_server_layer(
    public: &OleanModule<'_>,
    server: &OleanModule<'_>,
    private: &OleanModule<'_>,
) -> Result<()> {
    let mut scratch = GlobalArena::new();
    let mut l = Lower {
        m: private,
        arena: &mut scratch,
        ids: TypedIds::new(private),
        remaining: private.budget,
    };
    let priv_imports: HashSet<NameId> = read_header(&mut l, private)?.into_iter().collect();
    l.remaining = server.budget;
    for imp in read_header(&mut l, server)? {
        if !priv_imports.contains(&imp) {
            return Err(KernelError::new(
                "olean_server_conflict",
                format!(
                    "server import {} missing from .olean.private",
                    l.arena.format_name(imp)
                ),
            ));
        }
    }

    let mut priv_consts: HashMap<NameId, u64> = HashMap::default();
    priv_consts.reserve(private.const_names.iter().len());
    l.remaining = private.budget;
    for (n, p) in private.const_names.iter().zip(private.constants.iter()) {
        let name = l.name(n)?;
        if priv_consts.insert(name, p).is_some() {
            return Err(invalid("duplicate private module constant name"));
        }
    }

    let mut pub_consts: HashMap<NameId, u64> = HashMap::default();
    pub_consts.reserve(public.const_names.iter().len());
    l.remaining = public.budget;
    for (n, p) in public.const_names.iter().zip(public.constants.iter()) {
        let name = l.name(n)?;
        pub_consts.insert(name, p);
    }

    let mut srv_seen: HashSet<NameId> = HashSet::default();
    srv_seen.reserve(server.const_names.iter().len());
    l.remaining = private.budget.saturating_add(server.budget);
    for (n, srv_ptr) in server.const_names.iter().zip(server.constants.iter()) {
        let name = l.name(n)?;
        if !srv_seen.insert(name) {
            return Err(invalid("duplicate server module constant name"));
        }
        let Some(&priv_ptr) = priv_consts.get(&name) else {
            return Err(KernelError::new(
                "olean_server_conflict",
                format!(
                    "server constant {} missing from .olean.private",
                    l.arena.format_name(name)
                ),
            ));
        };
        if srv_ptr == priv_ptr || pub_consts.get(&name) == Some(&srv_ptr) {
            continue;
        }
        // Slow path: server holds a distinct constant object from both public and private.
        // Reuse the single `scratch` arena and `TypedIds` cache to avoid O(N * file_size)
        // memory amplification. Accept only if server is an Axiom stub matching private's
        // upgraded signature, or semantically identical to private's declaration.
        let srv_decl = l.decl(srv_ptr)?;
        if srv_decl.name() != name {
            return Err(invalid("mismatched server module constant name"));
        }
        let priv_decl = l.decl(priv_ptr)?;
        if priv_decl.name() != name {
            return Err(invalid("mismatched private module constant name"));
        }
        if let Decl::Axiom {
            ty,
            level_params,
            is_unsafe,
            ..
        } = &srv_decl
        {
            if let Some((new_ty, new_params, new_unsafe)) =
                super::olean_private::stub_signature(&priv_decl)
            {
                if level_params.as_ref() == new_params
                    && *is_unsafe == new_unsafe
                    && (*ty == new_ty
                        || super::equiv::expr_alpha_equiv(l.arena, *ty, l.arena, new_ty))
                {
                    continue;
                }
            }
        }
        compare_decls_in_same_arena(l.arena, &srv_decl, &priv_decl)?;
    }
    Ok(())
}

fn lower_shared(
    public: &OleanModule<'_>,
    full: &OleanModule<'_>,
    arena: &mut GlobalArena,
) -> Result<Option<usize>> {
    let mut l = Lower {
        m: full,
        arena,
        ids: TypedIds::new(full),
        remaining: public.budget,
    };
    let imports = read_header(&mut l, public)?;
    let decls = decode_table(&mut l, public)?;
    let mut pointers: HashMap<_, _> = decls
        .iter()
        .zip(public.constants.iter())
        .map(|(d, p)| (d.name(), p))
        .collect();
    append_table(l.arena, decls)?;
    l.remaining = full.budget;
    if read_header(&mut l, full)? != imports {
        return Ok(None);
    }
    let mut seen = HashSet::default();
    let mut additional = Vec::new();
    let mut upgraded = 0;
    for (n, p) in full.const_names.iter().zip(full.constants.iter()) {
        let name = l.name(n)?;
        if !seen.insert(name) {
            return Err(invalid("duplicate private module constant name"));
        }
        let old = pointers.remove(&name);
        if old == Some(p) {
            continue;
        }
        let d = l.decl(p)?;
        if name != d.name() {
            return Err(invalid("mismatched private module constant name"));
        }
        if old.is_some() {
            let id = l.arena.get_decl_id(name).expect("public declaration");
            let Decl::Axiom {
                ty,
                level_params,
                is_unsafe,
                ..
            } = l.arena.get_decl(id)
            else {
                return Ok(None);
            };
            let Some((new_ty, new_params, new_unsafe)) = super::olean_private::stub_signature(&d)
            else {
                return Ok(None);
            };
            let field = if level_params.as_ref() != new_params {
                Some("level_params")
            } else if ty != &new_ty
                && !super::equiv::expr_alpha_equiv(l.arena, *ty, l.arena, new_ty)
            {
                Some("type")
            } else if *is_unsafe != new_unsafe {
                Some("is_unsafe")
            } else {
                None
            };
            if let Some(field) = field {
                return Err(KernelError::new(
                    "olean_private_conflict",
                    format!(
                        "{} / {field}: incompatible private signature",
                        l.arena.format_name(name)
                    ),
                ));
            }
            l.arena.push_decl(d);
            l.arena.decls.swap_remove(id.0 as usize);
            l.arena.decl_meta.swap_remove(id.0 as usize);
            upgraded += 1;
        } else {
            // New members linked to an existing group need the full partition check.
            let shared = |n: NameId| l.arena.get_decl_id(n).is_some();
            let overlaps = match &d {
                Decl::Inductive(i) => i.all.iter().chain(&i.ctors).copied().any(shared),
                Decl::Constructor(c) => shared(c.indep_ind),
                Decl::Recursor(r) => r.all.iter().copied().any(shared),
                _ => false,
            };
            if overlaps {
                return Ok(None);
            }
            additional.push(d);
        }
    }
    if pointers.keys().any(|n| {
        matches!(
            l.arena.get_decl_by_name(*n),
            Some((
                _,
                Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
            ))
        )
    }) {
        return Ok(None);
    }
    append_table(l.arena, additional)?;
    Ok(Some(upgraded))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn string_and_mpz_are_borrowed() {
        let h = OleanHeader {
            format_version: 2,
            flags: 1,
            lean_version: Some("4.36.0"),
            git_hash: "",
            base_addr: 4096,
        };
        let mut b = vec![0, 0, 0, 0, 1, 0, 0, 249];
        for n in [3u64, 3, 1] {
            b.extend(n.to_le_bytes())
        }
        b.extend([0xc3, 0xa9, 0]);
        assert!(matches!(
            decode(&b, 4096, h).unwrap().0,
            Object::String("é")
        ));
        b[32] = 255;
        assert!(decode(&b, 4096, h).is_err());
        let mut z = vec![0, 0, 0, 0, 32, 0, 0, 250];
        z.extend(1i32.to_le_bytes());
        z.extend((-1i32).to_le_bytes());
        z.extend(4120u64.to_le_bytes());
        z.extend(u64::MAX.to_le_bytes());
        assert!(
            matches!(decode(&z,4096,h).unwrap().0,Object::Mpz{negative:true,limbs} if limbs==&z[24..])
        );
        z[16] = 0;
        assert!(decode(&z, 4096, h).is_err());
    }
}
