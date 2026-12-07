//! Reader for Lean's little-endian, 64-bit compact-region module format.
use crate::arena::intern::GlobalArena;
use crate::types::*;
use num_bigint::BigUint;
use num_traits::ToPrimitive;
use std::collections::{HashMap, HashSet};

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
pub(super) fn decode<'a>(b: &'a [u8], addr: u64, h: OleanHeader<'_>) -> Result<(Object<'a>, usize)> {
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
pub struct OleanModule<'a> {
    pub header: OleanHeader<'a>,
    pub imports: Fields<'a>,
    pub const_names: Fields<'a>,
    pub constants: Fields<'a>,
    pub extra_const_names: Fields<'a>,
    bytes: &'a [u8],
    starts: Vec<bool>,
    import_flags: usize,
}
impl<'a> OleanModule<'a> {
    fn offset(&self, p: u64) -> Result<usize> {
        let off = p
            .checked_sub(self.header.base_addr)
            .and_then(|o| usize::try_from(o).ok())
            .ok_or_else(|| invalid("pointer outside region"))?;
        if off % 8 != 0 || self.starts.get(off / 8) != Some(&true) {
            return Err(invalid("pointer does not address an object"));
        }
        Ok(off)
    }
    pub fn object(&self, p: u64) -> Result<Object<'a>> {
        if p & 1 == 1 {
            return Ok(Object::Scalar(p >> 1));
        }
        let off = self.offset(p)?;
        Ok(decode(&self.bytes[off..], p, self.header)?.0)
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
    let (header, len) = OleanHeader::read(bytes)?;
    let root = word(bytes, len)?;
    let empty = Fields(&[]);
    let mut m = OleanModule {
        header,
        bytes,
        starts: vec![false; bytes.len() / 8],
        import_flags: 0,
        imports: empty,
        const_names: empty,
        constants: empty,
        extra_const_names: empty,
    };
    let mut at = len + 8;
    while at < bytes.len() {
        let (_, sz) = decode(&bytes[at..], header.base_addr + at as u64, header)?;
        *m.starts
            .get_mut(at / 8)
            .ok_or_else(|| invalid("truncated object header"))? = true;
        at = at
            .checked_add(sz)
            .and_then(|v| v.checked_add(7))
            .ok_or_else(|| invalid("size overflow"))?
            & !7;
    }
    if at != bytes.len() {
        return Err(invalid("truncated object padding"));
    }
    // Three colours, and one cursor per active object, including shared arrays.
    let mut color = vec![0u8; m.starts.len()];
    for i in 0..m.starts.len() {
        if !m.starts[i] || color[i] != 0 {
            continue;
        }
        let mut stack = vec![(i, m.object(header.base_addr + (8 * i) as u64)?.fields(), 0)];
        color[i] = 1;
        while let Some((index, f, next)) = stack.last_mut() {
            if *next == f.iter().len() {
                color[*index] = 2;
                stack.pop();
                continue;
            }
            let child = f.at(*next)?;
            *next += 1;
            if child & 1 != 0 {
                continue;
            }
            let j = m.offset(child)? / 8;
            match color[j] {
                1 => return Err(invalid("cycle in compact region")),
                0 => {
                    color[j] = 1;
                    stack.push((j, m.object(child)?.fields(), 0))
                }
                _ => {}
            }
        }
    }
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
struct Lower<'a, 'b> {
    m: &'b OleanModule<'a>,
    arena: &'b mut GlobalArena,
    ids: HashMap<(Role, u64), u32>,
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
            .get(&(r, p))
            .copied()
            .ok_or_else(|| invalid("typed child missing"))
    }
    fn ensure(&mut self, role: Role, ptr: u64) -> Result<u32> {
        let mut stack = vec![(role, ptr, false)];
        while let Some((r, p, finish)) = stack.pop() {
            if self.ids.contains_key(&(r, p)) {
                continue;
            }
            if p == 1 && matches!(r, Name | Level) {
                self.ids.insert((r, p), 0);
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
            self.ids.insert((r, p), id);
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
    // Validate in isolation so failed imports leave all arena tables intact.
    let mut staged = GlobalArena::new();
    let summary = lower_module(&m, &mut staged)?;
    if arena.num_names() == 1
        && arena.num_levels() == 1
        && arena.num_exprs() == 0
        && arena.num_decls() == 0
    {
        staged.format_version = arena.format_version.take();
        *arena = staged;
        return Ok(summary);
    }
    drop(staged);
    lower_module(&m, arena)
}
fn lower_module(m: &OleanModule<'_>, arena: &mut GlobalArena) -> Result<OleanSummary> {
    let before = arena.num_exprs();
    let mut l = Lower {
        m,
        arena,
        ids: HashMap::new(),
        remaining: m.bytes.len().saturating_mul(16),
    };
    for import in m.imports.iter() {
        let (f, s) = m.record(import, 0, 1)?;
        l.name(f.at(0)?)?;
        for i in 0..m.import_flags {
            flag(s, i)?;
        }
    }
    for n in m.extra_const_names.iter() {
        l.name(n)?;
    }
    let mut decls = Vec::new();
    let mut seen = HashSet::new();
    let mut owners = HashMap::new();
    for (n, c) in m.const_names.iter().zip(m.constants.iter()) {
        let d = l.decl(c)?;
        if l.name(n)? != d.name() || !seen.insert(d.name()) {
            return Err(invalid("duplicate or mismatched module constant name"));
        }
        if let Decl::Inductive(i) = &d {
            let first = *i
                .all
                .first()
                .ok_or_else(|| invalid("empty mutual inductive group"))?;
            if !i.all.contains(&i.name) {
                return Err(invalid("missing mutual inductive member"));
            }
            owners.insert(i.name, first);
        }
        decls.push(d);
    }
    // Lean persists a name-indexed map. A constructor can precede its parent.
    let mut order = Vec::new();
    let mut blocks = HashMap::<NameId, Block>::new();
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
    Ok(OleanSummary {
        constants: m.constants.iter().len(),
        expr_nodes: arena.num_exprs() - before,
        imports: m.imports.iter().len(),
    })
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
