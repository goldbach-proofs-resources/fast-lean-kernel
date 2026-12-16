//! Native `Nat` arithmetic & `Nat`/`String` literal expansion for `kernel_v2`.
//!
//! Strictly implements Lean 4's exact 14 native binary `Nat` operations plus
//! `Nat.succ` (never accelerating `Nat.log2` or `Nat.pred` on the regular
//! conversion path). Delegates heavy big-integer arithmetic directly to
//! `crate::nat_fast` (64-bit Karatsuba/NTT/GCD/div/rem, zero extra crates).

use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::FxHashMap as Map;

use super::source::{
    DeclKind, List, Name, ProgramView, SrcExpr, E, TAG_APP, TAG_BVAR, TAG_CONST, TAG_PI, TAG_SORT,
};
use super::{Check, V2Error, Val, R, V};
use crate::nat_fast::{self, NatVal};

/// Matches Lean 4's `LEAN_NAT_MAX_SIZE` (128 MiB = 2^30 bits).
pub(crate) const MAX_BYTES: u64 = 128 << 20;
pub(crate) const MAX_BITS: u64 = 8 * MAX_BYTES;

#[inline]
fn size_bytes(bits: u64) -> u64 {
    bits.div_ceil(64).max(1) * 8
}

#[inline]
pub(crate) fn shift_count(bits: u64, count: u64) -> Option<u32> {
    if bits == 0 {
        return Some(0);
    }
    let k = u32::try_from(count).ok()?;
    (size_bytes(bits).saturating_add(count / 8) < MAX_BYTES).then_some(k)
}

#[inline]
pub(crate) fn power_count(bits: u64, count: u32) -> Option<u32> {
    (bits <= 1 || count == 0 || size_bytes(bits) <= MAX_BYTES / u64::from(count)).then_some(count)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NatOp {
    Add,
    Sub,
    Mul,
    Pow,
    Div,
    Mod,
    Gcd,
    Beq,
    Ble,
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

#[derive(Clone)]
pub(crate) struct Primitives {
    pub(crate) nat: Name,
    pub(crate) zero: Name,
    pub(crate) succ: Name,
    pub(crate) string: Name,
    pub(crate) char_ty: Name,
    pub(crate) char_of_nat: Name,
    pub(crate) list: Name,
    pub(crate) list_nil: Name,
    pub(crate) list_cons: Name,
    pub(crate) string_mk: Name,
    pub(crate) string_of_list: Name,
    pub(crate) string_of_byte_array: Name,
    pub(crate) byte_array: Name,
    pub(crate) is_valid_utf8: Name,
    pub(crate) yes: Name,
    pub(crate) no: Name,
    pub(crate) eq_refl: Name,
    pub(crate) nat_canonical: bool,
    pub(crate) ops: Map<Name, NatOp>,
}

impl Primitives {
    pub(crate) fn new(p: &ProgramView<'_>) -> Self {
        let wk = &p.well_known;
        let id = |opt: Option<crate::types::NameId>| opt.map_or(0, |n| n.0);

        let mut ops = Map::default();
        let pairs = [
            (wk.nat_add, NatOp::Add),
            (wk.nat_sub, NatOp::Sub),
            (wk.nat_mul, NatOp::Mul),
            (wk.nat_pow, NatOp::Pow),
            (wk.nat_div, NatOp::Div),
            (wk.nat_mod, NatOp::Mod),
            (wk.nat_gcd, NatOp::Gcd),
            (wk.nat_beq, NatOp::Beq),
            (wk.nat_ble, NatOp::Ble),
            (wk.nat_land, NatOp::And),
            (wk.nat_lor, NatOp::Or),
            (wk.nat_xor, NatOp::Xor),
            (wk.nat_shift_left, NatOp::Shl),
            (wk.nat_shift_right, NatOp::Shr),
        ];
        for (opt, op) in pairs {
            if let Some(n) = opt {
                ops.insert(n.0, op);
            }
        }

        // Verify `Eq.refl` syntactic shape before allowing shortcut recognition.
        let eq = id(wk.eq);
        let refl_cand = id(wk.eq_refl);
        let eq_refl = (|| -> Option<Name> {
            if eq == 0 || refl_cand == 0 {
                return None;
            }
            let ctor = p.ctor(refl_cand)?;
            if ctor.induct != eq || ctor.params != 2 || ctor.fields != 0 {
                return None;
            }
            let mut t = p.get(refl_cand)?.ty;
            for _ in 0..2 {
                let pi = p.expr(t);
                if pi.tag() != TAG_PI {
                    return None;
                }
                t = pi.b();
            }
            for var in [0u32, 0, 1] {
                let node = p.expr(t);
                if node.tag() != TAG_APP || p.expr(node.b()) != SrcExpr::new(TAG_BVAR, 0, var) {
                    return None;
                }
                t = node.a();
            }
            let head = p.expr(t);
            (head.tag() == TAG_CONST && head.a() == eq).then_some(refl_cand)
        })()
        .unwrap_or(0);

        // Verify canonical `Nat : Type 0` inductive shape (`Nat.zero : Nat`, `Nat.succ : Nat -> Nat`)
        // before enabling `compute.rs` Nat-wrapper / `Nat -> Sort _` K-reduction shortcuts.
        let nat = id(wk.nat);
        let zero = id(wk.nat_zero);
        let succ = id(wk.nat_succ);
        let is_const_no_levels = |e: E, target: Name| {
            let node = p.expr(e);
            node.tag() == TAG_CONST && node.a() == target && node.b() == 0
        };
        let is_type0_sort = |e: E| {
            let node = p.expr(e);
            if node.tag() != TAG_SORT {
                return false;
            }
            matches!(
                p.levels.get(node.b() as usize),
                Some(crate::types::LevelNode::Succ(inner)) if inner.0 == 0
            )
        };
        let nat_canonical = (|| -> Option<()> {
            if nat == 0 || zero == 0 || succ == 0 {
                return None;
            }
            let d = p.get(nat)?;
            let info = p.ind(nat)?;
            if d.params != 0
                || info.params != 0
                || info.indices != 0
                || info.nested != 0
                || info.all.as_ref() != [nat]
                || info.ctors.as_ref() != [zero, succ]
                || !is_type0_sort(d.ty)
            {
                return None;
            }
            let d_zero = p.get(zero)?;
            let c_zero = p.ctor(zero)?;
            if d_zero.params != 0
                || c_zero.induct != nat
                || c_zero.params != 0
                || c_zero.fields != 0
                || c_zero.idx != 0
                || !is_const_no_levels(d_zero.ty, nat)
            {
                return None;
            }
            let d_succ = p.get(succ)?;
            let c_succ = p.ctor(succ)?;
            let succ_ty = p.expr(d_succ.ty);
            if d_succ.params != 0
                || c_succ.induct != nat
                || c_succ.params != 0
                || c_succ.fields != 1
                || c_succ.idx != 1
                || succ_ty.tag() != TAG_PI
                || !is_const_no_levels(succ_ty.a(), nat)
                || !is_const_no_levels(succ_ty.b(), nat)
            {
                return None;
            }
            Some(())
        })()
        .is_some();

        Self {
            nat,
            zero,
            succ,
            string: id(wk.string),
            char_ty: id(wk.char_),
            char_of_nat: id(wk.char_of_nat),
            list: id(wk.list),
            list_nil: id(wk.list_nil),
            list_cons: id(wk.list_cons),
            string_mk: id(wk.string_mk),
            string_of_list: id(wk.string_of_list),
            string_of_byte_array: p.lookup_path(&["String", "ofByteArray"]).unwrap_or(0),
            byte_array: p.lookup_path(&["ByteArray"]).unwrap_or(0),
            is_valid_utf8: p.lookup_path(&["ByteArray", "IsValidUTF8"]).unwrap_or(0),
            yes: id(wk.bool_true),
            no: id(wk.bool_false),
            eq_refl,
            nat_canonical,
            ops,
        }
    }
}

impl Check<'_> {
    #[inline]
    fn src_is_const_no_levels(&self, e: E, target: Name) -> bool {
        let node = self.p.expr(e);
        node.tag() == TAG_CONST && node.a() == target && node.b() == 0
    }

    #[inline]
    fn src_is_sort_level(&mut self, e: E, expected: u32) -> bool {
        let node = self.p.expr(e);
        if node.tag() != TAG_SORT {
            return false;
        }
        let Ok(lv) = self.h.levels.instantiate(self.p, node.b(), 0) else {
            return false;
        };
        self.h.levels.eq(lv, expected).unwrap_or(false)
    }

    pub(crate) fn validate_nat(&mut self) -> R<()> {
        if self.prim.nat == 0 {
            return Err(V2Error::invalid(
                "MISSING_NAT",
                "literal requires Nat declaration",
            ));
        }
        let d = self.decl(self.prim.nat)?;
        let Some(info) = self.p.ind(d.name) else {
            return Err(V2Error::invalid(
                "INVALID_NAT",
                "Nat must be an inductive type",
            ));
        };
        if info.ctors.as_ref() != [self.prim.zero, self.prim.succ]
            || info.params != 0
            || info.indices != 0
            || info.nested != 0
            || info.all.as_ref() != [d.name]
            || d.params != 0
            || !self.src_is_sort_level(d.ty, 1)
        {
            return Err(V2Error::invalid("INVALID_NAT", "invalid Nat shape"));
        }
        let d_zero = self.decl(self.prim.zero)?;
        let Some(c_zero) = self.p.ctor(d_zero.name) else {
            return Err(V2Error::invalid("INVALID_NAT", "Nat.zero must be a constructor"));
        };
        if c_zero.induct != d.name
            || d_zero.params != 0
            || c_zero.params != 0
            || c_zero.fields != 0
            || c_zero.idx != 0
            || !self.src_is_const_no_levels(d_zero.ty, d.name)
        {
            return Err(V2Error::invalid(
                "INVALID_NAT",
                "Nat.zero must have signature `Nat.zero : Nat`",
            ));
        }
        let d_succ = self.decl(self.prim.succ)?;
        let Some(c_succ) = self.p.ctor(d_succ.name) else {
            return Err(V2Error::invalid("INVALID_NAT", "Nat.succ must be a constructor"));
        };
        let succ_ty = self.p.expr(d_succ.ty);
        if c_succ.induct != d.name
            || d_succ.params != 0
            || c_succ.params != 0
            || c_succ.fields != 1
            || c_succ.idx != 1
            || succ_ty.tag() != TAG_PI
            || !self.src_is_const_no_levels(succ_ty.a(), d.name)
            || !self.src_is_const_no_levels(succ_ty.b(), d.name)
        {
            return Err(V2Error::invalid(
                "INVALID_NAT",
                "Nat.succ must have signature `Nat.succ : Nat -> Nat`",
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_string(&mut self) -> R<()> {
        if self.prim.string == 0 {
            return Err(V2Error::invalid("MISSING_STRING", "missing String type"));
        }
        let d = self.decl(self.prim.string)?;
        let Some(info) = self.p.ind(d.name) else {
            return Err(V2Error::invalid("INVALID_STRING", "bad String type"));
        };
        if info.nested != 0
            || d.params != 0
            || info.params != 0
            || info.indices != 0
            || info.all.as_ref() != [d.name]
            || info.ctors.len() != 1
            || !self.src_is_sort_level(d.ty, 1)
        {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "String literal requires `inductive String : Type 0` with 1 constructor",
            ));
        }
        let ctor_name = info.ctors[0];
        let d_ctor = self.decl(ctor_name)?;
        let Some(ctor) = self.p.ctor(ctor_name) else {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "String constructor must be registered",
            ));
        };
        if ctor.induct != d.name || d_ctor.params != 0 || ctor.params != 0 || ctor.idx != 0 {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "String constructor has invalid metadata",
            ));
        }

        // Canonical Lean >= 4.28 shape: `String.ofByteArray : (b : ByteArray) -> ByteArray.IsValidUTF8 b -> String`
        if ctor_name == self.prim.string_of_byte_array && ctor.fields == 2 {
            let ba_n = self.prim.byte_array;
            let utf8_n = self.prim.is_valid_utf8;
            let n1 = self.p.expr(d_ctor.ty);
            if ba_n != 0 && utf8_n != 0 && n1.tag() == TAG_PI && self.src_is_const_no_levels(n1.a(), ba_n) {
                let n2 = self.p.expr(n1.b());
                if n2.tag() == TAG_PI && self.src_is_const_no_levels(n2.b(), d.name) {
                    let dom1 = self.p.expr(n2.a());
                    let arg_ok = dom1.tag() == TAG_APP
                        && self.src_is_const_no_levels(dom1.a(), utf8_n)
                        && self.p.expr(dom1.b()) == SrcExpr::new(TAG_BVAR, 0, 0);
                    if arg_ok {
                        let ba_ok = self.decl(ba_n).ok().is_some_and(|bd| match bd.kind {
                            DeclKind::Ind(idx) => {
                                let bi = &self.p.inds[idx as usize];
                                bd.params == 0
                                    && bi.params == 0
                                    && bi.indices == 0
                                    && bi.nested == 0
                                    && bi.all.as_ref() == [ba_n]
                                    && bi.ctors.len() == 1
                                    && self.src_is_sort_level(bd.ty, 1)
                            }
                            DeclKind::Axiom => bd.params == 0 && self.src_is_sort_level(bd.ty, 1),
                            DeclKind::Def { .. }
                            | DeclKind::Thm(_)
                            | DeclKind::Opaque(_)
                            | DeclKind::Quot(_)
                            | DeclKind::Ctor(_)
                            | DeclKind::Rec(_) => false,
                        });
                        let utf8_ok = self.decl(utf8_n).ok().is_some_and(|ud| {
                            let uty = self.p.expr(ud.ty);
                            let ty_ok = uty.tag() == TAG_PI
                                && self.src_is_const_no_levels(uty.a(), ba_n)
                                && self.src_is_sort_level(uty.b(), 0);
                            match ud.kind {
                                DeclKind::Ind(idx) => {
                                    let ui = &self.p.inds[idx as usize];
                                    ud.params == 0
                                        && ui.params == 1
                                        && ui.indices == 0
                                        && ui.nested == 0
                                        && ui.all.as_ref() == [utf8_n]
                                        && ui.ctors.len() == 1
                                        && ty_ok
                                }
                                DeclKind::Axiom => ud.params == 0 && ty_ok,
                                DeclKind::Def { .. }
                                | DeclKind::Thm(_)
                                | DeclKind::Opaque(_)
                                | DeclKind::Quot(_)
                                | DeclKind::Ctor(_)
                                | DeclKind::Rec(_) => false,
                            }
                        });
                        if ba_ok && utf8_ok {
                            return Ok(());
                        }
                    }
                }
            }
        } else if (ctor_name == self.prim.string_mk || ctor_name == self.prim.string_of_list)
            && ctor.fields == 1
        {
            // Canonical pre-4.28 shape: `String.mk : List.{0} Char -> String`
            let list_n = self.prim.list;
            let char_n = self.prim.char_ty;
            let n1 = self.p.expr(d_ctor.ty);
            if list_n != 0
                && char_n != 0
                && n1.tag() == TAG_PI
                && self.src_is_const_no_levels(n1.b(), d.name)
            {
                let dom0 = self.p.expr(n1.a());
                if dom0.tag() == TAG_APP && self.src_is_const_no_levels(dom0.b(), char_n) {
                    let lh = self.p.expr(dom0.a());
                    let list_head_ok = lh.tag() == TAG_CONST
                        && lh.a() == list_n
                        && self.p.lists.get(lh.b()).len() == 1
                        && self
                            .h
                            .levels
                            .instantiate(self.p, self.p.lists.get(lh.b())[0], 0)
                            .ok()
                            .is_some_and(|lv| self.h.levels.eq(lv, 0).unwrap_or(false));
                    let list_decl_ok = self.decl(list_n).ok().is_some_and(|ld| match ld.kind {
                        DeclKind::Ind(idx) => {
                            let li = &self.p.inds[idx as usize];
                            let nil_n = self.prim.list_nil;
                            let cons_n = self.prim.list_cons;
                            let nil_ok = nil_n != 0
                                && self.decl(nil_n).is_ok()
                                && self.p.ctor(nil_n).is_some_and(|c| {
                                    c.induct == list_n && c.params == 1 && c.fields == 0
                                });
                            let cons_ok = cons_n != 0
                                && self.decl(cons_n).is_ok()
                                && self.p.ctor(cons_n).is_some_and(|c| {
                                    c.induct == list_n && c.params == 1 && c.fields == 2
                                });
                            self.p.lists.get(ld.params).len() == 1
                                && li.params == 1
                                && li.indices == 0
                                && li.nested == 0
                                && li.all.as_ref() == [list_n]
                                && li.ctors.len() == 2
                                && li.ctors.contains(&nil_n)
                                && li.ctors.contains(&cons_n)
                                && nil_ok
                                && cons_ok
                        }
                        DeclKind::Axiom => self.p.lists.get(ld.params).len() == 1,
                        DeclKind::Def { .. }
                        | DeclKind::Thm(_)
                        | DeclKind::Opaque(_)
                        | DeclKind::Quot(_)
                        | DeclKind::Ctor(_)
                        | DeclKind::Rec(_) => false,
                    });
                    let char_decl_ok = self.decl(char_n).ok().is_some_and(|cd| match cd.kind {
                        DeclKind::Ind(idx) => {
                            let ci = &self.p.inds[idx as usize];
                            cd.params == 0
                                && ci.params == 0
                                && ci.indices == 0
                                && ci.nested == 0
                                && ci.all.as_ref() == [char_n]
                                && ci.ctors.len() == 1
                                && self.src_is_sort_level(cd.ty, 1)
                        }
                        DeclKind::Axiom => cd.params == 0 && self.src_is_sort_level(cd.ty, 1),
                        DeclKind::Def { .. }
                        | DeclKind::Thm(_)
                        | DeclKind::Opaque(_)
                        | DeclKind::Quot(_)
                        | DeclKind::Ctor(_)
                        | DeclKind::Rec(_) => false,
                    });
                    let char_of_nat_ok = if self.prim.char_of_nat != 0 {
                        match self.decl(self.prim.char_of_nat) {
                            Ok(con_d) => {
                                if self.prim.nat == 0 {
                                    false
                                } else {
                                    let ct = self.p.expr(con_d.ty);
                                    ct.tag() == TAG_PI
                                        && self.src_is_const_no_levels(ct.a(), self.prim.nat)
                                        && self.src_is_const_no_levels(ct.b(), char_n)
                                }
                            }
                            Err(_) => true,
                        }
                    } else {
                        true
                    };
                    if list_head_ok && list_decl_ok && char_decl_ok && char_of_nat_ok {
                        return Ok(());
                    }
                }
            }
        }

        Err(V2Error::invalid(
            "INVALID_STRING",
            "String constructor does not match canonical Lean 4 String.ofByteArray or String.mk signature",
        ))
    }

    pub(crate) fn intern_big(&mut self, n: BigUint) -> R<V> {
        if n.bits() > MAX_BITS {
            return Err(V2Error::invalid("NAT_OVERFLOW", "numeral size limit"));
        }
        if let Some(k) = n.to_u64() {
            return Ok(self.v(Val::Small(k)));
        }
        let idx = u32::try_from(self.h.big.len()).expect("worker big-int table overflow");
        self.h.big_bytes += (n.bits() as usize).div_ceil(8);
        self.h.big.push(n);
        Ok(self.v(Val::Big(idx)))
    }

    fn intern_nat_val(&mut self, nv: NatVal) -> R<V> {
        match nv {
            NatVal::Small(k) => Ok(self.v(Val::Small(k))),
            NatVal::Big(b) => self.intern_big(b),
        }
    }

    #[inline]
    pub(crate) fn boolean(&mut self, b: bool) -> R<V> {
        let n = if b { self.prim.yes } else { self.prim.no };
        if n == 0 {
            return Err(V2Error::invalid("MISSING_BOOL", "missing Bool constructor"));
        }
        let d = self.decl(n)?;
        if !matches!(d.kind, DeclKind::Ctor(_)) {
            return Err(V2Error::invalid("INVALID_BOOL", "expected Bool constructor"));
        }
        Ok(self.v(Val::Const(n, 0)))
    }

    fn number(&mut self, x: V) -> R<Option<V>> {
        let try_compute = self.h.memo[x as usize].wh == 0
            && self.top(x) == 0
            && matches!(
                self.node(x),
                Val::Const(k, _)
                    if matches!(self.p.get(k).map(|d| d.kind), Some(DeclKind::Def { .. }))
            );
        let n = if try_compute {
            if let Some(t) = self.compute(x)? {
                t
            } else {
                self.whnf(x)?
            }
        } else {
            self.whnf(x)?
        };
        Ok(match self.node(n) {
            Val::Small(_) | Val::Big(_) => Some(n),
            Val::Const(k, _) if k == self.prim.zero && k != 0 => Some(self.v(Val::Small(0))),
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_) => None,
        })
    }

    fn as_nat_val(&self, n: V) -> NatVal {
        match self.node(n) {
            Val::Small(x) => NatVal::Small(x),
            Val::Big(i) => NatVal::Big(self.big(i).clone()),
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_) => unreachable!("as_nat_val requires Small or Big"),
        }
    }

    fn big_op(&mut self, op: NatOp, a: V, b: V) -> R<V> {
        let x = self.as_nat_val(a);
        let y = self.as_nat_val(b);
        match op {
            NatOp::Beq => self.boolean(x.beq(&y)),
            NatOp::Ble => self.boolean(x.ble(&y)),
            NatOp::Add => self.intern_nat_val(x.add(&y)),
            NatOp::Sub => self.intern_nat_val(x.sub(&y)),
            NatOp::Mul => self.intern_nat_val(x.mul(&y)),
            NatOp::Div => self.intern_nat_val(x.div(&y)),
            NatOp::Mod => self.intern_nat_val(x.mod_(&y)),
            NatOp::Gcd => self.intern_nat_val(x.gcd(&y)),
            NatOp::And => self.intern_nat_val(x.land(&y)),
            NatOp::Or => self.intern_nat_val(x.lor(&y)),
            NatOp::Xor => self.intern_nat_val(x.xor(&y)),
            NatOp::Shr => self.intern_nat_val(x.shift_right(&y)),
            NatOp::Shl => {
                let xb = x.bit_len();
                if xb == 0 {
                    return Ok(self.v(Val::Small(0)));
                }
                let count = match &y {
                    NatVal::Small(k) => *k,
                    NatVal::Big(_) => {
                        return Err(V2Error::invalid("NAT_SHIFT_LIMIT", "Nat.shiftLeft limit"));
                    }
                };
                let Some(bits) = shift_count(xb, count) else {
                    return Err(V2Error::invalid("NAT_SHIFT_LIMIT", "Nat.shiftLeft limit"));
                };
                let shifted = match x {
                    NatVal::Small(k) => {
                        if bits < 64 && u64::from(bits) <= k.leading_zeros() as u64 {
                            NatVal::Small(k << bits)
                        } else {
                            let big = BigUint::from(k) << (bits as usize);
                            NatVal::from_biguint(big)
                        }
                    }
                    NatVal::Big(big) => {
                        let Some(res) = nat_fast::shift_left_big_u32_checked(&big, bits) else {
                            return Err(V2Error::invalid("NAT_SHIFT_LIMIT", "Nat.shiftLeft limit"));
                        };
                        NatVal::from_biguint(res)
                    }
                };
                self.intern_nat_val(shifted)
            }
            NatOp::Pow => {
                let xb = x.bit_len();
                if xb == 0 {
                    return Ok(self.v(Val::Small(u64::from(y.bit_len() == 0))));
                }
                if xb == 1 {
                    return Ok(self.v(Val::Small(1)));
                }
                let exp = match &y {
                    NatVal::Small(k) => u32::try_from(*k)
                        .ok()
                        .and_then(|e| power_count(xb, e)),
                    NatVal::Big(_) => None,
                }
                .ok_or_else(|| V2Error::invalid("NAT_POW_LIMIT", "Nat.pow limit"))?;
                let res = x
                    .checked_pow(&NatVal::Small(u64::from(exp)))
                    .ok_or_else(|| V2Error::invalid("NAT_POW_LIMIT", "Nat.pow limit"))?;
                self.intern_nat_val(res)
            }
        }
    }

    pub(crate) fn binary_nat(&mut self, op: NatOp, a: V, b: V) -> R<V> {
        let (Val::Small(x), Val::Small(y)) = (self.node(a), self.node(b)) else {
            return self.big_op(op, a, b);
        };
        let r = match op {
            NatOp::Add => x.checked_add(y),
            NatOp::Sub => Some(x.saturating_sub(y)),
            NatOp::Mul => x.checked_mul(y),
            NatOp::Div => Some(x.checked_div(y).unwrap_or(0)),
            NatOp::Mod => Some(x.checked_rem(y).unwrap_or(x)),
            NatOp::Pow if y <= u64::from(u32::MAX) => x.checked_pow(y as u32),
            NatOp::Pow => None,
            NatOp::Gcd => Some(nat_fast::gcd_u64(x, y)),
            NatOp::And => Some(x & y),
            NatOp::Or => Some(x | y),
            NatOp::Xor => Some(x ^ y),
            NatOp::Shl => {
                if y < 64 && y <= u64::from(x.leading_zeros()) {
                    Some(x << y)
                } else {
                    None
                }
            }
            NatOp::Shr => Some(if y >= 64 { 0 } else { x >> y }),
            NatOp::Beq => return self.boolean(x == y),
            NatOp::Ble => return self.boolean(x <= y),
        };
        if let Some(z) = r {
            Ok(self.v(Val::Small(z)))
        } else {
            self.big_op(op, a, b)
        }
    }

    #[inline(always)]
    pub(crate) fn numeric(&self, v: V) -> bool {
        let Val::App(f, _, n) = self.node(v) else {
            return false;
        };
        matches!(
            self.node(f),
            Val::Const(k, 0)
                if (n == 1 && k == self.prim.succ && k != 0)
                    || (n == 2 && self.prim.ops.contains_key(&k))
        )
    }

    #[inline]
    pub(crate) fn is_scalar(&self, v: V) -> bool {
        match self.node(v) {
            Val::Small(_) | Val::Big(_) => true,
            Val::Const(k, 0) if k != 0 && (k == self.prim.yes || k == self.prim.no || k == self.prim.zero) => {
                true
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_) => false,
        }
    }

    /// Fused `(x >> s) & mask` without materializing a huge shifted intermediate copy.
    fn masked_shift(&mut self, a: V, b: V) -> R<Option<V>> {
        let Val::App(f, _, 2) = self.node(a) else {
            return Ok(None);
        };
        let Val::Const(k, 0) = self.node(f) else {
            return Ok(None);
        };
        if !matches!(self.prim.ops.get(&k), Some(NatOp::Shr)) {
            return Ok(None);
        }
        let Some(x) = self.number(self.slice(a)[0])? else {
            return Ok(None);
        };
        let Val::Big(i) = self.node(x) else {
            return Ok(None);
        };
        let Some(shift) = self.number(self.slice(a)[1])? else {
            return Ok(None);
        };
        let Val::Small(s) = self.node(shift) else {
            return Ok(None);
        };
        let Ok(s_u32) = u32::try_from(s) else {
            return Ok(None);
        };
        let Some(mask) = self.number(b)? else {
            return Ok(None);
        };
        let Val::Big(j) = self.node(mask) else {
            return Ok(None);
        };
        let x_digits = self.big(i).to_u32_digits();
        let m_digits = self.big(j).to_u32_digits();
        let word_shift = (s_u32 / 32) as usize;
        let bit_shift = s_u32 % 32;
        if word_shift >= x_digits.len() {
            return Ok(Some(self.v(Val::Small(0))));
        }
        let out_len = m_digits.len().min(x_digits.len() - word_shift);
        let mut out = Vec::with_capacity(out_len);
        for idx in 0..out_len {
            let lo = x_digits[idx + word_shift] >> bit_shift;
            let hi = if bit_shift != 0 && idx + word_shift + 1 < x_digits.len() {
                x_digits[idx + word_shift + 1] << (32 - bit_shift)
            } else {
                0
            };
            out.push((lo | hi) & m_digits[idx]);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        if out.is_empty() {
            return Ok(Some(self.v(Val::Small(0))));
        }
        self.intern_big(BigUint::new(out)).map(Some)
    }

    pub(crate) fn reduce_nat(&mut self, v: V) -> R<Option<V>> {
        let Val::App(f, _, len) = self.node(v) else {
            return Ok(None);
        };
        match (self.node(f), len) {
            (Val::Const(n, 0), 1) if n == self.prim.succ && n != 0 => {
                // Iteratively peel consecutive `Nat.succ` chains so arbitrarily deep
                // Peano numerals reduce in O(1) OS stack frames.
                let mut count = 1u64;
                let mut cur = self.slice(v)[0];
                while let Val::App(sf, _, 1) = self.node(cur) {
                    if matches!(self.node(sf), Val::Const(sn, 0) if sn == self.prim.succ) {
                        count = count.saturating_add(1);
                        cur = self.slice(cur)[0];
                    } else {
                        break;
                    }
                }
                let Some(y) = self.number(cur)? else {
                    return Ok(None);
                };
                if let Val::Small(k) = self.node(y) {
                    if let Some(sum) = k.checked_add(count) {
                        return Ok(Some(self.v(Val::Small(sum))));
                    }
                }
                let big = match self.node(y) {
                    Val::Small(k) => BigUint::from(k) + count,
                    Val::Big(i) => nat_fast::add_big_small_ref(self.big(i), count),
                    Val::Sort(_)
                    | Val::Local(..)
                    | Val::Const(..)
                    | Val::App(..)
                    | Val::Pi(..)
                    | Val::Lam(..)
                    | Val::Let(..)
                    | Val::Proj(..)
                    | Val::Str(_) => unreachable!(),
                };
                Ok(Some(self.intern_big(big)?))
            }
            (Val::Const(n, 0), 2) => {
                let a = self.slice(v)[0];
                let b = self.slice(v)[1];
                let Some(&op) = self.prim.ops.get(&n) else {
                    return Ok(None);
                };
                if op == NatOp::And {
                    if let Some(res) = self.masked_shift(a, b)? {
                        return Ok(Some(res));
                    }
                }
                // `Nat.add a b` is structurally recursive on `b`: when `a` is not already
                // a concrete literal, evaluate `b` first (matching Lean's recursion order).
                // If `b` reduces to a small literal (`<= 8`) and `a` is not a pure arithmetic
                // term, defer to lazy delta unfolding so `whnf` never forces an expensive `a`.
                if op == NatOp::Add
                    && !self.is_nat_lit(a)
                    && self.top(a) == 0
                    && self.top(b) == 0
                {
                    let Some(y) = self.number(b)? else {
                        return Ok(None);
                    };
                    if matches!(self.node(y), Val::Small(k) if k <= 8) && !self.is_pure_nat_val(a) {
                        return Ok(None);
                    }
                    let Some(x) = self.number(a)? else {
                        return Ok(None);
                    };
                    return Ok(Some(self.binary_nat(op, x, y)?));
                }
                let Some(x) = self.number(a)? else {
                    return Ok(None);
                };
                let Some(y) = self.number(b)? else {
                    return Ok(None);
                };
                Ok(Some(self.binary_nat(op, x, y)?))
            }
            (
                Val::Sort(_)
                | Val::Local(..)
                | Val::Const(..)
                | Val::App(..)
                | Val::Pi(..)
                | Val::Lam(..)
                | Val::Let(..)
                | Val::Proj(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_),
                _,
            ) => Ok(None),
        }
    }

    fn require_builtin(&mut self, name: Name, label: &str, us: List) -> R<V> {
        if name == 0 {
            return Err(V2Error::invalid(
                "MISSING_PRIMITIVE",
                format!("missing primitive {label}"),
            ));
        }
        self.decl(name)?;
        Ok(self.v(Val::Const(name, us)))
    }

    /// O(1) check whether `v` is already a concrete `Nat` literal (`Small`, `Big`, or `Nat.zero`).
    #[inline]
    pub(crate) fn is_nat_lit(&self, mut v: V) -> bool {
        while let Val::Let(_, _, b) = self.node(v) {
            v = b;
        }
        match self.node(v) {
            Val::Small(_) | Val::Big(_) => true,
            Val::Const(n, 0) => n == self.prim.zero && n != 0,
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_) => false,
        }
    }

    /// True iff `reduce_nat(term)` is safe to run before delta unfolding when comparing
    /// `term` against `other`:
    /// - If `other` is already a `Nat` literal, always allow `reduce_nat`.
    /// - For `Nat.succ x`, avoid forcing an unreduced non-literal `x` prematurely when
    ///   `other` is not a literal (structural `Nat.succ` peeling or delta on `other` is cheaper).
    /// - All binary `NatOp`s (`Nat.add`/`mul`/`pow`/`div`/`beq`/...) run `reduce_nat`
    ///   directly (with `reduce_nat` itself deferring small-RHS `Nat.add` on non-pure LHS).
    #[inline]
    pub(crate) fn allow_reduce_nat(&self, term: V, other: V) -> bool {
        if self.is_nat_lit(other) {
            return true;
        }
        let Val::App(f, _, len) = self.node(term) else {
            return true;
        };
        if len == 1 && matches!(self.node(f), Val::Const(n, 0) if n == self.prim.succ && n != 0) {
            return self.is_nat_lit(self.slice(term)[0]);
        }
        true
    }

    /// Returns `true` if `v` is a closed numeric/struct literal or non-recursive arithmetic
    /// expression containing no `DeclKind::Rec` (or free locals/lambdas). Used in `equality.rs`
    /// to avoid eagerly forcing expensive recursive operands into `Nat` literals before
    /// trying cheap delta unfolding (e.g., `Nat.add (slow + 1) (1 + 0)`).
    pub(crate) fn is_pure_nat_val(&self, root: V) -> bool {
        enum Work {
            Val(V),
            Src(super::source::E),
        }

        let mut cur = root;
        while let Val::Let(_, _, b) = self.node(cur) {
            cur = b;
        }
        match self.node(cur) {
            Val::Small(_) | Val::Big(_) | Val::Sort(_) => return true,
            Val::Local(..) | Val::Lam(..) | Val::Pi(..) | Val::Str(_) => return false,
            Val::Const(n, _) => {
                if n == self.prim.zero && n != 0 {
                    return true;
                }
            }
            Val::App(..) | Val::Proj(..) => {}
            Val::Let(..) => unreachable!(),
        }

        let mut stack: [Work; 64] = [const { Work::Val(0) }; 64];
        let mut sp = 1usize;
        stack[0] = Work::Val(cur);
        let mut visited_vals: [V; 32] = [0; 32];
        let mut visited_vals_len = 0usize;
        let mut visited_defs: [Name; 24] = [0; 24];
        let mut visited_defs_len = 0usize;
        let mut budget = 256usize;
        let mut def_hops = 0usize;

        while sp > 0 {
            sp -= 1;
            if budget == 0 {
                return false;
            }
            budget -= 1;

            match stack[sp] {
                Work::Val(mut v) => {
                    while let Val::Let(_, _, b) = self.node(v) {
                        v = b;
                    }
                    if visited_vals[..visited_vals_len].contains(&v) {
                        continue;
                    }
                    if visited_vals_len < visited_vals.len() {
                        visited_vals[visited_vals_len] = v;
                        visited_vals_len += 1;
                    }
                    match self.node(v) {
                        Val::Small(_) | Val::Big(_) | Val::Sort(_) => {}
                        Val::Local(..) | Val::Lam(..) | Val::Pi(..) | Val::Str(_) => return false,
                        Val::Proj(_, _, x) => {
                            if sp >= stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Val(x);
                            sp += 1;
                        }
                        Val::Const(n, _) => {
                            if n == self.prim.zero
                                || n == self.prim.succ
                                || self.prim.ops.contains_key(&n)
                            {
                                continue;
                            }
                            let Some(d) = self.p.get(n) else {
                                return false;
                            };
                            match d.kind {
                                super::source::DeclKind::Rec(_) => return false,
                                super::source::DeclKind::Thm(_)
                                | super::source::DeclKind::Ctor(_)
                                | super::source::DeclKind::Ind(_)
                                | super::source::DeclKind::Axiom
                                | super::source::DeclKind::Opaque(_)
                                | super::source::DeclKind::Quot(_) => {}
                                super::source::DeclKind::Def { rhs, .. } => {
                                    if visited_defs[..visited_defs_len].contains(&n) {
                                        continue;
                                    }
                                    if def_hops >= 24 || sp >= stack.len() {
                                        return false;
                                    }
                                    def_hops += 1;
                                    if visited_defs_len < visited_defs.len() {
                                        visited_defs[visited_defs_len] = n;
                                        visited_defs_len += 1;
                                    }
                                    stack[sp] = Work::Src(rhs);
                                    sp += 1;
                                }
                            }
                        }
                        Val::App(f, _, _) => {
                            // Theorem applications are proof fields; skip their arguments.
                            if let Val::Const(n, _) = self.node(f) {
                                if matches!(
                                    self.p.get(n).map(|d| d.kind),
                                    Some(super::source::DeclKind::Thm(_))
                                ) {
                                    continue;
                                }
                            }
                            let args = self.slice(v);
                            if sp + 1 + args.len() > stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Val(f);
                            sp += 1;
                            for &a in args {
                                stack[sp] = Work::Val(a);
                                sp += 1;
                            }
                        }
                        Val::Let(..) => unreachable!(),
                    }
                }
                Work::Src(e) => {
                    let node = self.p.expr(e);
                    match node.tag() {
                        super::source::TAG_BVAR
                        | super::source::TAG_SORT
                        | super::source::TAG_NAT => {}
                        super::source::TAG_STR | super::source::TAG_FVAR => return false,
                        super::source::TAG_PI => {}
                        super::source::TAG_LAM => {
                            if sp >= stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(node.b());
                            sp += 1;
                        }
                        super::source::TAG_PROJ => {
                            if sp >= stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(node.b());
                            sp += 1;
                        }
                        super::source::TAG_APP => {
                            if sp + 2 > stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(node.a());
                            stack[sp + 1] = Work::Src(node.b());
                            sp += 2;
                        }
                        super::source::TAG_LET => {
                            let (_, val_e) = self.p.lets[node.a() as usize];
                            if sp + 2 > stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(val_e);
                            stack[sp + 1] = Work::Src(node.b());
                            sp += 2;
                        }
                        super::source::TAG_CONST => {
                            let n = node.a();
                            if n == self.prim.zero
                                || n == self.prim.succ
                                || self.prim.ops.contains_key(&n)
                            {
                                continue;
                            }
                            let Some(d) = self.p.get(n) else {
                                return false;
                            };
                            match d.kind {
                                super::source::DeclKind::Rec(_) => return false,
                                super::source::DeclKind::Thm(_)
                                | super::source::DeclKind::Ctor(_)
                                | super::source::DeclKind::Ind(_)
                                | super::source::DeclKind::Axiom
                                | super::source::DeclKind::Opaque(_)
                                | super::source::DeclKind::Quot(_) => {}
                                super::source::DeclKind::Def { rhs, .. } => {
                                    if visited_defs[..visited_defs_len].contains(&n) {
                                        continue;
                                    }
                                    if def_hops >= 24 || sp >= stack.len() {
                                        return false;
                                    }
                                    def_hops += 1;
                                    if visited_defs_len < visited_defs.len() {
                                        visited_defs[visited_defs_len] = n;
                                        visited_defs_len += 1;
                                    }
                                    stack[sp] = Work::Src(rhs);
                                    sp += 1;
                                }
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
        true
    }

    pub(crate) fn expand_literal(&mut self, v: V) -> R<V> {
        let pred = match self.node(v) {
            Val::Small(0) => {
                if self.prim.zero == 0 {
                    return Err(V2Error::invalid("MISSING_NAT_ZERO", "missing Nat.zero"));
                }
                self.decl(self.prim.zero)?;
                return Ok(self.v(Val::Const(self.prim.zero, 0)));
            }
            Val::Small(k) => self.v(Val::Small(k - 1)),
            Val::Big(i) => {
                let sub = nat_fast::sub_big_small_ref(self.big(i), 1);
                self.intern_nat_val(sub)?
            }
            Val::Str(i) => {
                let ch = self.require_builtin(self.prim.char_ty, "Char", 0)?;
                let of_nat = self.require_builtin(self.prim.char_of_nat, "Char.ofNat", 0)?;
                let level = self.h.levels.lists.intern(&[0]);
                let nil = self.require_builtin(self.prim.list_nil, "List.nil", level)?;
                let cons = self.require_builtin(self.prim.list_cons, "List.cons", level)?;
                let mk = self.require_builtin(self.prim.string_of_list, "String.ofList", 0)?;
                let mut tail = self.app(nil, ch);
                let text = self.p.strings[i as usize].as_ref();
                for c in text.chars().rev() {
                    let n = self.v(Val::Small(u64::from(c as u32)));
                    let value = self.app(of_nat, n);
                    tail = self.apps(cons, &[ch, value, tail]);
                }
                let s = self.app(mk, tail);
                return self.whnf(s);
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..) => return Ok(v),
        };
        if self.prim.succ == 0 {
            return Err(V2Error::invalid("MISSING_NAT_SUCC", "missing Nat.succ"));
        }
        self.decl(self.prim.succ)?;
        let succ = self.v(Val::Const(self.prim.succ, 0));
        Ok(self.app(succ, pred))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::source::OwnedProgram;
    use crate::CheckPolicy;
    use crate::types::{
        BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo,
        RecursorRule,
    };

    fn build_eq_arena(forged_fields: u32) -> (GlobalArena, NameId) {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nu1 = a.intern_name_str(NameId::ANONYMOUS, "u_1");
        let lu = a.intern_level(LevelNode::Param(nu));
        let lu1 = a.intern_level(LevelNode::Param(nu1));
        let su = a.intern_sort(lu);
        let su1 = a.intern_sort(lu1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let neq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let nrefl = a.intern_name_str(neq, "refl");
        let nrec = a.intern_name_str(neq, "rec");
        let equ = a.intern_const(neq, &[lu]);
        let reflu = a.intern_const(nrefl, &[lu]);
        let eq_ty = {
            let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
            let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        let refl_ret = {
            let t = a.intern_app(equ, b1);
            let t = a.intern_app(t, b0);
            a.intern_app(t, b0)
        };
        let refl_ty = {
            let t = a.intern_forall(nx, b0, refl_ret, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        let mot_eq = {
            let t = a.intern_app(equ, b2);
            let t = a.intern_app(t, b1);
            a.intern_app(t, b0)
        };
        let mot_ty = {
            let t = a.intern_forall(nx, mot_eq, su1, BinderInfo::Default);
            a.intern_forall(nx, b1, t, BinderInfo::Default)
        };
        let min_refl = {
            let t = a.intern_app(reflu, b2);
            a.intern_app(t, b1)
        };
        let min_ty = {
            let t = a.intern_app(b0, b1);
            a.intern_app(t, min_refl)
        };
        let maj = {
            let t = a.intern_app(equ, b4);
            let t = a.intern_app(t, b3);
            a.intern_app(t, b0)
        };
        let ret = {
            let t = a.intern_app(b3, b1);
            a.intern_app(t, b0)
        };
        let rec_ty = {
            let t = a.intern_forall(nx, maj, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, b3, t, BinderInfo::Default);
            let t = a.intern_forall(nx, min_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, mot_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        let rhs = {
            let t = a.intern_lam(nx, min_ty, b0, BinderInfo::Default);
            let t = a.intern_lam(nx, mot_ty, t, BinderInfo::Default);
            let t = a.intern_lam(nx, b0, t, BinderInfo::Default);
            a.intern_lam(nx, su, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: neq,
                level_params: Box::new([nu]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([neq]),
                ctors: Box::new([nrefl]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nrefl,
                level_params: Box::new([nu]),
                ty: refl_ty,
                indep_ind: neq,
                cidx: 0,
                num_params: 2,
                num_fields: forged_fields,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: nrec,
                level_params: Box::new([nu1, nu]),
                ty: rec_ty,
                all: Box::new([neq]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: nrefl, nfields: 0, rhs }]),
                k: true,
                is_unsafe: false,
            }],
        );
        a.finalize_readonly();
        (a, nrefl)
    }

    #[test]
    fn eq_refl_accepts_canonical_shape() {
        let (a, nrefl) = build_eq_arena(0);
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        assert_eq!(prim.eq_refl, nrefl.0);
    }

    #[test]
    fn eq_refl_rejects_forged_shape() {
        let (a, _nrefl) = build_eq_arena(1);
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        assert_eq!(prim.eq_refl, 0, "forged Eq.refl with fields != 0 must not register shortcut");
    }
}
