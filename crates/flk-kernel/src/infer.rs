//! Bidirectional type checking (`check`, `infer`, `known_type`, `sort`, `prop`)
//! directly in the unified `Val` domain.
//!
//! Includes iterative chain peeling for `Let`, `Lam`, and `Pi` telescopes so
//! deeply nested terms never exhaust native stack frames.

use super::level::U;
use super::locals::merge;
use super::source::{DeclEntry, DeclKind, List, Name, E, TAG_PI};
use super::{Check, Env, Scope, SmallArgs, V2Error, Val, ABS, MAX_SEMANTIC_DEPTH, NATIVE_DEPTH_LIMIT, R, V};

impl Check<'_> {
    #[inline]
    fn decl_ctx(&mut self, d: DeclEntry) -> Env {
        // Canonical positional universe params `1..=k` allow unrelated declarations
        // in the same worker chunk to share memoized values and equality results.
        // Quot declarations keep source param names for structural signature checks.
        if matches!(d.kind, DeclKind::Quot(_)) {
            self.fresh(d).1
        } else if d.params == 0 {
            0
        } else {
            let n = self.p.lists.get(d.params).len();
            let mut xs = SmallArgs::new();
            for i in 1..=n {
                xs.push(self.h.levels.param(i as u32));
            }
            let args = self.h.levels.lists.intern(&xs);
            self.root(d.params, args)
        }
    }

    pub(crate) fn declaration(&mut self, d: DeclEntry) -> R<()> {
        let ctx = self.decl_ctx(d);
        let ty = self.eval(d.ty, ctx)?;
        let level = self.sort(ty)?;
        match d.kind {
            DeclKind::Axiom => Ok(()),
            DeclKind::Thm(e) => {
                if level != 0 {
                    return Err(V2Error::invalid(
                        "NON_PROP_THEOREM",
                        "theorem type is not a proposition",
                    ));
                }
                let rhs = self.eval(e, ctx)?;
                self.check(rhs, ty)
            }
            DeclKind::Def { rhs: e, .. } | DeclKind::Opaque(e) => {
                let rhs = self.eval(e, ctx)?;
                self.check(rhs, ty)
            }
            DeclKind::Quot(qk) => self.quotient(d, qk, ty),
            DeclKind::Ind(_) | DeclKind::Ctor(_) | DeclKind::Rec(_) => Err(V2Error::invalid(
                "ORPHAN_IND_DECL",
                "orphaned structural declaration",
            )),
        }
    }

    /// Pass 2a for `OleanLibrary` compiler-generated partial definitions: verify `ty : Sort _`.
    pub(crate) fn declaration_type_only(&mut self, d: DeclEntry) -> R<()> {
        let ctx = self.decl_ctx(d);
        let ty = self.eval(d.ty, ctx)?;
        let _ = self.sort(ty)?;
        Ok(())
    }

    /// Pass 2b for `OleanLibrary` compiler-generated partial definitions: verify `val : ty`.
    pub(crate) fn declaration_body_only(&mut self, d: DeclEntry) -> R<()> {
        let ctx = self.decl_ctx(d);
        let ty = self.eval(d.ty, ctx)?;
        match d.kind {
            DeclKind::Opaque(e) | DeclKind::Def { rhs: e, .. } => {
                let rhs = self.eval(e, ctx)?;
                self.check(rhs, ty)
            }
            DeclKind::Axiom
            | DeclKind::Thm(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => Ok(()),
        }
    }

    pub(crate) fn sort(&mut self, t: V) -> R<U> {
        let ty = self.infer(t)?;
        if let Val::Sort(l) = self.node(ty) {
            return Ok(l);
        }
        let w = self.whnf(ty)?;
        match self.node(w) {
            Val::Sort(l) => Ok(l),
            Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => Err(V2Error::invalid(
                "NOT_A_SORT",
                format!(
                    "expected a type, got {} : {}",
                    self.describe(t, 4),
                    self.describe(w, 4)
                ),
            )),
        }
    }

    /// Conversion-only type synthesis for terms already known to be well typed.
    /// Result is tagged with `ABS` in `memo[v].ty` so it can NEVER bypass
    /// full verification in `infer()` or `check()`.
    pub(crate) fn known_type(&mut self, root: V) -> R<V> {
        let ty = self.h.memo[root as usize].ty;
        if ty != 0 {
            return Ok(ty & !ABS);
        }
        // Iteratively peel `Let` chains before recursing.
        let mut v = root;
        while let Val::Let(_, _, b) = self.node(v) {
            let m = self.h.memo[b as usize].ty;
            if m != 0 {
                let t = m & !ABS;
                self.h.memo[root as usize].ty = t | ABS;
                return Ok(t);
            }
            v = b;
        }
        let ty = self.h.memo[v as usize].ty;
        if ty != 0 {
            let t = ty & !ABS;
            self.h.memo[root as usize].ty = t | ABS;
            return Ok(t);
        }
        let t = match self.node(v) {
            Val::Local(_, ty) => ty,
            Val::Sort(l) => {
                let up = self.h.levels.succ(l);
                self.v(Val::Sort(up))
            }
            Val::Const(n, us) => self.const_type(n, us)?,
            Val::Small(_) | Val::Big(_) => self.v(Val::Const(self.prim.nat, 0)),
            Val::Str(_) => self.v(Val::Const(self.prim.string, 0)),
            Val::Let(..) => unreachable!("Let chain already peeled"),
            Val::App(..) | Val::Pi(..) | Val::Lam(..) | Val::Proj(..) => {
                if self.depth >= NATIVE_DEPTH_LIMIT {
                    let t = self.known_type_iter(v)?;
                    if root != v && self.h.memo[root as usize].ty == 0 {
                        self.h.memo[root as usize].ty = t | ABS;
                    }
                    return Ok(t);
                }
                self.with_depth_guard(|this| this.known_type_inner(v))?
            }
        };
        self.h.memo[v as usize].ty = t | ABS;
        if root != v && self.h.memo[root as usize].ty == 0 {
            self.h.memo[root as usize].ty = t | ABS;
        }
        Ok(t)
    }

    #[inline]
    fn known_type_inner(&mut self, v: V) -> R<V> {
        let t = match self.node(v) {
            Val::App(..) => self.infer_app::<false>(v)?,
            Val::Pi(d, s) => {
                let mut us_stack: Vec<U> = Vec::new();
                let mut cur_v = v;
                let mut cur_d = d;
                let mut cur_s = s;
                let end_u = loop {
                    let x = self.eigen(cur_d, self.top(cur_v));
                    let b = self.inst(cur_s, x)?;
                    let u = self.known_sort(cur_d)?;
                    us_stack.push(u);
                    if let Val::Pi(nd, ns) = self.node(b) {
                        cur_v = b;
                        cur_d = nd;
                        cur_s = ns;
                        continue;
                    }
                    break self.known_sort(b)?;
                };
                let mut level = end_u;
                for u in us_stack.into_iter().rev() {
                    level = self.h.levels.imax(u, level);
                }
                self.v(Val::Sort(level))
            }
            Val::Lam(d, s) => {
                let mut xs: Vec<V> = Vec::new();
                let mut cur_v = v;
                let mut cur_d = d;
                let mut cur_s = s;
                let mut body_ty = loop {
                    let x = self.eigen(cur_d, self.top(cur_v));
                    let b = self.inst(cur_s, x)?;
                    xs.push(x);
                    if let Val::Lam(nd, ns) = self.node(b) {
                        cur_v = b;
                        cur_d = nd;
                        cur_s = ns;
                        continue;
                    }
                    break self.known_type(b)?;
                };
                for x in xs.into_iter().rev() {
                    body_ty = self.abstract_pi(x, body_ty);
                }
                body_ty
            }
            Val::Proj(n, i, x) => self.project_type(n, i, x, true)?,
            Val::Local(..)
            | Val::Sort(_)
            | Val::Const(..)
            | Val::Let(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => unreachable!("leaf cases handled in known_type"),
        };
        Ok(t)
    }

    fn known_sort(&mut self, v: V) -> R<U> {
        let t = self.known_type(v)?;
        if let Val::Sort(l) = self.node(t) {
            return Ok(l);
        }
        let w = self.whnf(t)?;
        match self.node(w) {
            Val::Sort(l) => Ok(l),
            Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => Err(V2Error::invalid("NOT_A_SORT", "expected a sort")),
        }
    }

    #[inline]
    pub(crate) fn prop(&mut self, t: V) -> R<bool> {
        Ok(self.known_sort(t)? == 0)
    }

    /// Bidirectional checking `v : t` with iterative peeling for `Lam` and `Let` chains.
    pub(crate) fn check(&mut self, v: V, t: V) -> R<()> {
        if t == self.h.memo[v as usize].ty {
            return Ok(());
        }
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.check_iter(v, t);
        }
        self.check_inner(v, t)
    }

    #[inline]
    fn check_inner(&mut self, mut v: V, mut t: V) -> R<()> {
        let mut peeled_first: Option<(V, V)> = None;
        let mut peeled_rest: Vec<(V, V)> = Vec::new();
        loop {
            let known = self.h.memo[v as usize].ty;
            if t == known {
                break;
            }
            if known == 0 || (known & ABS) != 0 {
                if matches!(self.node(v), Val::Lam(..) | Val::Let(..)) {
                    if let Some(&prev) = self.h.checked_binders.get(&v) {
                        if self.eq(prev, t)? {
                            break;
                        }
                    }
                }
                match self.node(v) {
                    Val::Lam(d, s) => {
                        let (e, r) = self.pi(t)?;
                        if d != e {
                            self.sort(d)?;
                            if !self.eq(d, e)? {
                                return Err(V2Error::invalid(
                                    "LAM_DOM_MISMATCH",
                                    format!(
                                        "lambda domain mismatch {} vs {}",
                                        self.describe(d, 4),
                                        self.describe(e, 4)
                                    ),
                                ));
                            }
                        }
                        let x = self.eigen(d, merge(self.top(v), self.top(t)));
                        let rhs = self.inst(s, x)?;
                        let out = self.inst(r, x)?;
                        if peeled_first.is_none() {
                            peeled_first = Some((v, t));
                        } else {
                            peeled_rest.push((v, t));
                        }
                        v = rhs;
                        t = out;
                        continue;
                    }
                    Val::Let(d, x, b) => {
                        self.sort(d)?;
                        self.with_depth_guard(|this| this.check(x, d))?;
                        if peeled_first.is_none() {
                            peeled_first = Some((v, t));
                        } else {
                            peeled_rest.push((v, t));
                        }
                        v = b;
                        continue;
                    }
                    Val::Sort(_)
                    | Val::Local(..)
                    | Val::Const(..)
                    | Val::App(..)
                    | Val::Pi(..)
                    | Val::Proj(..)
                    | Val::Small(_)
                    | Val::Big(_)
                    | Val::Str(_) => {}
                }
            }
            let ty = self.infer(v)?;
            if !self.eq(ty, t)? {
                return Err(V2Error::invalid(
                    "TYPE_MISMATCH",
                    format!(
                        "type mismatch: {} has type {} but expected {}",
                        self.describe(v, 4),
                        self.describe(ty, 5),
                        self.describe(t, 5)
                    ),
                ));
            }
            break;
        }
        if let Some((bv, bt)) = peeled_first {
            self.h.checked_binders.insert(bv, bt);
        }
        for (bv, bt) in peeled_rest {
            self.h.checked_binders.insert(bv, bt);
        }
        Ok(())
    }

    pub(crate) fn pi(&mut self, t: V) -> R<(V, Scope)> {
        if let Val::Pi(d, s) = self.node(t) {
            return Ok((d, s));
        }
        let ty = self.whnf(t)?;
        match self.node(ty) {
            Val::Pi(d, s) => Ok((d, s)),
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => Err(V2Error::invalid(
                "FUNCTION_EXPECTED",
                format!("expected function type, got {}", self.describe(ty, 5)),
            )),
        }
    }

    pub(crate) fn const_type(&mut self, n: Name, us: List) -> R<V> {
        let d = self.decl(n)?;
        if self.p.lists.get(d.params).len() != self.h.levels.lists.get(us).len() {
            return Err(V2Error::invalid(
                "LEVEL_ARITY",
                format!("wrong number of universes for {}", self.p.display_name(n)),
            ));
        }
        let root = self.root(d.params, us);
        self.eval(d.ty, root)
    }

    /// Walk saturated application spines over raw `Pi` source telescopes,
    /// allocating only the final instantiated codomain type.
    fn infer_app<const VERIFY: bool>(&mut self, v: V) -> R<V> {
        let Val::App(f, start, n) = self.node(v) else {
            unreachable!("infer_app requires Val::App")
        };
        let mut i = start as usize;
        let end = i + n as usize;
        let mut ty = if VERIFY {
            self.infer(f)?
        } else {
            self.known_type(f)?
        };
        while i < end {
            let arg = self.h.args[i];
            i += 1;
            let (domain, scope) = self.pi(ty)?;
            if VERIFY {
                self.check(arg, domain)?;
            }
            if (scope.0 & ABS) != 0 {
                ty = self.inst(scope, arg)?;
                continue;
            }
            let mut e = scope.0;
            let mut env = self.extend(scope.1, arg, e);
            while i < end {
                let pi = self.p.expr(e);
                if pi.tag() != TAG_PI {
                    break;
                }
                let x = self.h.args[i];
                i += 1;
                if VERIFY {
                    let d = self.eval(pi.a(), env)?;
                    self.check(x, d)?;
                }
                e = pi.b();
                env = self.extend(env, x, e);
            }
            ty = self.eval(e, env)?;
        }
        Ok(ty)
    }

    /// Full type inference `infer(v) -> ty` with verified memoization in `memo[v].ty`.
    pub(crate) fn infer(&mut self, root: V) -> R<V> {
        let m = self.h.memo[root as usize].ty;
        if m != 0 && (m & ABS) == 0 {
            return Ok(m);
        }
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.infer_iter(root);
        }

        // Iteratively peel `Let` chains so deep `let` nests use O(1) OS stack.
        let mut v = root;
        let mut peeled_lets: Vec<V> = Vec::new();
        while let Val::Let(d, x, b) = self.node(v) {
            let bm = self.h.memo[v as usize].ty;
            if bm != 0 && (bm & ABS) == 0 {
                for lv in peeled_lets {
                    self.h.memo[lv as usize].ty = bm;
                }
                return Ok(bm);
            }
            self.sort(d)?;
            self.check(x, d)?;
            peeled_lets.push(v);
            v = b;
        }

        let m = self.h.memo[v as usize].ty;
        if m != 0 && (m & ABS) == 0 {
            for lv in peeled_lets {
                self.h.memo[lv as usize].ty = m;
            }
            return Ok(m);
        }

        let ty = self.with_native_frame(|this| this.infer_inner(v))?;
        self.h.memo[v as usize].ty = ty;
        for lv in peeled_lets {
            self.h.memo[lv as usize].ty = ty;
        }
        Ok(ty)
    }

    #[inline]
    fn infer_inner(&mut self, v: V) -> R<V> {
        let ty = match self.node(v) {
            Val::Local(_, ty) => ty,
            Val::Sort(l) => {
                let up = self.h.levels.succ(l);
                self.v(Val::Sort(up))
            }
            Val::Const(n, us) => self.const_type(n, us)?,
            Val::App(..) => self.infer_app::<true>(v)?,
            Val::Pi(domain, s) => {
                let mut levels_stack: Vec<(V, U)> = Vec::new();
                let mut cur_v = v;
                let mut cur_d = domain;
                let mut cur_s = s;
                let end_w = loop {
                    let u = self.sort(cur_d)?;
                    let x = self.eigen(cur_d, self.top(cur_v));
                    let body = self.inst(cur_s, x)?;
                    levels_stack.push((cur_v, u));
                    if let Val::Pi(nd, ns) = self.node(body) {
                        let bm = self.h.memo[body as usize].ty;
                        if bm != 0 && (bm & ABS) == 0 {
                            if let Val::Sort(w) = self.node(bm) {
                                break w;
                            }
                        }
                        cur_v = body;
                        cur_d = nd;
                        cur_s = ns;
                        continue;
                    }
                    break self.sort(body)?;
                };
                let mut level = end_w;
                for (pv, u) in levels_stack.into_iter().rev() {
                    level = self.h.levels.imax(u, level);
                    let sort_v = self.v(Val::Sort(level));
                    self.h.memo[pv as usize].ty = sort_v;
                }
                self.h.memo[v as usize].ty
            }
            Val::Lam(domain, s) => {
                let mut binders: Vec<(V, V)> = Vec::new();
                let mut cur_v = v;
                let mut cur_d = domain;
                let mut cur_s = s;
                let mut acc_ty = loop {
                    self.sort(cur_d)?;
                    let x = self.eigen(cur_d, self.top(cur_v));
                    let body = self.inst(cur_s, x)?;
                    binders.push((cur_v, x));
                    if let Val::Lam(nd, ns) = self.node(body) {
                        let bm = self.h.memo[body as usize].ty;
                        if bm != 0 && (bm & ABS) == 0 {
                            break bm;
                        }
                        cur_v = body;
                        cur_d = nd;
                        cur_s = ns;
                        continue;
                    }
                    break self.infer(body)?;
                };
                for (lv, x) in binders.into_iter().rev() {
                    acc_ty = self.abstract_pi(x, acc_ty);
                    self.h.memo[lv as usize].ty = acc_ty;
                }
                acc_ty
            }
            Val::Let(..) => unreachable!("Let chain already peeled"),
            Val::Proj(n, i, x) => self.project_type(n, i, x, false)?,
            Val::Small(_) | Val::Big(_) => {
                self.validate_nat()?;
                self.v(Val::Const(self.prim.nat, 0))
            }
            Val::Str(_) => {
                self.validate_string()?;
                self.v(Val::Const(self.prim.string, 0))
            }
        };
        Ok(ty)
    }

    fn project_type(&mut self, n: Name, idx: u32, x: V, known: bool) -> R<V> {
        let ty = if known {
            self.known_type(x)?
        } else {
            self.infer(x)?
        };
        self.project_type_from_obj_ty(n, idx, x, ty)
    }

    fn project_type_from_obj_ty(&mut self, n: Name, idx: u32, x: V, obj_ty: V) -> R<V> {
        let ty = self.whnf(obj_ty)?;
        let Val::Const(owner, levels) = self.node(self.head(ty)) else {
            return Err(V2Error::invalid(
                "PROJ_NON_IND",
                "projection of a non-inductive type",
            ));
        };
        if owner != n {
            return Err(V2Error::invalid(
                "PROJ_NAME_MISMATCH",
                "projection type name mismatch",
            ));
        }
        let Some(info) = self.p.ind(n) else {
            return Err(V2Error::invalid(
                "PROJ_NON_IND",
                "projection type is not inductive",
            ));
        };
        if info.indices != 0 {
            return Err(V2Error::invalid(
                "PROJ_INDEXED",
                "projection is forbidden on indexed inductive families",
            ));
        }
        if info.ctors.len() != 1 {
            return Err(V2Error::invalid(
                "PROJ_NOT_STRUCT",
                "projection requires exactly one constructor",
            ));
        }
        let ctor = info.ctors[0];
        let Some(c) = self.p.ctor(ctor) else {
            return Err(V2Error::invalid("UNKNOWN_CTOR", "unknown constructor"));
        };
        if idx >= c.fields {
            return Err(V2Error::invalid(
                "PROJ_OOB",
                format!("field {idx} does not exist"),
            ));
        }
        let args = self.args(ty);
        if args.len() != (info.params + info.indices) as usize {
            return Err(V2Error::invalid(
                "PROJ_UNSATURATED",
                "unsaturated projection type",
            ));
        }
        let mut r = self.const_type(ctor, levels)?;
        for &p in &args[..info.params as usize] {
            let (_, s) = self.pi(r)?;
            r = self.inst(s, p)?;
        }
        let proof = self.prop(ty)?;
        for j in 0..=idx {
            let (field, s) = self.pi(r)?;
            if j == idx {
                if proof && !self.prop(field)? {
                    return Err(V2Error::invalid(
                        "PROJ_DATA_FROM_PROP",
                        "data projection from Prop",
                    ));
                }
                return Ok(field);
            }
            let p = self.v(Val::Proj(n, j, x));
            let body = self.inst(s, p)?;
            if proof && !self.prop(field)? {
                let fresh = self.local(field);
                let alternate = self.inst(s, fresh)?;
                if !self.same_syntax(body, alternate)? {
                    return Err(V2Error::invalid(
                        "PROJ_DEP_DATA_FROM_PROP",
                        "dependent data projection from Prop",
                    ));
                }
            }
            r = body;
        }
        unreachable!("loop terminates at j == idx")
    }

    /// Heap-backed iterative `known_type` fallback for deep trees (`depth >= NATIVE_DEPTH_LIMIT`).
    #[cold]
    fn known_type_iter(&mut self, root: V) -> R<V> {
        self.with_depth_guard(|this| this.known_type_iter_inner(root))
    }

    #[cold]
    fn known_type_iter_inner(&mut self, root: V) -> R<V> {
        enum KFrame {
            AppHead { app_v: V, start: usize, end: usize },
            Proj { proj_v: V, name: Name, idx: u32, x: V },
            PiDom { pi_v: V, body: V },
            PiBody { pi_v: V, u: U },
            LamBody { lam_v: V, x: V },
            LetChain { orig: V },
        }

        let mut stack: Vec<KFrame> = Vec::with_capacity(64);
        let mut cur = root;
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.steps += 1;
            if self.steps >= self.budget {
                return Err(V2Error::BudgetExhausted);
            }
            let orig = cur;
            while let Val::Let(_, _, b) = self.node(cur) {
                let m = self.h.memo[cur as usize].ty;
                if m != 0 {
                    break;
                }
                cur = b;
            }
            let cached = self.h.memo[cur as usize].ty;
            if cached != 0 {
                result = cached & !ABS;
                if orig != cur && self.h.memo[orig as usize].ty == 0 {
                    self.h.memo[orig as usize].ty = result | ABS;
                }
            } else {
                if orig != cur {
                    stack.push(KFrame::LetChain { orig });
                }
                match self.node(cur) {
                    Val::Local(_, ty) => {
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::Sort(l) => {
                        let up = self.h.levels.succ(l);
                        let ty = self.v(Val::Sort(up));
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::Const(n, us) => {
                        let ty = self.const_type(n, us)?;
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::Small(_) | Val::Big(_) => {
                        let ty = self.v(Val::Const(self.prim.nat, 0));
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::Str(_) => {
                        let ty = self.v(Val::Const(self.prim.string, 0));
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::App(f, start, n) => {
                        let st = start as usize;
                        stack.push(KFrame::AppHead {
                            app_v: cur,
                            start: st,
                            end: st + n as usize,
                        });
                        cur = f;
                        continue 'dispatch;
                    }
                    Val::Proj(name, idx, x) => {
                        stack.push(KFrame::Proj {
                            proj_v: cur,
                            name,
                            idx,
                            x,
                        });
                        cur = x;
                        continue 'dispatch;
                    }
                    Val::Pi(d, s) => {
                        let x = self.eigen(d, self.top(cur));
                        let body = self.inst(s, x)?;
                        stack.push(KFrame::PiDom { pi_v: cur, body });
                        cur = d;
                        continue 'dispatch;
                    }
                    Val::Lam(d, s) => {
                        let x = self.eigen(d, self.top(cur));
                        let body = self.inst(s, x)?;
                        stack.push(KFrame::LamBody { lam_v: cur, x });
                        cur = body;
                        continue 'dispatch;
                    }
                    Val::Let(..) => unreachable!("Let chain already peeled"),
                }
            }

            while let Some(frame) = stack.pop() {
                match frame {
                    KFrame::LetChain { orig } => {
                        if self.h.memo[orig as usize].ty == 0 {
                            self.h.memo[orig as usize].ty = result | ABS;
                        }
                    }
                    KFrame::AppHead { app_v, start, end } => {
                        let mut i = start;
                        let mut ty = result;
                        while i < end {
                            let arg = self.h.args[i];
                            i += 1;
                            let (_, scope) = self.pi(ty)?;
                            if (scope.0 & ABS) != 0 {
                                ty = self.inst(scope, arg)?;
                                continue;
                            }
                            let mut e = scope.0;
                            let mut env = self.extend(scope.1, arg, e);
                            while i < end {
                                let pi = self.p.expr(e);
                                if pi.tag() != TAG_PI {
                                    break;
                                }
                                let x = self.h.args[i];
                                i += 1;
                                e = pi.b();
                                env = self.extend(env, x, e);
                            }
                            ty = self.eval(e, env)?;
                        }
                        self.h.memo[app_v as usize].ty = ty | ABS;
                        result = ty;
                    }
                    KFrame::Proj {
                        proj_v,
                        name,
                        idx,
                        x,
                    } => {
                        let ty = self.project_type_from_obj_ty(name, idx, x, result)?;
                        self.h.memo[proj_v as usize].ty = ty | ABS;
                        result = ty;
                    }
                    KFrame::PiDom { pi_v, body } => {
                        let u = match self.node(result) {
                            Val::Sort(l) => l,
                            Val::Local(..)
                            | Val::Const(..)
                            | Val::App(..)
                            | Val::Pi(..)
                            | Val::Lam(..)
                            | Val::Let(..)
                            | Val::Proj(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_) => {
                                let w = self.whnf(result)?;
                                let Val::Sort(l) = self.node(w) else {
                                    return Err(V2Error::invalid("NOT_A_SORT", "expected a sort"));
                                };
                                l
                            }
                        };
                        stack.push(KFrame::PiBody { pi_v, u });
                        cur = body;
                        continue 'dispatch;
                    }
                    KFrame::PiBody { pi_v, u } => {
                        let w_lvl = match self.node(result) {
                            Val::Sort(l) => l,
                            Val::Local(..)
                            | Val::Const(..)
                            | Val::App(..)
                            | Val::Pi(..)
                            | Val::Lam(..)
                            | Val::Let(..)
                            | Val::Proj(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_) => {
                                let w = self.whnf(result)?;
                                let Val::Sort(l) = self.node(w) else {
                                    return Err(V2Error::invalid("NOT_A_SORT", "expected a sort"));
                                };
                                l
                            }
                        };
                        let level = self.h.levels.imax(u, w_lvl);
                        let ty = self.v(Val::Sort(level));
                        self.h.memo[pi_v as usize].ty = ty | ABS;
                        result = ty;
                    }
                    KFrame::LamBody { lam_v, x } => {
                        let ty = self.abstract_pi(x, result);
                        self.h.memo[lam_v as usize].ty = ty | ABS;
                        result = ty;
                    }
                }
            }
            return Ok(result);
        }
    }

    #[cold]
    fn infer_iter(&mut self, root: V) -> R<V> {
        self.with_depth_guard(|this| this.infer_check_driver(IterGoal::Infer(root)))
    }

    #[cold]
    fn check_iter(&mut self, v: V, expected: V) -> R<()> {
        let _ =
            self.with_depth_guard(|this| this.infer_check_driver(IterGoal::Check(v, expected)))?;
        Ok(())
    }

    /// Unified heap-backed iterative `infer` / `check` machine for deep terms
    /// (`depth >= NATIVE_DEPTH_LIMIT`), guaranteeing O(1) OS stack usage on arbitrarily
    /// deep right-nested `App` / `Lam` / `Pi` / `Let` / `Proj` terms.
    #[cold]
    fn infer_check_driver(&mut self, initial: IterGoal) -> R<V> {
        enum AppCont {
            Scope(Scope),
            Raw { e: E, env: Env },
        }

        enum Frame {
            VerifyCheck {
                v: V,
                expected: V,
            },
            AppHead {
                app_v: V,
                start: usize,
                end: usize,
            },
            AppArg {
                app_v: V,
                next_i: usize,
                end: usize,
                arg: V,
                cont: AppCont,
            },
            ProjObj {
                proj_v: V,
                name: Name,
                idx: u32,
                x: V,
            },
            PiDom {
                pi_v: V,
                d: V,
                s: Scope,
            },
            PiBody {
                pi_v: V,
                u: U,
            },
            LamDom {
                lam_v: V,
                d: V,
                s: Scope,
            },
            LamBody {
                lam_v: V,
                x: V,
            },
            LetDom {
                let_v: V,
                d: V,
                x: V,
                b: V,
                expected: Option<V>,
            },
            LetVal {
                let_v: V,
                b: V,
                expected: Option<V>,
            },
            LetBody {
                let_v: V,
                expected: Option<V>,
            },
            CheckLamDom {
                lam_v: V,
                d: V,
                e: V,
                s: Scope,
                r: Scope,
                t: V,
            },
            CheckLamBody {
                lam_v: V,
                t: V,
            },
        }

        let mut stack: Vec<Frame> = Vec::with_capacity(128);
        let mut goal = initial;
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.steps += 1;
            if self.steps >= self.budget {
                return Err(V2Error::BudgetExhausted);
            }

            match goal {
                IterGoal::Check(v, t) => {
                    let known = self.h.memo[v as usize].ty;
                    if t == known {
                        result = t;
                    } else {
                        let mut handled = false;
                        result = 0;
                        if known == 0 || (known & ABS) != 0 {
                            if matches!(self.node(v), Val::Lam(..) | Val::Let(..)) {
                                if let Some(&prev) = self.h.checked_binders.get(&v) {
                                    if self.eq(prev, t)? {
                                        result = t;
                                        handled = true;
                                    }
                                }
                            }
                            if !handled {
                                match self.node(v) {
                                    Val::Lam(d, s) => {
                                        let (e, r) = self.pi(t)?;
                                        if d != e {
                                            stack.push(Frame::CheckLamDom {
                                                lam_v: v,
                                                d,
                                                e,
                                                s,
                                                r,
                                                t,
                                            });
                                            goal = IterGoal::Infer(d);
                                            continue 'dispatch;
                                        }
                                        let x = self.eigen(d, merge(self.top(v), self.top(t)));
                                        let rhs = self.inst(s, x)?;
                                        let out = self.inst(r, x)?;
                                        stack.push(Frame::CheckLamBody { lam_v: v, t });
                                        goal = IterGoal::Check(rhs, out);
                                        continue 'dispatch;
                                    }
                                    Val::Let(d, x, b) => {
                                        stack.push(Frame::LetDom {
                                            let_v: v,
                                            d,
                                            x,
                                            b,
                                            expected: Some(t),
                                        });
                                        goal = IterGoal::Infer(d);
                                        continue 'dispatch;
                                    }
                                    Val::Sort(_)
                                    | Val::Local(..)
                                    | Val::Const(..)
                                    | Val::App(..)
                                    | Val::Pi(..)
                                    | Val::Proj(..)
                                    | Val::Small(_)
                                    | Val::Big(_)
                                    | Val::Str(_) => {}
                                }
                            }
                        }
                        if !handled {
                            stack.push(Frame::VerifyCheck { v, expected: t });
                            goal = IterGoal::Infer(v);
                            continue 'dispatch;
                        }
                    }
                }
                IterGoal::Infer(v) => {
                    let m = self.h.memo[v as usize].ty;
                    if m != 0 && (m & ABS) == 0 {
                        result = m;
                    } else {
                        match self.node(v) {
                            Val::Local(_, ty) => {
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::Sort(l) => {
                                let up = self.h.levels.succ(l);
                                let ty = self.v(Val::Sort(up));
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::Const(n, us) => {
                                let ty = self.const_type(n, us)?;
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::Small(_) | Val::Big(_) => {
                                self.validate_nat()?;
                                let ty = self.v(Val::Const(self.prim.nat, 0));
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::Str(_) => {
                                self.validate_string()?;
                                let ty = self.v(Val::Const(self.prim.string, 0));
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::App(f, start, n) => {
                                let st = start as usize;
                                stack.push(Frame::AppHead {
                                    app_v: v,
                                    start: st,
                                    end: st + n as usize,
                                });
                                goal = IterGoal::Infer(f);
                                continue 'dispatch;
                            }
                            Val::Proj(name, idx, x) => {
                                stack.push(Frame::ProjObj {
                                    proj_v: v,
                                    name,
                                    idx,
                                    x,
                                });
                                goal = IterGoal::Infer(x);
                                continue 'dispatch;
                            }
                            Val::Pi(d, s) => {
                                stack.push(Frame::PiDom { pi_v: v, d, s });
                                goal = IterGoal::Infer(d);
                                continue 'dispatch;
                            }
                            Val::Lam(d, s) => {
                                stack.push(Frame::LamDom { lam_v: v, d, s });
                                goal = IterGoal::Infer(d);
                                continue 'dispatch;
                            }
                            Val::Let(d, x, b) => {
                                stack.push(Frame::LetDom {
                                    let_v: v,
                                    d,
                                    x,
                                    b,
                                    expected: None,
                                });
                                goal = IterGoal::Infer(d);
                                continue 'dispatch;
                            }
                        }
                    }
                }
            }

            // Deliver `result` up the continuation stack.
            while let Some(frame) = stack.pop() {
                match frame {
                    Frame::VerifyCheck { v, expected } => {
                        if !self.eq(result, expected)? {
                            return Err(V2Error::invalid(
                                "TYPE_MISMATCH",
                                format!(
                                    "type mismatch: {} has type {} but expected {}",
                                    self.describe(v, 4),
                                    self.describe(result, 5),
                                    self.describe(expected, 5)
                                ),
                            ));
                        }
                        result = expected;
                    }
                    Frame::AppHead { app_v, start, end } => {
                        if start >= end {
                            self.h.memo[app_v as usize].ty = result;
                        } else {
                            let arg = self.h.args[start];
                            let (domain, scope) = self.pi(result)?;
                            stack.push(Frame::AppArg {
                                app_v,
                                next_i: start + 1,
                                end,
                                arg,
                                cont: AppCont::Scope(scope),
                            });
                            goal = IterGoal::Check(arg, domain);
                            continue 'dispatch;
                        }
                    }
                    Frame::AppArg {
                        app_v,
                        next_i,
                        end,
                        arg,
                        cont,
                    } => {
                        match cont {
                            AppCont::Scope(scope) => {
                                if (scope.0 & ABS) != 0 {
                                    let ty = self.inst(scope, arg)?;
                                    if next_i >= end {
                                        self.h.memo[app_v as usize].ty = ty;
                                        result = ty;
                                    } else {
                                        let next_arg = self.h.args[next_i];
                                        let (domain, next_scope) = self.pi(ty)?;
                                        stack.push(Frame::AppArg {
                                            app_v,
                                            next_i: next_i + 1,
                                            end,
                                            arg: next_arg,
                                            cont: AppCont::Scope(next_scope),
                                        });
                                        goal = IterGoal::Check(next_arg, domain);
                                        continue 'dispatch;
                                    }
                                } else {
                                    let e = scope.0;
                                    let env = self.extend(scope.1, arg, e);
                                    if next_i < end && self.p.expr(e).tag() == TAG_PI {
                                        let pi = self.p.expr(e);
                                        let next_arg = self.h.args[next_i];
                                        let d = self.eval(pi.a(), env)?;
                                        stack.push(Frame::AppArg {
                                            app_v,
                                            next_i: next_i + 1,
                                            end,
                                            arg: next_arg,
                                            cont: AppCont::Raw { e: pi.b(), env },
                                        });
                                        goal = IterGoal::Check(next_arg, d);
                                        continue 'dispatch;
                                    }
                                    let ty = self.eval(e, env)?;
                                    if next_i >= end {
                                        self.h.memo[app_v as usize].ty = ty;
                                        result = ty;
                                    } else {
                                        let next_arg = self.h.args[next_i];
                                        let (domain, next_scope) = self.pi(ty)?;
                                        stack.push(Frame::AppArg {
                                            app_v,
                                            next_i: next_i + 1,
                                            end,
                                            arg: next_arg,
                                            cont: AppCont::Scope(next_scope),
                                        });
                                        goal = IterGoal::Check(next_arg, domain);
                                        continue 'dispatch;
                                    }
                                }
                            }
                            AppCont::Raw { e, env } => {
                                let next_env = self.extend(env, arg, e);
                                if next_i < end && self.p.expr(e).tag() == TAG_PI {
                                    let pi = self.p.expr(e);
                                    let next_arg = self.h.args[next_i];
                                    let d = self.eval(pi.a(), next_env)?;
                                    stack.push(Frame::AppArg {
                                        app_v,
                                        next_i: next_i + 1,
                                        end,
                                        arg: next_arg,
                                        cont: AppCont::Raw {
                                            e: pi.b(),
                                            env: next_env,
                                        },
                                    });
                                    goal = IterGoal::Check(next_arg, d);
                                    continue 'dispatch;
                                }
                                let ty = self.eval(e, next_env)?;
                                if next_i >= end {
                                    self.h.memo[app_v as usize].ty = ty;
                                    result = ty;
                                } else {
                                    let next_arg = self.h.args[next_i];
                                    let (domain, next_scope) = self.pi(ty)?;
                                    stack.push(Frame::AppArg {
                                        app_v,
                                        next_i: next_i + 1,
                                        end,
                                        arg: next_arg,
                                        cont: AppCont::Scope(next_scope),
                                    });
                                    goal = IterGoal::Check(next_arg, domain);
                                    continue 'dispatch;
                                }
                            }
                        }
                    }
                    Frame::ProjObj {
                        proj_v,
                        name,
                        idx,
                        x,
                    } => {
                        let ty = self.project_type_from_obj_ty(name, idx, x, result)?;
                        self.h.memo[proj_v as usize].ty = ty;
                        result = ty;
                    }
                    Frame::PiDom { pi_v, d, s } => {
                        let u = self.expect_sort_val(d, result)?;
                        let x = self.eigen(d, self.top(pi_v));
                        let body = self.inst(s, x)?;
                        stack.push(Frame::PiBody { pi_v, u });
                        goal = IterGoal::Infer(body);
                        continue 'dispatch;
                    }
                    Frame::PiBody { pi_v, u } => {
                        let w = self.expect_sort_val(pi_v, result)?;
                        let level = self.h.levels.imax(u, w);
                        let ty = self.v(Val::Sort(level));
                        self.h.memo[pi_v as usize].ty = ty;
                        result = ty;
                    }
                    Frame::LamDom { lam_v, d, s } => {
                        let _ = self.expect_sort_val(d, result)?;
                        let x = self.eigen(d, self.top(lam_v));
                        let body = self.inst(s, x)?;
                        stack.push(Frame::LamBody { lam_v, x });
                        goal = IterGoal::Infer(body);
                        continue 'dispatch;
                    }
                    Frame::LamBody { lam_v, x } => {
                        let ty = self.abstract_pi(x, result);
                        self.h.memo[lam_v as usize].ty = ty;
                        result = ty;
                    }
                    Frame::LetDom {
                        let_v,
                        d,
                        x,
                        b,
                        expected,
                    } => {
                        let _ = self.expect_sort_val(d, result)?;
                        stack.push(Frame::LetVal { let_v, b, expected });
                        goal = IterGoal::Check(x, d);
                        continue 'dispatch;
                    }
                    Frame::LetVal { let_v, b, expected } => {
                        stack.push(Frame::LetBody { let_v, expected });
                        goal = match expected {
                            Some(t) => IterGoal::Check(b, t),
                            None => IterGoal::Infer(b),
                        };
                        continue 'dispatch;
                    }
                    Frame::LetBody { let_v, expected } => {
                        if let Some(t) = expected {
                            self.h.checked_binders.insert(let_v, t);
                            result = t;
                        } else {
                            self.h.memo[let_v as usize].ty = result;
                        }
                    }
                    Frame::CheckLamDom {
                        lam_v,
                        d,
                        e,
                        s,
                        r,
                        t,
                    } => {
                        let _ = self.expect_sort_val(d, result)?;
                        if !self.eq(d, e)? {
                            return Err(V2Error::invalid(
                                "LAM_DOM_MISMATCH",
                                format!(
                                    "lambda domain mismatch {} vs {}",
                                    self.describe(d, 4),
                                    self.describe(e, 4)
                                ),
                            ));
                        }
                        let x = self.eigen(d, merge(self.top(lam_v), self.top(t)));
                        let rhs = self.inst(s, x)?;
                        let out = self.inst(r, x)?;
                        stack.push(Frame::CheckLamBody { lam_v, t });
                        goal = IterGoal::Check(rhs, out);
                        continue 'dispatch;
                    }
                    Frame::CheckLamBody { lam_v, t } => {
                        self.h.checked_binders.insert(lam_v, t);
                        result = t;
                    }
                }
            }
            return Ok(result);
        }
    }

    fn expect_sort_val(&mut self, term: V, ty: V) -> R<U> {
        if let Val::Sort(l) = self.node(ty) {
            return Ok(l);
        }
        let w = self.whnf(ty)?;
        match self.node(w) {
            Val::Sort(l) => Ok(l),
            Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => Err(V2Error::invalid(
                "NOT_A_SORT",
                format!(
                    "expected a type, got {} : {}",
                    self.describe(term, 4),
                    self.describe(w, 4)
                ),
            )),
        }
    }
}

enum IterGoal {
    Infer(V),
    Check(V, V),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::compute::SharedNaturals;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::CheckPolicy;
    use crate::types::{BinderInfo, Decl, LevelId, NameId};

    fn mk_pqf_arena() -> (GlobalArena, NameId, NameId, NameId, NameId, NameId) {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let np = a.intern_name_str(NameId::ANONYMOUS, "P");
        let nq = a.intern_name_str(NameId::ANONYMOUS, "Q");
        let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
        let nhp = a.intern_name_str(NameId::ANONYMOUS, "hp");
        let nhq = a.intern_name_str(NameId::ANONYMOUS, "hq");
        let ep = a.intern_const(np, &[]);
        let eq = a.intern_const(nq, &[]);
        let f_ty = a.intern_forall(nx, ep, ep, BinderInfo::Default);
        a.push_decl(Decl::Axiom { name: np, level_params: Box::new([]), ty: prop, is_unsafe: false });
        a.push_decl(Decl::Axiom { name: nq, level_params: Box::new([]), ty: prop, is_unsafe: false });
        a.push_decl(Decl::Axiom { name: nf, level_params: Box::new([]), ty: f_ty, is_unsafe: false });
        a.push_decl(Decl::Axiom { name: nhp, level_params: Box::new([]), ty: ep, is_unsafe: false });
        a.push_decl(Decl::Axiom { name: nhq, level_params: Box::new([]), ty: eq, is_unsafe: false });
        a.finalize_readonly();
        (a, np, nq, nf, nhp, nhq)
    }

    #[test]
    fn valid_app_infers_and_caches() {
        let (a, np, _nq, nf, nhp, _nhq) = mk_pqf_arena();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        let vf = c.v(Val::Const(nf.0, 0));
        let vhp = c.v(Val::Const(nhp.0, 0));
        let good = c.app(vf, vhp);
        let vp = c.v(Val::Const(np.0, 0));
        assert_eq!(c.infer(good).unwrap(), vp);
        assert_eq!(c.infer(good).unwrap(), vp);
    }

    #[test]
    fn known_type_abs_tag_cannot_bypass_infer() {
        let (a, np, _nq, nf, _nhp, nhq) = mk_pqf_arena();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        let vf = c.v(Val::Const(nf.0, 0));
        let vhq = c.v(Val::Const(nhq.0, 0));
        let bad = c.app(vf, vhq);
        let vp = c.v(Val::Const(np.0, 0));
        // Conversion-only known_type skips argument verification and tags memo with ABS.
        assert_eq!(c.known_type(bad).unwrap(), vp);
        // Full infer MUST NOT treat the ABS-tagged memo entry as verified.
        assert!(c.infer(bad).is_err(), "known_type ABS tag must not bypass infer");
    }
}
